/**
 * A small, backend-neutral tensor graph.
 *
 * The op set is deliberately a subset of what WebNN's MLGraphBuilder offers
 * (element-wise maths, clamp, cast, gather, expand), so any graph built here
 * can be lowered to WebNN, TF.js, WGSL or a plain CPU loop without needing
 * ops a backend lacks.
 *
 * Element-wise ops broadcast NumPy-style. Graphs have static shapes: the
 * shapes of inputs are fixed when the graph is built.
 */

export type DType = "float32" | "int32";
export type Shape = readonly number[];
export type TensorData = Float32Array | Int32Array;

export const UNARY_OPS = ["abs", "neg", "floor", "sqrt", "sin", "cos", "exp", "log"] as const;
export const BINARY_OPS = ["add", "sub", "mul", "div", "min", "max"] as const;
export type UnaryOp = (typeof UNARY_OPS)[number];
export type BinaryOp = (typeof BINARY_OPS)[number];

export type NodeBody =
  | { op: "input"; name: string }
  | { op: "constant"; data: TensorData }
  | { op: UnaryOp; x: number }
  | { op: BinaryOp; a: number; b: number }
  | { op: "clamp"; x: number; min: number; max: number }
  | { op: "cast"; x: number }
  /** `table` is 1-D; the result has the shape of `indices` (int32). */
  | { op: "gather"; table: number; indices: number }
  | { op: "expand"; x: number };

export type GraphNode = NodeBody & { id: number; shape: Shape; dtype: DType };

export interface Graph {
  /** Nodes in topological order; `nodes[i].id === i`. */
  nodes: GraphNode[];
  inputs: Record<string, { id: number; shape: Shape; dtype: DType }>;
  outputs: Record<string, number>;
}

export interface Operand {
  readonly id: number;
  readonly shape: Shape;
  readonly dtype: DType;
}

export type OperandLike = Operand | number;

/** The node ids a node reads. */
export function operandsOf(node: NodeBody): number[] {
  switch (node.op) {
    case "input":
    case "constant":
      return [];
    case "add":
    case "sub":
    case "mul":
    case "div":
    case "min":
    case "max":
      return [node.a, node.b];
    case "gather":
      return [node.table, node.indices];
    default:
      return [node.x];
  }
}

function remap(node: NodeBody, f: (id: number) => number): NodeBody {
  switch (node.op) {
    case "input":
    case "constant":
      return node;
    case "add":
    case "sub":
    case "mul":
    case "div":
    case "min":
    case "max":
      return { ...node, a: f(node.a), b: f(node.b) };
    case "gather":
      return { ...node, table: f(node.table), indices: f(node.indices) };
    default:
      return { ...node, x: f(node.x) };
  }
}

export function sizeOf(shape: Shape): number {
  let n = 1;
  for (const d of shape) n *= d;
  return n;
}

export function broadcastShapes(a: Shape, b: Shape): Shape {
  const rank = Math.max(a.length, b.length);
  const out: number[] = [];
  for (let i = 0; i < rank; i++) {
    const da = a[a.length - rank + i] ?? 1;
    const db = b[b.length - rank + i] ?? 1;
    if (da !== db && da !== 1 && db !== 1) {
      throw new Error(`Cannot broadcast [${a.join(", ")}] with [${b.join(", ")}]`);
    }
    out.push(da === 1 ? db : da);
  }
  return out;
}

function sameShape(a: Shape, b: Shape): boolean {
  return a.length === b.length && a.every((d, i) => d === b[i]);
}

const unaryFns: Record<UnaryOp, (x: number) => number> = {
  abs: Math.abs,
  neg: (x) => -x,
  floor: Math.floor,
  sqrt: Math.sqrt,
  sin: Math.sin,
  cos: Math.cos,
  exp: Math.exp,
  log: Math.log,
};

const binaryFns: Record<BinaryOp, (a: number, b: number) => number> = {
  add: (a, b) => a + b,
  sub: (a, b) => a - b,
  mul: (a, b) => a * b,
  div: (a, b) => a / b,
  min: Math.min,
  max: Math.max,
};

export function unaryFn(op: UnaryOp): (x: number) => number {
  return unaryFns[op];
}

export function binaryFn(op: BinaryOp): (a: number, b: number) => number {
  return binaryFns[op];
}

export function applyUnary(op: UnaryOp, x: number): number {
  return unaryFns[op](x);
}

export function applyBinary(op: BinaryOp, a: number, b: number): number {
  return binaryFns[op](a, b);
}

/**
 * Builds a graph. Identical nodes are shared (hash-consing), and ops whose
 * inputs are all scalar constants are folded at build time.
 */
export class GraphBuilder {
  private nodes: GraphNode[] = [];
  private keys = new Map<string, Operand>();
  private inputNames = new Set<string>();

  input(name: string, shape: Shape, dtype: DType = "float32"): Operand {
    if (this.inputNames.has(name)) throw new Error(`Duplicate input "${name}"`);
    this.inputNames.add(name);
    return this.push({ op: "input", name }, shape, dtype);
  }

  constant(value: number | ArrayLike<number>, shape?: Shape, dtype: DType = "float32"): Operand {
    const data =
      dtype === "int32"
        ? Int32Array.from(typeof value === "number" ? [value] : Array.from(value))
        : Float32Array.from(typeof value === "number" ? [value] : Array.from(value));
    const s = shape ?? (typeof value === "number" ? [] : [data.length]);
    if (sizeOf(s) !== data.length) throw new Error(`Constant of ${data.length} values cannot have shape [${s.join(", ")}]`);
    const key = data.length <= 4096 ? `c|${dtype}|${s.join(",")}|${Array.from(data).join(",")}` : undefined;
    return this.push({ op: "constant", data }, s, dtype, key);
  }

  add(a: OperandLike, b: OperandLike) { return this.binary("add", a, b); }
  sub(a: OperandLike, b: OperandLike) { return this.binary("sub", a, b); }
  mul(a: OperandLike, b: OperandLike) { return this.binary("mul", a, b); }
  div(a: OperandLike, b: OperandLike) { return this.binary("div", a, b); }
  min(a: OperandLike, b: OperandLike) { return this.binary("min", a, b); }
  max(a: OperandLike, b: OperandLike) { return this.binary("max", a, b); }

  abs(x: Operand) { return this.unary("abs", x); }
  neg(x: Operand) { return this.unary("neg", x); }
  floor(x: Operand) { return this.unary("floor", x); }
  sqrt(x: Operand) { return this.unary("sqrt", x); }
  sin(x: Operand) { return this.unary("sin", x); }
  cos(x: Operand) { return this.unary("cos", x); }
  exp(x: Operand) { return this.unary("exp", x); }
  log(x: Operand) { return this.unary("log", x); }

  clamp(x: Operand, min: number, max: number): Operand {
    const c = this.scalarValue(x);
    if (c !== undefined) return this.constant(Math.min(Math.max(c, min), max), [], x.dtype);
    return this.push({ op: "clamp", x: x.id, min, max }, x.shape, x.dtype);
  }

  cast(x: Operand, to: DType): Operand {
    if (x.dtype === to) return x;
    const c = this.scalarValue(x);
    if (c !== undefined) return this.constant(to === "int32" ? Math.trunc(c) : c, [], to);
    return this.push({ op: "cast", x: x.id }, x.shape, to);
  }

  gather(table: Operand, indices: Operand): Operand {
    if (table.shape.length !== 1) throw new Error("gather: table must be 1-D");
    if (indices.dtype !== "int32") throw new Error("gather: indices must be int32");
    return this.push({ op: "gather", table: table.id, indices: indices.id }, indices.shape, table.dtype);
  }

  expand(x: Operand, shape: Shape): Operand {
    if (sameShape(x.shape, shape)) return x;
    if (!sameShape(broadcastShapes(x.shape, shape), shape)) {
      throw new Error(`Cannot expand [${x.shape.join(", ")}] to [${shape.join(", ")}]`);
    }
    return this.push({ op: "expand", x: x.id }, shape, x.dtype);
  }

  /** Keeps only the nodes the outputs depend on, renumbered in order. */
  build(outputs: Record<string, Operand>): Graph {
    const live = new Set<number>();
    const stack = Object.values(outputs).map((o) => o.id);
    while (stack.length) {
      const id = stack.pop()!;
      if (live.has(id)) continue;
      live.add(id);
      stack.push(...operandsOf(this.nodes[id]!));
    }
    const newId = new Map<number, number>();
    const nodes: GraphNode[] = [];
    for (const node of this.nodes) {
      if (!live.has(node.id)) continue;
      const id = nodes.length;
      newId.set(node.id, id);
      const body = remap(node, (old) => newId.get(old)!);
      nodes.push({ ...body, id, shape: node.shape, dtype: node.dtype } as GraphNode);
    }
    const inputs: Graph["inputs"] = {};
    for (const n of nodes) {
      if (n.op === "input") inputs[n.name] = { id: n.id, shape: n.shape, dtype: n.dtype };
    }
    const outs: Record<string, number> = {};
    for (const [name, o] of Object.entries(outputs)) outs[name] = newId.get(o.id)!;
    return { nodes, inputs, outputs: outs };
  }

  private unary(op: UnaryOp, x: Operand): Operand {
    const c = this.scalarValue(x);
    if (c !== undefined) return this.constant(applyUnary(op, c), [], x.dtype);
    return this.push({ op, x: x.id }, x.shape, x.dtype);
  }

  private binary(op: BinaryOp, a: OperandLike, b: OperandLike): Operand {
    const dtype = typeof a !== "number" ? a.dtype : typeof b !== "number" ? b.dtype : "float32";
    const A = typeof a === "number" ? this.constant(a, [], dtype) : a;
    const B = typeof b === "number" ? this.constant(b, [], dtype) : b;
    if (A.dtype !== B.dtype) throw new Error(`${op}: dtype mismatch (${A.dtype} vs ${B.dtype})`);
    const ca = this.scalarValue(A);
    const cb = this.scalarValue(B);
    if (ca !== undefined && cb !== undefined) return this.constant(applyBinary(op, ca, cb), [], dtype);
    // Identities that are exact in floating point.
    if ((op === "add" && cb === 0) || (op === "sub" && cb === 0) || ((op === "mul" || op === "div") && cb === 1)) {
      return A;
    }
    if ((op === "add" && ca === 0) || (op === "mul" && ca === 1)) return B;
    if ((op === "min" || op === "max") && A.id === B.id) return A;
    // Commutative ops share a node regardless of argument order.
    const [x, y] = (op === "add" || op === "mul" || op === "min" || op === "max") && B.id < A.id ? [B, A] : [A, B];
    return this.push({ op, a: x.id, b: y.id }, broadcastShapes(A.shape, B.shape), dtype);
  }

  private scalarValue(x: Operand): number | undefined {
    const node = this.nodes[x.id];
    if (node?.op === "constant" && node.data.length === 1 && node.shape.length === 0) return node.data[0];
    return undefined;
  }

  private push(body: NodeBody, shape: Shape, dtype: DType, key?: string): Operand {
    const k = key ?? (body.op === "input" || body.op === "constant" ? undefined : `${JSON.stringify(body)}|${dtype}|${shape.join(",")}`);
    if (k !== undefined) {
      const hit = this.keys.get(k);
      if (hit) return hit;
    }
    const id = this.nodes.length;
    this.nodes.push({ ...body, id, shape: [...shape], dtype } as GraphNode);
    const operand: Operand = { id, shape: [...shape], dtype };
    if (k !== undefined) this.keys.set(k, operand);
    return operand;
  }
}

/** For each node, the index of the last node that reads it (or -1). */
export function lastUses(graph: Graph): Int32Array {
  const last = new Int32Array(graph.nodes.length).fill(-1);
  for (const node of graph.nodes) {
    for (const id of operandsOf(node)) last[id] = node.id;
  }
  for (const id of Object.values(graph.outputs)) last[id] = graph.nodes.length;
  return last;
}

/** Counts nodes by op, for display and debugging. */
export function graphStats(graph: Graph): { nodes: number; byOp: Record<string, number> } {
  const byOp: Record<string, number> = {};
  for (const n of graph.nodes) byOp[n.op] = (byOp[n.op] ?? 0) + 1;
  return { nodes: graph.nodes.length, byOp };
}

export interface Executor {
  run(inputs: Record<string, TensorData>): Promise<Record<string, TensorData>>;
  dispose?(): void;
}

export function checkInputs(graph: Graph, inputs: Record<string, TensorData>): void {
  for (const [name, desc] of Object.entries(graph.inputs)) {
    const data = inputs[name];
    if (!data) throw new Error(`Missing input "${name}"`);
    if (data.length !== sizeOf(desc.shape)) {
      throw new Error(`Input "${name}" has ${data.length} values; expected ${sizeOf(desc.shape)}`);
    }
  }
}
