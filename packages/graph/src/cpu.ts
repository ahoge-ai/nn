/**
 * Reference CPU executor. Plain loops, no SIMD: correct rather than fast, and
 * the yardstick the GPU backends are tested against.
 */
import {
  binaryFn,
  checkInputs,
  operandsOf,
  unaryFn,
  lastUses,
  sizeOf,
  type Executor,
  type Graph,
  type Shape,
  type TensorData,
} from "./index";

function alloc(dtype: "float32" | "int32", n: number): TensorData {
  return dtype === "int32" ? new Int32Array(n) : new Float32Array(n);
}

/** Strides of `shape` read as if broadcast to `out` (0 on broadcast axes). */
function broadcastStrides(shape: Shape, out: Shape): number[] {
  const strides = new Array<number>(out.length).fill(0);
  let stride = 1;
  for (let i = shape.length - 1; i >= 0; i--) {
    const o = out.length - shape.length + i;
    strides[o] = shape[i] === 1 ? 0 : stride;
    stride *= shape[i]!;
  }
  return strides;
}

/** Calls `f(outIndex, aIndex, bIndex)` for every element of `out`. */
function forEachBroadcast(
  out: Shape,
  a: Shape,
  b: Shape,
  f: (o: number, i: number, j: number) => void,
): void {
  const n = sizeOf(out);
  const sameA = sizeOf(a) === n;
  const sameB = sizeOf(b) === n;
  if (sameA && sameB) {
    for (let o = 0; o < n; o++) f(o, o, o);
    return;
  }
  if (sameA && sizeOf(b) === 1) {
    for (let o = 0; o < n; o++) f(o, o, 0);
    return;
  }
  if (sameB && sizeOf(a) === 1) {
    for (let o = 0; o < n; o++) f(o, 0, o);
    return;
  }
  const rank = out.length;
  const sa = broadcastStrides(a, out);
  const sb = broadcastStrides(b, out);
  const idx = new Array<number>(rank).fill(0);
  let i = 0;
  let j = 0;
  for (let o = 0; o < n; o++) {
    f(o, i, j);
    for (let d = rank - 1; d >= 0; d--) {
      idx[d]!++;
      i += sa[d]!;
      j += sb[d]!;
      if (idx[d]! < out[d]!) break;
      i -= sa[d]! * out[d]!;
      j -= sb[d]! * out[d]!;
      idx[d] = 0;
    }
  }
}

export function compileCpu(graph: Graph): Executor {
  const last = lastUses(graph);
  return {
    async run(inputs) {
      checkInputs(graph, inputs);
      const values: (TensorData | undefined)[] = new Array(graph.nodes.length);
      for (const node of graph.nodes) {
        const n = sizeOf(node.shape);
        let out: TensorData;
        switch (node.op) {
          case "input":
            out = inputs[node.name]!;
            break;
          case "constant":
            out = node.data;
            break;
          case "add":
          case "sub":
          case "mul":
          case "div":
          case "min":
          case "max": {
            const A = values[node.a]!;
            const B = values[node.b]!;
            out = alloc(node.dtype, n);
            const fn = binaryFn(node.op);
            const o = out;
            const fa = graph.nodes[node.a]!.shape;
            const fb = graph.nodes[node.b]!.shape;
            forEachBroadcast(node.shape, fa, fb, (k, i, j) => {
              o[k] = fn(A[i]!, B[j]!);
            });
            break;
          }
          case "clamp": {
            const X = values[node.x]!;
            out = alloc(node.dtype, n);
            for (let k = 0; k < n; k++) out[k] = Math.min(Math.max(X[k]!, node.min), node.max);
            break;
          }
          case "cast": {
            const X = values[node.x]!;
            out = alloc(node.dtype, n);
            // Matches WebNN/TF.js: float -> int truncates toward zero.
            for (let k = 0; k < n; k++) out[k] = node.dtype === "int32" ? Math.trunc(X[k]!) : X[k]!;
            break;
          }
          case "gather": {
            const T = values[node.table]!;
            const I = values[node.indices]!;
            out = alloc(node.dtype, n);
            for (let k = 0; k < n; k++) {
              const idx = I[k]!;
              if (idx < 0 || idx >= T.length) throw new Error(`gather: index ${idx} out of range [0, ${T.length})`);
              out[k] = T[idx]!;
            }
            break;
          }
          case "expand": {
            const X = values[node.x]!;
            out = alloc(node.dtype, n);
            const o = out;
            forEachBroadcast(node.shape, graph.nodes[node.x]!.shape, [], (k, i) => {
              o[k] = X[i]!;
            });
            break;
          }
          default: {
            const X = values[node.x]!;
            out = alloc(node.dtype, n);
            const fn = unaryFn(node.op);
            for (let k = 0; k < n; k++) out[k] = fn(X[k]!);
          }
        }
        values[node.id] = out;
        // Free intermediates once their last reader has run.
        for (const id of operandFree(graph, node.id, last)) values[id] = undefined;
      }
      const result: Record<string, TensorData> = {};
      for (const [name, id] of Object.entries(graph.outputs)) result[name] = values[id]!;
      return result;
    },
  };
}

function operandFree(graph: Graph, at: number, last: Int32Array): number[] {
  const ids: number[] = [];
  for (const id of new Set(operandsOf(graph.nodes[at]!))) if (last[id] === at) ids.push(id);
  return ids;
}
