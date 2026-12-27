import { GraphBuilder, type Graph, type Operand } from "@ahoge/graph";
import { cells, cellsGraph, noiseTables, perlin, perlinGraph, type NoiseTables } from "./noise";
import { mixSeed, type Seed } from "./seed";
import type { CellsFn, DensityDocument, DensityFn, Grid, NoiseFn } from "./schema";

/** The resolved octaves of a noise function: seed, per-axis frequency, weight. */
interface Octave {
  tables: NoiseTables;
  frequency: [number, number, number];
  weight: number;
}

const tableCache = new Map<number, NoiseTables>();
function tablesFor(seed: number): NoiseTables {
  let t = tableCache.get(seed);
  if (!t) {
    t = noiseTables(seed);
    tableCache.set(seed, t);
  }
  return t;
}

function octavesOf(seed: Seed, fn: NoiseFn): Octave[] {
  const base = frequencyOf(fn.frequency);
  const count = fn.octaves ?? 1;
  const lacunarity = fn.lacunarity ?? 2;
  const persistence = fn.persistence ?? 0.5;
  const amplitude = fn.amplitude ?? 1;
  let total = 0;
  for (let i = 0; i < count; i++) total += persistence ** i;
  const octaves: Octave[] = [];
  for (let i = 0; i < count; i++) {
    const f = lacunarity ** i;
    octaves.push({
      tables: tablesFor(mixSeed(seed.value, fn.seed ?? 0, i)),
      frequency: [base[0]! * f, base[1]! * f, base[2]! * f],
      weight: (amplitude * persistence ** i) / total,
    });
  }
  return octaves;
}

function frequencyOf(f: number | [number, number, number] | undefined): [number, number, number] {
  return typeof f === "number" || f === undefined ? [f ?? 1, f ?? 1, f ?? 1] : f;
}

function lookup(doc: DensityDocument, name: string): DensityFn {
  const fn = doc.definitions?.[name];
  if (fn === undefined) throw new Error(`Unknown definition "${name}"`);
  return fn;
}

/**
 * Walks a document once, sharing work for repeated `ref`s and rejecting
 * cycles. `T` is the value type: a graph operand or a plain number.
 */
abstract class Walker<T> {
  private memo = new Map<string, T>();
  private active = new Set<string>();

  constructor(protected seed: Seed, protected doc: DensityDocument) {}

  protected abstract constant(v: number): T;
  protected abstract coord(axis: 0 | 1 | 2): T;
  protected abstract add(a: T, b: T): T;
  protected abstract sub(a: T, b: T): T;
  protected abstract mul(a: T, b: T): T;
  protected abstract div(a: T, b: T): T;
  protected abstract min(a: T, b: T): T;
  protected abstract max(a: T, b: T): T;
  protected abstract unary(op: "abs" | "neg" | "sqrt" | "sin" | "cos" | "floor", x: T): T;
  protected abstract clamp(x: T, min: number, max: number): T;
  protected abstract noise(tables: NoiseTables, x: T, y: T, z: T): T;
  protected abstract cells(tables: NoiseTables, x: T, y: T, z: T): [T, T, T];

  private sampleAt(at: CellsFn["at"]): [T, T, T] {
    return at ? (at.map((a) => this.eval(a)) as [T, T, T]) : [this.coord(0), this.coord(1), this.coord(2)];
  }

  eval(fn: DensityFn): T {
    if (typeof fn === "number") return this.constant(fn);
    switch (fn.type) {
      case "constant":
        return this.constant(fn.value);
      case "x":
        return this.coord(0);
      case "y":
        return this.coord(1);
      case "z":
        return this.coord(2);
      case "add":
      case "mul":
      case "min":
      case "max": {
        const op = fn.type;
        return fn.args.map((a) => this.eval(a)).reduce((acc, v) => this[op](acc, v));
      }
      case "sub":
        return this.sub(this.eval(fn.a), this.eval(fn.b));
      case "div":
        return this.div(this.eval(fn.a), this.eval(fn.b));
      case "square": {
        const x = this.eval(fn.arg);
        return this.mul(x, x);
      }
      case "cube": {
        const x = this.eval(fn.arg);
        return this.mul(this.mul(x, x), x);
      }
      case "abs":
      case "neg":
      case "sqrt":
      case "sin":
      case "cos":
      case "floor":
        return this.unary(fn.type, this.eval(fn.arg));
      case "clamp":
        return this.clamp(this.eval(fn.arg), fn.min, fn.max);
      case "lerp": {
        const t = this.eval(fn.t);
        const a = this.eval(fn.a);
        return this.add(a, this.mul(t, this.sub(this.eval(fn.b), a)));
      }
      case "gradient": {
        const axis = fn.axis === "x" ? 0 : fn.axis === "y" ? 1 : 2;
        const t = this.clamp(this.div(this.sub(this.coord(axis), this.constant(fn.from)), this.constant(fn.to - fn.from)), 0, 1);
        return this.add(this.constant(fn.fromValue), this.mul(t, this.constant(fn.toValue - fn.fromValue)));
      }
      case "noise": {
        const [px, py, pz] = this.sampleAt(fn.at);
        let sum: T | undefined;
        for (const o of octavesOf(this.seed, fn)) {
          const n = this.noise(
            o.tables,
            this.mul(px, this.constant(o.frequency[0])),
            this.mul(py, this.constant(o.frequency[1])),
            this.mul(pz, this.constant(o.frequency[2])),
          );
          const term = this.mul(n, this.constant(o.weight));
          sum = sum === undefined ? term : this.add(sum, term);
        }
        return sum!;
      }
      case "cells": {
        const [px, py, pz] = this.sampleAt(fn.at);
        const f = frequencyOf(fn.frequency);
        const tables = tablesFor(mixSeed(this.seed.value, fn.seed ?? 0, 0x63656c6c));
        const [f1, f2, f3] = this.cells(
          tables,
          this.mul(px, this.constant(f[0])),
          this.mul(py, this.constant(f[1])),
          this.mul(pz, this.constant(f[2])),
        );
        switch (fn.output ?? "f1") {
          case "f1": return f1;
          case "f2": return f2;
          case "f3": return f3;
          case "f2-f1": return this.sub(f2, f1);
          case "f3-f1": return this.sub(f3, f1);
        }
      }
      case "ref": {
        const hit = this.memo.get(fn.name);
        if (hit !== undefined) return hit;
        if (this.active.has(fn.name)) throw new Error(`Definition "${fn.name}" refers to itself`);
        this.active.add(fn.name);
        const v = this.eval(lookup(this.doc, fn.name));
        this.active.delete(fn.name);
        this.memo.set(fn.name, v);
        return v;
      }
    }
  }
}

class GraphWalker extends Walker<Operand> {
  constructor(seed: Seed, doc: DensityDocument, private b: GraphBuilder, private coords: [Operand, Operand, Operand]) {
    super(seed, doc);
  }
  protected constant(v: number) { return this.b.constant(v); }
  protected coord(axis: 0 | 1 | 2) { return this.coords[axis]; }
  protected add(a: Operand, c: Operand) { return this.b.add(a, c); }
  protected sub(a: Operand, c: Operand) { return this.b.sub(a, c); }
  protected mul(a: Operand, c: Operand) { return this.b.mul(a, c); }
  protected div(a: Operand, c: Operand) { return this.b.div(a, c); }
  protected min(a: Operand, c: Operand) { return this.b.min(a, c); }
  protected max(a: Operand, c: Operand) { return this.b.max(a, c); }
  protected unary(op: "abs" | "neg" | "sqrt" | "sin" | "cos" | "floor", x: Operand) { return this.b[op](x); }
  protected clamp(x: Operand, min: number, max: number) { return this.b.clamp(x, min, max); }
  protected noise(t: NoiseTables, x: Operand, y: Operand, z: Operand) { return perlinGraph(this.b, t, x, y, z); }
  protected cells(t: NoiseTables, x: Operand, y: Operand, z: Operand) { return cellsGraph(this.b, t, x, y, z); }
}

class ScalarWalker extends Walker<number> {
  constructor(seed: Seed, doc: DensityDocument, private p: [number, number, number]) {
    super(seed, doc);
  }
  protected constant(v: number) { return v; }
  protected coord(axis: 0 | 1 | 2) { return this.p[axis]; }
  protected add(a: number, b: number) { return a + b; }
  protected sub(a: number, b: number) { return a - b; }
  protected mul(a: number, b: number) { return a * b; }
  protected div(a: number, b: number) { return a / b; }
  protected min(a: number, b: number) { return Math.min(a, b); }
  protected max(a: number, b: number) { return Math.max(a, b); }
  protected unary(op: "abs" | "neg" | "sqrt" | "sin" | "cos" | "floor", x: number) {
    return op === "neg" ? -x : Math[op](x);
  }
  protected clamp(x: number, min: number, max: number) { return Math.min(Math.max(x, min), max); }
  protected noise(t: NoiseTables, x: number, y: number, z: number) { return perlin(t, x, y, z); }
  protected cells(t: NoiseTables, x: number, y: number, z: number) { return cells(t, x, y, z); }
}

/** Evaluates a document at one point, without a graph. The reference for tests. */
export function sampleDensity(seed: Seed, doc: DensityDocument, x: number, y: number, z: number): number {
  return new ScalarWalker(seed, doc, [x, y, z]).eval(doc.density);
}

export interface CompiledDensity {
  graph: Graph;
  resolution: [number, number, number];
  /** The graph inputs for a grid: world coordinates along each axis. */
  inputsFor(grid: Grid): Record<string, Float32Array>;
}

/**
 * Compiles a document for a grid resolution, with `seed` choosing which
 * random variation of the document you get (the document itself is a
 * seed-free recipe). The output `density` has shape
 * [nz, ny, nx], so the sample (x, y, z) sits at index (z * ny + y) * nx + x.
 *
 * Coordinates enter as three small 1-D inputs shaped to broadcast ([1, 1, nx],
 * [1, ny, 1], [nz, 1, 1]), so moving the grid's origin or spacing needs new
 * inputs only, not a new graph, and work that depends on fewer axes stays
 * smaller than the full grid.
 */
export function compileDensity(seed: Seed, doc: DensityDocument, resolution: [number, number, number]): CompiledDensity {
  const [nx, ny, nz] = resolution;
  const b = new GraphBuilder();
  const coords: [Operand, Operand, Operand] = [
    b.input("x", [1, 1, nx]),
    b.input("y", [1, ny, 1]),
    b.input("z", [nz, 1, 1]),
  ];
  const value = new GraphWalker(seed, doc, b, coords).eval(doc.density);
  const shape = [nz, ny, nx];
  // Make sure the output covers the whole grid even if it ignores an axis.
  const graph = b.build({ density: b.expand(value, shape) });
  return {
    graph,
    resolution,
    inputsFor: (grid) => axisCoordinates(grid),
  };
}

/**
 * World coordinates along each axis of a grid.
 *
 * When the origin is a whole number of spacings (a lattice-aligned grid),
 * each coordinate is computed from its global lattice index as
 * `(origin / spacing + k) * spacing`, so a world point gets bit-identical
 * coordinates, and therefore identical density, from every aligned chunk
 * that contains it. Unaligned grids fall back to `origin + k * spacing`.
 */
export function axisCoordinates(grid: Grid): { x: Float32Array; y: Float32Array; z: Float32Array } {
  const s = typeof grid.spacing === "number" ? [grid.spacing, grid.spacing, grid.spacing] : grid.spacing;
  const axis = (i: 0 | 1 | 2) => {
    const step = s[i]!;
    const base = grid.origin[i] / step;
    const aligned = Number.isInteger(base);
    return Float32Array.from({ length: grid.resolution[i] }, (_, k) => (aligned ? (base + k) * step : grid.origin[i] + k * step));
  };
  return { x: axis(0), y: axis(1), z: axis(2) };
}

export interface CompiledPoints {
  graph: Graph;
  count: number;
  /** The graph inputs for `count` points given as separate x, y and z arrays. */
  inputsFor(points: { x: ArrayLike<number>; y: ArrayLike<number>; z: ArrayLike<number> }): Record<string, Float32Array>;
}

/**
 * Compiles a document to evaluate a list of `count` arbitrary points rather
 * than a grid. The output `density` has shape [count]. Each point's value
 * depends only on that point, so how points are batched doesn't matter.
 */
export function compileDensityPoints(seed: Seed, doc: DensityDocument, count: number): CompiledPoints {
  const b = new GraphBuilder();
  const coords: [Operand, Operand, Operand] = [b.input("x", [count]), b.input("y", [count]), b.input("z", [count])];
  const value = new GraphWalker(seed, doc, b, coords).eval(doc.density);
  const graph = b.build({ density: b.expand(value, [count]) });
  const take = (a: ArrayLike<number>) => {
    if (a.length !== count) throw new Error(`Expected ${count} coordinates, got ${a.length}`);
    return Float32Array.from(a);
  };
  return { graph, count, inputsFor: (p) => ({ x: take(p.x), y: take(p.y), z: take(p.z) }) };
}
