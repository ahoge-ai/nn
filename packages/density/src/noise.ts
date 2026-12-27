/**
 * Seeded 3D gradient noise (Ken Perlin's "improved noise"), written twice:
 * once as scalar JS (the reference) and once lowered to graph ops.
 *
 * The lowering avoids bitwise ops, which WebNN and most tensor libraries
 * lack: the permutation and gradient lookups become `gather`s on small
 * constant tables, and wrapping to 0..255 uses floor instead of `& 255`.
 */
import type { GraphBuilder, Operand } from "@ahoge/graph";
import { mulberry32 } from "./seed";

const GRADIENTS: [number, number, number][] = [
  [1, 1, 0], [-1, 1, 0], [1, -1, 0], [-1, -1, 0],
  [1, 0, 1], [-1, 0, 1], [1, 0, -1], [-1, 0, -1],
  [0, 1, 1], [0, -1, 1], [0, 1, -1], [0, -1, -1],
];

/** Gradient components per hash value (hash % 12), shared by every seed. */
const GX = Float32Array.from({ length: 256 }, (_, h) => GRADIENTS[h % 12]![0]);
const GY = Float32Array.from({ length: 256 }, (_, h) => GRADIENTS[h % 12]![1]);
const GZ = Float32Array.from({ length: 256 }, (_, h) => GRADIENTS[h % 12]![2]);

export interface NoiseTables {
  /** A seeded permutation of 0..255, repeated twice (512 entries). */
  perm: Float32Array;
  /** Per-hash feature point offsets in [0, 1), for cellular noise. */
  jx: Float32Array;
  jy: Float32Array;
  jz: Float32Array;
}

export function noiseTables(seed: number): NoiseTables {
  const p = Array.from({ length: 256 }, (_, i) => i);
  const rand = mulberry32(seed);
  for (let i = 255; i > 0; i--) {
    const j = Math.floor(rand.next() * (i + 1));
    [p[i], p[j]] = [p[j]!, p[i]!];
  }
  const jitter = () => Float32Array.from({ length: 256 }, () => rand.next());
  return { perm: Float32Array.from([...p, ...p]), jx: jitter(), jy: jitter(), jz: jitter() };
}

const fade = (t: number) => t * t * t * (t * (t * 6 - 15) + 10);
const lerp = (t: number, a: number, b: number) => a + t * (b - a);

/** Scalar reference implementation. Output is roughly in [-1, 1]. */
export function perlin(tables: NoiseTables, x: number, y: number, z: number): number {
  const P = tables.perm;
  const X = Math.floor(x);
  const Y = Math.floor(y);
  const Z = Math.floor(z);
  const fx = x - X;
  const fy = y - Y;
  const fz = z - Z;
  const xi = X - 256 * Math.floor(X / 256);
  const yi = Y - 256 * Math.floor(Y / 256);
  const zi = Z - 256 * Math.floor(Z / 256);
  const g = (h: number, dx: number, dy: number, dz: number) => GX[h]! * dx + GY[h]! * dy + GZ[h]! * dz;
  const A = P[xi]! + yi;
  const AA = P[A]! + zi;
  const AB = P[A + 1]! + zi;
  const B = P[xi + 1]! + yi;
  const BA = P[B]! + zi;
  const BB = P[B + 1]! + zi;
  const u = fade(fx);
  const v = fade(fy);
  const w = fade(fz);
  return lerp(
    w,
    lerp(
      v,
      lerp(u, g(P[AA]!, fx, fy, fz), g(P[BA]!, fx - 1, fy, fz)),
      lerp(u, g(P[AB]!, fx, fy - 1, fz), g(P[BB]!, fx - 1, fy - 1, fz)),
    ),
    lerp(
      v,
      lerp(u, g(P[AA + 1]!, fx, fy, fz - 1), g(P[BA + 1]!, fx - 1, fy, fz - 1)),
      lerp(u, g(P[AB + 1]!, fx, fy - 1, fz - 1), g(P[BB + 1]!, fx - 1, fy - 1, fz - 1)),
    ),
  );
}

/** The same noise as graph ops. x, y and z may have any broadcastable shapes. */
export function perlinGraph(b: GraphBuilder, tables: NoiseTables, x: Operand, y: Operand, z: Operand): Operand {
  const P = b.constant(tables.perm);
  const gx = b.constant(GX);
  const gy = b.constant(GY);
  const gz = b.constant(GZ);
  const at = (table: Operand, index: Operand) => b.gather(table, b.cast(index, "int32"));
  const wrap = (v: Operand) => b.sub(v, b.mul(b.floor(b.div(v, 256)), 256));
  const fadeG = (t: Operand) => b.mul(b.mul(b.mul(t, t), t), b.add(b.mul(t, b.sub(b.mul(t, 6), 15)), 10));
  const lerpG = (t: Operand, a: Operand, c: Operand) => b.add(a, b.mul(t, b.sub(c, a)));

  const X = b.floor(x);
  const Y = b.floor(y);
  const Z = b.floor(z);
  const fx = b.sub(x, X);
  const fy = b.sub(y, Y);
  const fz = b.sub(z, Z);
  const fx1 = b.sub(fx, 1);
  const fy1 = b.sub(fy, 1);
  const fz1 = b.sub(fz, 1);
  const xi = wrap(X);
  const yi = wrap(Y);
  const zi = wrap(Z);

  const A = b.add(at(P, xi), yi);
  const AA = b.add(at(P, A), zi);
  const AB = b.add(at(P, b.add(A, 1)), zi);
  const B = b.add(at(P, b.add(xi, 1)), yi);
  const BA = b.add(at(P, B), zi);
  const BB = b.add(at(P, b.add(B, 1)), zi);

  const grad = (hashIndex: Operand, dx: Operand, dy: Operand, dz: Operand) => {
    const h = b.cast(at(P, hashIndex), "int32");
    return b.add(b.add(b.mul(b.gather(gx, h), dx), b.mul(b.gather(gy, h), dy)), b.mul(b.gather(gz, h), dz));
  };

  const u = fadeG(fx);
  const v = fadeG(fy);
  const w = fadeG(fz);
  return lerpG(
    w,
    lerpG(
      v,
      lerpG(u, grad(AA, fx, fy, fz), grad(BA, fx1, fy, fz)),
      lerpG(u, grad(AB, fx, fy1, fz), grad(BB, fx1, fy1, fz)),
    ),
    lerpG(
      v,
      lerpG(u, grad(b.add(AA, 1), fx, fy, fz1), grad(b.add(BA, 1), fx1, fy, fz1)),
      lerpG(u, grad(b.add(AB, 1), fx, fy1, fz1), grad(b.add(BB, 1), fx1, fy1, fz1)),
    ),
  );
}

const OFFSETS: [number, number, number][] = [];
for (let dz = -1; dz <= 1; dz++) for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) OFFSETS.push([dx, dy, dz]);

const wrap256 = (v: number) => v - 256 * Math.floor(v / 256);

/**
 * Cellular (Worley) noise, scalar reference. Each unit cell holds one seeded
 * feature point; returns the distances to the nearest three among the 27
 * cells around (x, y, z), in cell units.
 *
 * F2 − F1 is near 0 on the walls between two cells, F3 − F1 near 0 along the
 * edges where three cells meet, so they trace walls and filaments.
 */
export function cells(tables: NoiseTables, x: number, y: number, z: number): [number, number, number] {
  const P = tables.perm;
  const X = Math.floor(x);
  const Y = Math.floor(y);
  const Z = Math.floor(z);
  const fx = x - X;
  const fy = y - Y;
  const fz = z - Z;
  let f1 = 1e9;
  let f2 = 1e9;
  let f3 = 1e9;
  for (const [dx, dy, dz] of OFFSETS) {
    const h = P[P[P[wrap256(X + dx)]! + wrap256(Y + dy)]! + wrap256(Z + dz)]!;
    const ex = dx + tables.jx[h]! - fx;
    const ey = dy + tables.jy[h]! - fy;
    const ez = dz + tables.jz[h]! - fz;
    const d = ex * ex + ey * ey + ez * ez;
    f3 = Math.min(f3, Math.max(f2, d));
    f2 = Math.min(f2, Math.max(f1, d));
    f1 = Math.min(f1, d);
  }
  return [Math.sqrt(f1), Math.sqrt(f2), Math.sqrt(f3)];
}

/** Cellular noise as graph ops; same results as `cells`. */
export function cellsGraph(b: GraphBuilder, tables: NoiseTables, x: Operand, y: Operand, z: Operand): [Operand, Operand, Operand] {
  const P = b.constant(tables.perm);
  const JX = b.constant(tables.jx);
  const JY = b.constant(tables.jy);
  const JZ = b.constant(tables.jz);
  const at = (table: Operand, index: Operand) => b.gather(table, b.cast(index, "int32"));
  const wrap = (v: Operand) => b.sub(v, b.mul(b.floor(b.div(v, 256)), 256));
  const X = b.floor(x);
  const Y = b.floor(y);
  const Z = b.floor(z);
  const fx = b.sub(x, X);
  const fy = b.sub(y, Y);
  const fz = b.sub(z, Z);
  let f1: Operand | undefined;
  let f2: Operand | undefined;
  let f3: Operand | undefined;
  const big = b.constant(1e9);
  for (const [dx, dy, dz] of OFFSETS) {
    const hIndex = b.add(at(P, b.add(at(P, wrap(b.add(X, dx))), wrap(b.add(Y, dy)))), wrap(b.add(Z, dz)));
    const h = b.cast(at(P, hIndex), "int32");
    const ex = b.sub(b.add(b.gather(JX, h), dx), fx);
    const ey = b.sub(b.add(b.gather(JY, h), dy), fy);
    const ez = b.sub(b.add(b.gather(JZ, h), dz), fz);
    const d = b.add(b.add(b.mul(ex, ex), b.mul(ey, ey)), b.mul(ez, ez));
    if (!f1) {
      f1 = d;
      f2 = big;
      f3 = big;
      continue;
    }
    f3 = b.min(f3!, b.max(f2!, d));
    f2 = b.min(f2!, b.max(f1, d));
    f1 = b.min(f1, d);
  }
  return [b.sqrt(f1!), b.sqrt(f2!), b.sqrt(f3!)];
}
