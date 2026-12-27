/**
 * Reproducible seeds.
 *
 * A `Seed` is a 32-bit value that forks into child seeds by *label and key*,
 * never by drawing from a shared random stream. So a child's seed depends
 * only on its parent and its own identity:
 *
 *   const universe = Seed.from(12345);
 *   const cell = universe.fork("cosmic-web").fork("cell", cx, cy, cz);
 *
 * Generating cell A before or after cell B gives the same result, and any
 * part of a world can be generated on its own. All maths is 32-bit integer
 * (Math.imul and shifts), so results are identical on every platform.
 */

/** Mixes integers into a 32-bit value (order matters). */
export function mixSeed(...parts: number[]): number {
  let h = 0x9e3779b9;
  for (const p of parts) {
    h = Math.imul(h ^ (p | 0), 0x85ebca6b);
    h ^= h >>> 13;
    h = Math.imul(h, 0xc2b2ae35);
    h ^= h >>> 16;
  }
  return h >>> 0;
}

/** FNV-1a over UTF-16 code units, finished with `mixSeed`. */
export function hashString(s: string): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return mixSeed(h, s.length);
}

/** Splits an integer key into 32-bit words so large keys don't collide. */
function keyParts(key: number): number[] {
  if (!Number.isSafeInteger(key)) throw new Error(`Seed keys must be integers, got ${key}`);
  const lo = key >>> 0;
  const hi = Math.floor(key / 4294967296) | 0;
  return [lo, hi];
}

export interface Random {
  /** Uniform in [0, 1). */
  next(): number;
  /** Uniform integer in [min, max]. */
  int(min: number, max: number): number;
  /** Uniform in [min, max). */
  range(min: number, max: number): number;
}

/** mulberry32: a small, fast, well-mixed 32-bit generator. */
export function mulberry32(seed: number): Random {
  let a = seed >>> 0;
  const next = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  return {
    next,
    int: (min, max) => min + Math.floor(next() * (max - min + 1)),
    range: (min, max) => min + next() * (max - min),
  };
}

export class Seed {
  private constructor(readonly value: number) {}

  /** A root seed from a number (taken as 32 bits) or any string. */
  static from(seed: number | string): Seed {
    if (typeof seed === "string") return new Seed(hashString(seed));
    return new Seed(mixSeed(...keyParts(Math.trunc(seed))));
  }

  /** Wraps an existing 32-bit value without re-hashing it. */
  static of(value: number): Seed {
    return new Seed(value >>> 0);
  }

  /** A child seed identified by a label and optional integer keys (an index, cell coordinates…). */
  fork(label: string, ...keys: number[]): Seed {
    return new Seed(mixSeed(this.value, hashString(label), keys.length, ...keys.flatMap(keyParts)));
  }

  /** A stateless 32-bit hash of this seed and integer keys. */
  hash(...keys: number[]): number {
    return mixSeed(this.value, ...keys.flatMap(keyParts));
  }

  /** A stateless value in [0, 1) for this seed and integer keys. */
  unit(...keys: number[]): number {
    return this.hash(...keys) / 4294967296;
  }

  /**
   * A random stream, for drawing several values for *one* object. Don't share
   * a stream between objects whose order may change: fork them instead.
   */
  random(): Random {
    return mulberry32(this.value);
  }

  toString(): string {
    return this.value.toString(16).padStart(8, "0");
  }
}
