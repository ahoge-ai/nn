import type { Grid } from "./schema";
import type { Seed } from "./seed";

export interface PointSampleOptions {
  /** Probability of a point per sample = clamp(value × gain, 0, 1). Default 1. */
  gain?: number;
  /** Samples at or below this value never get a point. Default 0. */
  threshold?: number;
  /** Stop after this many points. Default 500,000. */
  maxPoints?: number;
}

export interface PointCloud {
  /** xyz world positions, 3 floats per point. */
  positions: Float32Array;
  /** The density value at each point. */
  values: Float32Array;
  count: number;
  /** True if `maxPoints` cut the cloud short. */
  truncated: boolean;
}

/**
 * Scatters points through a density grid (shape [nz, ny, nx]): each sample
 * gets at most one point, with a probability from its value, jittered inside
 * its voxel.
 *
 * The dice are keyed by the sample's *global* lattice position
 * (origin / spacing + index), not its index in this grid, so two grids that
 * overlap place the same points in the overlap. That needs the origin to be
 * a whole number of spacings.
 */
export function samplePoints(values: ArrayLike<number>, grid: Grid, seed: Seed, options: PointSampleOptions = {}): PointCloud {
  const gain = options.gain ?? 1;
  const threshold = options.threshold ?? 0;
  const maxPoints = options.maxPoints ?? 500_000;
  const [nx, ny, nz] = grid.resolution;
  const s = typeof grid.spacing === "number" ? [grid.spacing, grid.spacing, grid.spacing] : grid.spacing;
  const base = [0, 1, 2].map((i) => Math.round(grid.origin[i]! / s[i]!));
  const positions: number[] = [];
  const vals: number[] = [];
  let truncated = false;
  outer: for (let z = 0; z < nz; z++)
    for (let y = 0; y < ny; y++)
      for (let x = 0; x < nx; x++) {
        const v = values[(z * ny + y) * nx + x]!;
        if (!(v > threshold)) continue;
        const gx = base[0]! + x;
        const gy = base[1]! + y;
        const gz = base[2]! + z;
        if (seed.unit(gx, gy, gz, 0) >= Math.min(1, v * gain)) continue;
        if (vals.length >= maxPoints) {
          truncated = true;
          break outer;
        }
        positions.push(
          (gx + seed.unit(gx, gy, gz, 1) - 0.5) * s[0]!,
          (gy + seed.unit(gx, gy, gz, 2) - 0.5) * s[1]!,
          (gz + seed.unit(gx, gy, gz, 3) - 0.5) * s[2]!,
        );
        vals.push(v);
      }
  return { positions: Float32Array.from(positions), values: Float32Array.from(vals), count: vals.length, truncated };
}
