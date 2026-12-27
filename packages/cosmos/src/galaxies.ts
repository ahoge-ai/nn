/**
 * Galaxies as discrete objects with stable identities.
 *
 * Space is divided into a fixed lattice of ownership cells (`galaxies.cellSize`
 * world units). Each cell may hold up to `perCell` galaxies, identified by the
 * cell's integer coordinates plus a local index. Whether a candidate exists,
 * and where it sits, depends only on the universe seed, its identity and the
 * cosmic web density at its own position, never on which query, chunk or
 * order produced it. So a region gives the same galaxies whether it's asked
 * for at once or piece by piece.
 */
import type { Executor, Graph } from "@ahoge/graph";
import { compileCpu } from "@ahoge/graph/cpu";
import { compileDensityPoints, type CompiledPoints, type Seed } from "@ahoge/density";
import { cosmicWebDocument, cosmicWebSeed, galaxySeed, type UniverseConfig } from "./index";

export type Vec3 = [number, number, number];

export interface GalaxyId {
  /** Integer coordinates of the ownership cell. */
  cell: Vec3;
  /** Which of the cell's candidates, 0 ≤ index < perCell. */
  index: number;
}

export interface Galaxy {
  id: GalaxyId;
  /** `id` as a string, e.g. "12,-3,40#0". */
  key: string;
  position: Vec3;
  /** Cosmic web density at `position`. */
  density: number;
  /** The root seed for everything inside this galaxy. */
  seed: Seed;
}

/** A half-open box of world space: min ≤ p < max on each axis. */
export interface Box {
  min: Vec3;
  max: Vec3;
}

export interface GalaxyQueryOptions {
  /** Runs density graphs. Defaults to the plain-JS reference executor. */
  executor?: (graph: Graph) => Executor;
  /**
   * Cells per side of each evaluation batch. Only affects speed and memory;
   * results don't depend on it.
   */
  chunkCells?: number;
}

export function galaxyKey(id: GalaxyId): string {
  return `${id.cell.join(",")}#${id.index}`;
}

/** The galaxy's own seed: a pure function of the universe and its identity. */
export function galaxyIdSeed(config: UniverseConfig, id: GalaxyId): Seed {
  return galaxySeed(config).fork("galaxy", ...id.cell, id.index);
}

/** Where a candidate sits inside its cell, before deciding whether it exists. */
export function candidatePosition(config: UniverseConfig, id: GalaxyId): Vec3 {
  const s = galaxySeed(config);
  const c = config.galaxies.cellSize;
  return [0, 1, 2].map((axis) => (id.cell[axis]! + s.unit(...id.cell, id.index, axis + 1)) * c) as Vec3;
}

function existenceRoll(config: UniverseConfig, id: GalaxyId): number {
  return galaxySeed(config).unit(...id.cell, id.index, 0);
}

const compiledCache = new Map<string, CompiledPoints>();
function compiledFor(config: UniverseConfig, count: number): CompiledPoints {
  const doc = cosmicWebDocument(config);
  const seed = cosmicWebSeed(config);
  const key = `${seed.value}|${JSON.stringify(doc)}|${count}`;
  let c = compiledCache.get(key);
  if (!c) {
    if (compiledCache.size > 8) compiledCache.clear();
    c = compileDensityPoints(seed, doc, count);
    compiledCache.set(key, c);
  }
  return c;
}

/** All galaxies whose position lies inside `box`, ordered by identity. */
export async function galaxiesIn(config: UniverseConfig, box: Box, options: GalaxyQueryOptions = {}): Promise<Galaxy[]> {
  const { cellSize, perCell, gain } = config.galaxies;
  const chunk = options.chunkCells ?? 16;
  const lo = box.min.map((v) => Math.floor(v / cellSize)) as Vec3;
  const hi = box.max.map((v) => Math.ceil(v / cellSize) - 1) as Vec3;
  if (lo.some((l, i) => l > hi[i]!)) return [];

  const batch = chunk * chunk * chunk * perCell;
  const compiled = compiledFor(config, batch);
  const exec = (options.executor ?? compileCpu)(compiled.graph);
  const inside = (p: Vec3) => p.every((v, i) => v >= box.min[i]! && v < box.max[i]!);
  const found: Galaxy[] = [];

  for (let cz = lo[2]; cz <= hi[2]; cz += chunk)
    for (let cy = lo[1]; cy <= hi[1]; cy += chunk)
      for (let cx = lo[0]; cx <= hi[0]; cx += chunk) {
        const ids: GalaxyId[] = [];
        const positions: Vec3[] = [];
        for (let k = cz; k < Math.min(cz + chunk, hi[2] + 1); k++)
          for (let j = cy; j < Math.min(cy + chunk, hi[1] + 1); j++)
            for (let i = cx; i < Math.min(cx + chunk, hi[0] + 1); i++)
              for (let index = 0; index < perCell; index++) {
                const id: GalaxyId = { cell: [i, j, k], index };
                const p = candidatePosition(config, id);
                if (!inside(p)) continue;
                ids.push(id);
                positions.push(p);
              }
        if (!ids.length) continue;
        // Unused batch slots are padded with zeros and ignored.
        const pts = { x: new Float32Array(batch), y: new Float32Array(batch), z: new Float32Array(batch) };
        positions.forEach((p, n) => {
          pts.x[n] = p[0];
          pts.y[n] = p[1];
          pts.z[n] = p[2];
        });
        const density = (await exec.run(compiled.inputsFor(pts))).density!;
        ids.forEach((id, n) => {
          const d = density[n]!;
          if (existenceRoll(config, id) >= Math.min(1, Math.max(0, d) * gain)) return;
          found.push({ id, key: galaxyKey(id), position: positions[n]!, density: d, seed: galaxyIdSeed(config, id) });
        });
      }

  exec.dispose?.();
  return found.sort(compareIds);
}

function compareIds(a: Galaxy, b: Galaxy): number {
  for (const axis of [2, 1, 0]) {
    const d = a.id.cell[axis]! - b.id.cell[axis]!;
    if (d) return d;
  }
  return a.id.index - b.id.index;
}
