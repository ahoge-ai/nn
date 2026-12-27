/**
 * Universe configuration. Everything is derived from one root seed, forked
 * by name for each layer, so the same config always gives the same universe
 * and each layer can be generated on its own.
 *
 *   root ─ "cosmic-web"  → the large-scale density field (filaments, walls, voids)
 *        ─ "galaxies"    → galaxies on a fixed lattice of ownership cells
 *                          └ "galaxy" (cell, index) → each galaxy's own seed
 */
import { Seed, type DensityDocument, type DensityFn } from "@ahoge/density";

export interface CosmicWebConfig {
  /** Typical void size, in world units. */
  cellSize: number;
  /** Filament thickness, as a fraction of a cell. */
  filamentWidth: number;
  /** Wall (sheet) thickness, as a fraction of a cell. */
  wallWidth: number;
  /** How bright walls are relative to filaments (0 hides them). */
  wallStrength: number;
  /** How far the cell structure is bent, as a fraction of a cell. */
  warp: number;
  /** How much density clumps along the structure, 0..1. */
  clumping: number;
}

export interface GalaxyConfig {
  /** Side of each ownership cell, in world units. Fixed per universe. */
  cellSize: number;
  /** Candidate galaxies per cell. */
  perCell: number;
  /** A candidate exists with probability clamp(density × gain, 0, 1). */
  gain: number;
}

export interface UniverseConfig {
  /**
   * The generation algorithm version. Bump it whenever a change would alter
   * what an existing seed produces, so old universes can still be identified.
   */
  version: 1;
  seed: number | string;
  web: CosmicWebConfig;
  galaxies: GalaxyConfig;
}

export const defaultUniverse: UniverseConfig = {
  version: 1,
  seed: 12345,
  web: { cellSize: 40, filamentWidth: 0.16, wallWidth: 0.05, wallStrength: 0.12, warp: 0.25, clumping: 0.6 },
  galaxies: { cellSize: 3, perCell: 1, gain: 1.5 },
};

export function universeSeed(config: UniverseConfig): Seed {
  if (config.version !== 1) throw new Error(`Unsupported universe version ${config.version}`);
  return Seed.from(config.seed);
}

/** The seed to compile the cosmic web document with. */
export function cosmicWebSeed(config: UniverseConfig): Seed {
  return universeSeed(config).fork("cosmic-web");
}

/** The seed of the galaxy layer; each galaxy forks its own from this. */
export function galaxySeed(config: UniverseConfig): Seed {
  return universeSeed(config).fork("galaxies");
}

const ramp = (distance: DensityFn, width: number): DensityFn => ({
  type: "clamp",
  arg: { type: "sub", a: 1, b: { type: "div", a: distance, b: width } },
  min: 0,
  max: 1,
});

/**
 * The cosmic web as a density document. Voids are the cells of warped
 * cellular noise; density peaks along the edges where three cells meet
 * (filaments), with fainter sheets where two meet (walls), and is broken
 * into clumps by fBm.
 *
 * Compile it with `cosmicWebSeed(config)`.
 */
export function cosmicWebDocument(config: UniverseConfig): DensityDocument {
  const web = config.web;
  const warpNoise = (s: number): DensityFn => ({
    type: "noise",
    seed: s,
    frequency: 1 / (web.cellSize * 1.5),
    octaves: 2,
    amplitude: web.warp * web.cellSize,
  });
  const at: [DensityFn, DensityFn, DensityFn] = [
    { type: "add", args: [{ type: "x" }, warpNoise(1)] },
    { type: "add", args: [{ type: "y" }, warpNoise(2)] },
    { type: "add", args: [{ type: "z" }, warpNoise(3)] },
  ];
  const cells = (output: "f2-f1" | "f3-f1"): DensityFn => ({ type: "cells", seed: 10, frequency: 1 / web.cellSize, output, at });
  return {
    definitions: {
      filaments: { type: "cube", arg: ramp(cells("f3-f1"), web.filamentWidth) },
      walls: { type: "mul", args: [{ type: "square", arg: ramp(cells("f2-f1"), web.wallWidth) }, web.wallStrength] },
      clumps: {
        type: "clamp",
        arg: {
          type: "add",
          args: [1 - web.clumping / 2, { type: "noise", seed: 20, frequency: 3 / web.cellSize, octaves: 3, amplitude: web.clumping }],
        },
        min: 0,
        max: 2,
      },
    },
    density: {
      type: "mul",
      args: [{ type: "add", args: [{ type: "ref", name: "filaments" }, { type: "ref", name: "walls" }] }, { type: "ref", name: "clumps" }],
    },
  };
}

export * from "./galaxies";
