import { describe, expect, it } from "vitest";
import { compileCpu } from "@ahoge/graph/cpu";
import { cells, compileDensity, noiseTables, sampleDensity, samplePoints, Seed, type DensityDocument, type Grid } from "../src/index";

const S = Seed.from(12345);

describe("cellular noise", () => {
  it("orders its distances and stays within the 27 cells", () => {
    const t = noiseTables(9);
    for (let i = 0; i < 500; i++) {
      const [f1, f2, f3] = cells(t, i * 0.173 - 30, i * 0.091, -i * 0.057);
      expect(f1).toBeLessThanOrEqual(f2);
      expect(f2).toBeLessThanOrEqual(f3);
      expect(f1).toBeLessThan(Math.sqrt(3));
    }
  });

  for (const output of ["f1", "f2", "f3", "f2-f1", "f3-f1"] as const) {
    it(`compiles to the same values as the reference: ${output}`, async () => {
      const doc: DensityDocument = { density: { type: "cells", frequency: 0.21, output } };
      const grid: Grid = { origin: [-7, 3, 11], resolution: [8, 6, 5], spacing: 1.3 };
      const c = compileDensity(S, doc, grid.resolution);
      const out = (await compileCpu(c.graph).run(c.inputsFor(grid))).density!;
      const [nx, ny] = grid.resolution;
      let worst = 0;
      for (let i = 0; i < out.length; i++) {
        const x = i % nx;
        const y = Math.floor(i / nx) % ny;
        const z = Math.floor(i / (nx * ny));
        const p = [-7 + x * 1.3, 3 + y * 1.3, 11 + z * 1.3].map(Math.fround);
        worst = Math.max(worst, Math.abs(out[i]! - sampleDensity(S, doc, p[0]!, p[1]!, p[2]!)));
      }
      expect(worst).toBeLessThan(1e-4);
    });
  }

  it("shares the work between outputs of the same cells", () => {
    const one = compileDensity(S, { density: { type: "cells", output: "f3" } }, [4, 4, 4]).graph.nodes.length;
    const two = compileDensity(S, 
      { density: { type: "add", args: [{ type: "cells", output: "f3" }, { type: "cells", output: "f1" }] } },
      [4, 4, 4],
    ).graph.nodes.length;
    // Only the extra sqrt, the add and the like are new.
    expect(two).toBeLessThanOrEqual(one + 5);
  });
});

describe("samplePoints", () => {
  const seed = Seed.from("points");
  const field = (grid: Grid) => {
    const [nx, ny, nz] = grid.resolution;
    const v = new Float32Array(nx * ny * nz);
    for (let i = 0; i < v.length; i++) v[i] = 0.3;
    return v;
  };

  it("is reproducible and roughly matches the probability", () => {
    const grid: Grid = { origin: [0, 0, 0], resolution: [20, 20, 20], spacing: 1 };
    const a = samplePoints(field(grid), grid, seed);
    const b = samplePoints(field(grid), grid, seed);
    expect(Array.from(a.positions)).toEqual(Array.from(b.positions));
    expect(a.count / 8000).toBeGreaterThan(0.27);
    expect(a.count / 8000).toBeLessThan(0.33);
  });

  it("places the same points where two grids overlap", () => {
    const g1: Grid = { origin: [0, 0, 0], resolution: [10, 10, 10], spacing: 2 };
    const g2: Grid = { origin: [10, 0, 0], resolution: [10, 10, 10], spacing: 2 };
    const inOverlap = (p: Float32Array) => {
      const out: string[] = [];
      for (let i = 0; i < p.length; i += 3) if (p[i]! >= 9 && p[i]! < 19) out.push(`${p[i]},${p[i + 1]},${p[i + 2]}`);
      return out.sort();
    };
    const a = inOverlap(samplePoints(field(g1), g1, seed).positions);
    const b = inOverlap(samplePoints(field(g2), g2, seed).positions);
    expect(a.length).toBeGreaterThan(50);
    expect(a).toEqual(b);
  });
});
