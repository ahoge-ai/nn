import { describe, expect, it } from "vitest";
import { compileCpu } from "@ahoge/graph/cpu";
import { compileTf, useTfBackend } from "@ahoge/graph/tfjs";
import {
  compileDensity,
  compileDensityPoints,
  noiseTables,
  parseDensityDocument,
  perlin,
  presets,
  sampleDensity,
  Seed,
  type DensityDocument,
  type Grid,
} from "../src/index";

const S = Seed.from(12345);

function expectClose(actual: ArrayLike<number>, expected: ArrayLike<number>, tol = 1e-4) {
  expect(actual.length).toBe(expected.length);
  let worst = 0;
  for (let i = 0; i < actual.length; i++) worst = Math.max(worst, Math.abs(actual[i]! - expected[i]!));
  expect(worst).toBeLessThan(tol);
}

function reference(doc: DensityDocument, grid: Grid): Float32Array {
  const [nx, ny, nz] = grid.resolution;
  const s = typeof grid.spacing === "number" ? [grid.spacing, grid.spacing, grid.spacing] : grid.spacing;
  const out = new Float32Array(nx * ny * nz);
  for (let z = 0; z < nz; z++)
    for (let y = 0; y < ny; y++)
      for (let x = 0; x < nx; x++) {
        // Coordinates go through float32, as the graph inputs do.
        const p = [grid.origin[0] + x * s[0]!, grid.origin[1] + y * s[1]!, grid.origin[2] + z * s[2]!].map(Math.fround);
        out[(z * ny + y) * nx + x] = sampleDensity(S, doc, p[0]!, p[1]!, p[2]!);
      }
  return out;
}

describe("noise", () => {
  it("is deterministic per seed, varies across seeds and stays near [-1, 1]", () => {
    const a = noiseTables(1);
    const b = noiseTables(2);
    let differs = false;
    let max = 0;
    for (let i = 0; i < 2000; i++) {
      const p = [i * 0.137, i * 0.071 - 40, i * 0.031 + 7] as const;
      const v = perlin(a, ...p);
      expect(perlin(noiseTables(1), ...p)).toBe(v);
      if (perlin(b, ...p) !== v) differs = true;
      max = Math.max(max, Math.abs(v));
    }
    expect(differs).toBe(true);
    expect(max).toBeLessThanOrEqual(1.05);
    expect(max).toBeGreaterThan(0.4);
  });

  it("is zero on integer lattice points", () => {
    expect(perlin(noiseTables(5), 3, -7, 300)).toBe(0);
  });
});

describe("compileDensity", () => {
  const small = (g: Grid): Grid => ({ ...g, resolution: [9, 7, 5], spacing: 5.3 });

  for (const preset of presets) {
    it(`matches the scalar reference: ${preset.name}`, async () => {
      const grid = small(preset.grid);
      const compiled = compileDensity(S, preset.document, grid.resolution);
      const out = await compileCpu(compiled.graph).run(compiled.inputsFor(grid));
      expectClose(out.density!, reference(preset.document, grid));
    });
  }

  it("matches on the TF.js backend too", async () => {
    expect(await useTfBackend("cpu")).toBe(true);
    const preset = presets[1]!;
    const grid = small(preset.grid);
    const compiled = compileDensity(S, preset.document, grid.resolution);
    const out = await compileTf(compiled.graph).run(compiled.inputsFor(grid));
    expectClose(out.density!, reference(preset.document, grid));
  });

  it("works at negative and large coordinates", async () => {
    const doc: DensityDocument = { density: { type: "noise", frequency: 0.37, octaves: 2 } };
    const grid: Grid = { origin: [-1000.25, 70000.5, -3.75], resolution: [6, 5, 4], spacing: 1.7 };
    const compiled = compileDensity(S, doc, grid.resolution);
    const out = await compileCpu(compiled.graph).run(compiled.inputsFor(grid));
    // The graph runs in float32: at y * frequency ≈ 26,000 the fractional part
    // only has ~0.002 resolution, so allow for that against the float64 reference.
    expectClose(out.density!, reference(doc, grid), 1e-2);
  });

  it("fills the whole grid when the function ignores some axes", async () => {
    const doc: DensityDocument = { density: { type: "gradient", axis: "y", from: 0, to: 2, fromValue: 0, toValue: 1 } };
    const grid: Grid = { origin: [0, 0, 0], resolution: [2, 3, 2], spacing: 1 };
    const compiled = compileDensity(S, doc, grid.resolution);
    const out = await compileCpu(compiled.graph).run(compiled.inputsFor(grid));
    expect(Array.from(out.density!)).toEqual([0, 0, 0.5, 0.5, 1, 1, 0, 0, 0.5, 0.5, 1, 1]);
  });

  it("compiles a shared definition once", () => {
    const noise = { type: "noise", octaves: 3 } as const;
    const once = compileDensity(S, { density: noise }, [4, 4, 4]).graph.nodes.length;
    const shared = compileDensity(S, 
      { definitions: { n: noise }, density: { type: "add", args: [{ type: "ref", name: "n" }, { type: "ref", name: "n" }] } },
      [4, 4, 4],
    ).graph.nodes.length;
    expect(shared).toBe(once + 1);
  });

  it("rejects cycles and unknown names", () => {
    expect(() => compileDensity(S, { definitions: { a: { type: "ref", name: "a" } }, density: { type: "ref", name: "a" } }, [1, 1, 1])).toThrow(/refers to itself/);
    expect(() => compileDensity(S, { density: { type: "ref", name: "nope" } }, [1, 1, 1])).toThrow(/Unknown definition/);
  });
});

describe("parseDensityDocument", () => {
  it("accepts the presets", () => {
    for (const p of presets) expect(() => parseDensityDocument(JSON.parse(JSON.stringify(p.document)))).not.toThrow();
  });

  it("rejects malformed documents", () => {
    expect(() => parseDensityDocument({ density: { type: "noise", octaves: 0 } })).toThrow();
    expect(() => parseDensityDocument({ density: { type: "wobble" } })).toThrow();
    expect(() => parseDensityDocument({})).toThrow();
    // The seed is a compile parameter, not part of the document.
    expect(() => parseDensityDocument({ seed: 1, density: 1 })).toThrow();
  });
});

describe("the compile seed", () => {
  it("picks a variation of the same document", async () => {
    const doc = presets[0]!.document;
    const grid: Grid = { origin: [0, 0, 0], resolution: [6, 6, 6], spacing: 7 };
    const run = async (seed: Seed) => {
      const c = compileDensity(seed, doc, grid.resolution);
      return Array.from((await compileCpu(c.graph).run(c.inputsFor(grid))).density!);
    };
    expect(await run(Seed.from(1))).toEqual(await run(Seed.from(1)));
    expect(await run(Seed.from(1))).not.toEqual(await run(Seed.from(2)));
  });
});

describe("lattice-aligned grids", () => {
  it("give bit-identical values at shared points from different chunks", async () => {
    const doc = presets[1]!.document;
    const spacing = 0.7;
    const run = async (origin: [number, number, number]) => {
      const grid: Grid = { origin, resolution: [6, 6, 6], spacing };
      const c = compileDensity(S, doc, grid.resolution);
      return (await compileCpu(c.graph).run(c.inputsFor(grid))).density!;
    };
    // The second chunk starts 4 lattice steps further along every axis.
    const a = await run([-7 * spacing, 3 * spacing, 11 * spacing]);
    const b = await run([-3 * spacing, 7 * spacing, 15 * spacing]);
    for (let z = 0; z < 2; z++)
      for (let y = 0; y < 2; y++)
        for (let x = 0; x < 2; x++) {
          expect(b[(z * 6 + y) * 6 + x]).toBe(a[((z + 4) * 6 + (y + 4)) * 6 + (x + 4)]);
        }
  });
});

describe("compileDensityPoints", () => {
  it("matches the grid compiler at the same points", async () => {
    const doc = presets[0]!.document;
    const grid: Grid = { origin: [0, 0, 0], resolution: [3, 3, 3], spacing: 9 };
    const c = compileDensity(S, doc, grid.resolution);
    const gridOut = (await compileCpu(c.graph).run(c.inputsFor(grid))).density!;
    const pts = { x: [] as number[], y: [] as number[], z: [] as number[] };
    for (let z = 0; z < 3; z++) for (let y = 0; y < 3; y++) for (let x = 0; x < 3; x++) pts.x.push(x * 9), pts.y.push(y * 9), pts.z.push(z * 9);
    const p = compileDensityPoints(S, doc, 27);
    const pointOut = (await compileCpu(p.graph).run(p.inputsFor(pts))).density!;
    expectClose(pointOut, gridOut, 1e-6);
  });
});
