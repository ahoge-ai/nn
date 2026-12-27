import { describe, expect, it } from "vitest";
import { compileCpu } from "@ahoge/graph/cpu";
import { compileDensity, parseDensityDocument, samplePoints, type Grid } from "@ahoge/density";
import { cosmicWebDocument, cosmicWebSeed, defaultUniverse, galaxySeed, type UniverseConfig } from "../src/index";

const grid: Grid = { origin: [0, 0, 0], resolution: [24, 24, 24], spacing: 4 };

async function galaxies(config: UniverseConfig) {
  const c = compileDensity(cosmicWebSeed(config), cosmicWebDocument(config), grid.resolution);
  const { density } = await compileCpu(c.graph).run(c.inputsFor(grid));
  return { density: density!, points: samplePoints(density!, grid, galaxySeed(config), { gain: 0.5 }) };
}

describe("cosmic web", () => {
  it("produces a valid density document", () => {
    expect(() => parseDensityDocument(JSON.parse(JSON.stringify(cosmicWebDocument(defaultUniverse))))).not.toThrow();
  });

  it("gives the same universe for the same seed", async () => {
    const a = await galaxies(defaultUniverse);
    const b = await galaxies({ ...defaultUniverse });
    expect(Array.from(a.points.positions)).toEqual(Array.from(b.points.positions));
  });

  it("gives a different universe for a different seed", async () => {
    const a = await galaxies(defaultUniverse);
    const b = await galaxies({ ...defaultUniverse, seed: "elsewhere" });
    expect(Array.from(a.density)).not.toEqual(Array.from(b.density));
  });

  it("is mostly empty space with dense structure", async () => {
    const { density } = await galaxies(defaultUniverse);
    const empty = Array.from(density).filter((v) => v < 0.01).length / density.length;
    expect(empty).toBeGreaterThan(0.4);
    expect(Math.max(...density)).toBeGreaterThan(0.5);
  });
});
