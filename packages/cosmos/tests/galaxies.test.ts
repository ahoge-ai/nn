import { describe, expect, it } from "vitest";
import { defaultUniverse, galaxiesIn, galaxyIdSeed, type Box, type Galaxy, type UniverseConfig } from "../src/index";

// Small cells so a cheap region still holds a few hundred candidates.
const config: UniverseConfig = { ...defaultUniverse, galaxies: { cellSize: 4, perCell: 2, gain: 0.8 } };
const region: Box = { min: [-20, 8, 30], max: [36, 52, 70] };

const summary = (gs: Galaxy[]) => gs.map((g) => `${g.key}@${g.position.join(",")}`);

/** Splits a box at the given cut points on each axis into half-open sub-boxes. */
function split(box: Box, cuts: [number[], number[], number[]]): Box[] {
  const edges = cuts.map((c, i) => [box.min[i]!, ...c, box.max[i]!]);
  const boxes: Box[] = [];
  for (let z = 0; z < edges[2]!.length - 1; z++)
    for (let y = 0; y < edges[1]!.length - 1; y++)
      for (let x = 0; x < edges[0]!.length - 1; x++)
        boxes.push({
          min: [edges[0]![x]!, edges[1]![y]!, edges[2]![z]!],
          max: [edges[0]![x + 1]!, edges[1]![y + 1]!, edges[2]![z + 1]!],
        });
  return boxes;
}

async function union(boxes: Box[], chunkCells?: number): Promise<string[]> {
  const all: Galaxy[] = [];
  for (const b of boxes) all.push(...(await galaxiesIn(config, b, { chunkCells })));
  return summary(all).sort();
}

describe("galaxiesIn", () => {
  it("finds galaxies with unique identities inside the box", async () => {
    const gs = await galaxiesIn(config, region);
    expect(gs.length).toBeGreaterThan(20);
    expect(new Set(gs.map((g) => g.key)).size).toBe(gs.length);
    for (const g of gs) {
      g.position.forEach((v, i) => {
        expect(v).toBeGreaterThanOrEqual(region.min[i]!);
        expect(v).toBeLessThan(region.max[i]!);
        // A galaxy always sits inside the cell that owns it.
        expect(Math.floor(v / config.galaxies.cellSize)).toBe(g.id.cell[i]);
      });
      expect(g.seed.value).toBe(galaxyIdSeed(config, g.id).value);
    }
  });

  it("gives the same galaxies as one query or as chunks, in any order", async () => {
    const whole = summary(await galaxiesIn(config, region)).sort();
    // Cuts that don't line up with cell boundaries.
    const pieces = split(region, [[-3.3, 17], [29.9], [41, 55.5]]);
    expect(await union(pieces)).toEqual(whole);
    expect(await union([...pieces].reverse())).toEqual(whole);
  });

  it("doesn't depend on the evaluation batch size", async () => {
    const whole = summary(await galaxiesIn(config, region)).sort();
    expect(await union([region], 1)).toEqual(whole);
    expect(await union([region], 5)).toEqual(whole);
  });

  it("changes with the universe seed", async () => {
    const other = await galaxiesIn({ ...config, seed: "elsewhere" }, region);
    expect(summary(other)).not.toEqual(summary(await galaxiesIn(config, region)));
  });

  it("returns nothing for an empty box", async () => {
    expect(await galaxiesIn(config, { min: [5, 5, 5], max: [5, 9, 9] })).toEqual([]);
  });
});
