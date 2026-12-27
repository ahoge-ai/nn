import type { DensityDocument, DensityFn, Grid } from "./schema";

export interface Preset {
  name: string;
  description: string;
  document: DensityDocument;
  grid: Grid;
}

const cube: Grid = { origin: [0, 0, 0], resolution: [96, 96, 96], spacing: 1 };

const terrain: DensityFn = {
  type: "add",
  args: [
    { type: "gradient", axis: "y", from: 16, to: 80, fromValue: 1, toValue: -1 },
    { type: "noise", seed: 1, frequency: 1 / 48, octaves: 5, amplitude: 0.9 },
  ],
};

export const presets: Preset[] = [
  {
    name: "Terrain",
    description: "A height gradient plus fBm noise. Positive is solid, as in Minecraft.",
    grid: cube,
    document: { seed: 12345, density: terrain },
  },
  {
    name: "Terrain with caves",
    description: "The terrain, carved by thin tunnels where a second noise crosses zero.",
    grid: cube,
    document: {
      seed: 12345,
      definitions: {
        terrain,
        tunnels: {
          type: "sub",
          a: { type: "abs", arg: { type: "noise", seed: 2, frequency: [1 / 40, 1 / 24, 1 / 40], octaves: 2 } },
          b: 0.06,
        },
      },
      density: {
        type: "min",
        args: [
          { type: "ref", name: "terrain" },
          { type: "mul", args: [{ type: "ref", name: "tunnels" }, 8] },
        ],
      },
    },
  },
  {
    name: "Domain warp",
    description: "Noise sampled at positions pushed around by other noise.",
    grid: cube,
    document: {
      seed: 7,
      definitions: {
        warp: { type: "noise", seed: 10, frequency: 1 / 40, octaves: 3, amplitude: 24 },
      },
      density: {
        type: "noise",
        seed: 11,
        frequency: 1 / 32,
        octaves: 4,
        at: [
          { type: "add", args: [{ type: "x" }, { type: "ref", name: "warp" }] },
          { type: "y" },
          { type: "add", args: [{ type: "z" }, { type: "noise", seed: 12, frequency: 1 / 40, octaves: 3, amplitude: 24 }] },
        ],
      },
    },
  },
  {
    name: "Nebula",
    description: "A ball of ridged noise fading out from the centre.",
    grid: { origin: [-48, -48, -48], resolution: [96, 96, 96], spacing: 1 },
    document: {
      seed: 99,
      density: {
        type: "mul",
        args: [
          {
            type: "clamp",
            arg: {
              type: "sub",
              a: 1,
              b: {
                type: "div",
                a: {
                  type: "sqrt",
                  arg: {
                    type: "add",
                    args: [
                      { type: "square", arg: { type: "x" } },
                      { type: "square", arg: { type: "y" } },
                      { type: "square", arg: { type: "z" } },
                    ],
                  },
                },
                b: 46,
              },
            },
            min: 0,
            max: 1,
          },
          {
            type: "sub",
            a: 1,
            b: { type: "abs", arg: { type: "noise", seed: 3, frequency: 1 / 20, octaves: 4 } },
          },
        ],
      },
    },
  },
];
