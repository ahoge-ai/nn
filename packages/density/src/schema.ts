import { z } from "zod";

/**
 * A density function, in the spirit of Minecraft's density functions: a JSON
 * tree evaluated at every point of a 3D grid. A bare number is a constant.
 */
export type DensityFn =
  | number
  | { type: "constant"; value: number }
  | { type: "x" | "y" | "z" }
  | { type: "add" | "mul" | "min" | "max"; args: DensityFn[] }
  | { type: "sub" | "div"; a: DensityFn; b: DensityFn }
  | { type: "abs" | "neg" | "square" | "cube" | "sqrt" | "sin" | "cos" | "floor"; arg: DensityFn }
  | { type: "clamp"; arg: DensityFn; min: number; max: number }
  | { type: "lerp"; t: DensityFn; a: DensityFn; b: DensityFn }
  /** Linear ramp along an axis, clamped outside [from, to]. */
  | { type: "gradient"; axis: Axis; from: number; to: number; fromValue: number; toValue: number }
  | NoiseFn
  | CellsFn
  /** Uses a named entry from the document's `definitions`. */
  | { type: "ref"; name: string };

export type Axis = "x" | "y" | "z";

export interface NoiseFn {
  type: "noise";
  /** Mixed with the compile seed; give two noises different seeds to decorrelate them. */
  seed?: number;
  /** Cycles per world unit, per axis or for all three. Default 1. */
  frequency?: number | [number, number, number];
  /** fBm octaves. Default 1. */
  octaves?: number;
  /** Frequency multiplier per octave. Default 2. */
  lacunarity?: number;
  /** Amplitude multiplier per octave. Default 0.5. */
  persistence?: number;
  /** Output scale; the octave sum is normalised to roughly [-1, 1] first. Default 1. */
  amplitude?: number;
  /** Where to sample, instead of world x/y/z. Lets one function warp another's domain. */
  at?: [DensityFn, DensityFn, DensityFn];
}

/** Which cellular-noise distance to output. See `cells` in noise.ts. */
export type CellsOutput = "f1" | "f2" | "f3" | "f2-f1" | "f3-f1";

export interface CellsFn {
  type: "cells";
  seed?: number;
  /** Cells per world unit. Default 1. */
  frequency?: number | [number, number, number];
  /** Default "f1". Distances are in cell units. */
  output?: CellsOutput;
  at?: [DensityFn, DensityFn, DensityFn];
}

/**
 * A seed-free recipe for a density field. The seed is supplied when
 * compiling, so one document gives a different variation per seed.
 */
export interface DensityDocument {
  definitions?: Record<string, DensityFn>;
  density: DensityFn;
}

const vec3 = z.tuple([z.number(), z.number(), z.number()]);

export const densityFnSchema: z.ZodType<DensityFn> = z.lazy(() =>
  z.union([
    z.number(),
    z.object({ type: z.literal("constant"), value: z.number() }).strict(),
    z.object({ type: z.enum(["x", "y", "z"]) }).strict(),
    z.object({ type: z.enum(["add", "mul", "min", "max"]), args: z.array(densityFnSchema).min(1) }).strict(),
    z.object({ type: z.enum(["sub", "div"]), a: densityFnSchema, b: densityFnSchema }).strict(),
    z
      .object({
        type: z.enum(["abs", "neg", "square", "cube", "sqrt", "sin", "cos", "floor"]),
        arg: densityFnSchema,
      })
      .strict(),
    z.object({ type: z.literal("clamp"), arg: densityFnSchema, min: z.number(), max: z.number() }).strict(),
    z.object({ type: z.literal("lerp"), t: densityFnSchema, a: densityFnSchema, b: densityFnSchema }).strict(),
    z
      .object({
        type: z.literal("gradient"),
        axis: z.enum(["x", "y", "z"]),
        from: z.number(),
        to: z.number(),
        fromValue: z.number(),
        toValue: z.number(),
      })
      .strict()
      .refine((g) => g.from !== g.to, { message: "gradient: from and to must differ" }),
    z
      .object({
        type: z.literal("noise"),
        seed: z.number().int().optional(),
        frequency: z.union([z.number().positive(), vec3]).optional(),
        octaves: z.number().int().min(1).max(12).optional(),
        lacunarity: z.number().positive().optional(),
        persistence: z.number().positive().optional(),
        amplitude: z.number().optional(),
        at: z.tuple([densityFnSchema, densityFnSchema, densityFnSchema]).optional(),
      })
      .strict(),
    z
      .object({
        type: z.literal("cells"),
        seed: z.number().int().optional(),
        frequency: z.union([z.number().positive(), vec3]).optional(),
        output: z.enum(["f1", "f2", "f3", "f2-f1", "f3-f1"]).optional(),
        at: z.tuple([densityFnSchema, densityFnSchema, densityFnSchema]).optional(),
      })
      .strict(),
    z.object({ type: z.literal("ref"), name: z.string() }).strict(),
  ]),
);

export const densityDocumentSchema: z.ZodType<DensityDocument> = z
  .object({
    definitions: z.record(z.string(), densityFnSchema).optional(),
    density: densityFnSchema,
  })
  .strict();

/** Validates unknown JSON as a density document; throws a readable error. */
export function parseDensityDocument(json: unknown): DensityDocument {
  const result = densityDocumentSchema.safeParse(json);
  if (!result.success) throw new Error(z.prettifyError(result.error));
  return result.data;
}

/** A box of sample points: `resolution` samples per axis, `spacing` world units apart. */
export interface Grid {
  origin: [number, number, number];
  resolution: [number, number, number];
  spacing: number | [number, number, number];
}
