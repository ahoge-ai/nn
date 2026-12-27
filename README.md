# nn

A playground for hardware-accelerated computation over large grids, written in TypeScript.

The current idea: describe *what* to compute as a JSON document (a tree of
density functions, much like Minecraft's), compile that to a small tensor
graph at runtime, and run the graph on whichever backend the browser has.

## Layout

| Path | What it is |
| --- | --- |
| `packages/graph` (`@ahoge/graph`) | Backend-neutral tensor graph: a builder with broadcasting, constant folding and node sharing, plus executors. `@ahoge/graph/cpu` is a plain-JS reference; `@ahoge/graph/tfjs` runs on TF.js (WebGPU, WebGL or CPU). |
| `packages/density` (`@ahoge/density`) | Reproducible seeds (`Seed`), the JSON density format (validated with zod), seeded gradient and cellular noise, the compiler from a document to a graph, and density-weighted point scattering. Includes a scalar evaluator used as the test reference. |
| `packages/cosmos` (`@ahoge/cosmos`) | Universe configuration: one root seed forked per layer. Currently builds the cosmic web density field and the seed for scattering galaxies through it. |
| `apps/playground` (`@ahoge/playground`) | React app: edit a document, pick a grid and backend, view slices, projections or a 3D point cloud. |

The graph's op set is kept to things WebNN also has (element-wise maths,
clamp, cast, gather, expand), so a WebNN or hand-written WGSL backend can be
added later without changing the graph or the density compiler.

## Running

```bash
pnpm install
pnpm dev        # playground on http://localhost:5173
pnpm test
pnpm typecheck
```

## Seeds

Everything that is random comes from a `Seed`, and seeds fork by *label and
key*, never by drawing from a shared random stream:

```ts
const universe = Seed.from(12345);              // or Seed.from("any string")
const cell = universe.fork("cosmic-web").fork("cell", cx, cy, cz);
const galaxy = cell.fork("galaxy", i);
```

A child's seed depends only on its parent and its own identity, so any part
of a world can be generated alone, in any order, with the same result. The
hashes are 32-bit integer maths, identical on every platform. Changing them
changes every universe, which is why `UniverseConfig` carries a `version`.

## Density documents

```json
{
  "seed": 12345,
  "definitions": {
    "hills": { "type": "noise", "seed": 1, "frequency": 0.02, "octaves": 5 }
  },
  "density": {
    "type": "add",
    "args": [
      { "type": "gradient", "axis": "y", "from": 16, "to": 80, "fromValue": 1, "toValue": -1 },
      { "type": "ref", "name": "hills" }
    ]
  }
}
```

Function types: numbers (constants), `x` `y` `z`, `add` `mul` `min` `max`
(any number of `args`), `sub` `div` (`a`, `b`), `abs` `neg` `square` `cube`
`sqrt` `sin` `cos` `floor` (`arg`), `clamp`, `lerp`, `gradient`, `noise`,
`cells` and `ref`. `cells` is cellular (Worley) noise: `output` picks `f1`,
`f2`, `f3`, `f2-f1` (near 0 on walls between cells) or `f3-f1` (near 0 along
edges where three cells meet). `noise` takes `seed`, `frequency`, `octaves`, `lacunarity`,
`persistence`, `amplitude`, and an optional `at: [x, y, z]` of functions to
warp where it samples. See `packages/density/src/schema.ts`.

A document is compiled for a grid *resolution*. The grid's origin and spacing
are graph inputs, so moving the grid reuses the compiled graph. The output has
shape `[nz, ny, nx]`.

## Known limits

- Everything runs in float32, so noise loses detail far from the origin
  (around `coordinate × frequency` in the tens of thousands).
- The reference backend runs on the main thread and is slow on big grids.
