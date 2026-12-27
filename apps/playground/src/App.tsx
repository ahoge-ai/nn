import { useEffect, useMemo, useRef, useState } from "react";
import { graphStats } from "@ahoge/graph";
import {
  compileDensity,
  parseDensityDocument,
  presets as densityPresets,
  samplePoints,
  Seed,
  type CompiledDensity,
  type DensityDocument,
  type Grid,
  type PointCloud,
} from "@ahoge/density";
import { cosmicWebDocument, cosmicWebSeed, defaultUniverse, galaxiesIn, type UniverseConfig } from "@ahoge/cosmos";
import { drawDensity, type ViewAxis, type ViewMode } from "./render";
import { BACKENDS, executorFactory, executorFor, type BackendId } from "./run";
import { PointCloudView } from "./PointCloudView";

type Mode = ViewMode | "points";

interface PlaygroundPreset {
  name: string;
  description: string;
  document: DensityDocument;
  grid: Grid;
  mode?: Mode;
  /** For presets built from a universe: show its real galaxies in 3D. */
  universe?: UniverseConfig;
}

const presets: PlaygroundPreset[] = [
  {
    name: "Cosmic web",
    description:
      "From @ahoge/cosmos: warped cellular noise, dense along filaments where three voids meet, fainter on the walls between two. In 3D, points are the universe's galaxies on their fixed lattice (edit the JSON to fall back to plain density scattering).",
    document: cosmicWebDocument(defaultUniverse),
    grid: { origin: [0, 0, 0], resolution: [128, 128, 128], spacing: 1.5 },
    mode: "points",
    universe: defaultUniverse,
  },
  ...densityPresets,
];

type Vec3 = [number, number, number];

interface Result {
  data: Float32Array;
  grid: Grid;
  resolution: Vec3;
  ms: number;
  backend: BackendId;
}

function Vec3Input({ label, value, onChange, step, min }: { label: string; value: Vec3; onChange: (v: Vec3) => void; step?: number; min?: number }) {
  return (
    <label className="field">
      <span>{label}</span>
      <div className="vec3">
        {value.map((v, i) => (
          <input
            key={i}
            type="number"
            value={v}
            step={step}
            min={min}
            onChange={(e) => {
              const next = [...value] as Vec3;
              next[i] = Number(e.target.value);
              onChange(next);
            }}
          />
        ))}
      </div>
    </label>
  );
}

export function App() {
  const [seed, setSeed] = useState(12345);
  const [presetIndex, setPresetIndex] = useState(0);
  const preset = presets[presetIndex]!;
  const [text, setText] = useState(() => JSON.stringify(preset.document, null, 2));
  const [origin, setOrigin] = useState<Vec3>(preset.grid.origin);
  const [resolution, setResolution] = useState<Vec3>(preset.grid.resolution);
  const [spacing, setSpacing] = useState(typeof preset.grid.spacing === "number" ? preset.grid.spacing : 1);
  const [backend, setBackend] = useState<BackendId>("tfjs-webgpu");
  const [axis, setAxis] = useState<ViewAxis>("z");
  const [slice, setSlice] = useState(48);
  const [mode, setMode] = useState<Mode>(preset.mode ?? "solid");
  const [gain, setGain] = useState(preset.universe?.galaxies.gain ?? 0.35);
  const [pointSize, setPointSize] = useState(1.2);
  const [result, setResult] = useState<Result>();
  const [error, setError] = useState<string>();
  const [busy, setBusy] = useState(false);
  const [runCount, setRunCount] = useState(0);
  const canvas = useRef<HTMLCanvasElement>(null);

  const choosePreset = (i: number) => {
    const p = presets[i]!;
    setPresetIndex(i);
    setText(JSON.stringify(p.document, null, 2));
    setOrigin(p.grid.origin);
    setResolution(p.grid.resolution);
    setSpacing(typeof p.grid.spacing === "number" ? p.grid.spacing : 1);
    setMode(p.mode ?? "solid");
    setGain(p.universe?.galaxies.gain ?? 0.35);
  };

  // Compiling depends only on the document and the resolution; moving the
  // grid reuses the same graph with new coordinate inputs.
  // A universe preset whose JSON hasn't been edited shows that universe, with
  // the seed field as its universe seed.
  const universe = useMemo(
    () => (preset.universe && text === JSON.stringify(preset.document, null, 2) ? { ...preset.universe, seed } : undefined),
    [preset, text, seed],
  );
  const compileSeed = universe ? cosmicWebSeed(universe) : Seed.from(seed);

  const compiled = useMemo((): { value?: CompiledDensity; doc?: DensityDocument; error?: string; ms?: number } => {
    try {
      const start = performance.now();
      const doc = parseDensityDocument(JSON.parse(text));
      const value = compileDensity(compileSeed, doc, resolution);
      return { value, doc, ms: performance.now() - start };
    } catch (e) {
      return { error: e instanceof Error ? e.message : String(e) };
    }
  }, [text, compileSeed.value, resolution[0], resolution[1], resolution[2]]);

  useEffect(() => {
    if (!compiled.value) return;
    const c = compiled.value;
    const grid: Grid = { origin, resolution: c.resolution, spacing };
    let stale = false;
    const timer = setTimeout(async () => {
      setBusy(true);
      try {
        const exec = await executorFor(backend, c.graph);
        const start = performance.now();
        const out = await exec.run(c.inputsFor(grid));
        if (stale) return;
        setResult({ data: out.density as Float32Array, grid, resolution: c.resolution, ms: performance.now() - start, backend });
        setError(undefined);
      } catch (e) {
        if (!stale) setError(e instanceof Error ? e.message : String(e));
      } finally {
        if (!stale) setBusy(false);
      }
    }, 250);
    return () => {
      stale = true;
      clearTimeout(timer);
    };
  }, [compiled.value, origin[0], origin[1], origin[2], spacing, backend, runCount]);

  useEffect(() => {
    if (result && canvas.current && mode !== "points") drawDensity(canvas.current, result.data, result.resolution, axis, slice, mode);
  }, [result, axis, slice, mode]);

  // Points are keyed by the document's seed, so the same document and grid
  // always scatter the same points.
  const pointSeed = Seed.from(seed).fork("points");
  // With a universe, points are its real galaxies: discrete objects on the
  // universe's own lattice, independent of the grid.
  const scattered = useMemo(
    () => (mode === "points" && !universe && result ? samplePoints(result.data, result.grid, pointSeed, { gain }) : undefined),
    [mode, universe, result, pointSeed.value, gain],
  );
  const [galaxies, setGalaxies] = useState<{ cloud: PointCloud; ms: number }>();
  useEffect(() => {
    setGalaxies(undefined);
    if (mode !== "points" || !universe || !result) return;
    const g = result.grid;
    const s = typeof g.spacing === "number" ? [g.spacing, g.spacing, g.spacing] : g.spacing;
    const box = { min: g.origin, max: g.origin.map((o, i) => o + g.resolution[i]! * s[i]!) as Vec3 };
    let stale = false;
    const timer = setTimeout(async () => {
      try {
        const executor = await executorFactory(backend);
        const start = performance.now();
        const found = await galaxiesIn({ ...universe, galaxies: { ...universe.galaxies, gain } }, box, { executor, chunkCells: 32 });
        if (stale) return;
        const positions = new Float32Array(found.length * 3);
        found.forEach((x, i) => positions.set(x.position, i * 3));
        const values = Float32Array.from(found, (x) => x.density);
        setGalaxies({ cloud: { positions, values, count: found.length, truncated: false }, ms: performance.now() - start });
      } catch (e) {
        if (!stale) setError(e instanceof Error ? e.message : String(e));
      }
    }, 150);
    return () => {
      stale = true;
      clearTimeout(timer);
    };
  }, [mode, universe, result, backend, gain]);
  const cloud = universe ? galaxies?.cloud : scattered;
  const view = useMemo(() => {
    if (!result) return undefined;
    const g = result.grid;
    const s = typeof g.spacing === "number" ? [g.spacing, g.spacing, g.spacing] : g.spacing;
    const size = g.resolution.map((n, i) => n * s[i]!);
    return {
      center: g.origin.map((o, i) => o + size[i]! / 2) as Vec3,
      extent: Math.max(...size),
    };
  }, [result]);

  const depth = resolution[{ x: 0, y: 1, z: 2 }[axis]] ?? 1;
  const stats = compiled.value ? graphStats(compiled.value.graph) : undefined;

  return (
    <div className="app">
      <aside className="panel">
        <h1>nn · density playground</h1>
        <label className="field">
          <span>Preset</span>
          <select value={presetIndex} onChange={(e) => choosePreset(Number(e.target.value))}>
            {presets.map((p, i) => (
              <option key={p.name} value={i}>{p.name}</option>
            ))}
          </select>
        </label>
        <p className="hint">{preset.description}</p>
        <label className="field grow">
          <span>Density document (JSON)</span>
          <textarea spellCheck={false} value={text} onChange={(e) => setText(e.target.value)} />
        </label>
        {compiled.error && <pre className="error">{compiled.error}</pre>}
      </aside>

      <main className="main">
        <div className="controls">
          <label className="field">
            <span>Seed</span>
            <div className="seed">
              <input type="number" value={seed} min={0} step={1} onChange={(e) => setSeed(Math.trunc(Number(e.target.value)) || 0)} />
              <button
                type="button"
                className="icon"
                title="New random seed"
                aria-label="New random seed"
                onClick={() => setSeed(Math.floor(Math.random() * 2 ** 32))}
              >
                ↻
              </button>
            </div>
          </label>
          <Vec3Input label="Origin" value={origin} onChange={setOrigin} step={8} />
          <Vec3Input label="Resolution" value={resolution} onChange={(v) => setResolution(v.map((n) => Math.max(1, Math.min(256, Math.round(n)))) as Vec3)} min={1} />
          <label className="field">
            <span>Spacing</span>
            <input type="number" value={spacing} step={0.25} min={0.01} onChange={(e) => setSpacing(Number(e.target.value) || 1)} />
          </label>
          <label className="field">
            <span>Backend</span>
            <select value={backend} onChange={(e) => setBackend(e.target.value as BackendId)}>
              {BACKENDS.map((b) => (
                <option key={b.id} value={b.id}>{b.label}</option>
              ))}
            </select>
          </label>
          <button onClick={() => setRunCount((n) => n + 1)} disabled={!compiled.value}>Run again</button>
        </div>

        <div className="controls">
          <label className="field">
            <span>View</span>
            <select value={mode} onChange={(e) => setMode(e.target.value as Mode)}>
              <option value="points">3D points (scattered by density)</option>
              <option value="solid">Solid (density &gt; 0)</option>
              <option value="values">Values (−1 … 1)</option>
              <option value="projection">Projection (sum through grid)</option>
            </select>
          </label>
          {mode === "points" ? (
            <>
              <label className="field grow">
                <span>{universe ? "Galaxy" : "Point"} probability per unit density: {gain.toFixed(2)}</span>
                <input type="range" min={0.02} max={2} step={0.01} value={gain} onChange={(e) => setGain(Number(e.target.value))} />
              </label>
              <label className="field grow">
                <span>Point size: {pointSize.toFixed(1)}</span>
                <input type="range" min={0.2} max={4} step={0.1} value={pointSize} onChange={(e) => setPointSize(Number(e.target.value))} />
              </label>
            </>
          ) : (
          <>
          <label className="field">
            <span>Look along</span>
            <select value={axis} onChange={(e) => setAxis(e.target.value as ViewAxis)}>
              <option value="z">z (front)</option>
              <option value="x">x (side)</option>
              <option value="y">y (top)</option>
            </select>
          </label>
          <label className="field grow">
            <span>Slice {Math.min(slice, depth - 1)} / {depth - 1}</span>
            <input type="range" min={0} max={depth - 1} value={Math.min(slice, depth - 1)} disabled={mode === "projection"} onChange={(e) => setSlice(Number(e.target.value))} />
          </label>
          </>
          )}
        </div>

        <div className="stage">
          {mode === "points" ? (
            cloud && view && <PointCloudView cloud={cloud} center={view.center} extent={view.extent} pointSize={pointSize} />
          ) : (
            <canvas ref={canvas} className={busy ? "busy" : undefined} />
          )}
        </div>

        <div className="status">
          {error ? (
            <span className="error-text">{error}</span>
          ) : result ? (
            <span>
              {result.resolution.join("×")} = {(result.data.length / 1e6).toFixed(2)}M samples in {result.ms.toFixed(1)} ms on{" "}
              {BACKENDS.find((b) => b.id === result.backend)?.label}
              {cloud &&
                (universe
                  ? ` · ${cloud.count.toLocaleString()} galaxies found in ${galaxies!.ms.toFixed(0)} ms`
                  : ` · ${cloud.count.toLocaleString()} points${cloud.truncated ? " (capped)" : ""}`)}
              {busy && " · running…"}
            </span>
          ) : (
            <span>{busy ? "Running…" : "—"}</span>
          )}
          {stats && compiled.ms !== undefined && (
            <span className="muted">
              Graph: {stats.nodes} nodes, compiled in {compiled.ms.toFixed(1)} ms ·{" "}
              {Object.entries(stats.byOp).map(([op, n]) => `${op} ${n}`).join(", ")}
            </span>
          )}
        </div>
      </main>
    </div>
  );
}
