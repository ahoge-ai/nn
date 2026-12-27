import type { Executor, Graph } from "@ahoge/graph";
import { compileCpu } from "@ahoge/graph/cpu";
import { compileTf, useTfBackend, type TfBackend } from "@ahoge/graph/tfjs";

export type BackendId = "reference" | `tfjs-${TfBackend}`;

export const BACKENDS: { id: BackendId; label: string }[] = [
  { id: "tfjs-webgpu", label: "TF.js · WebGPU" },
  { id: "tfjs-webgl", label: "TF.js · WebGL" },
  { id: "tfjs-cpu", label: "TF.js · CPU" },
  { id: "reference", label: "Reference (plain JS)" },
];

/** Prepares an executor for a graph on the chosen backend. */
export async function executorFor(backend: BackendId, graph: Graph): Promise<Executor> {
  if (backend === "reference") return compileCpu(graph);
  const name = backend.slice("tfjs-".length) as TfBackend;
  if (!(await useTfBackend(name))) throw new Error(`${name} isn't available in this browser`);
  return compileTf(graph);
}

/** Readies a backend once, then returns a synchronous executor factory for it. */
export async function executorFactory(backend: BackendId): Promise<(graph: Graph) => Executor> {
  if (backend === "reference") return compileCpu;
  const name = backend.slice("tfjs-".length) as TfBackend;
  if (!(await useTfBackend(name))) throw new Error(`${name} isn't available in this browser`);
  return compileTf;
}
