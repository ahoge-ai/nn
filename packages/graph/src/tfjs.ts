/**
 * TF.js executor. Each graph node becomes one TF.js op; TF.js then runs it on
 * WebGPU, WebGL or its CPU backend. Intermediates are disposed as soon as
 * their last reader has run, so large grids don't keep every step in memory.
 */
import * as tf from "@tensorflow/tfjs-core";
import { checkInputs, lastUses, operandsOf, type Executor, type Graph, type TensorData } from "./index";

export type TfBackend = "webgpu" | "webgl" | "cpu";

const loaders: Record<TfBackend, () => Promise<unknown>> = {
  webgpu: () => import("@tensorflow/tfjs-backend-webgpu"),
  webgl: () => import("@tensorflow/tfjs-backend-webgl"),
  cpu: () => import("@tensorflow/tfjs-backend-cpu"),
};

/** Loads and selects a TF.js backend. Resolves false if it can't run here. */
export async function useTfBackend(backend: TfBackend): Promise<boolean> {
  await loaders[backend]();
  try {
    const ok = await tf.setBackend(backend);
    if (ok) await tf.ready();
    return ok;
  } catch {
    return false;
  }
}

export function currentTfBackend(): string {
  return tf.getBackend();
}

export function compileTf(graph: Graph): Executor {
  const last = lastUses(graph);
  return {
    async run(inputs) {
      checkInputs(graph, inputs);
      const values: (tf.Tensor | undefined)[] = new Array(graph.nodes.length);
      const owned = new Set<tf.Tensor>();
      try {
        for (const node of graph.nodes) {
          const shape = [...node.shape];
          const v = (id: number) => values[id]!;
          let t: tf.Tensor;
          switch (node.op) {
            case "input":
              t = tf.tensor(inputs[node.name]!, shape, node.dtype);
              break;
            case "constant":
              t = tf.tensor(node.data, shape, node.dtype);
              break;
            case "add": t = tf.add(v(node.a), v(node.b)); break;
            case "sub": t = tf.sub(v(node.a), v(node.b)); break;
            case "mul": t = tf.mul(v(node.a), v(node.b)); break;
            case "div": t = tf.div(v(node.a), v(node.b)); break;
            case "min": t = tf.minimum(v(node.a), v(node.b)); break;
            case "max": t = tf.maximum(v(node.a), v(node.b)); break;
            case "abs": t = tf.abs(v(node.x)); break;
            case "neg": t = tf.neg(v(node.x)); break;
            case "floor": t = tf.floor(v(node.x)); break;
            case "sqrt": t = tf.sqrt(v(node.x)); break;
            case "sin": t = tf.sin(v(node.x)); break;
            case "cos": t = tf.cos(v(node.x)); break;
            case "exp": t = tf.exp(v(node.x)); break;
            case "log": t = tf.log(v(node.x)); break;
            case "clamp": t = tf.clipByValue(v(node.x), node.min, node.max); break;
            case "cast": t = tf.cast(v(node.x), node.dtype); break;
            case "gather": t = tf.gather(v(node.table), v(node.indices)); break;
            case "expand": t = tf.broadcastTo(v(node.x), shape); break;
          }
          values[node.id] = t;
          owned.add(t);
          for (const id of new Set(operandsOf(node))) {
            if (last[id] === node.id) {
              values[id]!.dispose();
              owned.delete(values[id]!);
              values[id] = undefined;
            }
          }
        }
        const result: Record<string, TensorData> = {};
        for (const [name, id] of Object.entries(graph.outputs)) {
          result[name] = (await values[id]!.data()) as TensorData;
        }
        return result;
      } finally {
        for (const t of owned) t.dispose();
      }
    },
  };
}
