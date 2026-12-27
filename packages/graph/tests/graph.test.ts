import { describe, expect, it } from "vitest";
import { GraphBuilder, graphStats } from "../src/index";
import { compileCpu } from "../src/cpu";
import { compileTf, useTfBackend } from "../src/tfjs";

describe("GraphBuilder", () => {
  it("shares identical nodes and folds scalar constants", () => {
    const b = new GraphBuilder();
    const x = b.input("x", [4]);
    const a = b.add(x, b.mul(2, 3));
    const c = b.add(b.constant(6), x);
    expect(c.id).toBe(a.id);
    const g = b.build({ out: a });
    expect(graphStats(g).byOp).toEqual({ input: 1, constant: 1, add: 1 });
  });

  it("drops nodes the outputs don't use", () => {
    const b = new GraphBuilder();
    const x = b.input("x", [2]);
    b.sin(x);
    const g = b.build({ out: b.cos(x) });
    expect(g.nodes.map((n) => n.op)).toEqual(["input", "cos"]);
  });

  it("rejects shapes that don't broadcast", () => {
    const b = new GraphBuilder();
    expect(() => b.add(b.input("a", [2, 3]), b.input("b", [4]))).toThrow(/broadcast/);
  });
});

function sample() {
  const b = new GraphBuilder();
  const x = b.input("x", [1, 1, 3]);
  const y = b.input("y", [1, 2, 1]);
  const z = b.input("z", [2, 1, 1]);
  const sum = b.add(b.add(x, b.mul(y, 10)), b.mul(z, 100));
  const table = b.constant([5, 6, 7, 8]);
  const idx = b.cast(b.clamp(b.floor(b.div(x, 1)), 0, 3), "int32");
  const picked = b.gather(table, idx);
  return b.build({
    sum,
    clamped: b.clamp(b.neg(sum), -150, -5),
    minmax: b.max(b.min(sum, 105), 11),
    picked: b.expand(picked, [2, 2, 3]),
  });
}

const inputs = {
  x: Float32Array.from([0, 1, 2]),
  y: Float32Array.from([0, 1]),
  z: Float32Array.from([0, 1]),
};

describe("CPU executor", () => {
  it("broadcasts, clamps and gathers", async () => {
    const out = await compileCpu(sample()).run(inputs);
    expect(Array.from(out.sum!)).toEqual([0, 1, 2, 10, 11, 12, 100, 101, 102, 110, 111, 112]);
    expect(Array.from(out.clamped!)).toEqual([-5, -5, -5, -10, -11, -12, -100, -101, -102, -110, -111, -112]);
    expect(Array.from(out.minmax!)).toEqual([11, 11, 11, 11, 11, 12, 100, 101, 102, 105, 105, 105]);
    expect(Array.from(out.picked!)).toEqual([5, 6, 7, 5, 6, 7, 5, 6, 7, 5, 6, 7]);
  });

  it("reports missing inputs", async () => {
    await expect(compileCpu(sample()).run({ x: inputs.x } as never)).rejects.toThrow(/Missing input "y"/);
  });
});

describe("TF.js executor", () => {
  it("matches the CPU executor on the TF.js CPU backend", async () => {
    expect(await useTfBackend("cpu")).toBe(true);
    const g = sample();
    const cpu = await compileCpu(g).run(inputs);
    const tf = await compileTf(g).run(inputs);
    for (const name of Object.keys(cpu)) expect(Array.from(tf[name]!)).toEqual(Array.from(cpu[name]!));
  });
});
