import { describe, expect, it } from "vitest";
import { Seed } from "../src/index";

describe("Seed", () => {
  it("forks by identity, not by order", () => {
    const root = Seed.from(12345);
    const a1 = root.fork("cell", 1, 2, 3).value;
    const b1 = root.fork("cell", 4, 5, 6).value;
    const b2 = root.fork("cell", 4, 5, 6).value;
    const a2 = root.fork("cell", 1, 2, 3).value;
    expect(a2).toBe(a1);
    expect(b2).toBe(b1);
    expect(a1).not.toBe(b1);
  });

  it("separates labels, keys and parents", () => {
    const root = Seed.from(1);
    const values = [
      root.fork("a").value,
      root.fork("b").value,
      root.fork("a", 0).value,
      root.fork("a", 0, 0).value,
      root.fork("a", -1).value,
      root.fork("a", 2 ** 32).value,
      Seed.from(2).fork("a").value,
      root.fork("a").fork("a").value,
    ];
    expect(new Set(values).size).toBe(values.length);
  });

  it("is stable across releases", () => {
    // Changing these values changes every generated universe.
    expect(Seed.from(12345).toString()).toMatchInlineSnapshot(`"da729b05"`);
    expect(Seed.from("andromeda").fork("galaxy", 7).toString()).toMatchInlineSnapshot(`"998409fa"`);
  });

  it("gives uniform-looking units and streams", () => {
    const s = Seed.from("u");
    let sum = 0;
    for (let i = 0; i < 10000; i++) sum += s.unit(i);
    expect(sum / 10000).toBeGreaterThan(0.48);
    expect(sum / 10000).toBeLessThan(0.52);
    const r = s.random();
    for (let i = 0; i < 1000; i++) {
      const n = r.int(3, 5);
      expect(n).toBeGreaterThanOrEqual(3);
      expect(n).toBeLessThanOrEqual(5);
    }
    expect(() => s.fork("x", 0.5)).toThrow(/integers/);
  });
});
