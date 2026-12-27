export type ViewAxis = "x" | "y" | "z";
export type ViewMode = "values" | "solid" | "projection";

/**
 * Draws a density grid ([nz, ny, nx], index (z * ny + y) * nx + x) to a canvas:
 * one slice across `axis` at `index`, or a projection through the whole grid.
 * World +y points up on screen.
 */
export function drawDensity(
  canvas: HTMLCanvasElement,
  data: Float32Array,
  resolution: [number, number, number],
  axis: ViewAxis,
  index: number,
  mode: ViewMode,
): void {
  const [nx, ny, nz] = resolution;
  const at = (x: number, y: number, z: number) => data[(z * ny + y) * nx + x]!;
  // Screen (u, v) -> grid point, for each viewing axis.
  const view = {
    z: { w: nx, h: ny, depth: nz, p: (u: number, v: number, d: number) => at(u, ny - 1 - v, d) },
    x: { w: nz, h: ny, depth: nx, p: (u: number, v: number, d: number) => at(d, ny - 1 - v, u) },
    y: { w: nx, h: nz, depth: ny, p: (u: number, v: number, d: number) => at(u, d, nz - 1 - v) },
  }[axis];
  canvas.width = view.w;
  canvas.height = view.h;
  const ctx = canvas.getContext("2d")!;
  const img = ctx.createImageData(view.w, view.h);
  const px = img.data;

  if (mode === "projection") {
    const sums = new Float32Array(view.w * view.h);
    let max = 1e-6;
    for (let v = 0; v < view.h; v++)
      for (let u = 0; u < view.w; u++) {
        let s = 0;
        for (let d = 0; d < view.depth; d++) s += Math.max(0, view.p(u, v, d));
        sums[v * view.w + u] = s;
        max = Math.max(max, s);
      }
    for (let i = 0; i < sums.length; i++) {
      const t = Math.sqrt(sums[i]! / max);
      px.set([255 * Math.min(1, t * 1.4), 200 * t, 255 * Math.min(1, t * 0.6 + 0.15 * (1 - t)), 255], i * 4);
    }
  } else {
    const d = Math.min(Math.max(0, index), view.depth - 1);
    for (let v = 0; v < view.h; v++)
      for (let u = 0; u < view.w; u++) {
        const value = view.p(u, v, d);
        const i = (v * view.w + u) * 4;
        if (mode === "solid") {
          px.set(value > 0 ? [120 + 60 * Math.min(1, value), 110, 90, 255] : [24, 32, 52, 255], i);
        } else {
          const g = Math.round(255 * Math.min(1, Math.max(0, (value + 1) / 2)));
          px.set([g, g, g, 255], i);
        }
      }
  }
  ctx.putImageData(img, 0, 0);
}
