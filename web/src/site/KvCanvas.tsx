import { useEffect, useRef } from "react";

/**
 * The paged KV cache as a grid of blocks. `owner[i]` is the request index holding block i (-1 = free),
 * `flash` marks blocks that were just taken back by a preemption.
 */
export function KvCanvas({ owner, flash, height, colorOf, version }: {
  owner: Int32Array; flash?: (i: number) => boolean; height: number; colorOf: (idx: number) => string; version: number;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const cv = ref.current!;
    const dpr = window.devicePixelRatio || 1, W = cv.clientWidth, H = height;
    if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); }
    const ctx = cv.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    const n = owner.length;
    // fewest columns whose rows still fit the height, so the grid always spans the full width
    let cols = Math.max(1, Math.floor(Math.sqrt((n * W) / H)));
    while (Math.ceil(n / cols) * (W / cols) > H) cols += 1;
    const cell = W / cols, gap = cell > 8 ? 1.5 : 0.7;
    const free = getComputedStyle(cv).getPropertyValue("--kv-free") || "#262626";
    for (let i = 0; i < n; i++) {
      ctx.fillStyle = flash?.(i) ? "#fb7185" : owner[i] < 0 ? free : colorOf(owner[i]);
      ctx.fillRect((i % cols) * cell + gap, Math.floor(i / cols) * cell + gap, cell - 2 * gap, cell - 2 * gap);
    }
  });
  return <canvas ref={ref} style={{ height }} className="block w-full rounded-md" data-version={version} />;
}
