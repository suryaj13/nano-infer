import { useEffect, useMemo, useRef, useState } from "react";
import { SlidingNumber } from "@/animate/sliding-number";
import { Button } from "@/components/base/buttons/button";
import { SegmentedControl, SegmentedControlItem } from "@/components/base/segmented-control/segmented-control";
import { makeContinuous, runStatic, stepContinuous, workload } from "@/engine/engine.js";
import { Field, Panel, Tile } from "@/site/Field";
import { useRaf } from "@/site/hooks";
import { KvCanvas } from "@/site/KvCanvas";

const BLOCK = 16, CONT = "#2dd4bf", STAT = "#fbbf24", GRID = "#333", MUTED = "#a3a3a3", WAIT = "#404040", RUN = "#60a5fa", RED = "#fb7185";
const hue = (id: number) => `hsl(${(id * 137.508) % 360} 68% 60%)`;

function rolling(xs: number[], w = 25) {
  const out: number[] = []; let acc = 0;
  xs.forEach((x, i) => { acc += x - (i >= w ? xs[i - w] : 0); out.push(acc / Math.min(i + 1, w)); });
  return out;
}

function fit(cv: HTMLCanvasElement, h: number) {
  const dpr = window.devicePixelRatio || 1, w = cv.clientWidth;
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
  const ctx = cv.getContext("2d")!; ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, w, h);
  return [ctx, w, h] as const;
}

function build(reqs: number[][], bs: number, kv: number) {
  const sim = makeContinuous(reqs, bs, kv, BLOCK), seqs = [...sim.sched.waiting], stat = runStatic(reqs, bs);
  return { bs, kv, sim, seqs, stat, staticRoll: rolling(stat.active), active: [] as number[], contRoll: [] as number[],
    status: new Map<number, string>(seqs.map((s: any) => [s.id, "w"])), preemptedAt: new Map<number, number>(), flash: new Map<number, number>(),
    finished: 0, tokens: 0, pass: 0, log: [] as [string, string][], done: false };
}
type Sim = ReturnType<typeof build>;

function step(st: Sim) {
  const batch = stepContinuous(st.sim);
  st.pass += 1;
  const seqs = batch.prefill.length ? batch.prefill : batch.decode;
  st.tokens += seqs.length;
  st.active.push(batch.decode.length);
  const w = 25, n = st.active.length, prev = st.contRoll.length ? st.contRoll[n - 2] * Math.min(n - 1, w) : 0;
  st.contRoll.push((prev + batch.decode.length - (n > w ? st.active[n - 1 - w] : 0)) / Math.min(n, w));
  const push = (m: string, c: string) => { st.log.push([m, c]); if (st.log.length > 5) st.log.shift(); };
  if (batch.prefill.length) {
    batch.prefill.forEach((s: any) => st.status.set(s.id, "r"));
    if (batch.prefill.length > 1 || st.log.length < 3) push(`pass ${st.pass}: prefill ${batch.prefill.length} new request${batch.prefill.length > 1 ? "s" : ""}`, "a");
  }
  for (const s of batch.preempted) {
    st.status.set(s.id, "w"); st.preemptedAt.set(s.id, st.pass);
    for (const b of st.sim.bm.tables.get(s.id) || []) st.flash.set(b, st.pass);
    push(`pass ${st.pass}: out of blocks, preempt request ${s.id} (${s.outLen} tokens done, will recompute)`, "p");
  }
  for (const s of seqs) if (s.done && st.status.get(s.id) !== "f") {
    st.status.set(s.id, "f"); st.finished += 1;
    if (st.finished % 9 === 0) push(`pass ${st.pass}: request ${s.id} finished (${s.outLen} tokens), blocks freed`, "f");
  }
  if (!st.sim.sched.hasWork) st.done = true;
}

function drawChart(cv: HTMLCanvasElement, st: Sim | null, bs: number) {
  const [ctx, W, H] = fit(cv, 250), pad = { l: 30, r: 8, t: 10, b: 20 };
  const xmax = st ? Math.max(st.stat.steps, st.active.length) : 1000;
  const X = (i: number) => pad.l + (i / xmax) * (W - pad.l - pad.r), Y = (v: number) => H - pad.b - (v / (bs * 1.08)) * (H - pad.t - pad.b);
  ctx.strokeStyle = GRID; ctx.fillStyle = MUTED; ctx.font = '11px "IBM Plex Mono", monospace'; ctx.lineWidth = 1;
  for (const v of [0, bs / 2, bs]) { ctx.beginPath(); ctx.moveTo(pad.l, Y(v)); ctx.lineTo(W - pad.r, Y(v)); ctx.stroke(); ctx.fillText(String(v), 4, Y(v) + 4); }
  ctx.fillText("forward pass", W - 92, H - 5);
  if (!st) return;
  const line = (arr: number[], upto: number, c: string, alpha: number) => {
    ctx.globalAlpha = alpha; ctx.strokeStyle = c; ctx.lineWidth = 2; ctx.beginPath();
    const stride = Math.max(1, Math.floor(arr.length / 1500));
    for (let i = 0; i < Math.min(upto, arr.length); i += stride) i === 0 ? ctx.moveTo(X(i), Y(arr[i])) : ctx.lineTo(X(i), Y(arr[i]));
    ctx.stroke(); ctx.globalAlpha = 1;
  };
  line(st.staticRoll, st.staticRoll.length, STAT, 0.2);
  line(st.staticRoll, st.done ? st.staticRoll.length : st.pass, STAT, 0.95);
  line(st.contRoll, st.contRoll.length, CONT, 1);
  if (st.done) for (const [x, c, label] of [[st.pass, CONT, "continuous done"], [st.stat.steps, STAT, "static done"]] as const) {
    ctx.strokeStyle = c; ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.moveTo(X(x), pad.t); ctx.lineTo(X(x), H - pad.b); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = c; ctx.fillText(label, Math.min(X(x) + 4, W - 104), pad.t + (c === CONT ? 10 : 24));
  }
}

function drawQueue(cv: HTMLCanvasElement, st: Sim | null) {
  const [ctx, W, H] = fit(cv, 70);
  if (!st) return;
  const n = st.seqs.length, cols = Math.ceil(Math.sqrt((n * W) / H)), cell = Math.min(W / cols, H / Math.ceil(n / cols));
  st.seqs.forEach((s: any, i: number) => {
    const stt = st.status.get(s.id), pre = st.preemptedAt.get(s.id);
    ctx.fillStyle = stt === "f" ? CONT : stt === "r" ? RUN : pre && st.pass - pre < 40 ? RED : WAIT;
    ctx.beginPath(); ctx.arc((i % cols) * cell + cell / 2, Math.floor(i / cols) * cell + cell / 2, Math.max(1.2, cell * 0.36), 0, 7); ctx.fill();
  });
}

export function Simulator() {
  const [preset, setPreset] = useState("readme");
  const [readme, setReadme] = useState<number[][] | null>(null);
  const [n, setN] = useState(300), [out, setOut] = useState(120), [seed, setSeed] = useState(7);
  const [bs, setBs] = useState(32), [kv, setKv] = useState(400), [sp, setSp] = useState(8);
  const [running, setRunning] = useState(false), [tick, setTick] = useState(0), [err, setErr] = useState("");
  const sim = useRef<Sim | null>(null), chart = useRef<HTMLCanvasElement>(null), queue = useRef<HTMLCanvasElement>(null);

  useEffect(() => { fetch("readme_workload.json").then((r) => r.json()).then(setReadme); }, []);
  // any change to the workload or the engine clears the run, like the reset button
  useEffect(() => { sim.current = null; setRunning(false); setErr(""); setTick((t) => t + 1); }, [preset, n, out, seed, bs, kv]);
  useEffect(() => {
    if (chart.current) drawChart(chart.current, sim.current, bs);
    if (queue.current) drawQueue(queue.current, sim.current);
  });

  function run() {
    const reqs = preset === "readme" ? readme : workload(n, seed, out);
    if (!reqs) return;
    const need = Math.max(...reqs.map(([p, o]) => Math.ceil((p + o) / BLOCK)));
    if (need > kv) { setErr(`KV cache too small: the longest request needs ${need} blocks on its own. Raise KV cache blocks to at least ${need}.`); return; }
    setErr(""); sim.current = build(reqs, bs, kv); setRunning(true);
  }
  useRaf(() => {
    const st = sim.current;
    if (!st) return false;
    for (let i = 0; i < sp && !st.done; i++) step(st);
    setTick((t) => t + 1);
    if (st.done) { setRunning(false); return false; }
  }, running);

  const st = sim.current;
  const owner = useMemo(() => new Int32Array(kv), [kv]);
  owner.fill(-1);
  if (st) for (const [sid, blocks] of st.sim.bm.tables) for (const b of blocks) owner[b] = sid;
  const used = st ? st.sim.bm.numBlocks - st.sim.bm.numFree : 0;
  const x = st && st.done ? st.stat.steps / st.pass : 0;
  const matches = st?.done && preset === "readme" && bs === 32 && (kv === 2048 || kv === 400);

  return (
    <>
      <div className="py-7">
        <h1 className="text-display-3-semibold tracking-tight">500-request scheduler simulator</h1>
        <p className="mt-2 max-w-[76ch] text-text-secondary">No model here, only the scheduler and the block manager, so it can run hundreds of long requests fast. Static batching waits for the slowest request in each batch; continuous batching swaps finished requests out every pass. Shrink the KV cache to force preemptions. CI checks that this JavaScript port reproduces the Python numbers exactly.</p>
      </div>
      <div className="grid gap-4 lg:grid-cols-[300px_minmax(0,1fr)]">
        <Panel>
          <div className="space-y-4">
            <SegmentedControl aria-label="Workload" className="w-full" selectedKeys={[preset]} onSelectionChange={(k) => setPreset([...k][0] as string)}>
              <SegmentedControlItem id="readme" className="flex-1">README workload</SegmentedControlItem>
              <SegmentedControlItem id="custom" className="flex-1">custom</SegmentedControlItem>
            </SegmentedControl>
            {preset === "custom" && <>
              <Field label="requests" value={n} onChange={setN} min={50} max={1000} step={10} />
              <Field label="mean output tokens" value={out} onChange={setOut} min={20} max={400} step={10} hint="long-tailed (exponential), prompts 16–512 tokens" />
              <Field label="seed" value={seed} onChange={setSeed} min={0} max={99} />
            </>}
            <Field label="batch size" value={bs} onChange={setBs} min={4} max={64} step={4} />
            <Field label="KV cache blocks" value={kv} onChange={setKv} min={64} max={2048} step={16} hint={`${kv} × 16 = ${(kv * BLOCK).toLocaleString()} token slots`} />
            <Field label="speed" value={sp} display={`${sp}×`} onChange={setSp} min={1} max={60} hint="forward passes per frame" />
            <div className="flex gap-2">
              <Button className="flex-1 justify-center" onClick={run} disabled={running || (preset === "readme" && !readme)}>{st?.done ? "Run again" : "Run"}</Button>
              <Button className="flex-1 justify-center" variant="secondary" onClick={() => setRunning((r) => !r)} disabled={!st || st.done}>{running ? "Pause" : "Resume"}</Button>
            </div>
            {err && <p className="text-body-regular text-rose-400" role="alert">{err}</p>}
          </div>
        </Panel>
        <div className="min-w-0">
          {st?.done && (
            <div className="mb-4 flex flex-wrap items-center gap-x-6 gap-y-1 rounded-xl border border-accent-500/40 bg-accent-500/10 px-4 py-3" aria-live="polite">
              <span className="flex items-baseline gap-2 font-mono text-[26px] font-medium text-accent-400"><SlidingNumber number={x} decimalPlaces={2} fromNumber={1} />×<span className="font-sans text-headline-medium text-text-primary">{x >= 1 ? "fewer" : "more"} forward passes</span></span>
              <span className="text-body-regular text-text-secondary">continuous {st.pass.toLocaleString()}, static {st.stat.steps.toLocaleString()}, {st.sim.sched.numPreemptions} preemptions{matches ? ". Matches the README table." : ""}</span>
            </div>
          )}
          <div className="mb-4 grid grid-cols-2 gap-2.5 md:grid-cols-5">
            <Tile k="forward passes" v={st ? st.pass.toLocaleString() : 0} s={st ? `static needs ${st.stat.steps.toLocaleString()}` : "static needs –"} />
            <Tile k="tokens / pass" v={st && st.pass ? (st.tokens / st.pass).toFixed(2) : "–"} s={st ? `static ${(st.stat.tokens / st.stat.steps).toFixed(2)}` : "static –"} />
            <Tile k="KV cache used" v={`${st ? Math.round(st.sim.bm.utilization() * 100) : 0}%`} s={`${used} / ${kv} blocks`} />
            <Tile k="preemptions" v={st ? st.sim.sched.numPreemptions.toLocaleString() : 0} s="recompute, never crash" />
            <Tile k="requests" v={st ? `${st.finished} / ${st.seqs.length}` : 0} s={st ? `waiting ${st.sim.sched.waiting.length}, running ${st.sim.sched.running.length}` : ""} />
          </div>
          <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_minmax(0,1.25fr)]">
            <Panel title="Paged KV cache, one square is a 16-token block">
              <KvCanvas owner={owner} flash={(i) => { const f = st?.flash.get(i); return f !== undefined && st!.pass - f < 6; }} height={400} colorOf={hue} version={tick} />
            </Panel>
            <Panel title="Requests decoding per forward pass">
              <canvas ref={chart} className="block w-full" style={{ height: 250 }} />
              <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-caption-1-regular text-text-secondary">
                <span className="flex items-center gap-1.5"><i className="size-2.5 rounded-sm" style={{ background: CONT }} />continuous batching (live)</span>
                <span className="flex items-center gap-1.5"><i className="size-2.5 rounded-sm" style={{ background: STAT }} />static batching</span>
                <span>rolling average of 25 passes</span>
              </div>
              <h3 className="mt-5 mb-2 text-headline-semibold">Request queue</h3>
              <canvas ref={queue} className="block w-full" style={{ height: 70 }} />
              <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-caption-1-regular text-text-secondary">
                {[[WAIT, "waiting"], [RUN, "running"], [CONT, "finished"], [RED, "preempted"]].map(([c, l]) => <span key={l} className="flex items-center gap-1.5"><i className="size-2.5 rounded-full" style={{ background: c }} />{l}</span>)}
              </div>
              <div className="mt-3 h-[92px] overflow-hidden font-mono text-[12px] leading-relaxed text-text-secondary">
                {!st && <span>Press Run to serve the queue.</span>}
                {st?.log.slice().reverse().map(([m, c], i) => <div key={i} style={{ color: c === "p" ? RED : c === "f" ? CONT : c === "a" ? RUN : undefined }}>{m}</div>)}
              </div>
            </Panel>
          </div>
        </div>
      </div>
    </>
  );
}
