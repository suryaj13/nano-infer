import { useMemo, useRef, useState } from "react";
import StatusMark from "@/bits/StatusMark";
import { Chip } from "@/components/base/badges/chip";
import { Button } from "@/components/base/buttons/button";
import { SegmentedControl, SegmentedControlItem } from "@/components/base/segmented-control/segmented-control";
import { OutOfBlocks } from "@/engine/engine.js";
import { BLOCK, Lane, color, makeRequests } from "@/engine/lanes.js";
import { Field, Panel, Tile } from "@/site/Field";
import { useRaf } from "@/site/hooks";
import { KvCanvas } from "@/site/KvCanvas";
import { useModel } from "@/site/model";

const MARK: Record<string, any> = { wait: "pending", run: "running", done: "done", pre: "failed" };
const RANK: Record<string, number> = { run: 0, pre: 1, wait: 2, done: 3 };
const one = (k: any) => [...k][0] as string;

export function Playground() {
  const loaded = useModel();
  const [policy, setPolicy] = useState("continuous");
  const [n, setN] = useState(32), [bs, setBs] = useState(16), [kv, setKv] = useState(256), [temp, setTemp] = useState(0.8);
  const [speed, setSpeed] = useState("watch");
  const [mine, setMine] = useState("");
  const [note, setNote] = useState<{ text: string; bad?: boolean } | null>(null);
  const [tick, setTick] = useState(0);
  const lane = useRef<any>(null), frame = useRef(0), results = useRef<Record<string, Record<string, number>>>({});
  const [running, setRunning] = useState(false);

  function start() {
    if (!loaded) return null;
    const specs = makeRequests(n, 1); // same queue every run, so policies compare fairly
    const need = Math.max(...specs.map((r) => Math.ceil((loaded.model.encode(r.text).length + r.out) / BLOCK)));
    if (need > kv) { setNote({ text: `KV cache too small: the longest request alone needs ${need} blocks. Raise KV cache blocks to at least ${need}.`, bad: true }); return null; }
    lane.current = new Lane(policy, loaded.model, specs, kv, bs, temp);
    lane.current.key = `${n}/${bs}/${kv}`;
    setNote(null); setRunning(true); setTick((t) => t + 1);
    return lane.current;
  }

  function finish(L: any) {
    setRunning(false);
    if (L.error) {
      setNote({ bad: true, text: L.error instanceof OutOfBlocks
        ? `Static batching ran out of KV memory: it has no way to preempt, so ${L.bm.numBlocks} blocks can't hold a batch of ${L.batch}. Continuous batching handles the same cache by preempting and recomputing.`
        : `Error: ${L.error.message}` });
      return;
    }
    const tps = L.tokens / (L.ms / 1000);
    const r: Record<string, number> = (results.current[L.key] = { ...(results.current[L.key] || {}), [L.policy]: tps });
    let text = `${L.policy === "continuous" ? "Continuous" : "Static"} batching served ${L.reqs.length} requests: ${L.tokens.toLocaleString()} tokens in ${(L.ms / 1000).toFixed(1)}s, ${Math.round(tps).toLocaleString()} tokens/sec in your browser, ${L.passes.toLocaleString()} forward passes.`;
    text += r.continuous && r.static
      ? ` Same settings: continuous ${Math.round(r.continuous).toLocaleString()} vs static ${Math.round(r.static).toLocaleString()} tokens/sec, ${(r.continuous / r.static).toFixed(2)}×.`
      : ` Switch to ${L.policy === "continuous" ? "static" : "continuous"} batching and serve again to compare.`;
    setNote({ text });
  }

  useRaf(() => {
    const L = lane.current;
    if (!L) return false;
    frame.current += 1;
    const budget = speed === "max" ? 26 : 0, passes = speed === "fast" ? 4 : frame.current % 3 === 0 ? 1 : 0;
    const t0 = performance.now();
    for (let i = 0; !L.done && (budget ? performance.now() - t0 < budget : i < passes); i++) L.step();
    setTick((t) => t + 1);
    if (L.done) { finish(L); return false; }
  }, running);

  function addMine() {
    const text = mine.trim();
    if (!text || !loaded) return;
    setMine("");
    const L = lane.current && !lane.current.error ? lane.current : start();
    if (!L) return;
    L.add({ text: text.endsWith("\n") ? text : `${text}\n`, out: 120, mine: true });
    setRunning(true); setTick((t) => t + 1);
  }

  const L = lane.current;
  const owner = useMemo(() => new Int32Array(L ? L.bm.numBlocks : kv), [L, kv]);
  owner.fill(-1);
  if (L) for (const [sid, blocks] of L.bm.tables) for (const b of blocks) owner[b] = L.byId.get(sid).idx;
  const used = L ? L.bm.numBlocks - L.bm.numFree : 0;
  const fin = L ? L.reqs.filter((r: any) => r.status === "done").length : 0;
  const run = L ? L.reqs.filter((r: any) => r.status === "run").length : 0;
  const ordered = L ? [...L.reqs].sort((a: any, b: any) => RANK[a.status] - RANK[b.status] || a.idx - b.idx) : [];

  return (
    <>
      <div className="py-7">
        <h1 className="text-display-3-semibold tracking-tight">Playground</h1>
        <p className="mt-2 max-w-[72ch] text-text-secondary">Serve the same trained GPT with either policy and your own settings. Shrink the KV cache to force preemptions, raise the temperature, or queue a prompt of your own while it runs.</p>
      </div>
      <div className="grid gap-4 lg:grid-cols-[300px_minmax(0,1fr)]">
        <Panel>
          <div className="space-y-4">
            <SegmentedControl aria-label="Serving policy" className="w-full" selectedKeys={[policy]} onSelectionChange={(k) => setPolicy(one(k))}>
              <SegmentedControlItem id="continuous" className="flex-1">continuous</SegmentedControlItem>
              <SegmentedControlItem id="static" className="flex-1">static</SegmentedControlItem>
            </SegmentedControl>
            <Field label="requests in the queue" value={n} onChange={setN} min={8} max={64} step={4} />
            <Field label="max batch size" value={bs} onChange={setBs} min={2} max={32} step={2} />
            <Field label="KV cache blocks" value={kv} onChange={setKv} min={32} max={512} step={16} hint={`${kv} × 16 = ${(kv * BLOCK).toLocaleString()} token slots`} />
            <Field label="temperature" value={temp} display={temp.toFixed(1)} onChange={setTemp} min={0} max={1.5} step={0.1} />
            <SegmentedControl aria-label="Speed" className="w-full" selectedKeys={[speed]} onSelectionChange={(k) => setSpeed(one(k))}>
              <SegmentedControlItem id="watch" className="flex-1">watch it</SegmentedControlItem>
              <SegmentedControlItem id="fast" className="flex-1">fast</SegmentedControlItem>
              <SegmentedControlItem id="max" className="flex-1">max</SegmentedControlItem>
            </SegmentedControl>
            <div className="flex gap-2">
              <Button className="flex-1 justify-center" onClick={start} disabled={!loaded}>{L ? "Serve again" : "Serve"}</Button>
              <Button className="flex-1 justify-center" variant="secondary" onClick={() => setRunning(false)} disabled={!running}>Stop</Button>
            </div>
            <form className="flex gap-2" onSubmit={(e) => { e.preventDefault(); addMine(); }}>
              <input value={mine} onChange={(e) => setMine(e.target.value)} maxLength={80} placeholder="your own prompt, e.g. ROMEO:" aria-label="Your own prompt"
                className="min-w-0 flex-1 rounded-lg border border-border-button-default bg-background-full px-2.5 py-2 font-mono text-[13px] text-text-primary placeholder:text-text-placeholder" />
              <Button type="submit" variant="secondary" disabled={!loaded}>Add</Button>
            </form>
            <div className="font-mono text-caption-1-regular text-text-secondary">
              {loaded ? `model ready: ${(loaded.floats / 1e6).toFixed(2)}M floats, ${loaded.manifest.config.n_layer} layers, trained ${loaded.manifest.meta.steps} steps, val loss ${loaded.manifest.meta.val_loss}` : "loading model weights (3.3 MB)…"}
            </div>
          </div>
        </Panel>
        <div className="min-w-0">
          {note && <div className={`mb-4 rounded-xl border px-4 py-3 text-body-regular ${note.bad ? "border-rose-500/40 bg-rose-500/10" : "border-accent-500/40 bg-accent-500/10"}`} aria-live="polite">{note.text}</div>}
          <div className="mb-4 grid grid-cols-2 gap-2.5 md:grid-cols-5">
            <Tile k="tokens / sec" v={L && L.ms > 30 ? Math.round(L.tokens / (L.ms / 1000)).toLocaleString() : "–"} s="compute time only" />
            <Tile k="forward passes" v={L ? L.passes.toLocaleString() : 0} s={`batch fill ${L && L.decodes ? Math.round((100 * L.fill) / L.decodes) : 0}%`} />
            <Tile k="KV cache used" v={`${L ? Math.round((100 * used) / L.bm.numBlocks) : 0}%`} s={`${used} / ${L ? L.bm.numBlocks : kv} blocks`} />
            <Tile k="preemptions" v={L ? (L.sched ? L.preemptions : "n/a") : 0} s="recompute, never crash" />
            <Tile k="requests done" v={L ? `${fin} / ${L.reqs.length}` : 0} s={L ? `waiting ${L.reqs.length - fin - run}, running ${run}` : ""} />
          </div>
          <div className="grid gap-4 xl:grid-cols-[minmax(0,.9fr)_minmax(0,1.3fr)]">
            <Panel title="Paged KV cache">
              <KvCanvas owner={owner} flash={(i) => { const f = L?.flash.get(i); return f !== undefined && L.passes - f < 8; }} height={360} colorOf={color} version={tick} />
              <div className="mt-2.5 flex flex-wrap gap-x-4 gap-y-1 text-caption-1-regular text-text-secondary">
                <span className="flex items-center gap-1.5"><i className="size-2.5 rounded-sm" style={{ background: "var(--kv-free)" }} />free</span>
                <span className="flex items-center gap-1.5"><i className="size-2.5 rounded-sm" style={{ background: color(3) }} />one color per request</span>
                <span className="flex items-center gap-1.5"><i className="size-2.5 rounded-sm" style={{ background: "var(--danger)" }} />preempted</span>
              </div>
            </Panel>
            <Panel title="Live generations">
              {!L && <p className="text-text-secondary">Press Serve to start. Each request gets a card here and streams its text as it is generated.</p>}
              <div className="grid max-h-[520px] grid-cols-[repeat(auto-fill,minmax(220px,1fr))] gap-2 overflow-auto">
                {ordered.map((r: any) => (
                  <div key={r.idx} className={`min-h-[96px] rounded-lg border border-separator-border bg-background-full px-3 py-2 font-mono text-[12.5px] leading-normal ${r.status === "done" ? "opacity-60" : r.status === "wait" ? "opacity-40" : ""}`} style={{ borderLeft: `3px solid ${r.status === "pre" ? "var(--danger)" : color(r.idx)}` }}>
                    <div className="mb-1 flex items-center justify-between text-[11.5px] text-text-secondary">
                      <span className="flex items-center gap-1.5">request {r.idx + 1}{r.mine && <Chip color="cyan">yours</Chip>}</span>
                      <span className="tnum flex items-center gap-1.5">
                        {r.status === "done" ? `${r.gen.length} tokens` : r.status === "pre" ? `preempted ×${r.preempted}` : r.status === "run" ? `${r.gen.length} / ${r.seq.maxNewTokens}` : "waiting"}
                        <StatusMark status={MARK[r.status]} size={13} strokeWidth={1.6} color={color(r.idx)} doneColor="#2dd4bf" errorColor="#fb7185" />
                      </span>
                    </div>
                    <span className="whitespace-pre-wrap break-words"><span className="text-text-tertiary">{r.text}</span>{r.gen}</span>
                  </div>
                ))}
              </div>
            </Panel>
          </div>
        </div>
      </div>
    </>
  );
}
