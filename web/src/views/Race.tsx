import { useEffect, useMemo, useRef, useState } from "react";
import SplitFlapText from "@/bits/SplitFlapText";
import StatusMark from "@/bits/StatusMark";
import { SlidingNumber } from "@/animate/sliding-number";
import { Chip } from "@/components/base/badges/chip";
import { Button } from "@/components/base/buttons/button";
import { SegmentedControl, SegmentedControlItem } from "@/components/base/segmented-control/segmented-control";
import { OutOfBlocks } from "@/engine/engine.js";
import { BATCH, Lane, N_REQ, ROOMY, color, makeRequests, memoryPlan } from "@/engine/lanes.js";
import { useRaf, useRerender } from "@/site/hooks";
import { KvCanvas } from "@/site/KvCanvas";
import { useModel } from "@/site/model";
import { Measured } from "@/views/Measured";

type Policy = "static" | "continuous";
const COPY: Record<Policy, { title: string; how: string; tone: string }> = {
  static: { title: "Static batching", how: "Fill a batch, run it until the longest request is done, then load the next batch.", tone: "var(--lane-stat)" },
  continuous: { title: "Continuous batching", how: "Every pass, finished requests leave and waiting ones take their slots.", tone: "var(--lane-cont)" },
};

function laneWord(lane: any) {
  if (lane.error) return lane.error instanceof OutOfBlocks ? "OUT OF MEMORY" : "ERROR";
  if (lane.done) return "FINISHED";
  return lane.passes ? "RUNNING" : "READY";
}

function LaneCard({ policy, lane, tick }: { policy: Policy; lane: any; tick: number }) {
  const c = COPY[policy];
  const live = lane.done ? [] : lane.slots;
  const nLive = live.filter((s: any) => !s.pad).length;
  const owner = useMemo(() => new Int32Array(lane.bm.numBlocks), [lane]);
  owner.fill(-1);
  for (const [sid, blocks] of lane.bm.tables) for (const b of blocks) owner[b] = lane.byId.get(sid).idx;
  const used = lane.bm.numBlocks - lane.bm.numFree;
  const word = laneWord(lane);
  return (
    <article className="rounded-2xl border border-separator-border bg-background-secondary-default p-4 sm:p-5" style={{ borderTop: `3px solid ${c.tone}` }}>
      <header className="flex flex-wrap items-center gap-x-3 gap-y-2">
        <h2 className="text-title-2-semibold" style={{ color: c.tone }}>{c.title}</h2>
        <div className="ml-auto" aria-label={`status: ${word.toLowerCase()}`}>
          <SplitFlapText text={word} padTo={13} align="left" fontSize={17} gap={2} tileRadius={3} flipDuration={0.22} stagger={0.02} flipsPerChar={2} intro={false}
            tileColor={lane.error ? "#4c1d24" : "#1f1f1f"} textColor={lane.error ? "#fecdd3" : lane.done ? c.tone : "#d4d4d4"} />
        </div>
      </header>
      <p className="mt-1 text-body-regular text-text-secondary">{c.how}</p>

      <div className="mt-4 flex justify-between text-caption-1-regular text-text-secondary">
        <span>batch slots this pass</span>
        <span className="tnum font-mono text-text-primary">{lane.done ? "" : `${nLive} of ${BATCH} doing work`}</span>
      </div>
      <div className="mt-1.5 grid grid-cols-[repeat(16,minmax(0,1fr))] gap-1">
        {Array.from({ length: BATCH }, (_, i) => {
          const s = live[i];
          return <div key={i} className={`aspect-square rounded ${s?.pad ? "pad-slot" : ""}`} style={{ background: s && !s.pad ? color(s.idx) : s?.pad ? undefined : "var(--kv-free)" }} />;
        })}
      </div>

      <div className="mt-4 flex justify-between text-caption-1-regular text-text-secondary">
        <span>tokens generated</span>
        <span className="tnum font-mono text-text-primary">{lane.tokens.toLocaleString()} / {lane.total.toLocaleString()}</span>
      </div>
      <div className="mt-1.5 h-2.5 overflow-hidden rounded-full" style={{ background: "var(--kv-free)" }} role="progressbar" aria-valuemin={0} aria-valuemax={lane.total} aria-valuenow={lane.tokens}>
        <div className="h-full rounded-full" style={{ width: `${(100 * lane.tokens) / lane.total}%`, background: c.tone }} />
      </div>

      <dl className="mt-4 grid grid-cols-3 gap-3">
        {[
          ["forward passes", lane.passes.toLocaleString()],
          ["average batch fill", lane.decodes ? `${Math.round((100 * lane.fill) / lane.decodes)}%` : "–"],
          ["tokens / sec here", lane.ms > 30 ? Math.round(lane.tokens / (lane.ms / 1000)).toLocaleString() : "–"],
        ].map(([k, v]) => (
          <div key={k} className="border-l-2 border-separator-border pl-2.5">
            <dt className="text-caption-1-regular text-text-secondary">{k}</dt>
            <dd className="tnum font-mono text-[22px] font-medium leading-tight sm:text-2xl">{v}</dd>
          </div>
        ))}
      </dl>

      <div className="mt-4 flex flex-wrap justify-between gap-x-3 text-caption-1-regular text-text-secondary">
        <span>paged KV cache, one square is 16 tokens of attention memory</span>
        <span className="tnum font-mono text-text-primary">{used} / {lane.bm.numBlocks} blocks{lane.preemptions ? `, ${lane.preemptions} preemptions` : ""}</span>
      </div>
      <div className="mt-1.5">
        <KvCanvas owner={owner} flash={(i) => { const f = lane.flash.get(i); return f !== undefined && lane.passes - f < 8; }} height={112} colorOf={color} version={tick} />
      </div>
    </article>
  );
}

function Verdict({ race }: { race: any }) {
  const S = race.lanes.static, C = race.lanes.continuous;
  const pc = (l: any) => `${Math.round((100 * l.tokens) / l.total)}%`;
  if (!race.over) {
    return (
      <div className="flex flex-wrap items-center gap-x-6 gap-y-1">
        <span>Pass <b className="tnum font-mono">{Math.max(S.passes, C.passes)}</b></span>
        <span>continuous <b className="tnum font-mono" style={{ color: "var(--lane-cont)" }}>{pc(C)}</b> done</span>
        <span>static <b className="tnum font-mono" style={{ color: "var(--lane-stat)" }}>{S.error ? "stopped" : pc(S)}</b>{S.error ? "" : " done"}</span>
        {C.done && !S.done && <span className="text-body-regular text-text-secondary">Continuous is finished. Static is still waiting on the longest request in its batch.</span>}
      </div>
    );
  }
  if (S.error instanceof OutOfBlocks) {
    return (
      <div className="flex flex-wrap items-center gap-x-6 gap-y-2">
        <Chip color="rose">static batching ran out of KV memory</Chip>
        <span className="text-body-regular text-text-secondary">A batch of {BATCH} needs up to {race.plan.staticPeak} blocks and there are {race.kv}. It has no way to give memory back.</span>
        <span>Continuous batching finished all {N_REQ} requests on the same {race.kv} blocks by preempting and recomputing <b className="font-mono" style={{ color: "var(--lane-cont)" }}>{C.preemptions}</b> times.</span>
      </div>
    );
  }
  const same = S.reqs.filter((r: any, i: number) => r.gen === C.reqs[i].gen).length;
  return (
    <div className="flex flex-wrap items-center gap-x-7 gap-y-2">
      <span className="flex items-baseline gap-2 font-mono text-[28px] font-medium tracking-tight" style={{ color: "var(--lane-cont)" }}>
        <SlidingNumber number={S.passes / C.passes} decimalPlaces={2} fromNumber={1} />×
        <span className="font-sans text-headline-medium text-text-primary">fewer forward passes</span>
      </span>
      <span className="text-body-regular text-text-secondary">continuous <b className="font-mono text-text-primary">{C.passes}</b>, static <b className="font-mono text-text-primary">{S.passes}</b>, for the same {C.tokens.toLocaleString()} tokens</span>
      <Chip color={same === N_REQ ? "cyan" : "rose"}>{same} / {N_REQ} outputs identical between lanes</Chip>
    </div>
  );
}

const MARK: Record<string, any> = { wait: "pending", run: "running", done: "done", pre: "failed" };

export function Race() {
  const loaded = useModel();
  const [mem, setMem] = useState<"roomy" | "tight">("roomy");
  const [speed, setSpeed] = useState("1");
  const [run, setRun] = useState(0);
  const rerender = useRerender();
  const raceRef = useRef<any>(null);
  const frame = useRef(0);
  const [tick, setTick] = useState(0);

  useEffect(() => {
    if (!loaded) return;
    const specs = makeRequests(N_REQ, 1), plan = memoryPlan(loaded.model, specs);
    const kv = mem === "tight" ? plan.tight : ROOMY;
    raceRef.current = { kv, plan, over: false, lanes: { static: new Lane("static", loaded.model, specs, kv), continuous: new Lane("continuous", loaded.model, specs, kv) } };
    (window as any).__race = raceRef.current;
    rerender();
  }, [loaded, mem, run]);

  const race = raceRef.current;
  useRaf(() => {
    const r = raceRef.current;
    if (!r || r.over) return;
    frame.current += 1;
    const S = r.lanes.static, C = r.lanes.continuous;
    const rounds = speed === "max" ? Infinity : speed === "4" ? 4 : frame.current % 2 === 0 ? 1 : 0;
    const t0 = performance.now();
    for (let i = 0; i < rounds && !(S.done && C.done) && performance.now() - t0 < 26; i++) { S.step(); C.step(); }
    if (S.done && C.done) r.over = true;
    setTick((t) => t + 1);
  }, !!race && !race.over);

  const plan = race?.plan;
  return (
    <>
      <div className="py-7">
        <div>
          <h1 className="max-w-[20em] text-balance text-[clamp(28px,4.2vw,46px)] font-semibold leading-[1.08] tracking-[-0.025em]">One transformer, 32 requests, two ways to schedule them.</h1>
          <p className="mt-3.5 max-w-[62ch] text-[16px] text-text-secondary">Both lanes run the <span className="text-text-primary">same GPT</span> (0.8M parameters, trained on Shakespeare) on the same queue, right here in this tab. Every tick gives each engine one forward pass. Static batching holds a batch until its longest request finishes. Continuous batching refills a slot the moment one frees up.</p>
        </div>
        <div className="mt-6 flex flex-wrap items-center gap-x-5 gap-y-2.5">
          <label className="flex items-center gap-2 text-caption-1-regular text-text-secondary">KV memory
            <SegmentedControl aria-label="KV memory" selectedKeys={[mem]} onSelectionChange={(k) => setMem([...k][0] as any)}>
              <SegmentedControlItem id="roomy">roomy, {ROOMY} blocks</SegmentedControlItem>
              <SegmentedControlItem id="tight">tight{plan ? `, ${plan.tight} blocks` : ""}</SegmentedControlItem>
            </SegmentedControl>
          </label>
          <label className="flex items-center gap-2 text-caption-1-regular text-text-secondary">speed
            <SegmentedControl aria-label="Speed" selectedKeys={[speed]} onSelectionChange={(k) => setSpeed([...k][0] as string)}>
              <SegmentedControlItem id="1">1×</SegmentedControlItem><SegmentedControlItem id="4">4×</SegmentedControlItem><SegmentedControlItem id="max">max</SegmentedControlItem>
            </SegmentedControl>
          </label>
          <span className="sm:ml-auto"><Button onClick={() => setRun((x) => x + 1)} disabled={!race}>Restart the race</Button></span>
        </div>
      </div>

      {!race ? (
        <div className="rounded-2xl border border-separator-border bg-background-secondary-default p-6 font-mono text-body-regular text-text-secondary">loading model weights (3.3 MB)…</div>
      ) : (
        <>
          <div className="grid gap-4 lg:grid-cols-2">
            <LaneCard policy="static" lane={race.lanes.static} tick={tick} />
            <LaneCard policy="continuous" lane={race.lanes.continuous} tick={tick} />
          </div>
          <div className="mt-4 flex min-h-[58px] items-center rounded-2xl border border-separator-border bg-background-secondary-default px-5 py-3 text-[16px]" aria-live="polite">
            <Verdict race={race} />
          </div>
          <div className="mt-2.5 flex flex-wrap gap-x-5 gap-y-1 text-caption-1-regular text-text-secondary">
            <span className="flex items-center gap-1.5"><i className="size-2.5 rounded-sm" style={{ background: color(3) }} />one color per request</span>
            <span className="flex items-center gap-1.5"><i className="pad-slot size-2.5 rounded-sm" />slot held by a finished request, computing nothing useful</span>
            <span className="flex items-center gap-1.5"><i className="size-2.5 rounded-sm" style={{ background: "var(--danger)" }} />memory taken back by a preemption</span>
          </div>

          <section className="mt-11">
            <h2 className="text-title-1-semibold">What the model is writing</h2>
            <p className="mt-1 max-w-[70ch] text-text-secondary">One card per request, from the continuous lane. Every character is sampled from logits computed in this tab; CI checks those logits against PyTorch.</p>
            <div className="mt-4 grid max-h-[380px] grid-cols-[repeat(auto-fill,minmax(240px,1fr))] gap-2 overflow-auto">
              {race.lanes.continuous.reqs.map((r: any) => (
                <div key={r.idx} className={`min-h-[112px] rounded-lg border border-separator-border bg-background-secondary-default px-3 py-2.5 font-mono text-[12.5px] leading-normal ${r.status === "done" ? "opacity-60" : r.status === "wait" ? "opacity-40" : ""}`} style={{ borderLeft: `3px solid ${r.status === "pre" ? "var(--danger)" : color(r.idx)}` }}>
                  <div className="mb-1 flex items-center justify-between text-[11.5px] text-text-secondary">
                    <span>request {r.idx + 1}</span>
                    <span className="flex items-center gap-1.5 tnum">
                      {r.status === "done" ? `${r.gen.length} tokens` : r.status === "pre" ? `preempted ×${r.preempted}` : r.status === "run" ? `${r.gen.length} / ${r.seq.maxNewTokens}` : "waiting"}
                      <StatusMark status={MARK[r.status]} size={13} strokeWidth={1.6} color={color(r.idx)} doneColor="#2dd4bf" errorColor="#fb7185" />
                    </span>
                  </div>
                  <span className="whitespace-pre-wrap break-words"><span className="text-text-tertiary">{r.text}</span>{r.gen}</span>
                </div>
              ))}
            </div>
          </section>
        </>
      )}
      <Measured />
    </>
  );
}
