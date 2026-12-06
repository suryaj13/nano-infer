import { useEffect, useState } from "react";
import CountUp from "@/bits/CountUp";

type Row = { policy: string; [k: string]: any };

function Bars({ rows, field, tones }: { rows: Row[]; field: string; tones: string[] }) {
  const max = Math.max(...rows.map((r) => r[field]));
  return (
    <div className="mt-3 space-y-2.5">
      {rows.map((r, i) => (
        <div key={r.policy} className={`grid grid-cols-[minmax(0,1fr)_5.5em] items-center gap-x-3 gap-y-1 sm:grid-cols-[13em_minmax(0,1fr)_5.5em] ${i === rows.length - 1 ? "font-medium" : ""}`}>
          <span className="text-body-regular">{r.policy}</span>
          <span className="order-3 col-span-2 h-[18px] overflow-hidden rounded sm:order-none sm:col-span-1" style={{ background: "var(--kv-free)" }}>
            <i className="block h-full rounded" style={{ width: `${(100 * r[field]) / max}%`, background: tones[i] }} />
          </span>
          <span className="tnum text-right font-mono"><CountUp to={Math.round(r[field])} separator="," duration={1.2} /></span>
        </div>
      ))}
    </div>
  );
}

/** Published wall-clock numbers from the Python engine (copies of assets/*.json, kept in sync by a test). */
export function Measured() {
  const [d, setD] = useState<{ sv: any; pc: any } | null>(null);
  useEffect(() => {
    Promise.all(["data/serving.json", "data/prefix_cache.json"].map((u) => fetch(u).then((r) => r.json()))).then(([sv, pc]) => setD({ sv, pc }));
  }, []);
  if (!d) return null;
  const { sv, pc } = d;
  return (
    <section className="mt-11">
      <h2 className="text-title-1-semibold">Measured in PyTorch</h2>
      <p className="mt-1 max-w-[70ch] text-text-secondary">The browser race counts forward passes. These are wall-clock numbers from the Python engine serving the same model.</p>
      <div className="mt-4 grid gap-4 lg:grid-cols-[minmax(0,1.25fr)_minmax(0,1fr)]">
        <div className="rounded-2xl border border-separator-border bg-background-secondary-default p-5">
          <h3 className="text-headline-semibold">Throughput, tokens per second</h3>
          <p className="text-body-regular text-text-secondary">{sv.requests} requests, batch {sv.batch}, {sv.rows[0].tokens.toLocaleString()} output tokens, median of {sv.repeats} runs</p>
          <Bars rows={sv.rows} field="tok_per_s" tones={["#525252", "var(--lane-stat)", "var(--lane-cont)"]} />
          <p className="mt-3 text-caption-1-regular text-text-secondary">{sv.speedup_vs_static}× static batching and {sv.speedup_vs_one}× one-at-a-time, with token-for-token identical outputs. {sv.hardware}.</p>
        </div>
        <div className="rounded-2xl border border-separator-border bg-background-secondary-default p-5">
          <h3 className="text-headline-semibold">Prefix caching, prefill tokens computed</h3>
          <p className="text-body-regular text-text-secondary">{pc.requests} requests sharing a {pc.system_len}-token system prompt</p>
          <Bars rows={pc.rows} field="prefill_tokens" tones={["var(--lane-stat)", "var(--lane-cont)"]} />
          <p className="mt-3 text-caption-1-regular text-text-secondary">{pc.prefill_reduction}× fewer prefill tokens at a {(100 * pc.rows[1].hit_rate).toFixed(1)}% block hit rate, same outputs. Wall-clock gain is {pc.speedup}× on a model this small, because decode dominates.</p>
        </div>
      </div>
    </section>
  );
}
