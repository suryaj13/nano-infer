import type { ReactNode } from "react";
import { Slider } from "@/components/base/slider/slider";

/** A labelled slider row: name on the left, live value on the right, optional hint underneath. */
export function Field({ label, value, display, onChange, min, max, step = 1, hint }: {
  label: string; value: number; display?: ReactNode; onChange: (v: number) => void; min: number; max: number; step?: number; hint?: ReactNode;
}) {
  return (
    <div>
      <div className="mb-1 flex justify-between text-body-regular">
        <span>{label}</span>
        <span className="tnum font-mono text-accent-400">{display ?? value}</span>
      </div>
      <Slider aria-label={label} thumbLabel={label} value={value} onChange={onChange} minValue={min} maxValue={max} step={step} showTooltip={false} />
      {hint && <div className="mt-1 text-caption-1-regular text-text-secondary">{hint}</div>}
    </div>
  );
}

export function Tile({ k, v, s }: { k: string; v: ReactNode; s?: ReactNode }) {
  return (
    <div className="rounded-xl border border-separator-border bg-background-secondary-default px-3.5 py-2.5">
      <div className="text-caption-1-regular text-text-secondary">{k}</div>
      <div className="tnum font-mono text-[22px] font-medium leading-tight">{v}</div>
      {s != null && <div className="tnum font-mono text-caption-1-regular text-text-secondary">{s}</div>}
    </div>
  );
}

export function Panel({ title, children, className = "" }: { title?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <section className={`rounded-2xl border border-separator-border bg-background-secondary-default p-4 sm:p-5 ${className}`}>
      {title && <h2 className="mb-3 text-headline-semibold">{title}</h2>}
      {children}
    </section>
  );
}
