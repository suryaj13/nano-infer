import { PillTab, PillTabList } from "@/components/base/tabs/pill-tab";
import { useHashRoute } from "@/site/hooks";
import { Playground } from "@/views/Playground";
import { Race } from "@/views/Race";
import { Simulator } from "@/views/Simulator";

const PAGES = [
  { id: "race", label: "Race" },
  { id: "playground", label: "Playground" },
  { id: "simulator", label: "500-request simulator" },
];

export function App() {
  const [route, go] = useHashRoute("race");
  const page = PAGES.some((p) => p.id === route) ? route : "race";
  return (
    <div className="min-h-screen bg-background-full text-text-primary">
      <nav className="flex flex-wrap items-center gap-x-5 gap-y-2 border-b border-separator-border px-4 py-3 sm:px-7">
        <a href="#race" className="flex items-center gap-2.5 font-mono text-[17px] font-medium tracking-tight">
          <span className="grid grid-cols-3 gap-0.5" aria-hidden>
            {[1, 1, 2, 1, 2, 0].map((k, i) => <i key={i} className="size-[5px] rounded-[1px]" style={{ background: k === 1 ? "var(--lane-cont)" : k === 2 ? "var(--lane-stat)" : "var(--kv-free)" }} />)}
          </span>
          nano-infer
        </a>
        <PillTabList aria-label="Pages">
          {PAGES.map((p) => <PillTab key={p.id} variant="gray" isSelected={page === p.id} onSelect={() => go(p.id)}>{p.label}</PillTab>)}
        </PillTabList>
        <div className="ml-auto flex gap-4 text-body-regular">
          <a className="text-text-secondary hover:text-text-primary" href="https://github.com/suryaj13/nano-infer#how-it-works">How it works</a>
          <a className="text-text-secondary hover:text-text-primary" href="https://github.com/suryaj13/nano-infer">GitHub</a>
        </div>
      </nav>
      <main className="mx-auto max-w-[1280px] px-4 pb-10 sm:px-7">
        {page === "race" && <Race />}
        {page === "playground" && <Playground />}
        {page === "simulator" && <Simulator />}
      </main>
      <footer className="flex flex-wrap gap-x-6 gap-y-1.5 border-t border-separator-border px-4 py-5 text-body-regular text-text-secondary sm:px-7">
        <span className="mr-auto">Built by <a className="text-text-primary underline-offset-2 hover:underline" href="https://github.com/suryaj13">Surya Jagarlamudi</a>. Engine in Python and PyTorch; this page runs a JavaScript port that CI checks against it.</span>
        <a className="hover:text-text-primary" href="https://suryaj13.github.io/rag-eval-engine/">rag-eval-engine</a>
        <a className="hover:text-text-primary" href="https://suryaj13.github.io/max-exploit/">max-exploit</a>
        <a className="hover:text-text-primary" href="https://suryaj13.github.io/nano-solver/">nano-solver</a>
      </footer>
    </div>
  );
}
