"""Regenerate every figure in assets/ from real simulator runs.

    pip install -e ".[viz]"
    python scripts/make_figures.py

Nothing here is hand-drawn data: each chart replays the same workload and the same
Scheduler / BlockManager the tests cover, and records what happens on every forward pass.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.colors import ListedColormap

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nanoinfer.block_manager import BlockManager
from nanoinfer.scheduler import Scheduler
from nanoinfer.sequence import Sequence
from nanoinfer.simulate import workload

ASSETS = ROOT / "assets"
BG, PANEL, GRID, FG, MUTED = "#0d1117", "#161b22", "#30363d", "#e6edf3", "#8b949e"
GREEN, ORANGE, RED, BLUE = "#3fb950", "#f0883e", "#f85149", "#58a6ff"
MAX_SEQS, REQUESTS = 32, 500

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": PANEL, "savefig.facecolor": BG,
    "axes.edgecolor": GRID, "axes.labelcolor": FG, "text.color": FG,
    "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": GRID,
    "font.family": ["Inter", "DejaVu Sans"], "font.size": 12,
    "axes.spines.top": False, "axes.spines.right": False,
})


@dataclass
class Trace:
    active: list[int] = field(default_factory=list)      # sequences decoding this pass
    util: list[float] = field(default_factory=list)      # KV cache utilization
    preempt_steps: list[int] = field(default_factory=list)
    owners: list[list[int]] = field(default_factory=list)  # block -> owner slot (for the gif)


def trace_static(reqs: list[tuple[int, int]]) -> Trace:
    tr = Trace()
    for i in range(0, len(reqs), MAX_SEQS):
        group = reqs[i: i + MAX_SEQS]
        tr.active.append(0)  # prefill pass
        for t in range(1, max(o for _, o in group)):
            tr.active.append(sum(o > t for _, o in group))
    return tr


def trace_continuous(reqs: list[tuple[int, int]], num_blocks: int,
                     record_owners: bool = False) -> Trace:
    bm = BlockManager(num_blocks, 16)
    sched = Scheduler(bm, max_num_seqs=MAX_SEQS, max_prefill_tokens=8192)
    for p, o in reqs:
        sched.add(Sequence(prompt=[0] * p, max_new_tokens=o))
    tr, step = Trace(), 0
    while sched.has_work:
        batch = sched.schedule()
        tr.active.append(len(batch.decode))
        if batch.preempted:
            tr.preempt_steps.append(step)
        sched.update(batch, [1] * len(batch.seqs))
        tr.util.append(bm.utilization())
        if record_owners:
            owner = [-1] * num_blocks
            for sid, blocks in bm.tables.items():
                for b in blocks:
                    owner[b] = sid
            tr.owners.append(owner)
        step += 1
    return tr


def rolling(xs: list[int], w: int = 25) -> list[float]:
    out, acc = [], 0.0
    for i, x in enumerate(xs):
        acc += x - (xs[i - w] if i >= w else 0)
        out.append(acc / min(i + 1, w))
    return out


def style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=15, fontweight="bold", pad=12)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.6)


def fig_batch_fill(static: Trace, cont: Trace) -> None:
    n = 1500
    st, ct = rolling(static.active)[:n], rolling(cont.active)[:n]
    fig, ax = plt.subplots(figsize=(12, 4.6))
    ax.fill_between(range(n), st, color=ORANGE, alpha=0.25)
    ax.plot(st, color=ORANGE, lw=1.6, label="static batching")
    ax.fill_between(range(n), ct, color=GREEN, alpha=0.25)
    ax.plot(ct, color=GREEN, lw=1.6, label="continuous batching")
    ax.axhline(MAX_SEQS, color=MUTED, ls="--", lw=1)
    ax.text(n * 0.005, MAX_SEQS + 0.6, f"batch size = {MAX_SEQS}", color=MUTED, fontsize=10)
    ax.set_xlim(0, n)
    ax.set_ylim(0, MAX_SEQS + 4)
    style(ax, "sequences decoding per forward pass",
          "forward pass (first 1,500, rolling avg of 25)", "decoding sequences")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(ASSETS / "batch_fill.png", dpi=160)
    plt.close(fig)


def fig_passes(static: Trace, cont: Trace, squeezed: Trace) -> None:
    rows = [("static batching", len(static.active), ORANGE),
            ("continuous, KV squeezed to 400 blocks", len(squeezed.active), BLUE),
            ("continuous batching", len(cont.active), GREEN)]
    ax_order = list(reversed(range(len(rows))))
    fig, ax = plt.subplots(figsize=(12, 3.8))
    for i, (name, v, c) in enumerate(rows):
        i = ax_order[i]
        ax.barh(i, v, color=c, height=0.6)
        speed = rows[0][1] / v
        tag = f"{v:,} passes" + ("" if v == rows[0][1] else f"  ·  {speed:.2f}x fewer")
        ax.text(v + 80, i, tag, va="center", fontsize=12, fontweight="bold")
    ax.set_yticks(ax_order, [r[0] for r in rows])
    ax.set_xlim(0, rows[0][1] * 1.32)
    ax.grid(axis="x", alpha=0.6)
    ax.set_axisbelow(True)
    ax.set_title(f"forward passes to finish {REQUESTS} requests (lower is better)", loc="left",
                 fontsize=15, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(ASSETS / "forward_passes.png", dpi=160)
    plt.close(fig)


def fig_kv_pressure(squeezed: Trace) -> None:
    fig, ax = plt.subplots(figsize=(12, 4.2))
    util = [u * 100 for u in squeezed.util]
    ax.plot(util, color=BLUE, lw=1.2)
    ax.fill_between(range(len(util)), util, color=BLUE, alpha=0.2)
    for s in squeezed.preempt_steps:
        ax.axvline(s, color=RED, alpha=0.35, lw=0.8)
    ax.plot([], [], color=RED, lw=2, label=f"preemption ({len(squeezed.preempt_steps)} passes)")
    ax.set_ylim(0, 105)
    ax.set_xlim(0, len(util))
    style(ax, "KV cache under memory pressure (400 blocks): fills up, preempts, recovers",
          "forward pass", "KV blocks in use (%)")
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(ASSETS / "kv_pressure.png", dpi=160)
    plt.close(fig)


def gif_blocks(trace: Trace, num_blocks: int) -> None:
    side = int(num_blocks ** 0.5)
    rng = __import__("random").Random(7)
    palette = [BG] + [c for c in plt.get_cmap("turbo")(
        [rng.random() * 0.8 + 0.1 for _ in range(64)])]
    cmap = ListedColormap(palette)

    def frame_grid(owner: list[int]):
        return [[0 if owner[r * side + c] < 0 else 1 + owner[r * side + c] % 64
                 for c in range(side)] for r in range(side)]

    frames = list(range(0, min(len(trace.owners), 900), 6))
    fig, ax = plt.subplots(figsize=(6, 6.6))
    fig.subplots_adjust(left=0.03, right=0.97, bottom=0.03, top=0.86)
    im = ax.imshow(frame_grid(trace.owners[0]), cmap=cmap, vmin=0, vmax=64)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    fig.text(0.03, 0.95, "paged KV cache, live", fontsize=17, fontweight="bold")
    sub = fig.text(0.03, 0.905, "", fontsize=11, color=MUTED, family="DejaVu Sans Mono")

    def update(i):
        step = frames[i]
        im.set_data(frame_grid(trace.owners[step]))
        sub.set_text(f"pass {step:4d} · {trace.util[step]:4.0%} of {num_blocks} blocks used"
                     " · 1 color = 1 sequence")
        return im, sub

    anim = animation.FuncAnimation(fig, update, frames=len(frames), blit=False)
    anim.save(ASSETS / "kv_cache.gif", writer=animation.PillowWriter(fps=15), dpi=90)
    plt.close(fig)


def fig_serving() -> dict:
    import json

    sv = json.loads((ASSETS / "serving.json").read_text())
    rows = sv["rows"]
    colors = [MUTED, ORANGE, GREEN]
    fig, ax = plt.subplots(figsize=(12, 3.9))
    for i, (r, c) in enumerate(zip(rows, colors, strict=True)):
        y = len(rows) - 1 - i
        ax.barh(y, r["tok_per_s"], color=c, height=0.6)
        ax.text(r["tok_per_s"] + 40, y, f"{r['tok_per_s']:,.0f} tok/s  ·  {r['forward_passes']:,} passes",
                va="center", fontsize=12, fontweight="bold")
    ax.set_yticks(range(len(rows))[::-1], [r["policy"] for r in rows])
    ax.set_xlim(0, rows[-1]["tok_per_s"] * 1.45)
    ax.grid(axis="x", alpha=0.6)
    ax.set_axisbelow(True)
    m = sv["model"]
    ax.set_title(f"real model serving: {sv['requests']} requests, {rows[0]['tokens']:,} tokens, same outputs from all three",
                 loc="left", fontsize=15, fontweight="bold", pad=12)
    fig.text(0.01, 0.02, f"{m['params'] / 1e6:.2f}M-param GPT trained on TinyShakespeare (val loss {m['val_loss']}) · "
             f"batch {sv['batch']} · median of {sv['repeats']} runs · {sv['hardware']}",
             fontsize=9.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(ASSETS / "serving.png", dpi=160)
    plt.close(fig)
    return sv


def banner(static: Trace, cont: Trace, out: str, size: tuple[float, float], sv: dict) -> None:
    fig = plt.figure(figsize=size)
    ratio = sv["speedup_vs_static"]
    fig.text(0.05, 0.72, "nano-infer", fontsize=54, fontweight="bold")
    fig.text(0.05, 0.56, "an LLM inference engine, built from scratch", fontsize=20,
             color=MUTED)
    fig.text(0.05, 0.40, "serves a real GPT · paged KV cache · continuous batching",
             fontsize=14, color=BLUE, family="DejaVu Sans Mono")
    fig.text(0.05, 0.13, f"{ratio:.2f}x", fontsize=46, fontweight="bold", color=GREEN)
    fig.text(0.05 + 0.024 * size[0] / 12 * 7.2, 0.155, "tokens/sec vs static batching (real model)",
             fontsize=16, color=FG)
    ax = fig.add_axes([0.62, 0.30, 0.34, 0.5])
    n = 1500
    st, ct = rolling(static.active)[:n], rolling(cont.active)[:n]
    ax.plot(st, color=ORANGE, lw=1.6)
    ax.fill_between(range(n), st, color=ORANGE, alpha=0.15)
    ax.plot(ct, color=GREEN, lw=1.6)
    ax.fill_between(range(n), ct, color=GREEN, alpha=0.2)
    ax.set_ylim(0, MAX_SEQS + 2)
    ax.set_axis_off()
    fig.text(0.62, 0.22, "sequences decoding per pass", fontsize=11, color=MUTED)
    fig.text(0.62, 0.17, "— continuous", fontsize=11, color=GREEN)
    fig.text(0.74, 0.17, "— static", fontsize=11, color=ORANGE)
    fig.text(0.05, 0.03, "github.com/suryaj13/nano-infer", fontsize=11, color=MUTED,
             family="DejaVu Sans Mono")
    fig.savefig(ASSETS / out, dpi=100)
    plt.close(fig)


def main() -> None:
    ASSETS.mkdir(exist_ok=True)
    reqs = workload(REQUESTS, 0)
    static = trace_static(reqs)
    cont = trace_continuous(reqs, 2048)
    squeezed = trace_continuous(reqs, 400, record_owners=True)
    print(f"static {len(static.active)} | continuous {len(cont.active)} | "
          f"squeezed {len(squeezed.active)} passes, {len(squeezed.preempt_steps)} preempting passes")
    fig_batch_fill(static, cont)
    fig_passes(static, cont, squeezed)
    fig_kv_pressure(squeezed)
    gif_blocks(squeezed, 400)
    sv = fig_serving()
    banner(static, cont, "banner.png", (12.8, 4.0), sv)
    banner(static, cont, "social_preview.png", (12.8, 6.4), sv)
    print("wrote", sorted(p.name for p in ASSETS.iterdir()))


if __name__ == "__main__":
    main()
