"""Train the small char-level GPT on TinyShakespeare (CPU is fine, ~20 min on 2 cores).

    pip install -e ".[gpu]"   # torch
    python scripts/train_tiny.py --steps 3000
"""

from __future__ import annotations

import argparse
import math
import sys
import time
import urllib.request
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nanoinfer.model import GPT, CharTokenizer, GPTConfig, save

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--ctx", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--out", default=str(ROOT / "models" / "tiny-shakespeare.pt"))
    ap.add_argument("--init", default=None, help="checkpoint to continue from (e.g. longer ctx)")
    ap.add_argument("--n-layer", type=int, default=4)
    ap.add_argument("--n-head", type=int, default=4)
    ap.add_argument("--n-embd", type=int, default=128)
    a = ap.parse_args()
    torch.manual_seed(0)

    data_path = ROOT / "data" / "tinyshakespeare.txt"
    data_path.parent.mkdir(exist_ok=True)
    if not data_path.exists():
        urllib.request.urlretrieve(URL, data_path)
    text = data_path.read_text()
    tok = CharTokenizer("".join(sorted(set(text))))
    ids = torch.tensor(tok.encode(text))
    n = int(0.9 * len(ids))
    train, val = ids[:n], ids[n:]

    model = GPT(GPTConfig(vocab_size=len(tok.chars), n_layer=a.n_layer, n_head=a.n_head,
                          n_embd=a.n_embd))
    prior_steps = 0
    if a.init:
        from nanoinfer.model import load
        model, _, prior = load(a.init)
        model.train()
        prior_steps = prior.get("steps", 0)
    print(f"{model.num_params() / 1e6:.2f}M params, vocab {len(tok.chars)}")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05, betas=(0.9, 0.98))

    def batch(split):
        src = train if split == "train" else val
        ix = torch.randint(len(src) - a.ctx - 1, (a.batch,))
        x = torch.stack([src[i: i + a.ctx] for i in ix])
        return x, torch.stack([src[i + 1: i + a.ctx + 1] for i in ix])

    @torch.no_grad()
    def evaluate():
        model.eval()
        out = {s: sum(model(*batch(s))[1].item() for _ in range(20)) / 20 for s in ("train", "val")}
        model.train()
        return out

    t0 = time.time()
    for step in range(a.steps + 1):
        lr = a.lr * min(1, step / 100) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / a.steps)))
        for g in opt.param_groups:
            g["lr"] = lr
        if step % 250 == 0:
            ev = evaluate()
            print(f"step {step:5d} | train {ev['train']:.3f} | val {ev['val']:.3f} | "
                  f"{time.time() - t0:6.0f}s", flush=True)
        if step == a.steps:
            break
        _, loss = model(*batch("train"))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    Path(a.out).parent.mkdir(exist_ok=True)
    save(model, tok, a.out, {"steps": prior_steps + a.steps, "ctx": a.ctx,
                             "val_loss": round(ev["val"], 4),
                             "train_loss": round(ev["train"], 4), "dataset": "tinyshakespeare"})
    print("saved", a.out)


if __name__ == "__main__":
    main()
