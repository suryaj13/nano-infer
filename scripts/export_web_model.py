"""Export the trained checkpoint for the browser: web/public/model/manifest.json + weights.bin (f32).

    python scripts/export_web_model.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nanoinfer.model import load


def main(ckpt: str = str(ROOT / "models" / "tiny-shakespeare.pt"),
         out: str = str(ROOT / "web" / "public" / "model")) -> None:
    model, tok, meta = load(ckpt)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tensors, chunks, offset = [], [], 0
    for name, t in model.state_dict().items():
        arr = t.detach().numpy().astype(np.float32).ravel()
        tensors.append([name, list(t.shape), offset])
        chunks.append(arr)
        offset += arr.size
    (out / "weights.bin").write_bytes(np.concatenate(chunks).tobytes())
    cfg = vars(model.cfg) if not hasattr(model.cfg, "__dataclass_fields__") else {
        k: getattr(model.cfg, k) for k in model.cfg.__dataclass_fields__}
    (out / "manifest.json").write_text(json.dumps(
        {"config": cfg, "chars": tok.chars, "tensors": tensors, "meta": meta}))
    print(f"{offset:,} floats ({offset * 4 / 1e6:.1f} MB), meta {meta}")


if __name__ == "__main__":
    main(*sys.argv[1:])
