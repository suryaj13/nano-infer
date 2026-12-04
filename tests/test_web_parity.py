"""The browser simulator (docs/engine.js) must match the Python engine exactly."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from nanoinfer.simulate import run_continuous, run_static, workload

DOCS = Path(__file__).resolve().parents[1] / "docs"


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_js_port_matches_python():
    reqs = workload(500, 0)
    assert json.loads((DOCS / "readme_workload.json").read_text()) == [list(r) for r in reqs]
    out = json.loads(subprocess.run(["node", str(DOCS / "parity.js")], capture_output=True,
                                    text=True, check=True).stdout)
    squeezed = run_continuous(reqs, 32, 400)
    assert out == {
        "static": run_static(reqs, 32).steps,
        "continuous": run_continuous(reqs, 32, 2048).steps,
        "squeezed": squeezed.steps,
        "squeezed_preemptions": squeezed.preemptions,
    }


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_browser_model_matches_pytorch():
    torch = pytest.importorskip("torch")
    from nanoinfer.model import load
    from nanoinfer.model_runner import generate_naive

    root = DOCS.parent
    model, tok, _ = load(str(root / "models" / "tiny-shakespeare.pt"))
    prompt = "ROMEO:\nWhat light"
    out = json.loads(subprocess.run(["node", str(DOCS / "model_parity.js"), str(DOCS / "model"), prompt, "60"],
                                    capture_output=True, text=True, check=True).stdout)
    ids = tok.encode(prompt)
    with torch.no_grad():
        ref = model(torch.tensor([ids]))[0][0, -1]
    assert (torch.tensor(out["logits"]) - ref).abs().max().item() < 1e-4
    assert out["greedy"] == generate_naive(model, ids, 60)
