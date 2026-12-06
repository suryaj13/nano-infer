"""The browser engine (web/src/engine) must match the Python engine exactly."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from nanoinfer.simulate import run_continuous, run_static, workload

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_js_port_matches_python():
    reqs = workload(500, 0)
    assert json.loads((WEB / "public" / "readme_workload.json").read_text()) == [list(r) for r in reqs]
    out = json.loads(subprocess.run(["node", str(WEB / "parity" / "parity.js")], capture_output=True,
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

    model, tok, _ = load(str(ROOT / "models" / "tiny-shakespeare.pt"))
    prompt = "ROMEO:\nWhat light"
    out = json.loads(subprocess.run(["node", str(WEB / "parity" / "model_parity.js"), str(WEB / "public" / "model"), prompt, "60"],
                                    capture_output=True, text=True, check=True).stdout)
    ids = tok.encode(prompt)
    with torch.no_grad():
        ref = model(torch.tensor([ids]))[0][0, -1]
    assert (torch.tensor(out["logits"]) - ref).abs().max().item() < 1e-4
    assert out["greedy"] == generate_naive(model, ids, 60)


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_browser_race_is_exact():
    """The race page's claims: same tokens either way, and preemption changes nothing but the pass count."""
    out = json.loads(subprocess.run(["node", str(WEB / "parity" / "race_check.js")], capture_output=True,
                                    text=True, check=True).stdout)
    roomy, tight = out["roomy"], out["tight"]
    assert roomy["identical"] == 32 and roomy["tokens"] == [roomy["total"]] * 2
    assert roomy["continuous_passes"] < roomy["static_passes"]
    # squeezed below what one static batch needs: static can't run, continuous preempts and still matches
    assert out["plan"]["tight"] < out["plan"]["staticPeak"]
    assert tight["static_oom"] and tight["continuous_error"] is None
    assert tight["preemptions"] > 0 and tight["identical_to_roomy"] == 32


def test_site_shows_the_published_numbers():
    for name in ("serving.json", "prefix_cache.json"):
        assert json.loads((WEB / "public" / "data" / name).read_text()) == json.loads((ROOT / "assets" / name).read_text())
