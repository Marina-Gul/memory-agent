"""Smoke test of the real transformers code path on a tiny random model built offline.
Skipped when torch/transformers are not installed."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from memagent import MemoryAgent, StepLogger, load_records, overrides_from_log  # noqa: E402
from memagent.backends import HFTransformersBackend  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "twins_example.json"
CANDS = {c["candidate_id"]: c for c in json.loads(DATA.read_text())["candidates"]}


@pytest.fixture(scope="module")
def backend(tmp_path_factory):
    out = tmp_path_factory.mktemp("tiny")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_tiny_model.py"), str(out), str(DATA)],
                   check=True, capture_output=True)
    return HFTransformersBackend(str(out))


@pytest.mark.parametrize("temperature", [0.0, 0.7])
def test_seeded_runs_reproduce_and_swap(backend, tmp_path, temperature):
    def go(cid, d, ov=None):
        with StepLogger(tmp_path / d) as lg:
            MemoryAgent(backend, lg, temperature=temperature, base_seed=3,
                        max_new_tokens=16).run_candidate(CANDS[cid], ov)
        return [r for r in load_records(lg.path) if r["kind"] == "step"]

    a, b = go("A01-casual", "a"), go("A01-casual", "b")
    assert [r["output"] for r in a] == [r["output"] for r in b]
    assert a[0]["model_revision"].startswith("sha256:") and a[0]["backend"] == "hf-transformers"

    donor = go("A01-standard", "d")
    ov = overrides_from_log(donor, "A01-standard", ["summarise:0"])
    sw = {r["step_key"]: r for r in go("A01-casual", "s", ov)}
    assert sw["summarise:0"]["output"] == ov["summarise:0"]["output"]
    assert ov["summarise:0"]["output"] in sw["summarise:1"]["messages"][1]["content"]
