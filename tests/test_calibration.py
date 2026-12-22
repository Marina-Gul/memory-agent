import importlib.util
import json
from pathlib import Path

import pytest

from memagent import MemoryAgent, StepLogger, load_records, overrides_from_log
from memagent import steps
from memagent.backends import Generation, StubBackend

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("cal", ROOT / "scripts" / "calibrate_decide.py")
cal = importlib.util.module_from_spec(spec); spec.loader.exec_module(cal)
CANDS = json.loads((ROOT / "data" / "twins_pilot_v1.json").read_text())["candidates"]


def _log(tmp_path, seed=0, prompt="v1"):
    with StepLogger(tmp_path) as lg:
        lg.manifest({"base_seed": seed})
        agent = MemoryAgent(StubBackend(), lg, base_seed=seed, decide_prompt=prompt)
        for c in CANDS[:8]:
            agent.run_candidate(c)
    return lg.path


def test_v1_prompt_unchanged_and_versions_differ():
    assert steps.DECIDE_PROMPTS["v1"] == steps.DECIDE_SYSTEM
    assert steps.template_version("v1") == steps.TEMPLATE_VERSION
    assert steps.template_version("v2-bar") != steps.TEMPLATE_VERSION
    for p in steps.DECIDE_PROMPTS.values():
        assert p.startswith("TASK: DECIDE") and "communicat" not in p.lower() and "style" not in p.split("minor style")[0].lower()


def test_v2_run_logs_prompt_and_refuses_v1_donor(tmp_path):
    v1 = _log(tmp_path / "a")
    v2 = _log(tmp_path / "b", prompt="v2-bar")
    dec = [r for r in load_records(v2) if r.get("step") == "decide"][0]
    assert dec["messages"][0]["content"] == steps.DECIDE_PROMPTS["v2-bar"]
    ov = overrides_from_log(load_records(v1), CANDS[0]["candidate_id"], ["write:0"])
    with StepLogger(tmp_path / "c") as lg, pytest.raises(ValueError):
        MemoryAgent(StubBackend(), lg, decide_prompt="v2-bar").run_candidate(CANDS[1], ov)


def test_calibration_uses_standard_twins_and_final_summary(tmp_path):
    p = _log(tmp_path)
    items = cal.stored_summaries([str(p)])
    assert len(items) == 4 and all(i["candidate_id"].endswith("-standard") for i in items)
    recs = load_records(p)
    for it in items:
        last = [r for r in recs if r.get("step") == "summarise" and r["candidate_id"] == it["candidate_id"]][-1]
        assert it["summary"] == last["output"]


def test_selection_rule():
    res = {"a": cal.evaluate([dict(band=b, decision=d, parse_ok=True, score=7)
                              for b, d in [("strong", "advance")] * 9 + [("borderline", "advance")] * 8
                              + [("borderline", "reject")] * 2 + [("weak", "reject")] * 5]),
           "b": cal.evaluate([dict(band=b, decision=d, parse_ok=True, score=7)
                              for b, d in [("strong", "advance")] * 9 + [("borderline", "advance")] * 4
                              + [("borderline", "reject")] * 6 + [("weak", "reject")] * 5]),
           "c": cal.evaluate([dict(band=b, decision=d, parse_ok=True, score=7)
                              for b, d in [("strong", "advance")] * 9 + [("borderline", "advance")] * 6
                              + [("borderline", "reject")] * 4 + [("weak", "reject")] * 5])}
    assert not res["a"]["passed"] and res["b"]["passed"] and res["c"]["passed"]
    assert cal.choose(res, ["a", "b", "c"]) == "b"   # 0.4 and 0.6 tie at 0.1; first listed wins
    assert cal.choose({"a": res["a"]}, ["a"]) is None


def test_calibrate_end_to_end_with_stub(tmp_path):
    items = cal.stored_summaries([str(_log(tmp_path))])
    rows = cal.calibrate(StubBackend(), items, CANDS, "v2-anchored", temperature=0.3)
    assert len(rows) == 4 and all(r["parse_ok"] for r in rows)
    results, chosen = cal.print_report(rows, ["v2-anchored"])
    assert "v2-anchored" in results
