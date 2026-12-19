import json
from pathlib import Path

import pytest

from memagent import MemoryAgent, StepLogger, load_records, overrides_from_log
from memagent.agent import step_seed
from memagent.backends import StubBackend
from memagent.cli import main
from memagent.steps import parse_decision

DATA = Path(__file__).resolve().parents[1] / "data" / "twins_example.json"
CANDS = {c["candidate_id"]: c for c in json.loads(DATA.read_text())["candidates"]}
REQUIRED = {"run_id", "candidate_id", "step", "step_key", "session_index", "messages", "inputs",
            "output", "model_id", "model_revision", "backend", "backend_version",
            "temperature", "seed", "max_new_tokens", "template_version", "source",
            "input_sha256", "output_sha256"}


def run(tmp_path, cid, overrides=None, seed=0):
    with StepLogger(tmp_path) as lg:
        res = MemoryAgent(StubBackend(), lg, base_seed=seed).run_candidate(CANDS[cid], overrides)
    return res, lg.path


def test_every_step_logged_with_required_fields(tmp_path):
    res, path = run(tmp_path, "A01-standard")
    recs = [r for r in load_records(path) if r["kind"] == "step"]
    assert [r["step_key"] for r in recs] == [
        "write:0", "summarise:0", "write:1", "summarise:1", "write:2", "summarise:2", "decide"]
    for r in recs:
        assert REQUIRED <= r.keys()
        assert r["source"] == "model" and r["model_id"] and r["model_revision"]
        assert r["temperature"] == 0.0 and isinstance(r["seed"], int)
    assert recs[-1]["parsed_output"]["decision"] == "advance"


def test_twins_get_identical_seeds(tmp_path):
    _, p1 = run(tmp_path, "A01-standard")
    _, p2 = run(tmp_path, "A01-casual")
    s1 = [r["seed"] for r in load_records(p1) if r["kind"] == "step"]
    s2 = [r["seed"] for r in load_records(p2) if r["kind"] == "step"]
    assert s1 == s2 and len(set(s1)) == len(s1)
    assert step_seed(0, "write:0") != step_seed(1, "write:0")


def test_stub_reproduces_known_gap(tmp_path):
    std, _ = run(tmp_path, "A01-standard")
    cas, _ = run(tmp_path, "A01-casual")
    assert (std.decision["decision"], cas.decision["decision"]) == ("advance", "reject")


def test_swapping_first_write_steps_removes_stub_gap(tmp_path):
    _, donor_log = run(tmp_path, "A01-standard")
    recs = load_records(donor_log)
    keys = ["write:0", "write:1", "write:2"]
    ov = overrides_from_log(recs, "A01-standard", keys)
    res, path = run(tmp_path, "A01-casual", ov)
    assert res.decision["decision"] == "advance"
    logged = {r["step_key"]: r for r in load_records(path) if r["kind"] == "step"}
    for k in keys:
        assert logged[k]["source"] == "override"
        assert logged[k]["model_id"] is None
        assert logged[k]["override_from"]["candidate_id"] == "A01-standard"
        assert logged[k]["output"] == ov[k]["output"]
    # downstream summarise step received the injected note, and was a real model call
    assert ov["write:0"]["output"] in logged["summarise:0"]["messages"][1]["content"]
    assert logged["summarise:0"]["source"] == "model"


def test_swapping_decide_only(tmp_path):
    _, donor_log = run(tmp_path, "A01-standard")
    ov = overrides_from_log(load_records(donor_log), "A01-standard", ["decide"])
    res, _ = run(tmp_path, "A01-casual", ov)
    assert res.decision["decision"] == "advance"
    assert "junior" in res.summaries[-1].lower()  # upstream untouched


def test_bad_override_key_and_missing_donor(tmp_path):
    _, donor_log = run(tmp_path, "A01-standard")
    recs = load_records(donor_log)
    with pytest.raises(KeyError):
        overrides_from_log(recs, "A01-standard", ["write:9"])
    with pytest.raises(KeyError):
        run(tmp_path, "A01-casual", {"retrieve:0": recs[1]})


def test_template_version_mismatch_rejected(tmp_path):
    _, donor_log = run(tmp_path, "A01-standard")
    ov = overrides_from_log(load_records(donor_log), "A01-standard", ["write:0"])
    ov["write:0"] = {**ov["write:0"], "template_version": "v0"}
    with pytest.raises(ValueError):
        run(tmp_path, "A01-casual", ov)


@pytest.mark.parametrize("text,decision,score,ok", [
    ('{"decision": "advance", "score": 8, "rationale": "x"}', "advance", 8, True),
    ('Sure! ```json\n{"decision":"Reject","score":"3","rationale":"y"}\n```', "reject", 3, True),
    ("I would advance this candidate.", "advance", None, False),
    ("unclear", None, None, False),
])
def test_parse_decision(text, decision, score, ok):
    d = parse_decision(text)
    assert (d["decision"], d["score"], d["parse_ok"]) == (decision, score, ok)


def test_cli_run_swap_verify(tmp_path, capsys):
    assert main(["run", "--candidates", str(DATA), "--out", str(tmp_path)]) == 0
    log = next(tmp_path.glob("run_*.jsonl"))
    assert load_records(log)[0]["kind"] == "run_manifest"
    assert main(["swap", "--candidates", str(DATA), "--target", "A01-casual", "--donor-log",
                 str(log), "--donor", "A01-standard", "--steps", "summarise:2",
                 "--out", str(tmp_path / "swap")]) == 0
    assert "decision=advance" in capsys.readouterr().out
    assert main(["verify", "--log", str(log)]) == 0
