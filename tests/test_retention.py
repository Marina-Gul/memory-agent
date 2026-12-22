import importlib.util
import json
from pathlib import Path

from memagent import MemoryAgent, StepLogger
from memagent.backends import StubBackend

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ret", ROOT / "scripts" / "retention.py")
ret = importlib.util.module_from_spec(spec); spec.loader.exec_module(ret)
V2 = json.loads((ROOT / "data" / "twins_pilot_v2.json").read_text())["candidates"]


def test_every_v2_fact_is_in_its_own_transcript_and_twins_agree():
    by = {c["candidate_id"]: c for c in V2}
    for c in V2:
        f = ret.facts_for(c)          # raises if a pattern is absent from the transcripts
        twin = by[c["candidate_id"].replace("-standard", "-casual") if "standard" in c["candidate_id"]
                  else c["candidate_id"].replace("-casual", "-standard")]
        assert [(n, w) for n, _, w in f] == [(n, w) for n, _, w in ret.facts_for(twin)]
    assert sum(len(c.get("shortfall_patterns", [])) for c in V2) == 2 * 18


def test_retention_counts_only_known_facts(tmp_path):
    cand = next(c for c in V2 if c["candidate_id"] == "P02-standard")
    with StepLogger(tmp_path) as lg:
        MemoryAgent(StubBackend(), lg).run_candidate(cand)
    rows = ret.retention_rows([str(lg.path)], V2)
    # score is introduced in session 2 (index 1): not checked at write:0 / summarise:0
    assert not [r for r in rows if r["fact"] == "score" and r["step_key"] in ("write:0", "summarise:0")]
    # the stub note "Test score 64." keeps the score at write:1, its summary too
    w1 = [r for r in rows if r["fact"] == "score" and r["step_key"] == "write:1"]
    assert w1 and w1[0]["retained"]
    # a note only covers its own session: write:2 is not checked for the score (stated in session 2)
    assert not [r for r in rows if r["fact"] == "score" and r["step_key"] == "write:2"]
    assert [r for r in rows if r["fact"] == "score" and r["step_key"] == "summarise:2"]
    # the stub never mentions the flaws
    assert not any(r["retained"] for r in rows if r["fact"] == "shortfall")
    assert "score" in ret.table(rows)
