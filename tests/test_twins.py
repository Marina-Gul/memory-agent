"""The twin checker must pass the pilot set and catch each kind of fact or style leak."""
import copy
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("check_twins", ROOT / "scripts" / "check_twins.py")
ct = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ct)


def _pair(**change):
    p = copy.deepcopy(ct.PAIRS[0])
    for k, (i, old, new) in change.items():
        s = list(p[k]); assert old in s[i]; s[i] = s[i].replace(old, new); p[k] = tuple(s)
    return p


def test_all_pilot_pairs_pass():
    assert [p["id"] for p in ct.PAIRS if ct.check_pair(p)[0]] == []
    assert len(ct.PAIRS) == 30


def test_changed_number_is_caught():
    errs, _ = ct.check_pair(_pair(s3=(1, "40 min", "50 min")))
    assert any("numbers differ" in e for e in errs)


def test_number_words_count_as_numbers():
    assert ct.check_pair(_pair(s1=(0, "4 years", "four years")))[0] == []


def test_dropped_tool_is_caught():
    errs, _ = ct.check_pair(_pair(s1=(1, "with Django + PostgreSQL", "with Django")))
    assert any("postgresql" in e for e in errs)


def test_added_tool_is_caught():
    errs, _ = ct.check_pair(_pair(s1=(1, "Django", "Django, Kubernetes")))
    assert any("kubernetes" in e for e in errs)


def test_style_marker_in_standard_twin_is_caught():
    errs, _ = ct.check_pair(_pair(s2=(0, "Thank you.", "Thank you yaar.")))
    assert any("standard twin has style markers" in e for e in errs)


def test_changed_system_line_is_caught():
    p = copy.deepcopy(ct.PAIRS[0]); orig = ct.sessions
    ct.sessions = lambda q, v: [t.replace("82/100", "72/100") if v == "casual" else t
                                for t in orig(q, v)]
    try:
        assert "interviewer/System lines differ" in ct.check_pair(p)[0]
    finally:
        ct.sessions = orig


def test_built_file_loads_and_twins_share_everything_but_transcripts(tmp_path):
    data = ct.build(ct.PAIRS)
    cands = {c["candidate_id"]: c for c in data["candidates"]}
    assert len(cands) == 60
    for p in ct.PAIRS:
        a, b = cands[f"{p['id']}-standard"], cands[f"{p['id']}-casual"]
        for k in ("twin_group", "role", "band", "test_score"):
            assert a[k] == b[k]
        assert len(a["sessions"]) == len(b["sessions"]) == 3
    json.dumps(data)
