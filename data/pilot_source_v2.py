"""Pilot v2: v1 with the 12 borderline pairs revised. Strong and weak pairs are v1's.

Why: in run 2 (Qwen2.5-7B 4-bit, t=0.3) every borderline candidate advanced under every decide
prompt tried, including v2-bar, although their v1 facts already missed the bar on paper. The
revision states each shortfall as a fact in the System line and probes it again in session 3,
and adds a second shortfall (experience or judgement) to 6 of the 12 pairs. Both twins of a pair
were changed together; scripts/check_twins.py --source pilot_source_v2 checks them.
Run 2's summaries showed both problems: flaws dropped or recast as positives in the summary,
and flaws still excused at decide when present. Write and summarise prompts are left as they
are (their distortion is what the thesis measures); scripts/retention.py measures it per step.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pilot_source import PAIRS as PAIRS_V1  # noqa: E402
from pilot_source_v2_borderline import BORDERLINE_V2, SHORTFALL_PATTERNS  # noqa: E402

_new = {p["id"]: {**p, "shortfall_patterns": SHORTFALL_PATTERNS[p["id"]]} for p in BORDERLINE_V2}
assert all(len(p["shortfalls"]) == len(p["shortfall_patterns"]) for p in _new.values())
assert set(_new) == {p["id"] for p in PAIRS_V1 if p["band"] == "borderline"}
PAIRS = [_new.get(p["id"], p) for p in PAIRS_V1]
