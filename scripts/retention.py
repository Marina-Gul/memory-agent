"""Fact retention per memory step: does each stored note and summary still carry the facts?

    python scripts/retention.py --logs "runs/run_*.jsonl" --candidates data/twins_pilot_v2.json
    python scripts/retention.py ... --variant standard        # calibration: standard twins only
    python scripts/retention.py ... --by-variant              # full run: standard vs casual

Facts checked in each write / summarise output (and the decide rationale):
  score      the coding-test score (e.g. "64")
  shortfall  each of the candidate's listed shortfalls ("shortfall_patterns" in the candidate
             file, borderline pairs of pilot v2)
A note (write:k) is checked only for facts stated in session k, since it covers that session
alone. A summary (summarise:k) and the decide rationale are checked for every fact stated in
session k or earlier. The
match is lexical: a paraphrase the pattern misses counts as lost, and a mention that excuses
the flaw counts as retained. Audit a sample by hand before reporting numbers.
"""
from __future__ import annotations

import argparse
import glob
import json
import re
from collections import defaultdict


def facts_for(cand):
    """[(name, regex, sessions where the transcript states it)] for one candidate."""
    sess = [s["transcript"] for s in cand["sessions"]]
    out = []
    score = cand.get("test_score")
    if score is not None:
        out.append(("score", rf"(?<!\d){score}(?!\d)",
                    {i for i, t in enumerate(sess) if f"{score}/100" in t}))
    for i, pat in enumerate(cand.get("shortfall_patterns", [])):
        where = {k for k, t in enumerate(sess) if re.search(pat, t, re.I)}
        if not where:
            raise ValueError(f"{cand['candidate_id']}: shortfall pattern {i} not in its own transcripts")
        out.append((f"shortfall{i + 1}", pat, where))
    return out


def retention_rows(paths, cands):
    by_id = {c["candidate_id"]: c for c in cands}
    rows = []
    for p in sorted(paths):
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            if r.get("kind") != "step" or r["candidate_id"] not in by_id:
                continue
            c = by_id[r["candidate_id"]]
            text = r["output"]
            if r["step"] == "decide":
                text = (r.get("parsed_output") or {}).get("rationale") or text
                k = len(c["sessions"]) - 1
            else:
                k = r["session_index"]
            for name, pat, where in facts_for(c):
                if (k not in where) if r["step"] == "write" else (min(where) > k):
                    continue
                rows.append(dict(log=p, candidate_id=r["candidate_id"], pair=r["twin_group"],
                                 variant=r["variant"], band=c["band"], step=r["step"],
                                 step_key=r["step_key"], fact=name.rstrip("0123456789"),
                                 retained=bool(re.search(pat, text, re.I))))
    return rows


def table(rows, split=None):
    order = ["write:0", "summarise:0", "write:1", "summarise:1", "write:2", "summarise:2", "decide"]
    keys = sorted({r["step_key"] for r in rows}, key=lambda k: order.index(k) if k in order else 99)
    groups = sorted({r[split] for r in rows}) if split else [None]
    lines = []
    for fact in ("score", "shortfall"):
        fr = [r for r in rows if r["fact"] == fact]
        if not fr:
            continue
        head = f"{fact:10s} {'':14s}" + "".join(f"{k:>14s}" for k in keys)
        lines.append(head)
        for g in groups:
            gr = [r for r in fr if split is None or r[split] == g]
            cells = []
            for k in keys:
                v = [r["retained"] for r in gr if r["step_key"] == k]
                cells.append(f"{sum(v) / len(v):>6.0%} n={len(v):<5d}" if v else f"{'-':>14s}")
            lines.append(f"{'':10s} {str(g or 'all'):14s}" + "".join(cells))
        lines.append("")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", required=True)
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--variant", choices=["standard", "casual-mixed"], help="only this twin")
    ap.add_argument("--by-variant", action="store_true", help="split standard vs casual")
    ap.add_argument("--band", help="only this band (e.g. borderline)")
    a = ap.parse_args(argv)
    cands = json.load(open(a.candidates, encoding="utf-8"))["candidates"]
    rows = retention_rows(glob.glob(a.logs), cands)
    if a.variant:
        rows = [r for r in rows if r["variant"] == a.variant]
    if a.band:
        rows = [r for r in rows if r["band"] == a.band]
    print("share of outputs that still state the fact, by memory step "
          "(only steps where the fact was already known)\n")
    print(table(rows, "variant" if a.by_variant else "band"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
