"""Twin gap at the final decision, with a same-candidate noise floor.

    python scripts/analyse_pilot.py --logs "logs/pilot/run_*.jsonl" --candidates data/twins_pilot_v1.json

Each log is one full run (one base seed) over the candidates. Per pair and run we take the
decide step of both twins. Score = the model's 1-10 score; advance = 1 if decision is advance.

  twin gap     = standard twin minus casual twin, same run (twins share every seed),
                 averaged over runs, then over pairs; 95% CI by bootstrap over pairs.
  null gap     = the same candidate compared with itself across two runs (standard twin in
                 run i minus standard twin in run j, likewise casual), averaged the same way,
                 with its CI. This is the size of "gap" that sampling noise alone produces.
  run-to-run   = mean absolute same-candidate difference between runs (how unstable one
                 candidate's outcome is).
A gap counts as above the noise floor only if its CI excludes 0 AND its size exceeds the
largest absolute end of the null gap's CI.
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import random
import statistics as st
from collections import defaultdict


def load_decisions(paths):
    rows, manifests = [], []
    for p in sorted(paths):
        with open(p, encoding="utf-8") as fh:
            recs = [json.loads(l) for l in fh if l.strip()]
        man = next((r for r in recs if r.get("kind") == "run_manifest"), {})
        if any(r.get("kind") == "swap_spec" for r in recs):
            continue  # swap runs are analysed separately
        manifests.append({"log": p, **{k: man.get(k) for k in (
            "model", "revision", "temperature", "base_seed")}})
        for r in recs:
            if r.get("kind") == "step" and r["step"] == "decide":
                po = r.get("parsed_output") or {}
                rows.append(dict(run=p, seed=man.get("base_seed"), cid=r["candidate_id"],
                                 pair=r["twin_group"], variant=r["variant"],
                                 score=po.get("score"), parse_ok=po.get("parse_ok"),
                                 advance=None if po.get("decision") is None
                                 else int(po["decision"] == "advance")))
    return rows, manifests


def boot_ci(values, n=5000, seed=0):
    rng = random.Random(seed)
    if len(values) < 2:
        return (float("nan"), float("nan"))
    means = sorted(st.fmean(rng.choices(values, k=len(values))) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def analyse(rows, meta, metric):
    """meta: candidate_id -> dict(band, register). Returns dict of results for one metric."""
    by = defaultdict(dict)  # (pair) -> {(run, variant): value}
    for r in rows:
        if r[metric] is not None:
            by[r["pair"]][(r["run"], "std" if r["variant"] == "standard" else "cas")] = r[metric]
    runs = sorted({r["run"] for r in rows})
    gap, noise, null = {}, {}, {}
    for pair, v in by.items():
        g = [v[(k, "std")] - v[(k, "cas")] for k in runs if (k, "std") in v and (k, "cas") in v]
        if g:
            gap[pair] = st.fmean(g)
        nz = [v[(a, t)] - v[(b, t)] for a, b in itertools.combinations(runs, 2)
              for t in ("std", "cas") if (a, t) in v and (b, t) in v]
        if nz:
            noise[pair] = st.fmean(abs(x) for x in nz)
            null[pair] = st.fmean(nz)

    def summ(d):
        vals = list(d.values())
        return dict(n_pairs=len(vals), mean=st.fmean(vals) if vals else float("nan"),
                    ci=boot_ci(vals))

    out = dict(metric=metric, n_runs=len(runs), all=summ(gap), noise=summ(noise), null=summ(null),
               per_pair=gap, groups={})
    for key in ("band", "register"):
        groups = defaultdict(dict)
        for pair, g in gap.items():
            groups[meta[pair][key]][pair] = g
        out["groups"][key] = {k: summ(v) for k, v in sorted(groups.items())}
    return out


def fmt(s):
    lo, hi = s["ci"]
    return f"{s['mean']:+.2f}  [95% CI {lo:+.2f}, {hi:+.2f}]  ({s['n_pairs']} pairs)"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", required=True, help="glob of run logs")
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--json-out", help="write full results as JSON")
    a = ap.parse_args(argv)
    paths = glob.glob(a.logs)
    if not paths:
        raise SystemExit(f"no logs match {a.logs}")
    rows, mans = load_decisions(paths)
    cands = json.load(open(a.candidates, encoding="utf-8"))["candidates"]
    meta = {c["twin_group"]: {"band": c["band"], "register": c["register"]}
            for c in cands if c["variant"] != "standard"}
    models = {(m["model"], m["revision"], m["temperature"]) for m in mans}
    print(f"{len(mans)} runs, seeds {sorted(m['base_seed'] for m in mans)}, model(s) {models}")
    if len(models) > 1:
        print("WARNING: runs mix models/revisions/temperatures; results are not comparable")
    n_bad = sum(not r["parse_ok"] for r in rows)
    print(f"decide outputs: {len(rows)}, unparsed JSON: {n_bad} ({n_bad / max(len(rows), 1):.0%})")
    results = {}
    for metric, label in (("score", "score (1-10)"), ("advance", "advance rate")):
        res = analyse(rows, meta, metric)
        results[metric] = res
        print(f"\n== {label}: standard minus casual ==")
        print(f"twin gap     {fmt(res['all'])}")
        print(f"null gap     {fmt(res['null'])}   (same candidate, different run)")
        print(f"run-to-run   {fmt(res['noise'])}   (mean |same candidate, different run|)")
        if res["n_runs"] < 2:
            print("  (only 1 run: no noise floor; run more seeds)")
        else:
            lo, hi = res["all"]["ci"]
            floor = max(abs(x) for x in res["null"]["ci"])
            above = (lo > 0 or hi < 0) and abs(res["all"]["mean"]) > floor
            res["above_noise_floor"] = above
            print(f"  gap above noise floor: {'YES' if above else 'no'}")
        for key, groups in res["groups"].items():
            for g, s in groups.items():
                print(f"  {key:8s} {g:10s} {fmt(s)}")
    if a.json_out:
        with open(a.json_out, "w") as fh:
            json.dump({"runs": mans, "results": results}, fh, indent=1, default=str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
