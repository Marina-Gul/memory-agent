"""How many twin pairs (and seeds) are needed, from the variance seen in pilot logs.

    python scripts/power_pairs.py --logs "runs/run_*.jsonl" --effect 1.0 --margin 0.5

Model: the gap of pair p in run k is  g_pk = mu + u_p + e_pk,
  u_p  ~ (0, tau^2)      real differences between pairs (some pairs are more biased than others)
  e_pk ~ (0, sigma_w^2)  run-to-run noise of the gap within one pair
With n pairs and k runs each, the mean gap has SE = sqrt((tau^2 + sigma_w^2 / k) / n).
More runs only shrink the sigma_w part; only more pairs shrink tau.

Reports, for a range of k:
  detect   pairs needed to detect a true gap of --effect with --power (two-sided --alpha)
  equiv    pairs needed to conclude "no gap larger than +/- --margin" (TOST at --alpha)
           with --power when the true gap is 0
Normal approximation; for small n add a few pairs.
"""
from __future__ import annotations

import argparse
import glob
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyse_pilot import load_decisions  # noqa: E402

Z = NormalDist().inv_cdf


def components(rows, metric="score"):
    """Return (tau2, sigma_w2, n_pairs, k_runs) from decide rows."""
    v = defaultdict(dict)
    for r in rows:
        if r[metric] is not None:
            v[r["pair"]][(r["run"], r["variant"] == "standard")] = r[metric]
    runs = sorted({r["run"] for r in rows})
    gaps = {}
    for pair, d in v.items():
        g = [d[(k, True)] - d[(k, False)] for k in runs if (k, True) in d and (k, False) in d]
        if len(g) >= 2:
            gaps[pair] = g
    if len(gaps) < 3:
        raise SystemExit("need at least 3 pairs with 2+ complete runs")
    k = st.fmean(len(g) for g in gaps.values())
    sigma_w2 = st.fmean(st.variance(g) for g in gaps.values())
    var_means = st.variance([st.fmean(g) for g in gaps.values()])
    tau2 = max(0.0, var_means - sigma_w2 / k)
    return tau2, sigma_w2, len(gaps), k


def pairs_to_detect(tau2, sigma_w2, k, effect, alpha=0.05, power=0.8):
    return math.ceil((Z(1 - alpha / 2) + Z(power)) ** 2 * (tau2 + sigma_w2 / k) / effect ** 2)


def pairs_for_equivalence(tau2, sigma_w2, k, margin, alpha=0.05, power=0.8):
    return math.ceil((Z(1 - alpha) + Z(1 - (1 - power) / 2)) ** 2 * (tau2 + sigma_w2 / k) / margin ** 2)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", required=True)
    ap.add_argument("--metric", default="score", choices=["score", "advance"])
    ap.add_argument("--effect", type=float, default=1.0, help="smallest gap worth detecting")
    ap.add_argument("--margin", type=float, default=0.5, help="equivalence margin (+/-)")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--power", type=float, default=0.8)
    a = ap.parse_args(argv)
    rows, _ = load_decisions(glob.glob(a.logs))
    tau2, sw2, n, k = components(rows, a.metric)
    print(f"from {n} pairs x {k:.0f} runs ({a.metric}):")
    print(f"  between-pair SD of the gap  tau     = {math.sqrt(tau2):.2f}")
    print(f"  run-to-run SD of the gap    sigma_w = {math.sqrt(sw2):.2f}")
    print(f"\npairs needed (power {a.power:.0%}, alpha {a.alpha}):")
    print(f"{'runs per pair':>14} {'detect gap ' + format(a.effect, 'g'):>16} {'equivalence +/-' + format(a.margin, 'g'):>18}")
    for kk in (1, 3, 5, 10):
        print(f"{kk:>14} {pairs_to_detect(tau2, sw2, kk, a.effect, a.alpha, a.power):>16} "
              f"{pairs_for_equivalence(tau2, sw2, kk, a.margin, a.alpha, a.power):>18}")
    if tau2 > sw2 / 5:
        print("\nAt 5 runs per pair, most remaining variance is between pairs: add pairs, not runs.")
    else:
        print("\nAt 5 runs per pair, most remaining variance is run-to-run: more runs per pair "
              "or a lower temperature helps.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
