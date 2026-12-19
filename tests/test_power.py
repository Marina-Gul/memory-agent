import importlib.util
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("power_pairs", ROOT / "scripts" / "power_pairs.py")
pp = importlib.util.module_from_spec(spec); spec.loader.exec_module(pp)


def _rows(n, k, tau, sw, mu=0.0, seed=1):
    rng = random.Random(seed); rows = []
    for p in range(n):
        u = rng.gauss(0, tau)
        for r in range(k):
            g = mu + u + rng.gauss(0, sw)
            rows += [dict(pair=f"P{p}", run=f"r{r}", variant="standard", score=5 + g),
                     dict(pair=f"P{p}", run=f"r{r}", variant="casual", score=5.0)]
    return rows


def test_recovers_variance_components():
    tau2, sw2, n, k = pp.components(_rows(400, 5, tau=2.0, sw=1.0))
    assert n == 400 and k == 5
    assert abs(tau2 ** 0.5 - 2.0) < 0.25 and abs(sw2 ** 0.5 - 1.0) < 0.1


def test_textbook_sample_size():
    # SD 1, effect 0.5, 80% power, two-sided 0.05 -> 32 (normal approximation, 31.4 rounded up)
    assert pp.pairs_to_detect(1.0, 0.0, 1, 0.5) == 32
    # more runs help only the run-to-run part
    assert pp.pairs_to_detect(1.0, 4.0, 10, 0.5) < pp.pairs_to_detect(1.0, 4.0, 1, 0.5)
    assert pp.pairs_to_detect(1.0, 4.0, 1000, 0.5) >= 32
