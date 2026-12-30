"""Rejection rate of the clustered slope test under the null, CR1 (the original) against CR2.

x and y are unrelated but each is correlated within a participant, as repeated visits are.
A test of nominal size 0.05 should reject about 5% of the time.

Run from the repo root: uv run python checks/check_clustered.py   (400 data sets per case;
--full for 2,000)
"""

import sys

import numpy as np
from scipy import stats as sps

from physiopareto.read import _cluster_slope_p

R = 2000 if "--full" in sys.argv else 400


def one(rng, sizes, icc=0.8):
    ids = np.repeat(np.arange(len(sizes)), sizes)
    n = len(ids)
    x = np.sqrt(icc) * rng.normal(size=len(sizes))[ids] + np.sqrt(1 - icc) * rng.normal(size=n)
    y = np.sqrt(icc) * rng.normal(size=len(sizes))[ids] + np.sqrt(1 - icc) * rng.normal(size=n)
    return sps.rankdata(x), sps.rankdata(y), ids


cases = {
    "8 participants x 4 rows": [4] * 8,
    "15 participants x 4 rows": [4] * 15,
    "30 participants x 4 rows": [4] * 30,
    "100 participants x 4 rows": [4] * 100,
    "15 participants, one with 40 rows": [40] + [2] * 14,
    "30 participants, 1 to 8 rows": list(np.tile(np.arange(1, 9), 4)[:30]),
}
# Known limit: when one participant holds most of the rows, CR2 halves the excess but does
# not remove it. That case is printed and only required to improve on CR1.
DOMINATED = "15 participants, one with 40 rows"
print("%-36s %8s %8s" % ("null rejection rate at 0.05", "CR1", "CR2"))
for name, sizes in cases.items():
    rej = np.zeros(2)
    for i in range(R):
        x, y, g = one(np.random.default_rng(i), np.array(sizes))
        rej += [_cluster_slope_p(x, y, g, cr2=False) < 0.05, _cluster_slope_p(x, y, g) < 0.05]
    rej /= R
    print("%-36s %8.3f %8.3f" % (name, *rej))
    assert abs(rej[1] - 0.05) <= abs(rej[0] - 0.05) + 0.005, (name, rej)
    assert name == DOMINATED or rej[1] < 0.075, (name, rej)

# one row per participant and many participants: CR2 agrees with the ordinary slope test
rng = np.random.default_rng(0)
x, y = rng.normal(size=3000), rng.normal(size=3000)
p_ols = sps.linregress(x, y).pvalue
p_cr2 = _cluster_slope_p(x, y, np.arange(3000))
print("independent rows, n = 3000: ordinary p %.4f, CR2 p %.4f" % (p_ols, p_cr2))
assert abs(p_ols - p_cr2) < 0.02
print("ok")
