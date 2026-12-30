"""Sanity of physiopareto.select.

Part 1 (no solver): _ic prefers a better reconstruction; suggest_k on hand-made scans.
Part 2: k_scan finds the true k of a simulated simplex; bootstrap_archetypes (PCHA and SISAL) stays\nnear the fit; archetype_errors and error_ellipse give the right mean, covariance and outline.
Part 3: elbow_k (ParTI's elbow of cumulative PCA variance) on simulated simplices, k = 3, 4, 5 at
three noise levels, against the true k and, when the ParTI-py clone of check_parti.py is set up,
against ParTI-py's own elbow on the same matrices (one subprocess, about a second).

Run from the repo root: uv run python checks/check_select.py
"""

import os
import subprocess
import tempfile
from pathlib import Path

os.environ.setdefault("PHYSIOPARETO_JOBS", "1")     # no worker pool to start

import numpy as np
import pandas as pd

from physiopareto import select as new
from physiopareto.solver import fit_once

# 1. solver-free parts ---------------------------------------------------------
rng = np.random.default_rng(0)
for n, d, k in [(200, 3, 2), (500, 5, 4), (1000, 8, 6)]:
    X = rng.normal(size=(n, d))
    good, bad = X + 0.05 * rng.normal(size=(n, d)), 0.8 * X + 0.3 * rng.normal(size=(n, d))
    a, b = new._ic(X, good, k), new._ic(X, bad, k)
    print(f"_ic n={n} d={d} k={k}: close fit {a:.4f}  poor fit {b:.4f}")
    assert np.isfinite(a) and a < b


def scan(ks, ve, ic, boot):
    n = len(ks)
    return pd.DataFrame({"n_archetypes": ks, "varexpl": ve, "IC": ic, "RSS": 1 - np.asarray(ve),
                         "boot_var": boot if boot is not None else [np.nan] * n})


ks = [2, 3, 4, 5, 6, 7]
scans = {
    "all three agree (k=4)": scan(ks, [.50, .75, .90, .92, .93, .935],
                                  [1.0, 0.5, 0.0, 0.2, 0.4, 0.6],
                                  [.01, .01, .012, .09, .12, .15]),
    "disagree": scan(ks, [.40, .60, .78, .86, .90, .92],
                     [1.0, 0.6, 0.4, 0.2, 0.1, 0.3],
                     [.02, .02, .03, .03, .10, .20]),
    "bootstrap abstains (flat)": scan(ks, [.50, .75, .90, .92, .93, .935],
                                      [1.0, 0.5, 0.0, 0.2, 0.4, 0.6],
                                      [.05, .05, .05, .05, .05, .05]),
    "boot_var all NaN": scan(ks, [.50, .75, .90, .92, .93, .935],
                             [1.0, 0.5, 0.0, 0.2, 0.4, 0.6], None),
    "only two k": scan([2, 3], [.5, .8], [1.0, 0.4], [.01, .02]),
}
for name, s in scans.items():
    print(f"suggest_k[{name}]: {new.suggest_k(s)}")
sug = new.suggest_k(scans["all three agree (k=4)"])
assert sug["agree"] and sug["suggested"] == 4
assert not new.suggest_k(scans["disagree"])["agree"]
assert new.suggest_k(scans["bootstrap abstains (flat)"])["bootstrap_stable"] is None
assert new.suggest_k(scans["boot_var all NaN"])["bootstrap_stable"] is None

# 2. solver-dependent parts ----------------------------------------------------
k_true, d, n = 4, 6, 1000
rng = np.random.default_rng(1)
Zt = rng.normal(0, 2, size=(k_true, d))
Aw = rng.dirichlet(np.full(k_true, 0.8), size=n)
X = Aw @ Zt + 0.15 * rng.normal(size=(n, d))
X = (X - X.mean(0)) / X.std(0)

kw = {"ks": range(3, 6), "n_restarts": 1, "n_bootstrap": 3, "progress": False}
sc = new.k_scan(X, **kw)
print(sc.round(4).to_string(index=False))
sug = new.suggest_k(sc)
print("suggest_k:", sug)
assert (np.diff(sc["varexpl"].to_numpy()) >= -0.005).all(), "varexpl decreases with k"
assert sug["suggested"] == k_true, sug

Z, A, rss = fit_once(X, k_true, 0)
B = new.bootstrap_archetypes(X, Z, n_boot=5, progress=False)
print("bootstrap_archetypes shape:", B.shape)
assert B.shape == (5, k_true, d)
dev = np.linalg.norm(B.mean(axis=0) - Z, axis=1)
print("mean bootstrap corner vs fitted corner distance:", dev.round(3))
assert (dev < 0.5).all()

# archetype_errors: mean and covariance per corner, as ParTI-py reports them
err = new.archetype_errors(B)
assert err["mean"].shape == (k_true, d) and err["cov"].shape == (k_true, d, d) and err["n_used"] == 5
assert np.allclose(err["mean"], B.mean(axis=0))
assert np.allclose(err["cov"][0], np.cov(B[:, 0].T, bias=True))      # divided by n, as ParTI-py
assert np.allclose(err["sd"] ** 2, np.einsum("kii->ki", err["cov"]))
Bn = B.copy(); Bn[1] = np.nan                                       # a failed resample is dropped
assert new.archetype_errors(Bn)["n_used"] == 4
# error_ellipse: the outline of a 3-SD ellipse sits at Mahalanobis distance 3 from the mean
C = err["cov"][0][:2, :2]
E = new.error_ellipse(err["mean"][0, :2], C, n_sd=3)
dm = E - err["mean"][0, :2]
maha = np.sqrt(np.einsum("ni,ij,nj->n", dm, np.linalg.inv(C), dm))
assert E.shape == (100, 2) and np.allclose(maha, 3), maha[:3]
print("archetype SD per corner (PCHA, 5 resamples):", err["sd"].mean(axis=1).round(3))

# SISAL resamples: corners outside the data, matched to the SISAL fit
from physiopareto._sisal import sisal_once
Zs = min((sisal_once(X, k_true, s) for s in range(5)), key=lambda r: r[2])[0]
Bs = new.bootstrap_archetypes(X, Zs, n_boot=5, method="sisal", n_restarts=5, progress=False)
dev_s = np.linalg.norm(Bs.mean(axis=0) - Zs, axis=1)
print("SISAL mean bootstrap corner vs fitted corner distance:", dev_s.round(3))
# SISAL corners move ~0.3 SD per feature between resamples (PCHA ~0.07), so the mean of 5 is looser
assert Bs.shape == (5, k_true, d) and (dev_s < 1.0).all()
Xg = X.copy(); Xg[0, 0] = np.nan
try:
    new.bootstrap_archetypes(Xg, Zs, n_boot=2, method="sisal", progress=False)
    raise AssertionError("SISAL bootstrap accepted a table with gaps")
except ValueError:
    pass


# 3. elbow of cumulative PCA variance -------------------------------------------
assert sug["pca_elbow"] == k_true, sug          # k_scan stores it, suggest_k reports it
assert new.suggest_k(scans["disagree"])["pca_elbow"] is None    # hand-made scan: no X


def simplex(k, d, n, noise, seed):
    rng = np.random.default_rng(seed)
    X = rng.dirichlet(np.full(k, 0.8), size=n) @ rng.normal(0, 2, size=(k, d))
    X = X + noise * rng.normal(size=(n, d))
    return (X - X.mean(0)) / X.std(0)


D3, N3 = 8, 1000
grid = [(k, noise, s) for k in (3, 4, 5) for noise in (0.1, 0.3, 0.6) for s in (0, 1)]
mats = [simplex(k, D3, N3, noise, 100 + 10 * k + s) for k, noise, s in grid]
ours = [new.elbow_k(X, max_dim=min(D3, 20)) for X in mats]

PARTI_DIR = Path(__file__).resolve().parents[1] / "scratch" / "parti-py"
PARTI_PY = PARTI_DIR / ".venv" / "bin" / "python"
theirs = [None] * len(mats)
if PARTI_PY.exists():
    # ParTI.choose_dim with choose_dim_by=ALG_PCA, without its PCHA curve: sklearn PCA, cumulative
    # explained_variance_ratio_ up to max_dim, elbow_chooser, k = dim + 1
    code = ("import sys, numpy as np; sys.path.insert(0, sys.argv[1]); "
            "from parti import elbow_chooser; from sklearn.decomposition import PCA; "
            "d = np.load(sys.argv[2]); ks = []\n"
            "for i in range(int(d['m'])):\n"
            "    X = d['X%d' % i]; p = PCA(min(X.shape)).fit(X)\n"
            "    ks.append(int(elbow_chooser(np.cumsum(p.explained_variance_ratio_)[:min(X.shape[1], 20)])) + 1)\n"
            "print(' '.join(map(str, ks)))")
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "in.npz"
        np.savez(f, m=len(mats), **{"X%d" % i: X for i, X in enumerate(mats)})
        r = subprocess.run([str(PARTI_PY), "-c", code, str(PARTI_DIR), str(f)],
                           capture_output=True, text=True, check=True)
    theirs = [int(t) for t in r.stdout.split()]
else:
    print(f"ParTI-py not found at {PARTI_PY}: elbow compared with the true k only")

print(f"elbow_k on simulated simplices (n={N3}, d={D3}):")
print("  true k  noise  seed  physiopareto  ParTI-py   cumulative variance, PCs 1-5")
for (k, noise, s), X, a, b in zip(grid, mats, ours, theirs):
    curve = " ".join(f"{v:.3f}" for v in new.elbow_curve(X)[:5])
    print(f"  {k:6d}  {noise:5.1f}  {s:4d}  {a:12d}  {str(b):>8}   {curve}")
if theirs[0] is not None:
    assert ours == theirs, "elbow_k differs from ParTI-py's elbow"
hit = {nz: np.mean([a == k for (k, z, _), a in zip(grid, ours) if z == nz]) for nz in (0.1, 0.3, 0.6)}
print("  fraction at the true k by noise:", {k: round(float(v), 2) for k, v in hit.items()})
# at low noise the rule finds k = 3 and 4; at k = 5 the fourth PC holds a few % of the variance
# and the elbow lands one PC early (k = 4) on both packages, a property of the rule
assert all(a == k for (k, z, _), a in zip(grid, ours) if z == 0.1 and k < 5)

# edge cases: two features, gaps, more features than max_dim
assert new.elbow_k(rng.normal(size=(200, 2))) == 2
Xg = mats[3].copy()
Xg[np.random.default_rng(5).random(Xg.shape) < 0.1] = np.nan
kg = new.elbow_k(Xg)
print(f"elbow_k with 10% of entries missing (true k {grid[3][0]}): {kg}  (complete: {ours[3]})")
assert 2 <= kg <= D3
Xw = np.hstack([mats[0], np.random.default_rng(6).normal(size=(N3, 30))])
assert len(new.elbow_curve(Xw)) == 20 and 2 <= new.elbow_k(Xw) <= 21

print("ok")
