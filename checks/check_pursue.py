"""Sanity of physiopareto.pursue: lam = 0 is PCA, the loss never rises, a triangle hidden
behind larger-variance nuisance directions is found, and how much triangle the pursuit makes
from a cloud with no corners.

Run from the repo root: uv run python checks/check_pursue.py
`--full` (minutes) adds rejection rates on Gaussian clouds: the t-ratio test with and without
the pursuit rerun on every shuffled copy, and the enrichment of held-out variables.
"""

import os
import sys

os.environ.setdefault("PHYSIOPARETO_JOBS", "1")     # no worker pool to start

import numpy as np
import pandas as pd

from physiopareto import fit_archetypes, fit_space, pursuit_path, read, t_ratio
from physiopareto._util import align
from physiopareto.pursue import principal_angle, pursue

FULL = "--full" in sys.argv


def hidden_triangle(n=600, noise=0.15, seed=0):
    """8 features: a triangle on 2 axes, 2 orthogonal Gaussian nuisance axes with more variance.

    Returns (X centred, orthonormal basis of the triangle's plane, its corners in feature space).
    """
    rng = np.random.default_rng(seed)
    corners = np.array([[0.0, 2.0], [-1.8, -1.0], [1.8, -1.0]]) * 1.3
    T = rng.dirichlet(np.ones(3) * 0.8, size=n) @ corners
    Q = np.linalg.qr(rng.normal(size=(8, 4)))[0]
    X = T @ Q[:, :2].T + 2.0 * rng.normal(size=(n, 2)) @ Q[:, 2:].T + noise * rng.normal(size=(n, 8))
    return X - X.mean(axis=0), Q[:, :2].T, (corners - T.mean(axis=0)) @ Q[:, :2].T


def corner_error(Zf, Ztrue):
    return float(np.sqrt(((align(Ztrue, Zf) - Ztrue) ** 2).sum(axis=1)).mean())


X, plane, Ztrue = hidden_triangle()

# 1. lam = 0 is the PCA plane ------------------------------------------------------
print("== lam = 0 ==")
p0 = pursue(X, k=3, lam=0.0, n_starts=2, progress=False)
print(f"  n_pcs {p0.n_pcs}, angle to PCA plane {p0.angle_to_pca:.3f} deg, variance kept "
      f"{p0.var_kept:.4f} (PCA {p0.var_kept_pca:.4f})")
assert p0.n_pcs == 4, "90% of the variance should take the two nuisance PCs and the triangle's two"
assert p0.angle_to_pca < 0.5
assert abs(p0.var_kept - p0.var_kept_pca) < 1e-4

# 2. the path: the loss never rises, a triangle behind nuisance variance is found ---
print("\n== hidden triangle (n = %d, d = %d) ==" % X.shape)
Xp, basis_p = fit_space(X, "pca", 2)
fit_p = fit_archetypes(Xp, 3, progress=False)
table, fits = pursuit_path(X, k=3, lams=(0, 4, 16), n_starts=2, progress=False)
print(f"  {'plane':<10s} {'angle to truth':>14s} {'var kept':>9s} {'outside':>8s} {'t-ratio':>8s} {'corner err':>10s}")
print(f"  {'PCA, plain':<10s} {principal_angle(basis_p, plane):>14.1f} {p0.var_kept_pca:>9.3f} "
      f"{'':>8s} {t_ratio(Xp, fit_p.Z):>8.3f} {corner_error(fit_p.Z @ basis_p, Ztrue):>10.2f}")
for (lam, q), t in zip(fits.items(), table["t_ratio"]):
    print(f"  {'lam=%g' % lam:<10s} {principal_angle(q.basis, plane):>14.1f} {q.var_kept:>9.3f} "
          f"{q.outside:>8.4f} {t:>8.3f} {corner_error(q.Z @ q.basis, Ztrue):>10.2f}")
    h = np.array(q.history)
    assert (np.diff(h) <= 1e-9 * max(1.0, abs(h[0]))).all(), "L rose at lam=%g" % lam
best = fits[16.0]
assert principal_angle(basis_p, plane) > 60, "the PCA plane should miss the triangle"
assert principal_angle(best.basis, plane) < 10
assert corner_error(best.Z @ best.basis, Ztrue) < 0.5 * corner_error(fit_p.Z @ basis_p, Ztrue)
assert (np.diff(table["var_kept"]) <= 1e-6).all(), "variance kept should fall with lam"
assert (np.diff(table["outside"]) <= 1e-4).all(), "share outside should fall with lam"
assert table["t_ratio"].iloc[-1] > table["t_ratio"].iloc[0] + 0.2
assert np.allclose(best.basis @ best.basis.T, np.eye(2), atol=1e-8)

# 3. a cloud with no corners -------------------------------------------------------
print("\n== Gaussian cloud, no corners (n = 500, d = 6) ==")
G = np.random.default_rng(1).normal(size=(500, 6))
G = (G - G.mean(axis=0)) / G.std(axis=0)
tg, _ = pursuit_path(G, k=3, lams=(0, 16), n_pcs=6, n_starts=2, progress=False)
print(tg.round(4).to_string(index=False))
print("  whatever the t-ratio does here, it was searched for: test it only with the rerun")

if FULL:
    from physiopareto import summarize_significance, t_ratio_test

    print("\n== --full: rejection rates on Gaussian clouds (target 0.05) ==")
    cfg = dict(pursuit=dict(k=3, lam=16.0, n_pcs=6, n_starts=2))
    n_rep, rej_rerun, rej_naive, enr_p = 40, 0, 0, []
    for rep in range(n_rep):
        rng = np.random.default_rng(100 + rep)
        Xg = rng.normal(size=(400, 6))
        Xg = (Xg - Xg.mean(axis=0)) / Xg.std(axis=0)
        tab, _ = t_ratio_test(Xg, 3, cfg, n_iter=39, n_draws=1, seed=rep, n_jobs=-1, progress=False)
        rej_rerun += summarize_significance(tab)["p"] < 0.05
        # the naive test: pursue once, then shuffle the two pursued coordinates
        q = pursue(Xg, lam=16.0, n_pcs=6, n_starts=2, progress=False)
        tab, _ = t_ratio_test(q.Xfit, 3, None, n_iter=39, n_draws=1, seed=rep, n_jobs=-1, progress=False)
        rej_naive += summarize_significance(tab)["p"] < 0.05
        meta = pd.DataFrame({"y%d" % j: rng.normal(size=len(Xg)) for j in range(5)})
        res, _ = read.enrichment(read.distances(q.Xfit, q.Z), meta, Xg, add_control=False)
        enr_p += list(res["p"])
    print(f"  t-ratio test, pursuit rerun per shuffle   {rej_rerun / n_rep:.3f}  ({n_rep} clouds)")
    print(f"  t-ratio test, shuffling the pursued plane {rej_naive / n_rep:.3f}  ({n_rep} clouds)")
    print(f"  enrichment of independent variables, raw p < 0.05: {np.mean(np.array(enr_p) < 0.05):.3f} "
          f"({len(enr_p)} tests)")

print("\nall checks passed")
