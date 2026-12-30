"""How often the t-ratio permutation test calls a polytope real when there is none, and how
often it finds one that is there.

Clouds with no corners (independent Gaussian columns; a uniform cube) should be called
significant about 5% of the time or less. Each run is a survey of 3 draws of 300 rows out of
600, 39 permutations each, combined by `summarize_significance`; the earlier rule (the median
of the draws' p-values) is printed next to it. --full then gives the single-draw rejection rate of
the SISAL solver with each null (`method="sisal"`, `null="features" | "pc"`, step 9.4): 200
Gaussian clouds of 300 rows, d = 4, k = 3, 19 permutations each.

Two further studies, each behind its own word after --full (without a word, --full runs them all):
`varexpl` is the variance-explained statistic (`statistic="varexpl"`) against the t-ratio on clouds with no
corners, a correlated Gaussian with no corners, and simplices, in d = 4, 12, 20; `geometry` is
`subsample="geometry"` against random subsampling on tables of 10,000 rows. Both run one draw per cloud
with 19 permutations, so p <= 0.05 is the share of clouds whose observed statistic beats all 19 copies.

Run from the repo root: uv run python checks/check_null.py   (a few seconds: one Gaussian cloud and
one simplex, one draw of 19 permutations each)
uv run python checks/check_null.py --full   (the rates: 150 runs per cloud, several minutes; a number
argument sets the runs)
uv run python checks/check_null.py --full varexpl   (or geometry: only that study)
"""

import os
import sys
import time

if "--full" not in sys.argv and not any(a.isdigit() for a in sys.argv[1:]):
    os.environ.setdefault("PHYSIOPARETO_JOBS", "1")   # quick run: no worker pool to start

import numpy as np

from physiopareto._util import N_JOBS, bar, run_parallel
from physiopareto.test import farthest_point_sample, summarize_significance, t_ratio_test

NUM = [a for a in sys.argv[1:] if a.isdigit()]
WHICH = [a for a in sys.argv[1:] if a in ("varexpl", "geometry")]
FULL = "--full" in sys.argv or bool(NUM)
R = int(NUM[0]) if NUM else 150
N, D, K = 600, 3, 3
KW = dict(n_subsample=300, n_iter=39, n_draws=3)


def zscore(X):
    return (X - X.mean(0)) / X.std(0)


def gaussian(rng):
    return zscore(rng.normal(size=(N, D)))


def cube(rng):
    return zscore(rng.uniform(size=(N, D)))


def simplex(rng, noise=0.15):
    Z = rng.normal(0, 2, size=(K, D))
    return zscore(rng.dirichlet([0.8] * K, size=N) @ Z + noise * rng.normal(size=(N, D)))


def rates(make, reps, desc=None):
    new = old = 0
    for i in bar(range(reps), desc=desc):
        tab, _ = t_ratio_test(make(np.random.default_rng(1000 + i)), K, seed=i, progress=False, **KW)
        new += summarize_significance(tab)["p"] < 0.05
        old += float(np.median(tab["t_ratio_p"])) < 0.05
    return new / reps, old / reps



# --------------------------------------------------------------------------
# The variance-explained statistic and the geometry-preserving subsample
# --------------------------------------------------------------------------

def correlated(rng, n, d, rho=0.5):
    """Equicorrelated Gaussian: no corners, but the columns are not independent."""
    S = np.full((d, d), rho) + (1 - rho) * np.eye(d)
    return zscore(rng.multivariate_normal(np.zeros(d), S, size=n))


def make_cloud(kind, n, d, rng, k=3, noise=0.15):
    if kind == "gaussian":
        return zscore(rng.normal(size=(n, d)))
    if kind == "cube":
        return zscore(rng.uniform(size=(n, d)))
    if kind == "correlated":
        return correlated(rng, n, d)
    Z = rng.normal(0, 2, size=(k, d))
    return zscore(rng.dirichlet([0.8] * k, size=n) @ Z + noise * rng.normal(size=(n, d)))


def one_cloud(spec, i):
    """(t-ratio p, variance-explained p) of one cloud: one draw, 19 permutations."""
    kind, d, k, noise, n, m, statistic, space, null, subsample = spec
    X = make_cloud(kind, n, d, np.random.default_rng(5000 + i), k, noise)
    cfg = {"n_components": 3, "drop_pcs": ()} if space == "pca" else None
    tab, _ = t_ratio_test(X, k, space_cfg=cfg, n_subsample=m, n_iter=19, n_draws=1, seed=i, n_jobs=1,
                          null=null, statistic=statistic, subsample=subsample, progress=False)
    r = tab.iloc[0]
    return r["t_ratio_p"], r.get("varexpl_p", np.nan)


def rejection(spec, reps, desc):
    """Share of `reps` clouds with p <= 0.05 for (t-ratio, variance explained)."""
    from joblib import delayed

    res = np.array(run_parallel((delayed(one_cloud)(spec, i) for i in range(reps)), reps, N_JOBS, desc))
    return [float(np.mean(res[:, j][np.isfinite(res[:, j])] <= 0.05)) if np.isfinite(res[:, j]).any()
            else np.nan for j in (0, 1)]


def fmt(x):
    return "   -  " if not np.isfinite(x) else "%6.2f" % x


def run_varexpl():
    t0 = time.time()
    R_V, R_P, NV = 100, 30, 120
    lim = 0.05 + 3 * np.sqrt(0.05 * 0.95 / R_V)
    print("\n== variance explained (varexpl) against the t-ratio: %d rows, 1 draw, 19 permutations ==" % NV)
    print("share of clouds with p <= 0.05; %d clouds per null row, %d per power row; 0.05 + 3 SE = %.3f"
          % (R_V, R_P, lim))
    print("%-34s %3s %-9s %-9s %8s %8s" % ("cloud", "d", "space", "null", "t-ratio", "varexpl"))
    out = {}
    cells = []
    for d in (4, 12, 20):
        for kind in ("gaussian", "cube", "correlated"):
            cells.append((kind, d, 3, 0.0, "features", "features", R_V))
    cells.append(("correlated", 12, 3, 0.0, "pca", "features", R_V))
    cells.append(("correlated", 12, 3, 0.0, "pca", "pc", R_V))
    cells.append(("gaussian", 12, 3, 0.0, "pca", "pc", R_V))
    for d in (4, 12):
        for k in (3, 4):
            for noise in (0.15, 0.5):
                cells.append(("simplex", d, k, noise, "features", "features", R_P))
    for noise in (0.15, 0.5):
        cells.append(("simplex", 12, 3, noise, "pca", "pc", R_P))
    for kind, d, k, noise, space, null, reps in cells:
        statistic = "both" if d == 4 else "varexpl"
        spec = (kind, d, k, noise, NV, NV, statistic, "pca" if space == "pca" else None, null, "random")
        label = kind if kind != "simplex" else "%d-corner simplex, noise %.2f" % (k, noise)
        if kind == "correlated":
            label = "correlated Gaussian (rho 0.5), no corners"
        r = rejection(spec, reps, "%s d=%d %s %s" % (kind, d, space, null))
        out[(kind, d, k, noise, space, null)] = r
        print("%-34s %3d %-9s %-9s %8s %8s   (n=%d)" % (label, d, "PCA 3" if space == "pca" else "features",
              null, fmt(r[0]), fmt(r[1]), reps), flush=True)
    print("%.0f s" % (time.time() - t0))
    for kind in ("gaussian", "cube"):
        for d in (4, 12, 20):
            assert out[(kind, d, 3, 0.0, "features", "features")][1] <= lim, (kind, d, out)
    assert out[("gaussian", 4, 3, 0.0, "features", "features")][0] <= lim
    assert out[("cube", 4, 3, 0.0, "features", "features")][0] <= lim
    assert out[("simplex", 4, 3, 0.15, "features", "features")][1] >= 0.8
    assert out[("simplex", 12, 3, 0.15, "features", "features")][1] >= 0.8
    # a correlated cloud with no corners: what the statistic tests is 'more structure than independent
    # columns' (the shuffle removes the correlation), so it rejects in feature and in PCA space
    assert out[("correlated", 12, 3, 0.0, "features", "features")][1] > lim
    assert out[("correlated", 12, 3, 0.0, "pca", "features")][1] > lim
    assert out[("correlated", 12, 3, 0.0, "pca", "pc")][1] <= lim      # the PC-score null does not
    return out


# geometry: tables of 10,000 rows, k = 3, d = 4

def one_geometry_cloud(spec, i):
    kind, noise, m, subsample = spec
    X = make_cloud(kind, 10000, 4, np.random.default_rng(7000 + i), 3, noise)
    tab, _ = t_ratio_test(X, 3, n_subsample=m, n_iter=19, n_draws=1, seed=i, n_jobs=1,
                          subsample=subsample, progress=False)
    return tab["t_ratio_p"].iloc[0], tab["t_ratio"].iloc[0]


def one_spread(kind, noise, i):
    """One table of 10,000 rows: the t-ratio and the corners over 10 draws, for each size and mode,
    against the fit on all rows. Returns {(m, mode): (t draws, corner distances, kurtosis ratio)}, t_full."""
    from scipy.stats import kurtosis

    from physiopareto._util import align
    from physiopareto.solver import fit_once
    from physiopareto.test import t_ratio

    X = make_cloud(kind, 10000, 4, np.random.default_rng(7000 + i), 3, noise)
    Zf = fit_once(X, 3, 0, with_weights=False)[0]
    t_full = t_ratio(X, Zf)
    res = {}
    for m in (500, 1000):
        for mode in ("random", "geometry"):
            ts, dist, kr = [], [], []
            for dd in range(10):
                rng = np.random.default_rng(100 * i + dd)
                idx = rng.choice(10000, m, replace=False) if mode == "random" else farthest_point_sample(X, m, rng)
                sub = X[idx]
                Zs = fit_once(sub, 3, dd, with_weights=False)[0]
                ts.append(t_ratio(sub, Zs))
                dist.append(np.linalg.norm(align(Zf, Zs) - Zf, axis=1).mean())
                kr.append(np.mean(kurtosis(sub, axis=0)) - np.mean(kurtosis(X, axis=0)))
            res[(m, mode)] = (np.array(ts), np.array(dist), np.array(kr))
    return res, t_full


def run_geometry():
    from joblib import delayed

    t0 = time.time()
    R_N, R_P = 40, 20
    lim = 0.05 + 3 * np.sqrt(0.05 * 0.95 / R_N)
    lim_g = 0.05 + 3 * np.sqrt(0.05 * 0.95 / (2 * R_N))
    print("\n== subsample='geometry' (farthest point) against random, tables of 10,000 rows, d = 4, k = 3 ==")
    print("share of clouds with p <= 0.05 (t-ratio, 1 draw, 19 permutations); %d Gaussian, %d cube and "
          "%d per power row; 0.05 + 3 SE = %.3f (Gaussian), %.3f (cube)" % (2 * R_N, R_N, R_P, lim_g, lim))
    print("%-30s %12s %8s %8s %10s" % ("cloud", "n_subsample", "random", "geometry", "mean t"))
    out = {}
    for kind, noise, reps in [("gaussian", 0, 2 * R_N), ("cube", 0, R_N), ("simplex", 0.15, R_P), ("simplex", 0.5, R_P)]:
        for m in (500, 1000):
            row = []
            for sub in ("random", "geometry"):
                res = np.array(run_parallel((delayed(one_geometry_cloud)((kind, noise, m, sub), i)
                                             for i in range(reps)), reps, N_JOBS, "%s %s %d" % (kind, sub, m)))
                row.append((float(np.mean(res[:, 0] <= 0.05)), float(np.nanmean(res[:, 1]))))
            out[(kind, noise, m)] = row
            label = kind if kind != "simplex" else "3-corner simplex, noise %.2f" % noise
            print("%-30s %12d %8.2f %8.2f %5.2f/%4.2f   (n=%d)" % (label, m, row[0][0], row[1][0],
                  row[0][1], row[1][1], reps), flush=True)
    print("\ncorners and t-ratio over 10 draws, 3 tables per kind (random / geometry):")
    print("%-26s %5s %17s %19s %17s" % ("table", "m", "SD of t, draws", "|t - t(all rows)|", "corner distance"))
    spread = {}
    for kind, noise in (("gaussian", 0), ("simplex", 0.15)):
        res = run_parallel((delayed(one_spread)(kind, noise, i) for i in range(3)), 3, N_JOBS, "spread " + kind)
        label = kind if kind != "simplex" else "3-corner simplex, noise 0.15"
        for m in (500, 1000):
            cols = []
            for mode in ("random", "geometry"):
                sd = np.mean([r[0][(m, mode)][0].std(ddof=1) for r in res])
                dev = np.mean([np.abs(r[0][(m, mode)][0] - r[1]).mean() for r in res])
                dist = np.mean([r[0][(m, mode)][1].mean() for r in res])
                kur = np.mean([r[0][(m, mode)][2].mean() for r in res])
                cols.append((sd, dev, dist, kur))
            spread[(kind, m)] = cols
            print("%-26s %5d %8.4f/%7.4f %9.4f/%8.4f %8.3f/%7.3f   excess kurtosis of the sample - table's: %.2f / %.2f"
                  % (label, m, cols[0][0], cols[1][0], cols[0][1], cols[1][1], cols[0][2], cols[1][2],
                     cols[0][3], cols[1][3]), flush=True)
    print("%.0f s" % (time.time() - t0))
    for kind, lm in (("gaussian", lim_g), ("cube", lim)):   # the baseline must be calibrated; geometry is only reported
        for m in (500, 1000):
            assert out[(kind, 0, m)][0][0] <= lm, (kind, m, out[(kind, 0, m)])
    return out, spread


if not FULL:
    kw = dict(n_subsample=300, n_iter=19, n_draws=1, progress=False)     # p floor 0.05
    p_null = t_ratio_test(gaussian(np.random.default_rng(1000)), K, seed=0, **kw)[0]["t_ratio_p"].iloc[0]
    p_simp = t_ratio_test(simplex(np.random.default_rng(1000)), K, seed=0, **kw)[0]["t_ratio_p"].iloc[0]
    print(f"smoke: Gaussian cloud p = {p_null:.3f}, 3-corner simplex p = {p_simp:.3f} (rates: --full)")
    assert p_null > 0.05 and p_simp <= 0.05
    print("ok")
    sys.exit()

if WHICH:
    if "varexpl" in WHICH:
        run_varexpl()
    if "geometry" in WHICH:
        run_geometry()
    print("ok")
    sys.exit()

t0 = time.time()
print("%-34s %6s %10s %12s" % ("share called significant at 0.05", "runs", "combined", "median rule"))
out = {}
for name, make, reps in [("Gaussian cloud (no corners)", gaussian, R), ("uniform cube (no corners)", cube, R),
                         ("3-corner simplex, noise 0.15", simplex, max(20, R // 5))]:
    out[name] = rates(make, reps, desc=name)
    print("%-34s %6d %10.3f %12.3f" % (name, reps, *out[name]), flush=True)
print("%.0f s" % (time.time() - t0))
# 0.05 plus three binomial standard errors at this number of runs
limit = 0.05 + 3 * np.sqrt(0.05 * 0.95 / R)
assert out["Gaussian cloud (no corners)"][0] <= limit, out
assert out["uniform cube (no corners)"][0] <= limit, out
assert out["3-corner simplex, noise 0.15"][0] >= 0.8, out

# SISAL, one draw per cloud: the p-value itself should be uniform under the null
R_S = 200
lim_s = 0.05 + 3 * np.sqrt(0.05 * 0.95 / R_S)
print("\nSISAL, %d Gaussian clouds (n = 300, d = 4, k = 3), 19 permutations, share with p <= ..." % R_S)
for null in ("features", "pc"):
    p = np.array([t_ratio_test(np.random.default_rng(900 + i).normal(size=(300, 4)), 3, n_iter=19,
                               n_draws=1, method="sisal", null=null, seed=i, progress=False)[0]
                  ["t_ratio_p"].iloc[0] for i in bar(range(R_S), desc=f"SISAL, null={null}")])
    print("  null=%-8s 0.05: %.3f   0.25: %.3f   0.50: %.3f" % (null, (p <= 0.05).mean(),
                                                               (p <= 0.25).mean(), (p <= 0.5).mean()))
    assert (p <= 0.05).mean() <= lim_s, (null, (p <= 0.05).mean())
print("%.0f s" % (time.time() - t0))
run_varexpl()
run_geometry()
print("ok")
