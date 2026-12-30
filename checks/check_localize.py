"""The archetype-localization test: does it stay quiet on clouds with nothing beyond marginals
and correlations, and does it find a simplex?

1. `copula_null` keeps every column's values exactly and the Spearman correlations.
2. The batched hull solver against `solver.fit_once` on the same hull points (time, residual,
   archetype positions), and hull-only fits against all-rows fits on the same resamples.
3. Share called significant at 0.05 (entropy statistic, chosen in advance) on a correlated
   Gaussian cloud and on lognormal marginals with a Gaussian copula: about 5% or less. On 3- and
   4-corner simplices: most runs. Each run uses 40 resamples and 39 copula draws, so p <= 0.05
   means at most one draw reached the data's statistic.
4. Seconds for one test at the defaults (300 resamples, 200 draws).
5. Repeated visits and missing values (`groups=`, NaN): a resample draws whole participants; a
   complete table gives the same numbers as before; `copula_null` keeps the gap pattern.
   Under --full, the share called significant at 0.05 on person-visit tables (120 people x 5
   visits) with no corners and strong within-person correlation, with rows resampled singly and
   with `groups=`, and the power on a 3-corner simplex, with 0, 10 and 30% of entries missing
   completely at random.

Run from the repo root: uv run python checks/check_localize.py   (a few seconds: parts 1-2 on a
few resamples, then one test on a simplex and one on a Gaussian cloud)
uv run python checks/check_localize.py --full   (60 runs per cloud, 100 resamples and the timing at
the defaults, then part 5's rates over 40 runs, some ten minutes; a number argument sets the runs)
"""

import os
import sys
import time

if "--full" not in sys.argv and not any(a.isdigit() for a in sys.argv[1:]):
    os.environ.setdefault("PHYSIOPARETO_JOBS", "1")   # quick run: no worker pool to start

import numpy as np
from scipy.spatial import ConvexHull
from scipy.stats import spearmanr

from physiopareto._util import align, group_members
from physiopareto import localize
from physiopareto.localize import _hull_pcha, copula_null, localization_test, resampled_archetypes
from physiopareto.prepare import pca
from physiopareto.simulate import simulate_visits
from physiopareto.solver import fit_once

NUM = [a for a in sys.argv[1:] if a.isdigit()]
FULL = "--full" in sys.argv or bool(NUM)
R = int(NUM[0]) if NUM else 60
NH, NS = (100, 3) if FULL else (3, 1)      # hull resamples and solver starts in part 2
NA = 20 if FULL else 4                      # resamples for hull-only vs all rows
N, D = 1000, 6
KW = dict(n_boot=40, n_null=39)
KWQ = dict(n_boot=20, n_null=19)            # quick run; p floor 0.05


def zscore(X):
    return (X - X.mean(0)) / X.std(0)


def gaussian(rng):
    return zscore(rng.normal(size=(N, D)) @ rng.normal(size=(D, D)))


def lognormal(rng):
    return zscore(np.exp(rng.normal(size=(N, D)) @ rng.normal(size=(D, D)) / np.sqrt(D)))


def simplex(k):
    def make(rng, noise=0.15):
        Z = rng.normal(0, 2, size=(k, D))
        return zscore(rng.dirichlet([0.8] * k, size=N) @ Z + noise * rng.normal(size=(N, D)))
    return make


# 1. the null keeps marginals and rank correlations
rng = np.random.default_rng(0)
X = lognormal(rng)
Xn = copula_null(X, rng)
assert np.array_equal(np.sort(X, axis=0), np.sort(Xn, axis=0))
gap = float(np.abs(spearmanr(X).statistic - spearmanr(Xn).statistic).max())
print("copula null: columns keep their values exactly; largest Spearman difference %.3f" % gap)
assert gap < 5 / np.sqrt(N), gap

# 2. the batched hull solver against solver.fit_once on the same hull points, and hull-only
#    against all rows on the same resamples
def hull_points(X, k, n_boot, seed):
    rng, out = np.random.default_rng(seed), []
    for _ in range(n_boot):
        P = pca(X[rng.integers(N, size=N)]).scores[:, :k - 1]
        hull = ConvexHull(P)
        out.append((P[hull.vertices], P[hull.simplices], hull.equations))
    return out


print("batched hull solver against solver.fit_once on the same hull points (%d resamples):" % NH)
print("  %-10s %2s %9s %9s %9s %11s %11s %9s" % ("cloud", "k", "batch s", "1 start s", "rss batch", "rss 1 start", "rss best/%d" % NS, "shift"))
CLOUDS = [("gaussian", gaussian, 3), ("lognormal", lognormal, 3), ("simplex", simplex(3), 3),
          ("gaussian", gaussian, 4), ("simplex", simplex(4), 4)]
for name, make, k in (CLOUDS if FULL else [CLOUDS[2], CLOUDS[4]]):
    hulls = hull_points(make(np.random.default_rng(5)), k, NH, 5)
    t0 = time.time()
    Zb, rss = _hull_pcha(hulls, k)
    t1 = time.time()
    fits = [[fit_once(h[0], k, 10 * b + r, None, with_weights=False) for r in range(NS)]
            for b, h in enumerate(hulls)]
    t2 = time.time()
    tss = np.array([((h[0] - h[0].mean(0)) ** 2).sum() for h in hulls])
    one = np.array([f[0][2] for f in fits]) / tss
    best = [min(f, key=lambda g: g[2]) for f in fits]
    shift = np.median([np.linalg.norm(align(f[0], z) - f[0], axis=1).max() for f, z in zip(best, Zb)])
    print("  %-10s %2d %9.3f %9.2f %9.4f %11.4f %11.4f %9.3f" % (
        name, k, t1 - t0, (t2 - t1) / NS, np.mean(rss / tss), one.mean(),
        np.mean([f[2] for f in best] / tss), shift), flush=True)
    # as good as one random start of the general solver, up to a hundredth of the variance
    assert np.mean(rss / tss) <= one.mean() + 0.01, (name, k)
print("  rss = unexplained share of the hull points' variance, mean over resamples; shift = median over")
print("  resamples of the largest archetype distance to the best-of-%d fit" % NS)

X = simplex(3)(np.random.default_rng(1))
hull = resampled_archetypes(X, 3, NA, seed=0, hull_only=True, progress=False)
t1 = time.time()
full = resampled_archetypes(X, 3, NA, seed=0, hull_only=False, progress=False)
t2 = time.time()
dist = np.array([np.linalg.norm(align(f, h) - f, axis=1) for f, h in zip(full["Z"], hull["Z"])])
size = np.linalg.norm(full["Z"], axis=2).mean()
print("hull-only vs all rows (k = 3, %d resamples):" % NA + " median archetype shift %.3f, largest %.3f, "
      " archetype distance from centre %.2f; all rows take %.0f ms per resample" % (
          np.median(dist), dist.max(), size, 1000 * (t2 - t1) / NA))

# 5. repeated visits and missing values
NP, NV, DV = 120, 5, 6              # people, visits per person, features of the person-visit tables
KWV = dict(n_boot=30, n_null=39)    # --full rates for part 5
RV = int(NUM[0]) if NUM else 40


def visits_cloud(rng, within=0.3):
    """Person means from a correlated Gaussian cloud plus small within-person noise: no corners."""
    mu = zscore(rng.normal(size=(NP, DV)) @ rng.normal(size=(DV, DV)))
    return zscore(np.repeat(mu, NV, axis=0) + within * rng.normal(size=(NP * NV, DV))), np.repeat(np.arange(NP), NV)


def visits_simplex(rng):
    """Three real corners; people on the simplex, visits scattered around them."""
    df, _ = simulate_visits(NP, NV, DV, 3, within_sd=0.3, seed=int(rng.integers(1 << 30)))
    return zscore(df[[c for c in df if c.startswith("trait")]].to_numpy()), df["participant_id"].to_numpy()


def with_gaps(X, share, rng):
    X = X.copy()
    X[rng.random(X.shape) < share] = np.nan
    return X


def legacy_copula_null(X, rng):
    """`copula_null` as it was before it took NaN and groups."""
    from scipy.stats import norm, rankdata
    n, d = X.shape
    R = np.atleast_2d(np.corrcoef(norm.ppf((rankdata(X, axis=0) - 0.5) / n), rowvar=False))
    evals, evecs = np.linalg.eigh(R)
    G = rng.standard_normal((n, d)) @ (evecs * np.sqrt(np.clip(evals, 0, None))).T
    out = np.empty_like(X)
    for j in range(d):
        out[np.argsort(G[:, j]), j] = np.sort(X[:, j])
    return out


def within_share(X, groups):
    """Share of each column's variance that lies within persons (1 - between share), mean over columns."""
    members = group_members(groups, len(X))
    within = sum(((X[m] - np.nanmean(X[m], axis=0)) ** 2)[np.isfinite(X[m])].sum() for m in members)
    return within / np.nansum((X - np.nanmean(X, axis=0)) ** 2)


# a complete table gives what it gave before groups and NaN were accepted
rng = np.random.default_rng(3)
Xc = np.exp(rng.normal(size=(300, 5)) @ rng.normal(size=(5, 5)) / 2)
assert np.array_equal(copula_null(Xc, np.random.default_rng(7)), legacy_copula_null(Xc, np.random.default_rng(7)))
res = resampled_archetypes(Xc, 3, 15, seed=2, progress=False)
res_g = resampled_archetypes(Xc, 3, 15, seed=2, progress=False, groups=np.arange(300))    # one row per group
assert np.array_equal(res["Z"], res_g["Z"]) and np.array_equal(res["cos"], res_g["cos"])
t = localization_test(Xc, 3, n_boot=10, n_null=5, seed=1, n_jobs=1, progress=False)
assert abs(t["observed"]["entropy"] - 0.5251820542956085) < 1e-9 and abs(t["p"] - 1 / 6) < 1e-12   # recorded before the change
assert np.array_equal(copula_null(Xc, np.random.default_rng(7), np.arange(300)), copula_null(Xc, np.random.default_rng(7)))
print("complete table: copula_null and the resamples are bit-identical to before, the test gives the "
      "recorded entropy %.4f and p %.3f" % (t["observed"]["entropy"], t["p"]))

# a resample draws whole participants
Xv, gv = visits_cloud(np.random.default_rng(11))
drawn, orig = [], localize.resample_index
localize.resample_index = lambda rng, n, members=None: drawn.append(orig(rng, n, members)) or drawn[-1]
try:
    resampled_archetypes(Xv, 3, 8, seed=0, progress=False, groups=gv)
finally:
    localize.resample_index = orig
for idx in drawn:
    counts = np.bincount(idx, minlength=len(gv)).reshape(NP, NV)
    assert (counts == counts[:, :1]).all(), "a person's visits were split"     # each visit as often as the person's first
    assert counts[:, 0].sum() == NP                                              # as many people as there are
print("groups: %d resamples each drew %d whole participants (all %d visits together)" % (len(drawn), NP, NV))

# NaN: the copy keeps the gap pattern and every column's measured values; the person copy keeps the people together
Xg = with_gaps(Xv, 0.2, np.random.default_rng(12))
print("NaN, %.0f%% of entries missing; share of variance within persons: data %.3f" % (
    100 * np.isnan(Xg).mean(), within_share(Xg, gv)), end="")
for label, groups in [("rows", None), ("persons", gv)]:
    Xn = copula_null(Xg, np.random.default_rng(4), groups)
    assert np.array_equal(np.isnan(Xn), np.isnan(Xg)), label
    assert all(np.array_equal(np.sort(Xg[~np.isnan(Xg[:, j]), j]), np.sort(Xn[~np.isnan(Xn[:, j]), j])) for j in range(DV)), label
    print("; copy %s %.3f" % (label, within_share(Xn, gv)), end="")
    if groups is not None:
        assert abs(within_share(Xn, gv) - within_share(Xg, gv)) < 0.05
print()
for k in (3, 4):
    res = resampled_archetypes(Xg, k, 6, seed=0, progress=False, groups=gv)
    assert np.isfinite(res["Z"]).all() and res["Z"].shape == (6, k, k - 1)
bad = Xg.copy()
bad[5] = np.nan
try:
    resampled_archetypes(bad, 3, 2, progress=False)
    raise AssertionError("a row with no value was accepted")
except ValueError:
    pass
t = localization_test(Xg, 3, n_boot=10, n_null=9, seed=0, n_jobs=1, progress=False, groups=gv)
assert 0 < t["p"] <= 1 and np.isfinite(t["null"]["entropy"]).all()
print("NaN and groups together: test runs (k = 3, p = %.2f over %d copies)" % (t["p"], t["n_null"]))

if not FULL:     # quick run: one test on a 3-corner simplex and one on a cloud with no structure
    p_s = localization_test(simplex(3)(np.random.default_rng(1000)), 3, seed=0, progress=False, **KWQ)["p"]
    p_g = localization_test(gaussian(np.random.default_rng(1000)), 3, seed=0, progress=False, **KWQ)["p"]
    print("smoke: 3-corner simplex p = %.3f, correlated Gaussian p = %.3f (rates: --full)" % (p_s, p_g))
    assert p_s <= 0.05 < p_g
    print("ok")
    sys.exit()

# 3. false-positive and detection rates
print("%-44s %3s %6s %8s" % ("share with p <= 0.05", "k", "runs", "share"))
out = {}
for name, make, k, reps in [("correlated Gaussian (no structure)", gaussian, 3, R),
                            ("lognormal marginals, Gaussian copula", lognormal, 3, R),
                            ("correlated Gaussian (no structure)", gaussian, 4, R // 2),
                            ("3-corner simplex, noise 0.15", simplex(3), 3, max(10, R // 4)),
                            ("4-corner simplex, noise 0.15", simplex(4), 4, max(10, R // 4))]:
    t0 = time.time()
    hits = sum(localization_test(make(np.random.default_rng(1000 + i)), k, seed=i, progress=False, **KW)["p"] <= 0.05
               for i in range(reps))
    out[name, k] = (hits / reps, reps)
    print("%-44s %3d %6d %8.3f   %.0f s" % (name, k, reps, hits / reps, time.time() - t0), flush=True)


# 5. visits and gaps: false-positive rate and power with rows resampled singly and with groups=
def visit_rate(make, share, use_groups, reps):
    hits = 0
    for i in range(reps):
        rng = np.random.default_rng(2000 + i)
        X, g = make(rng)
        X = with_gaps(X, share, rng)
        keep = np.isnan(X).mean(axis=1) <= 0.5          # rows `prepare(max_missing=0.5)` would keep
        p = localization_test(X[keep], 3, seed=i, progress=False,
                              groups=g[keep] if use_groups else None, **KWV)["p"]
        hits += p <= 0.05
    return hits / reps


print("\nperson-visit tables, %d people x %d visits, %d features, k = 3; %d resamples, %d copies, %d runs"
      % (NP, NV, DV, KWV["n_boot"], KWV["n_null"], RV))
print("%-42s %8s %6s %8s" % ("share with p <= 0.05", "missing", "groups", "share"))
vis = {}
for name, make, cells in [("no corners, strong within-person (null)", visits_cloud, [(0.0, False), (0.0, True), (0.1, True), (0.3, True)]),
                          ("3-corner simplex (power)", visits_simplex, [(0.0, False), (0.0, True), (0.1, True), (0.3, True)])]:
    for share, use_groups in cells:
        t0 = time.time()
        vis[name, share, use_groups] = visit_rate(make, share, use_groups, RV)
        print("%-42s %7.0f%% %6s %8.3f   %.0f s" % (name, 100 * share, "yes" if use_groups else "no",
                                                    vis[name, share, use_groups], time.time() - t0), flush=True)

# 4. one test at the defaults
if True:
    t0 = time.time()
    res = localization_test(simplex(3)(np.random.default_rng(2)), 3, progress=False)
    print("defaults (300 resamples, 200 draws), k = 3, %d rows: %.0f s, p = %.4f, entropy %.3f against "
          "a null median of %.3f" % (N, time.time() - t0, res["p"], res["observed"]["entropy"],
                                     np.median(res["null"]["entropy"])))

for (name, k), (share, reps) in out.items():
    if "simplex" in name:
        assert share >= 0.8, (name, k, share)
    else:       # 0.05 plus three binomial standard errors at this number of runs
        assert share <= 0.05 + 3 * np.sqrt(0.05 * 0.95 / reps), (name, k, share)
upper = 0.05 + 3 * np.sqrt(0.05 * 0.95 / RV)      # 0.05 plus three binomial standard errors
for (name, share, use_groups), rate in vis.items():
    if "null" in name and use_groups:
        assert rate <= upper, (name, share, rate)         # calibrated with groups, with and without gaps
    elif "null" in name:
        assert rate > upper, (name, share, rate)          # rows resampled singly: far too many calls
    else:
        assert use_groups is False or rate > upper, (name, share, rate)    # a simplex is found, at every gap level
print("ok")
