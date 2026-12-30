"""Fitting on measured entries: how well the archetypes of the full table are recovered when
entries are missing, against the two usual alternatives (drop incomplete rows; fill with the
column mean).

A simulated simplex is fitted once complete (the reference). Entries are then removed in four
ways and the table is refitted three ways. The score is the largest distance, in z units,
between a refitted archetype and its match in the reference, averaged over simulated tables.

Run from the repo root: uv run python checks/check_missing.py   (a few seconds: each NaN-aware step
on one 600-row table)
uv run python checks/check_missing.py --full   (2,000 rows, plus the pattern table, the yardstick,
the coreset path, least-squares PCA scores and the k scan; a few minutes)
"""

import os
import sys

if "--full" not in sys.argv:       # quick run: one process; a worker pool takes seconds to start
    os.environ.setdefault("PHYSIOPARETO_JOBS", "1")

import numpy as np
import pandas as pd
from joblib import delayed

from physiopareto import prepare as prep_mod
from physiopareto._util import N_JOBS, align, run_parallel
from physiopareto.solver import (
    _pcha_masked,
    completed,
    fit_archetypes,
    fit_once,
    weights_on,
)

FULL = "--full" in sys.argv
N, D, K, NOISE, TABLES = (2000 if FULL else 600), 6, 4, 0.15, 3
FIT = dict(exact=True, n_restarts=5 if FULL else 2, progress=False)
FIT3 = dict(exact=True, n_restarts=3, progress=False)   # the pattern table, as recorded


def table(seed):
    rng = np.random.default_rng(seed)
    Z = rng.normal(0, 2, size=(K, D))
    X = rng.dirichlet([0.8] * K, size=N) @ Z + NOISE * rng.normal(size=(N, D))
    return (X - X.mean(0)) / X.std(0)


def at_random(share):
    return lambda X, rng: rng.random(X.shape) < share


def one_feature(X, rng):            # a lab that was ordered for half of the people
    gone = np.zeros(X.shape, bool)
    gone[rng.random(len(X)) < 0.5, 0] = True
    return gone


def high_values(X, rng):            # a value is missing more often the higher it is
    p = 0.6 / (1 + np.exp(-2 * X))
    return rng.random(X.shape) < p


def worst(Zref, Z):
    return float(np.sqrt(((align(Zref, Z) - Zref) ** 2).sum(axis=1)).max())


patterns = {"10% of entries at random": at_random(0.1), "30% of entries at random": at_random(0.3),
            "one feature missing in half the rows": one_feature,
            "missing more often when high": high_values}
if FULL:
    print("largest archetype shift from the complete-table fit, z units (mean of %d tables)" % TABLES)
    print("%-38s %9s %9s | %9s %9s %9s" % ("", "entries", "complete", "measured", "complete", "column"))
    print("%-38s %9s %9s | %9s %9s %9s" % ("pattern", "missing", "rows", "entries", "rows only", "mean"))


def one(name, s):
    """One simulated table under one pattern: the three refits against the complete-table fit."""
    X = table(s)
    ref = fit_archetypes(X, K, **FIT3)
    gone = patterns[name](X, np.random.default_rng(100 + s))
    gone[gone.all(axis=1), 0] = False                    # keep one feature in every row
    Xm = np.where(gone, np.nan, X)
    full_rows = ~gone.any(axis=1)
    masked = fit_archetypes(Xm, K, **FIT3)
    cc = fit_archetypes(X[full_rows], K, **FIT3) if full_rows.sum() > 5 * K else None
    filled = fit_archetypes(np.where(gone, np.nanmean(Xm, axis=0), X), K, **FIT3)
    return (gone.mean(), full_rows.mean(), worst(ref.Z, masked.Z),
            worst(ref.Z, cc.Z) if cc else np.nan, worst(ref.Z, filled.Z))


def yardstick(s):
    X = table(s)
    ref = fit_archetypes(X, K, **FIT3)
    rng = np.random.default_rng(200 + s)
    half = worst(ref.Z, fit_archetypes(X[rng.random(N) < 0.5], K, **FIT3).Z)
    Xm = np.where(rng.random(X.shape) < 0.3, np.nan, X)
    f = fit_archetypes(Xm, K, **FIT3)
    return half, f.rss / float(np.nansum((Xm - weights_on(Xm, ref.Z) @ ref.Z) ** 2))


if FULL:
    # one process per table; the fits inside each then run their restarts in sequence
    jobs = [(name, s) for name in patterns for s in range(TABLES)]
    tasks = [delayed(one)(*j) for j in jobs] + [delayed(yardstick)(s) for s in range(TABLES)]
    done = run_parallel(tasks, len(tasks), N_JOBS, "pattern table")
    res = {}
    for i, name in enumerate(patterns):
        m = np.nanmean(np.array(done[i * TABLES:(i + 1) * TABLES]), axis=0)
        res[name] = m
        print("%-38s %8.0f%% %8.0f%% | %9.3f %9.3f %9.3f" % (name, 100 * m[0], 100 * m[1], *m[2:]), flush=True)

    # measured-entries fitting should beat both alternatives when entries go missing at random
    for name in list(patterns)[:3]:
        assert res[name][2] <= res[name][3] + 0.02 and res[name][2] <= res[name][4] + 0.02, (name, res[name])

    # Two readings of those shifts. A yardstick: the shift when a complete table is refitted on a
    # random half of its rows. And the residual on the measured entries of the fitted archetypes
    # over that of the complete-table archetypes: near 1 means the two describe the measured
    # data equally well, so the shift is within what the remaining data can tell apart.
    half, ratio = zip(*done[len(jobs):])
    print("yardstick, complete table refitted on half its rows: %.3f" % np.mean(half))
    print("30%% at random: residual of the fitted archetypes / of the complete-table archetypes, "
          "on the measured entries: %.4f to %.4f" % (min(ratio), max(ratio)))
    assert max(ratio) <= 1.05, ratio
else:
    print("pattern table and yardstick skipped (run with --full)")

# a table without NaN goes through the old path untouched; with NaN the loss never rises
X = table(0)
rng = np.random.default_rng(0)
Xm = np.where(rng.random(X.shape) < 0.3, np.nan, X)
M = np.isfinite(Xm).astype(float)
X0 = np.where(M > 0, Xm - np.nanmean(Xm, axis=0), 0.0)
hist = []
for it in (5, 10, 20, 40, 80, 160):
    Z, A = _pcha_masked(X0, M, K, np.random.default_rng(1), np.ones(N), 0.0, it, 0.0)
    hist.append(float((M * (X0 - A @ Z) ** 2).sum()))
print("measured-entry loss after 5, 10, 20, 40, 80, 160 iterations:", np.round(hist, 2))
assert all(np.diff(hist) <= 1e-9 * hist[0]), hist

# weights of rows with missing features on fixed archetypes
ref = fit_archetypes(X, K, **FIT)
W = weights_on(Xm, ref.Z)
whole = np.isfinite(Xm).all(axis=1)
print("weights_on with NaN: min %.1e, |row sum - 1| %.1e, complete rows vs the complete-table call %.1e"
      % (W.min(), np.abs(W.sum(1) - 1).max(), np.abs(W[whole] - weights_on(X[whole], ref.Z)).max()))
assert W.min() >= 0 and np.abs(W.sum(1) - 1).max() < 1e-9
assert np.abs(W[whole] - weights_on(X[whole], ref.Z)).max() < 1e-6
err = np.abs(W - ref.A)[~whole]
print("  rows with missing features: mean |weight - complete-table weight| = %.3f" % err.mean())
Xc = completed(Xm, W, ref.Z)
assert np.isfinite(Xc).all() and np.array_equal(Xc[np.isfinite(Xm)], Xm[np.isfinite(Xm)])

# rss and variance explained count measured entries only
Z, A, rss = fit_once(Xm, K, 3)
assert abs(rss - np.nansum((Xm - A @ Z) ** 2)) < 1e-9
f = fit_archetypes(Xm, K, **FIT)
print("30%% missing: variance explained over measured entries %.4f (complete table %.4f), observed share %.3f"
      % (f.varexpl, ref.varexpl, f.observed))

if FULL:
    # coreset path at n = 5,000 with 20% missing
    rng = np.random.default_rng(5)
    Zt = rng.normal(0, 2, size=(K, D))
    Xb = rng.dirichlet([0.8] * K, size=5000) @ Zt + NOISE * rng.normal(size=(5000, D))
    Xb = (Xb - Xb.mean(0)) / Xb.std(0)
    Xbm = np.where(rng.random(Xb.shape) < 0.2, np.nan, Xb)
    fb, fbm, fbx = fit_archetypes(Xb, K, **FIT), fit_archetypes(Xbm, K, progress=False), fit_archetypes(Xbm, K, **FIT)
    print("n = 5,000, 20%% missing: largest shift from the complete-table fit, %s %.3f, all rows %.3f"
          % (fbm.mode, worst(fb.Z, fbm.Z), worst(fb.Z, fbx.Z)))
    assert worst(fb.Z, fbm.Z) < worst(fb.Z, fbx.Z) + 0.3
else:
    print("coreset path skipped (--full)")

# prepare(max_missing=...)
df = pd.DataFrame(X, columns=[f"f{i}" for i in range(D)])
df["age"] = rng.normal(50, 10, N)
dfm = df.copy()
dfm[[f"f{i}" for i in range(D)]] = Xm
feats = [f"f{i}" for i in range(D)]
p0 = prep_mod.prepare(dfm, feats)
p1 = prep_mod.prepare(dfm, feats, max_missing=0.5, covariates=["age"], outlier_method="robust_z")
print("prepare: complete rows %d; with max_missing=0.5 rows %d, rows with a missing feature %d, missing share %.3f"
      % (p0.info["n_fit"], p1.info["n_fit"], p1.info["n_rows_with_missing"], p1.info["missing_share"]))
assert p1.info["n_fit"] > p0.info["n_fit"] and np.isnan(p1.X).any()
assert np.allclose(np.nanmean(p1.X, axis=0), 0, atol=1e-9) and np.allclose(np.nanstd(p1.X, axis=0), 1)
same = prep_mod.prepare(df, feats, max_missing=0.5)       # nothing missing: the ordinary path
assert np.array_equal(same.X, prep_mod.prepare(df, feats).X)

# ---- the steps after the fit, on the 30%-missing table against the complete one ----------
from physiopareto import project as proj_mod
from physiopareto.prepare import fit_space, pca
from physiopareto.read import distances, enrichment, kernel_weights
from physiopareto.select import k_scan, suggest_k
from physiopareto.test import t_ratio_test

# PCA: pairwise-complete covariance; rows with gaps get their expected scores
r0, r1 = pca(X), pca(Xm)
cos = np.abs((r0.components * r1.components).sum(axis=1))
print("PCA, 30%% missing: largest |explained - complete| %.3f, smallest |cos| of a loading with its complete-table one %.3f"
      % (np.abs(r0.explained - r1.explained).max(), cos.min()))
assert np.abs(r0.explained - r1.explained).max() < 0.02 and cos[:K - 1].min() > 0.95
S0, B0 = fit_space(X, "pca", K - 1)
S1, B1 = fit_space(Xm, "pca", K - 1)
sign = np.sign((B0 * B1).sum(axis=1))
S1 = S1 * sign
Xc = Xm - np.nanmean(Xm, axis=0)
gap = ~whole
refp = fit_archetypes(S0, K, **FIT)
shift = worst(refp.Z, fit_archetypes(S1, K, **FIT).Z)
print("  rows with gaps, rms score error of the expected scores %.3f; largest archetype shift in PCA space %.3f"
      % (np.sqrt(((S1 - S0)[gap] ** 2).mean()), shift))
assert np.isfinite(S1).all() and shift < 2.0
if FULL:        # the rejected alternative: least-squares scores turn gaps into extreme points
    Sls = np.vstack([Xc[i, np.isfinite(Xc[i])] @ np.linalg.pinv(B1[:, np.isfinite(Xc[i])]) for i in range(N)]) * sign
    shift_ls = worst(refp.Z, fit_archetypes(Sls, K, **FIT).Z)
    print("  least-squares scores instead: rms score error %.3f, largest archetype shift %.3f"
          % (np.sqrt(((Sls - S0)[gap] ** 2).mean()), shift_ls))
    assert shift <= shift_ls

if FULL:
    # k scan: the IC and the suggestion
    ks = range(3, 6)
    sc0, sc1 = k_scan(X, ks, n_restarts=2, n_bootstrap=8, progress=False), k_scan(Xm, ks, n_restarts=2, n_bootstrap=8, progress=False)
    print("k scan, complete:    IC %s varexpl %s -> k = %d" % (np.round(sc0["IC"].to_numpy(), 1),
          np.round(sc0["varexpl"].to_numpy(), 3), suggest_k(sc0)["suggested"]))
    print("k scan, 30%% missing: IC %s varexpl %s -> k = %d" % (np.round(sc1["IC"].to_numpy(), 1),
          np.round(sc1["varexpl"].to_numpy(), 3), suggest_k(sc1)["suggested"]))
    assert suggest_k(sc1)["ic_minimum"] == K == suggest_k(sc0)["ic_minimum"]
else:
    print("k scan skipped (--full)")

# t-ratio test: a simplex with gaps is detected in feature space; a table with no structure and
# the same gaps is not. The PCA-space p is printed, not asserted: with 30% missing one draw of 400 rows
# gave 0.49 and one of 500 rows 0.01, so use several draws there.
kw = dict(n_subsample=500, n_iter=49, n_draws=1, progress=False) if FULL else \
    dict(n_subsample=200, n_iter=19, n_draws=1, progress=False)     # p floor 0.02 / 0.05
cfg = dict(n_components=K - 1, drop_pcs=())
Xnull = np.where(np.isfinite(Xm), np.random.default_rng(9).normal(size=X.shape), np.nan)
t_real = t_ratio_test(Xm, K, **kw)[0].iloc[0]
t_null = t_ratio_test(Xnull, K, **kw)[0].iloc[0] if FULL else {"t_ratio_p": np.nan}
p_pca = [t_ratio_test(T, K, space_cfg=cfg, **kw)[0].iloc[0]["t_ratio_p"] for T in (X, Xm)] if FULL else [np.nan] * 2
print("t-ratio test, 30%% missing, feature space: simplex t %.3f (null median %.3f) p %.3f"
      % (t_real["t_ratio"], t_real["null_median"], t_real["t_ratio_p"])
      + ("; independent normal columns p %.3f" % t_null["t_ratio_p"] if FULL else ""))
if FULL:
    print("  PCA space, simplex: p %.3f complete, %.3f with 30%% missing" % tuple(p_pca))
assert t_real["t_ratio_p"] <= 0.05 and (not FULL or t_null["t_ratio_p"] > 0.05)

# read: distances, kernel weights and enrichment take the table with gaps
fm = fit_archetypes(Xm, K, **FIT)
Dm, Dc = distances(Xm, fm.Z, fm.A), distances(X, fm.Z)
r_d = np.corrcoef(Dm[gap].ravel(), Dc[gap].ravel())[0, 1]
Wk, _ = kernel_weights(Xm, fm.Z, A=fm.A)
meta = pd.DataFrame({"held_out": X[:, 0] + rng.normal(size=N), "noise": rng.normal(size=N)})
st, _ = enrichment(Dm, meta, X=Xm, add_control=False)
print("read: rows with gaps, r of distance to archetypes with the complete-table distance %.3f; "
      "enrichment smallest p_bh, held-out %.1e, noise %.2f"
      % (r_d, st[st.variable == "held_out"].p_bh.min(), st[st.variable == "noise"].p_bh.min()))
assert np.isfinite(Dm).all() and np.isfinite(Wk).all() and r_d > 0.8
assert np.array_equal(distances(Xm, fm.Z), distances(completed(Xm, weights_on(Xm, fm.Z), fm.Z), fm.Z))
assert st[st.variable == "held_out"].p_bh.min() < 1e-6 and st["r2_from_fitted"].notna().all()

# project: new rows with gaps on fixed archetypes
pc = prep_mod.prepare(df, feats)
fc = fit_archetypes(pc.X, K, **FIT)
out0 = proj_mod.project(dfm, pc, fc.Z)
out1 = proj_mod.project(dfm, pc, fc.Z, max_missing=0.5)
full = proj_mod.project(df, pc, fc.Z)
i1 = np.isin(out1["rows"], out0["rows"])
g1 = ~i1
dA = np.abs(out1["A"][g1] - full["A"][out1["rows"][g1]]).mean()
print("project: complete rows %d, with max_missing=0.5 %d; rows with gaps, mean |weight - complete-row weight| %.3f; "
      "median outside %.3f (complete rows %.3f)" % (len(out0["rows"]), len(out1["rows"]), dA,
      np.median(out1["outside"][g1]), np.median(out1["outside"][i1])))
assert np.allclose(out1["A"][i1], out0["A"], atol=1e-6) and len(out1["rows"]) > len(out0["rows"])
assert np.abs(out1["A"].sum(1) - 1).max() < 1e-6 and dA < 0.15
_, Bc = fit_space(pc.X, "pca", K - 1)
fp = fit_archetypes(fit_space(pc.X, "pca", K - 1)[0], K, **FIT)
op1, opf = proj_mod.project(dfm, pc, fp.Z, Bc, max_missing=0.5), proj_mod.project(df, pc, fp.Z, Bc)
dP = np.abs(op1["A"][g1] - opf["A"][op1["rows"][g1]]).mean()
print("  PCA space: rows with gaps, mean |weight - complete-row weight| %.3f" % dP)
assert np.isfinite(op1["Xfit"]).all() and dP < 0.15
print("ok")
