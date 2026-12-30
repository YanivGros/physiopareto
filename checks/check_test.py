"""Sanity of physiopareto.test: t_ratio on hand-picked corners, summarize_significance on
hand-made tables, and the permutation test on a simulated simplex and a cloud with no corners.

Run from the repo root: uv run python checks/check_test.py
"""

import os

os.environ.setdefault("PHYSIOPARETO_JOBS", "1")     # no worker pool to start

import numpy as np
import pandas as pd

from physiopareto import test as new

rng = np.random.default_rng(0)

# 1. t_ratio, exact against the original ----------------------------------------
print("== t_ratio ==")
X5 = rng.normal(size=(500, 5))
X5 = X5 + 0.3 * X5[:, [0]] * X5[:, [1]]
cases = {
    "k = d + 1 (full simplex, d=5)": X5[rng.choice(500, 6, replace=False)],
    "k < d + 1 (k=3, d=5)": X5[rng.choice(500, 3, replace=False)],
    "k = 2 (d=5)": X5[rng.choice(500, 2, replace=False)],
}
for name, Z in cases.items():
    a = new.t_ratio(X5, Z)
    print(f"  {name:<34s} {a:.6g}")
    assert np.isfinite(a) and a > 0, name
Zdup = X5[[3, 3, 3, 3, 3, 3]]
for name, Z in {"degenerate, k = d + 1": Zdup, "degenerate, k = 3": Zdup[:3]}.items():
    a = new.t_ratio(X5, Z)
    print(f"  {name:<34s} {a}")
    assert np.isnan(a), name

# 2. summarize_significance, exact against the original --------------------------
print("\n== summarize_significance ==")
sub = pd.DataFrame({"draw": [0, 1, 2], "n_rows": 1000, "n_iter": [200, 200, 199],
                    "subsampled": True, "t_ratio": [0.6, 0.55, 0.62],
                    "null_median": [0.2, 0.21, 0.19], "t_ratio_p": [1 / 201, 3 / 201, 1 / 200],
                    "rss_p": [0.01, 0.02, 0.03]})
full = pd.DataFrame({"draw": [0, 1, 2], "n_rows": 800, "n_iter": [60, 60, 59],
                     "subsampled": False, "t_ratio": [0.6, 0.55, 0.62],
                     "null_median": [0.2, 0.21, 0.19], "t_ratio_p": [1 / 61, 3 / 61, 4 / 60],
                     "rss_p": [0.01, 0.02, 0.03]})
for name, tab in {"subsampled=True": sub, "subsampled=False": full}.items():
    a = new.summarize_significance(tab)
    print(f"  {name}: {a}")
    assert 0 < a["p"] <= 1, name
    if name == "subsampled=True":   # Rueger's rule: 1.5 x the middle of three draws
        assert abs(a["p"] - 1.5 * 1 / 200) < 1e-12, a

# a draw whose observed t-ratio failed is not evidence: it leaves with its permutations
for tab in (sub, full):
    one = tab.assign(t_ratio_p=[np.nan, 0.5, np.nan])
    a, b = new.summarize_significance(one), new.summarize_significance(tab.iloc[[1]].assign(t_ratio_p=0.5))
    none = new.summarize_significance(tab.assign(t_ratio_p=np.nan))
    print(f"  one valid draw p = {a['p']:.3f}; no valid draw p = {none['p']}, supported {none['supported']}")
    assert a["p"] == b["p"] and np.isnan(none["p"]) and not none["supported"]
Xl = np.random.default_rng(1).normal(size=(200, 2))
Xl = np.column_stack([Xl, Xl[:, 1] - Xl[:, 0]])          # a log ratio beside its two logs: a flat hull
tab, nul = new.t_ratio_test(Xl, 4, n_iter=9, n_draws=2, progress=False)
a = new.summarize_significance(tab)
print("  flat table, k = 4:", a["label"])
assert np.isfinite(nul[0]["t_null"]).all() and np.isnan(a["p"]) and not a["supported"]
# one dimension: the ratio of lengths, and no test
assert abs(new.t_ratio(np.array([[0.0], [1], [4]]), np.array([[1.0], [3]])) - 0.5) < 1e-12
for kw1 in ({"null": "pc"}, {"space_cfg": {"n_components": 1, "drop_pcs": ()}}):
    try:
        new.t_ratio_test(X5, 2, n_iter=3, progress=False, **kw1)
    except ValueError:
        continue
    raise AssertionError("a 1-D fit space was tested")

# 3. solver-dependent parts --------------------------------------------------------
print("\n== t_ratio_test on simulated data (n=300, d=4, k=3, 19 permutations) ==")
n, d, k = 300, 4, 3
Zt = rng.normal(0, 2, size=(k, d))
A = rng.dirichlet([0.8] * k, size=n)
Xs = A @ Zt + 0.1 * rng.normal(size=(n, d))
Xs = (Xs - Xs.mean(0)) / Xs.std(0)
Xc = rng.normal(size=(n, d))
kw = {"n_subsample": 300, "n_iter": 19, "n_draws": 1, "progress": False}

tab, _ = new.t_ratio_test(Xs, k, **kw)
print("simplex:\n", tab.to_string())
s = new.summarize_significance(tab)
print(s)
assert s["p"] <= 0.05, s

tab_c, _ = new.t_ratio_test(Xc, k, **kw)
print("no corners:\n", tab_c.to_string())
s_c = new.summarize_significance(tab_c)
print(s_c)
assert s_c["p"] > 0.05, s_c

tab_p, _ = new.t_ratio_test(Xs, k, space_cfg={"n_components": 3, "drop_pcs": ()}, **{**kw, "n_iter": 9})
print("PCA space (3 components) on simplex:\n", tab_p.to_string())
assert np.isfinite(tab_p["t_ratio"]).all() and np.isfinite(tab_p["t_ratio_p"]).all()

# 4. the solver and the null ----------------------------------------------------------
print("\n== method x null on the simplex and on the cloud (19 permutations) ==")
p_cloud = []
for method in ("pcha", "sisal"):
    for null in ("features", "pc"):
        r = {}
        for name, X in (("simplex", Xs), ("no corners", Xc)):
            t = new.t_ratio_test(X, k, method=method, null=null, **kw)[0].iloc[0]
            r[name] = t
            print(f"  {method:5s} null={null:8s} {name:10s}: t = {t['t_ratio']:.3f}  "
                  f"null median {t['null_median']:.3f}  p = {t['t_ratio_p']:.3f}  rss_p = {t['rss_p']}")
        assert r["simplex"]["t_ratio_p"] <= 0.05, (method, null)
        p_cloud.append(r["no corners"]["t_ratio_p"])
        if method == "sisal":      # SISAL wraps the cloud: t >= 1, and no RSS
            assert r["simplex"]["t_ratio"] >= 0.99 and np.isnan(r["simplex"]["rss_p"])
        else:
            assert r["simplex"]["t_ratio"] <= 1.0
# the cloud is a null case, so any one p sits at the floor 1 time in 20, and the two SISAL rows
# share one observed fit. SISAL on this cloud is such a draw (p = 0.05 with both nulls); over
# 200 clouds (2026-12-17, n = 300, d = 4, k = 3, 19 permutations) SISAL rejected 0.05 of them
# with the feature null and 0.06 with the PC null (`check_null.py --full`). Asserted here for PCHA only.
assert p_cloud[0] > 0.05 and p_cloud[1] > 0.05, p_cloud
try:
    new.t_ratio_test(np.where(rng.random(Xs.shape) < 0.05, np.nan, Xs), k, method="sisal", **kw)
    raise AssertionError("SISAL accepted a table with gaps in feature space")
except ValueError as e:
    print("  SISAL with gaps in feature space:", e)

# 5. defaults unchanged, and the options -------------------------------------------------
print("\n== defaults against the values recorded before the options were added ==")
rec = np.random.default_rng(0)
Zr = rec.normal(0, 2, size=(k, d))
Xr = rec.dirichlet([0.8] * k, size=n) @ Zr
Xr = Xr + 0.1 * rec.normal(size=(n, d))
Xr = (Xr - Xr.mean(0)) / Xr.std(0)
kw5 = dict(n_subsample=150, n_iter=9, n_draws=2, seed=5, progress=False, n_jobs=1)
RECORDED = {      # (t_ratio, null_median) of draws 0 and 1; p = 0.1 for every draw
    "default": (dict(), [(0.736215274539783, 0.4704386256039807), (0.790393145251711, 0.47146569515214465)]),
    "pca": (dict(space_cfg={"n_components": 3, "drop_pcs": ()}),
            [(0.7444617607447471, 0.5090350842267802), (0.7907368013223742, 0.4795576423671134)]),
    "sisal": (dict(method="sisal"), [(0.9627815212118055, 1.27413795857954), (0.9993575193786394, 1.3127477570726487)]),
}
COLS = ["draw", "n_rows", "n_iter", "subsampled", "t_ratio", "null_median", "t_ratio_p", "rss_p", "method", "null"]
for name, (extra, want) in RECORDED.items():
    tab5, nul5 = new.t_ratio_test(Xr, k, **kw5, **extra)
    got = [tuple(r) for r in tab5[["t_ratio", "null_median"]].to_numpy()]
    assert np.allclose(got, want, rtol=0, atol=1e-12), (name, got)
    assert (tab5["t_ratio_p"] == 0.1).all() and list(tab5.columns) == COLS, name
    assert sorted(nul5[0]) == ["t_null", "t_obs"], name
    print(f"  {name:8s} t = {got[0][0]:.12f}, {got[1][0]:.12f}: as recorded")

print("\n== statistic='varexpl' in d = 12, no hull ==")
import scipy.spatial


def no_hull(*a, **kw_):
    raise AssertionError("qhull was called")


d12, n12 = 12, 150
Z12 = rng.normal(0, 2, size=(3, d12))
X12 = rng.dirichlet([0.8] * 3, size=n12) @ Z12 + 0.15 * rng.normal(size=(n12, d12))
X12 = (X12 - X12.mean(0)) / X12.std(0)
G12 = rng.normal(size=(n12, d12))
kv = dict(n_subsample=n12, n_iter=39, n_draws=1, progress=False, n_jobs=1, statistic="varexpl")
real_hull = scipy.spatial.ConvexHull
scipy.spatial.ConvexHull = no_hull
try:
    tv, nv = new.t_ratio_test(X12, 3, **kv)
    tg, _ = new.t_ratio_test(G12, 3, **{**kv, "n_iter": 9})
    tpc, _ = new.t_ratio_test(X12, 3, space_cfg={"n_components": 3, "drop_pcs": ()}, **{**kv, "n_iter": 19})
finally:
    scipy.spatial.ConvexHull = real_hull
print(tv.drop(columns=["subsampled"]).to_string())
r = tv.iloc[0]
assert np.isnan(r["t_ratio"]) and np.isnan(r["t_ratio_p"]) and r["n_iter"] == r["varexpl_n_iter"] == 39
assert 0 < r["varexpl_null_median"] < r["varexpl"] <= 1 and r["varexpl_p"] <= 0.05
assert abs(r["varexpl_p"] - r["rss_p"]) < 1e-12      # same total SS in every copy in feature space
assert len(nv[0]["varexpl_null"]) == 39
print("  Gaussian d = 12: varexpl %.3f, null median %.3f, p = %.3f" % tuple(tg.iloc[0][["varexpl", "varexpl_null_median", "varexpl_p"]]))
assert tg.iloc[0]["varexpl_p"] > 0.05
print("  simplex, PCA space: varexpl %.3f, null median %.3f, p = %.3f" % tuple(tpc.iloc[0][["varexpl", "varexpl_null_median", "varexpl_p"]]))
assert tpc.iloc[0]["varexpl_p"] <= 0.05
s_v = new.summarize_significance(tv, "varexpl")
print(" ", s_v)
assert s_v["supported"] and s_v["label"].endswith("(variance explained)")
try:
    new.summarize_significance(tab, "varexpl")
    raise AssertionError("no varexpl columns, no error")
except ValueError as e:
    print("  summarize_significance on a table without them:", e)

print("\n== statistic='both' in d = 4, SISAL ==")
tb, _ = new.t_ratio_test(Xs, k, statistic="both", **kw)
print(tb.drop(columns=["subsampled", "method"]).to_string())
assert np.isfinite(tb[["t_ratio", "t_ratio_p", "varexpl", "varexpl_p"]].to_numpy()).all()
assert tb["t_ratio"].iloc[0] == tab["t_ratio"].iloc[0] and tb["t_ratio_p"].iloc[0] == tab["t_ratio_p"].iloc[0]
tsb, _ = new.t_ratio_test(Xs, k, statistic="both", method="sisal", **kw)
assert np.isfinite(tsb["t_ratio_p"]).all() and np.isnan(tsb[["varexpl", "varexpl_p"]].to_numpy()).all()
try:
    new.t_ratio_test(Xs, k, statistic="varexpl", method="sisal", **kw)
    raise AssertionError("SISAL accepted statistic='varexpl'")
except ValueError as e:
    print("  SISAL with 'varexpl':", e)
for bad in (dict(statistic="x"), dict(subsample="x")):
    try:
        new.t_ratio_test(Xs, k, **bad, **kw)
        raise AssertionError(bad)
    except ValueError:
        pass
tvp, _ = new.t_ratio_test(Xs, k, statistic="varexpl", space_cfg={"n_components": 3, "drop_pcs": ()},
                          **{**kw, "n_iter": 9})
print("  PCA space, 'varexpl': p = %.2f; compared as a share of each copy's own total in PCA space"
      % tvp["varexpl_p"].iloc[0])
assert np.isfinite(tvp["varexpl_p"]).all()

print("\n== subsample='geometry' ==")
Xg = rng.standard_t(3, size=(2000, 4))
Xg = (Xg - Xg.mean(0)) / Xg.std(0)
idx = new.farthest_point_sample(Xg, 100, np.random.default_rng(3))
far = int(np.argmax(((Xg - Xg[idx[0]]) ** 2).sum(1)))
assert len(set(idx.tolist())) == 100 and idx[1] == far, (idx[:3], far)
mx = np.abs(Xg).max(1)      # the sample reaches the extremes a random one misses
assert np.sort(mx[idx])[-10:].mean() > np.sort(mx[np.random.default_rng(3).choice(2000, 100, replace=False)])[-10:].mean()
Xdup = np.vstack([Xg[:50], Xg[:50]])
assert len(set(new.farthest_point_sample(Xdup, 50, np.random.default_rng(0)).tolist())) == 50
tgeo, _ = new.t_ratio_test(Xg, k, n_subsample=200, n_iter=9, n_draws=2, progress=False, n_jobs=1,
                           subsample="geometry")
print(tgeo[["n_rows", "t_ratio", "null_median", "t_ratio_p"]].to_string())
assert (tgeo["n_rows"] == 200).all() and (tgeo["subsampled"]).all()
trnd, _ = new.t_ratio_test(Xg, k, n_subsample=200, n_iter=9, n_draws=2, progress=False, n_jobs=1)
assert tgeo["t_ratio"].iloc[0] != trnd["t_ratio"].iloc[0]
for what, call in {
        "groups": lambda: new.t_ratio_test(Xg, k, n_subsample=200, groups=np.arange(2000) // 4,
                                           subsample="geometry", progress=False, **{"n_iter": 3}),
        "NaN in feature space": lambda: new.t_ratio_test(np.where(rng.random(Xg.shape) < 0.05, np.nan, Xg), k,
                                                         n_subsample=200, subsample="geometry",
                                                         progress=False, n_iter=3)}.items():
    try:
        call()
        raise AssertionError(what)
    except ValueError as e:
        print("  geometry with %s: %s" % (what, e))
Xgn = np.where(rng.random(Xg.shape) < 0.05, np.nan, Xg)
tgn, _ = new.t_ratio_test(Xgn, k, n_subsample=200, n_iter=3, n_draws=1, progress=False, n_jobs=1,
                          subsample="geometry", space_cfg={"n_components": 3, "drop_pcs": ()})
assert tgn["n_rows"].iloc[0] == 200
print("  NaN in PCA space: ok, %d rows" % tgn["n_rows"].iloc[0])


print("\nok")
