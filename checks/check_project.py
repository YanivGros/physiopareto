"""Sanity of physiopareto.project: placing a new cohort, row-dropping counts, the round trip on
the reference's own rows, simplex weights, the range check and the projection summary.

Solver-free: the archetypes are extreme rows of the prepared matrix.
Run from the repo root: uv run python checks/check_project.py
"""

import numpy as np

from physiopareto import prepare as prep_mod
from physiopareto import project as new
from physiopareto.simulate import simulate_cohort

feats = [f"trait_{i}" for i in range(1, 9)] + ["skewed_trait"]
tf = {"skewed_trait": "log1p"}


def extreme_rows(M, scale=1.0):
    """4 rows of M: the extremes of the first two columns (min and max of each)."""
    idx = [M[:, 0].argmin(), M[:, 0].argmax(), M[:, 1].argmin(), M[:, 1].argmax()]
    assert len(set(idx)) == 4
    return scale * M[idx]


def check_placed(label, res, k):
    A = res["A"]
    assert A.shape == (len(res["rows"]), k) and (A >= -1e-12).all()
    assert np.abs(A.sum(1) - 1).max() < 1e-9 and (res["outside"] >= -1e-12).all()
    print(f"{label}: {len(res['rows'])} of {res['n_input']} rows placed, "
          f"{(res['outside'] < 1e-6).mean():.0%} inside")


ref = simulate_cohort(n=2000, seed=0)
cohort = simulate_cohort(n=400, seed=1)
cases = {"no covariates": [], "covariates age, sex": ["age", "sex"]}
preps = {name: prep_mod.prepare(ref, features=feats, transforms=tf, covariates=cov)
         for name, cov in cases.items()}

# 1. a new cohort, feature space and PCA space; edge cases in the new table ------
edge = cohort.copy()
edge.loc[edge.index[[5, 17, 40]], "trait_3"] = np.nan
edge.loc[edge.index[[60, 61]], "skewed_trait"] = -1.0
edge["sex"] = edge["sex"].astype(object)
edge.loc[edge.index[[100, 101, 102, 103, 104]], "sex"] = "X"
for name, cov in cases.items():
    pn = preps[name]
    Xp, basis = prep_mod.fit_space(pn.X, "pca", 4)
    check_placed(f"project[{name}, features]", new.project(cohort, pn, extreme_rows(pn.X)), 4)
    check_placed(f"project[{name}, PCA 4]", new.project(cohort, pn, extreme_rows(Xp), components=basis), 4)
    res = new.project(edge, pn, extreme_rows(pn.X))
    assert res["n_missing"] == 3 and res["n_negative"] == 2, res
    assert res["n_covariate"] == (5 if cov else 0), res["n_covariate"]
    assert len(res["rows"]) == 400 - 3 - 2 - (5 if cov else 0)
    print(f"  edge cases: missing 3, negative 2, covariate {5 if cov else 0} dropped as expected")

# 2. round trip: the reference's own table ------------------------------------
for name, pn in preps.items():
    Xp, basis = prep_mod.fit_space(pn.X, "pca", 3)
    Zp = extreme_rows(Xp, scale=1.5)
    res = new.project(ref, pn, Zp, components=basis)
    assert np.array_equal(res["rows"], pn.rows)
    d1, d2 = float(np.abs(res["Xz"] - pn.X).max()), float(np.abs(res["Xfit"] - Xp).max())
    inside = res["outside"] < 1e-6
    rec = np.abs(res["A"][inside] @ Zp - res["Xfit"][inside])
    print(f"round trip[{name}]: |Xz - prep.X| {d1:.2g}, |Xfit - PCA scores| {d2:.2g}, "
          f"{inside.sum()} of {len(inside)} inside, reconstruction error {rec.max():.2g}")
    assert d1 < 1e-9 and d2 < 1e-9 and inside.sum() > 0 and rec.max() < 1e-6

# 3. simplex_weights, outside_distance ----------------------------------------
pn = preps["no covariates"]
Z = extreme_rows(pn.X)
A = new.simplex_weights(pn.X, Z)
dev = float(np.abs(A.sum(axis=1) - 1).max())
A_z = new.simplex_weights(Z, Z)
d_id = float(np.abs(A_z - np.eye(len(Z))).max())
out_z = new.outside_distance(Z, A_z, Z)
print(f"simplex_weights: min {A.min():.3g}, |row sum - 1| {dev:.3g}; at the archetypes |A - I| {d_id:.3g}, "
      f"outside {out_z.max():.3g}")
assert (A >= 0).all() and dev < 1e-12 and d_id < 1e-6 and out_z.max() < 1e-6

# 4. range_check, projection_summary ------------------------------------------
same = ref.sample(400, random_state=0)
scaled = same.copy()
scaled["trait_2"] = scaled["trait_2"] * 1000
flags = new.range_check(scaled, ref, feats)
print(f"range_check flags: {flags}")
assert len(flags) == 1 and flags[0].startswith("trait_2 ")
assert new.range_check(same, ref, feats) == []

r = new.project(ref, pn, Z)
q = new.project(cohort, pn, Z)
groups = np.random.default_rng(0).choice(["g1", "g2", "g3"], size=len(q["rows"]))
s, t = new.projection_summary(r["A"], r["outside"], q["A"], q["outside"], groups, [f"A{i + 1}" for i in range(4)])
print(f"projection_summary: {s.shape[0]} rows (reference + 3 groups) x {s.shape[1]} cols; {len(t)} tests, "
      f"p_adj in [{t['p_adj'].min():.3g}, {t['p_adj'].max():.3g}]")
assert len(s) == 4 and t["p_adj"].between(0, 1).all()

print("ok")
