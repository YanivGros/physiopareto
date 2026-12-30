"""Sanity of physiopareto.prepare on a simulated cohort: options, z-scoring, covariate
adjustment, outliers, PCA, scree null, fit space, design matrices, correlation helpers.

Run from the repo root: uv run python checks/check_prepare.py
"""

import numpy as np

from physiopareto import prepare as P
from physiopareto.simulate import simulate_cohort

df = simulate_cohort(n=2000)
feats = [f"trait_{i}" for i in range(1, 9)] + ["skewed_trait"]

# 1. prepare ----------------------------------------------------------------
cases = {
    "no options": {},
    "log1p transform": {"transforms": {"skewed_trait": "log1p"}},
    "covariates age, sex": {"covariates": ["age", "sex"]},
    "robust_z remove": {"outlier_method": "robust_z", "outlier_action": "remove"},
    "robust_z winsorize": {"outlier_method": "robust_z", "outlier_action": "winsorize"},
    "mahalanobis 0.001": {"outlier_method": "mahalanobis", "outlier_threshold": 0.001},
}
prepared = {}
for name, kw in cases.items():
    p = P.prepare(df, feats, **kw)
    prepared[name] = p
    assert p.X.shape == (len(p.rows), len(feats)) and np.isfinite(p.X).all(), name
    z = (p.values.to_numpy() - p.scaling["center"].to_numpy()) / p.scaling["scale"].to_numpy()
    zerr = float(np.abs(z - p.X).max())
    mu, sd = float(np.abs(p.X.mean(0)).max()), float(np.abs(p.X.std(0) - 1).max())
    print(f"prepare[{name}]: n_fit={p.info['n_fit']}, n_flagged={p.info['n_flagged']}, "
          f"|mean| {mu:.1e}, |sd-1| {sd:.1e}, |(values-center)/scale - X| {zerr:.1e}")
    assert zerr < 1e-9 and mu < 1e-9 and sd < 1e-6, name
assert prepared["robust_z remove"].info["n_flagged"] > 0
assert prepared["mahalanobis 0.001"].info["n_flagged"] > 0
assert len(prepared["robust_z winsorize"].rows) == len(prepared["no options"].rows)

p = prepared["covariates age, sex"]
age = df["age"].to_numpy()[p.rows]
r_age = float(np.abs([np.corrcoef(age, p.X[:, j])[0, 1] for j in range(len(feats))]).max())
r_raw = float(np.abs([np.corrcoef(age, prepared["no options"].X[:, j])[0, 1] for j in range(len(feats))]).max())
print(f"covariates: largest |r(age, feature)| {r_raw:.3f} before, {r_age:.1e} after")
assert r_age < 1e-9 < r_raw

# misspelled options and infinite values raise instead of passing through
dfi = df.copy()
dfi.loc[3, "trait_1"] = np.inf
for tab, kw in ((df, {"transforms": {"skewed_trait": "log"}}), (df, {"outlier_method": "robust-z"}),
                (df, {"outlier_method": "robust_z", "outlier_action": "winsorise"}),
                (dfi, {}), (dfi.assign(trait_2=df["trait_2"].where(df.index != 5)), {"max_missing": 0.5})):
    try:
        P.prepare(tab, feats, **kw)
    except ValueError as e:
        print("raises:", e)
        continue
    raise AssertionError(kw)

# 2. PCA, scree null, fit_space, n_components_for -------------------------------
X = prepared["no options"].X
pc = P.pca(X)
ex = np.asarray(pc.explained)
print(f"pca explained: {np.round(ex, 3).tolist()}")
assert (np.diff(ex) <= 1e-12).all() and abs(ex.sum() - 1) < 1e-9

sn = P.scree_null(X, n_perm=5, seed=1, progress=False)
print(f"scree_null n_signal = {sn['n_signal']} (4 true corners -> 3 expected)")
assert sn["n_signal"] >= 3

Xf, basis = P.fit_space(X, "features")
assert basis is None and np.array_equal(Xf, X)
Xp, basis = P.fit_space(X, "pca", n_components=5, drop_pcs=(0,))
print(f"fit_space pca 5 comps, drop PC1: {Xp.shape}, basis {basis.shape}")
assert Xp.shape[0] == len(X) and Xp.shape[1] == 4
Xw, bw = P.fit_space(np.random.default_rng(0).normal(size=(20, 30)), "pca")      # rows < features
assert Xw.shape == (20, 20) and bw.shape == (20, 30)
nc = [P.n_components_for(ex, t) for t in (0.5, 0.9, 0.99)]
print(f"n_components_for 0.5/0.9/0.99 = {nc}")
assert nc == sorted(nc)

# 3. design_from_spec reproduces _design_matrix --------------------------------
sub = df.iloc[p.rows]
cov = ["age", "sex", "session_id"]
D_ref = P._design_matrix(sub, cov)
D_new, ok = P.design_from_spec(sub, P.design_spec(sub, cov))
d = float(np.abs(D_new - D_ref).max())
print(f"design_from_spec vs _design_matrix: max |diff| = {d:.3g}")
assert ok.all() and d == 0

# 4. profile_columns, correlation helpers ---------------------------------------
prof = P.profile_columns(df)
num = prof.index[prof["kind"] == "continuous"].tolist()
kept = P.prune_correlated(df, num, 0.5)
R = np.abs(np.corrcoef(df[kept].to_numpy(), rowvar=False))
np.fill_diagonal(R, 0)
print(f"prune_correlated(0.5): kept {len(kept)} of {len(num)}, largest |r| among kept {R.max():.3f}")
assert set(kept) <= set(num) and R.max() < 0.5
assert np.allclose(P.fast_corr(df, num), np.corrcoef(df[num].to_numpy(), rowvar=False))
hp = P.high_correlation_pairs(df, num, 0.3)
print(f"high_correlation_pairs(0.3): {len(hp)} pairs")

print("ok")
