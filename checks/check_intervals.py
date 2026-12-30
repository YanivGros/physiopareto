"""Bootstrap intervals of the archetypes in original units (read.archetype_intervals).

Part 1 (fast): the bounds equal percentiles of the refits taken to units one by one, in feature
space, in a full PCA basis and through a log1p transform; a real bootstrap's bounds bracket the fit.
Part 2 (--full): coverage of the true simulated corners by the 95% interval, over cohorts drawn
afresh, at several sample sizes. The interval is the spread of the fitted corner over resamples,
so it misses the noise-free corner when the fit is biased; this part measures by how much.

Run from the repo root: uv run python checks/check_intervals.py [--full]
"""

import sys
import types

import numpy as np
from scipy.optimize import linear_sum_assignment

from physiopareto import read as R
from physiopareto.prepare import fit_space, prepare
from physiopareto.select import bootstrap_archetypes
from physiopareto.simulate import simulate_cohort
from physiopareto.solver import fit_archetypes

FULL = "--full" in sys.argv

# 1. arithmetic against a per-draw loop ---------------------------------------------------
df = simulate_cohort(n=1500, d=6, k=3, seed=2)
feats = [f"trait_{i}" for i in range(1, 7)] + ["skewed_trait"]
prep = prepare(df, feats, transforms={"skewed_trait": "log1p"})
X = prep.X
rng = np.random.default_rng(0)
Z = X[rng.choice(len(X), 3, replace=False)]
boot = Z[None] + 0.2 * rng.normal(size=(200, *Z.shape))


def by_loop(boot_f, level=0.95):
    per = np.stack([R.z_to_units(R.archetype_tables(types.SimpleNamespace(Z=b, k=len(b)), None,
                                                    prep.scaling)[0], prep.scaling).to_numpy()
                    for b in boot_f])
    a = 100 * (1 - level) / 2
    return np.percentile(per, [a, 100 - a], axis=0)


lo, hi = R.archetype_intervals(boot, None, prep.scaling)
ref = by_loop(boot)
d = max(np.abs(lo.to_numpy() - ref[0]).max(), np.abs(hi.to_numpy() - ref[1]).max())
print(f"feature space vs per-draw loop: max |diff| = {d:.2g}")
assert d < 1e-9 and list(lo.columns) == feats and list(lo.index) == ["A0", "A1", "A2"]

Xp, basis = fit_space(X, "pca", len(feats))
bp = boot @ basis.T                                    # the same draws, as full-basis PCA scores
lop, hip = R.archetype_intervals(bp, basis, prep.scaling)
dp = max(np.abs(lop.to_numpy() - lo.to_numpy()).max(), np.abs(hip.to_numpy() - hi.to_numpy()).max())
print(f"full PCA basis vs feature space: max |diff| = {dp:.2g}")
assert dp < 1e-9
assert (lo["skewed_trait"] > -1).all()                 # expm1 of anything is above -1
lo50, hi50 = R.archetype_intervals(boot, None, prep.scaling, level=0.5)
assert ((lo50 >= lo) & (hi50 <= hi)).all().all()
print("50% interval inside the 95% one: yes")

# a real bootstrap on the six simplex traits (skewed_trait is not on the simplex and its
# corners wander by several SD; the gross recording errors are removed first)
lin = feats[:6]
pl = prepare(df, lin, outlier_method="robust_z")
fit = fit_archetypes(pl.X, 3, n_restarts=3, progress=False)
B = bootstrap_archetypes(pl.X, fit.Z, n_boot=20, progress=False)
_, units = R.archetype_tables(fit, None, pl.scaling)
blo, bhi = R.archetype_intervals(B, None, pl.scaling)
inside = float(((units >= blo) & (units <= bhi)).to_numpy().mean())
width = float(np.median(((bhi - blo) / pl.scaling["scale"]).to_numpy()))
print(f"real bootstrap (20 refits, n = {len(pl.X)}): fit inside its own interval {inside:.0%} of "
      f"entries; median width {width:.2f} SD")
assert inside > 0.75 and width < 0.5    # the fit can sit outside its refits: bootstrap bias

# 2. coverage of the true corners ---------------------------------------------------------
if FULL:
    K, Dm, R_REP, N_BOOT = 3, 6, 20, 100
    tr = [f"trait_{i + 1}" for i in range(Dm)]
    print(f"\ncoverage of the true corners by the 95% interval: {R_REP} cohorts per row, "
          f"{N_BOOT} refits, k = {K}, d = {Dm}, robust_z outliers removed")
    print(f"{'n':>6} {'noise':>6} {'coverage':>9} {'median width SD':>16} "
          f"{'median |bias| SD':>17} {'bias outward':>13}")
    for n, noise in [(500, 0.15), (2000, 0.15), (8000, 0.15), (2000, 0.0), (2000, 0.4)]:
        cov, wid, bias, outw = [], [], [], []
        for r in range(R_REP):
            seed = 1000 + r
            Ztrue = np.random.default_rng(seed).normal(size=(K, Dm)) * 2      # simulate_cohort's first draw
            d_ = simulate_cohort(n=n, d=Dm, k=K, noise=noise, seed=seed)
            p_ = prepare(d_, tr, outlier_method="robust_z")
            f_ = fit_archetypes(p_.X, K, n_restarts=3, progress=False)
            _, u_ = R.archetype_tables(f_, None, p_.scaling)
            # fitted corner matched to each true corner, in units
            _, order = linear_sum_assignment(((Ztrue[:, None] - u_.to_numpy()[None]) ** 2).sum(axis=2))
            Bq = bootstrap_archetypes(p_.X, f_.Z, n_boot=N_BOOT, progress=False)
            l_, h_ = R.archetype_intervals(Bq, None, p_.scaling)
            l_, h_, u = l_.to_numpy()[order], h_.to_numpy()[order], u_.to_numpy()[order]
            sc = p_.scaling["scale"].to_numpy()
            cov.append(((Ztrue >= l_) & (Ztrue <= h_)).mean())
            wid.append(np.median((h_ - l_) / sc))
            bias.append(np.median(np.abs(u - Ztrue) / sc))
            c = Ztrue.mean(axis=0)
            outw.append(np.mean(np.linalg.norm(u - c, axis=1) > np.linalg.norm(Ztrue - c, axis=1)))
        print(f"{n:6d} {noise:6.2f} {np.mean(cov):9.2f} {np.median(wid):16.3f} "
              f"{np.median(bias):17.3f} {np.mean(outw):13.0%}")
