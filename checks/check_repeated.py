"""Repeated visits: resample and permute participants, not rows (step 5.4).

Part 1 (fast): group_members / resample_index keep each person's visits together, and the
participant bootstrap of a person-visit table spreads the corners wider than the row bootstrap.
Part 2 (--full): calibration. Over cohorts drawn afresh, the SD of a fitted corner coordinate is
the real sampling error; the bootstrap SD should match it. Reported as their ratio (1 = right,
below 1 = too narrow), for the row and the participant bootstrap. Then the t-ratio test on
person-visit clouds with no corners (the rate it calls one significant should be 0.05 or less) and
on a simplex (power), shuffling rows against shuffling whole participants.

Run from the repo root: uv run python checks/check_repeated.py [--full [boot] [ttest]]
(--full alone runs both studies; naming one runs only that one)
"""

import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

from physiopareto._util import block_permutation, group_members, group_subsample, resample_index
from physiopareto.select import bootstrap_archetypes, k_scan
from physiopareto.simulate import simulate_visits
from physiopareto.solver import fit_archetypes
from physiopareto.test import summarize_significance, t_ratio_test

FULL = "--full" in sys.argv
K = 3

# 1. resampling helpers --------------------------------------------------------------------
df, Ztrue = simulate_visits(n_people=200, visits=5, seed=0)
ids = df["participant_id"].to_numpy()
mem = group_members(ids, len(df))
assert len(mem) == 200 and sorted(np.concatenate(mem)) == list(range(len(df)))
assert all(len(set(ids[m])) == 1 for m in mem)
idx = resample_index(np.random.default_rng(1), len(df), mem)
per = np.bincount(np.searchsorted(np.unique(ids), ids[idx]), minlength=200)
assert len(idx) == len(df) and (per % 5 == 0).all()
print(f"participant resample: {len(idx)} rows, every drawn person with all 5 visits, "
      f"{(per > 0).sum()} of 200 people drawn")
r1 = resample_index(np.random.default_rng(3), 50)
assert np.array_equal(r1, np.random.default_rng(3).integers(50, size=50))   # rows: unchanged draw
try:
    group_members(ids[:-1], len(df))
    raise AssertionError("length mismatch not caught")
except ValueError:
    pass

# block permutation: people trade whole blocks with people of the same size, in visit order
sizes = np.r_[np.full(30, 3), np.full(20, 2), [4]]                 # one person alone at size 4
lab = np.repeat(np.arange(len(sizes)), sizes)
mem2 = group_members(lab, len(lab))
perm = block_permutation(np.random.default_rng(2), mem2)
assert sorted(perm) == list(range(len(lab)))
assert all(len(set(lab[perm[m]])) == 1 and len(perm[m]) == len(m) for m in mem2)
assert np.array_equal(perm[mem2[-1]], mem2[-1])
sub = group_subsample(np.random.default_rng(4), mem2, 40)
assert len(sub) >= 40 and all(np.isin(m, sub).all() or not np.isin(m, sub).any() for m in mem2)
print(f"block permutation: whole blocks, sizes kept; group subsample of >= 40 rows: {len(sub)} rows")


def corner_sd(B):
    return B.std(axis=0, ddof=1)


# 2. one table: participant bootstrap against row bootstrap ---------------------------------
X = df.filter(like="trait_").to_numpy()
fit = fit_archetypes(X, K, n_restarts=3, progress=False)
Br = bootstrap_archetypes(X, fit.Z, n_boot=30, progress=False)
Bg = bootstrap_archetypes(X, fit.Z, n_boot=30, groups=ids, progress=False)
ratio = float(np.median(corner_sd(Bg) / corner_sd(Br)))
print(f"200 people x 5 visits, within-person SD 0.15: participant / row bootstrap SD, median over "
      f"corner coordinates = {ratio:.2f}")
assert ratio > 1.1          # direction only; the size is for --full to judge
scan = k_scan(X, ks=[2, 3, 4], n_restarts=2, n_bootstrap=5, groups=ids, progress=False)
assert scan.attrs["n_groups"] == 200
print(f"k_scan with groups: boot_var {scan['boot_var'].round(4).tolist()} at k = 2, 3, 4")
tab, _ = t_ratio_test(X, K, n_subsample=300, n_iter=9, n_draws=2, groups=ids, progress=False)
print(f"t_ratio_test with groups: rows per draw {tab['n_rows'].tolist()}, p {tab['t_ratio_p'].tolist()}")
assert (tab["n_rows"] >= 300).all() and (tab["n_rows"] % 5 == 0).all()

# 3. --full studies: one parallel task per cohort or run, single-threaded inside ------------
def boot_task(visits, within, r, P, n_boot):
    """Fit one fresh cohort (new people, the same corners) and both bootstraps' corner SD."""
    d_, Zc = simulate_visits(n_people=P, visits=visits, within_sd=within, seed=10_000 + r,
                             corners_seed=7)
    Xr, person = d_.filter(like="trait_").to_numpy(), d_["participant_id"].to_numpy()
    f_ = fit_archetypes(Xr, K, n_restarts=3, n_jobs=1, progress=False)
    _, o = linear_sum_assignment(((Zc[:, None] - f_.Z[None]) ** 2).sum(axis=2))
    Zf = f_.Z[o]
    kw = dict(n_boot=n_boot, seed=r, n_jobs=1, progress=False)
    return (Zf, corner_sd(bootstrap_archetypes(Xr, Zf, **kw)),
            corner_sd(bootstrap_archetypes(Xr, Zf, groups=person, **kw)))


def zscore(A):
    return (A - A.mean(0)) / A.std(0)


def visits_cloud(rng, people=120, visits=5, within=0.1, simplex=False):
    if simplex:
        P_ = rng.dirichlet([0.8] * K, size=people) @ rng.normal(0, 2, size=(K, 3))
        P_ = P_ + 0.15 * rng.normal(size=P_.shape)
    else:
        P_ = rng.normal(size=(people, 3))
    lab_ = np.repeat(np.arange(people), visits)
    return zscore(P_[lab_] + within * rng.normal(size=(len(lab_), 3))), lab_


TKW = dict(n_subsample=300, n_iter=39, n_draws=3)


def ttest_task(i, simplex):
    """For rows shuffled, then participants shuffled: significant at 0.05 after combining the
    draws, and the share of single draws with p <= 0.05."""
    Xv, lab_ = visits_cloud(np.random.default_rng(5000 + i), simplex=simplex)
    out = []
    for g in (None, lab_):
        tab = t_ratio_test(Xv, K, seed=i, groups=g, n_jobs=1, progress=False, **TKW)[0]
        out += [summarize_significance(tab)["p"] < 0.05, float((tab["t_ratio_p"] <= 0.05).mean())]
    return tuple(out)


if FULL:
    from joblib import delayed

    from physiopareto._util import N_JOBS, run_parallel

    asked = [a for a in ("boot", "ttest") if a in sys.argv]
    SECTIONS = asked or ["boot", "ttest"]

if FULL and "boot" in SECTIONS:
    R_REP, N_BOOT, P = 30, 60, 300
    print(f"\nbootstrap SD / SD over {R_REP} fresh cohorts (median over the {K} x 6 corner "
          f"coordinates); {P} people, {N_BOOT} refits per bootstrap, k = {K}")
    print(f"{'visits':>6} {'within SD':>9} {'rows':>6} {'participants':>13}")
    for visits, within in [(1, 0.15), (2, 0.15), (5, 0.15), (5, 0.05), (5, 0.5)]:
        out = run_parallel((delayed(boot_task)(visits, within, r, P, N_BOOT) for r in range(R_REP)),
                           R_REP, N_JOBS, "cohorts", progress=False)
        true_sd = np.stack([o[0] for o in out]).std(axis=0, ddof=1)
        rr = np.median(np.median(np.stack([o[1] for o in out]), axis=0) / true_sd)
        rg = np.median(np.median(np.stack([o[2] for o in out]), axis=0) / true_sd)
        print(f"{visits:6d} {within:9.2f} {rr:6.2f} {rg:13.2f}", flush=True)

if FULL and "ttest" in SECTIONS:
    R_NULL, R_POW = 60, 20          # 60 null runs: a 5% rate is known to about +-2.8%
    print(f"\nt-ratio test, share called significant at 0.05: 120 people x 5 visits, 3 features, "
          f"within-person SD 0.1 (person SD 1), {TKW['n_draws']} draws of 300 rows x "
          f"{TKW['n_iter']} shuffles")
    print(f"{'':>34} {'rows shuffled':>21} {'participants shuffled':>22}")
    print(f"{'cloud':>28} {'runs':>5} {'combined':>10} {'per draw':>10} {'combined':>11} {'per draw':>10}")
    for name, simp, reps in [("Gaussian people (no corners)", False, R_NULL),
                             ("3-corner simplex", True, R_POW)]:
        out = np.array(run_parallel((delayed(ttest_task)(i, simp) for i in range(reps)),
                                    reps, N_JOBS, "runs", progress=False))
        print(f"{name:>28} {reps:5d} {out[:, 0].mean():10.2f} {out[:, 1].mean():10.2f} "
              f"{out[:, 2].mean():11.2f} {out[:, 3].mean():10.2f}", flush=True)
