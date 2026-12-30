"""Assay floors (step 5.2): detect_floors, at_floor, floor_summary, floor_sensitivity.

Part 1 (fast): a simulated k = 3 cohort with one feature censored at its 15th percentile (values
below it set to the limit). detect_floors suspects that feature and no other, at_floor flags about
15% of rows, and the refit without the flagged rows moves the archetype that is lowest on the
censored feature more than the others. On the uncensored table, 15% of rows flagged at random move
the corners little, shown beside the bootstrap SD.
Part 2 (--full): over 20 simulated cohorts and censoring shares of 5%, 15% and 30%, the shift of
the affected corner (over its bootstrap SD) when the flagged rows are left out, against the same
number of rows left out at random, and the distance of the corners from the true simulated corners
with the flagged rows, without them, and on the uncensored table.

Run from the repo root: PHYSIOPARETO_JOBS=3 uv run python checks/check_floors.py [--full]
"""

import sys
import time

import numpy as np
import pandas as pd

from physiopareto._util import align
from physiopareto.floors import at_floor, detect_floors, floor_sensitivity, floor_summary
from physiopareto.prepare import prepare
from physiopareto.simulate import simulate_cohort
from physiopareto.solver import fit_archetypes

FULL = "--full" in sys.argv
K, D, N = 3, 8, 1000
FEATS = [f"trait_{i}" for i in range(1, D + 1)]


def cohort(seed, share):
    """(censored table, uncensored table, censored feature, its limit, true corners, affected corner).

    The censored feature is the one where one corner is lowest by the widest margin; values
    below its `share` quantile are set to that quantile.
    """
    df = simulate_cohort(n=N, d=D, k=K, seed=seed)
    Ztrue = np.random.default_rng(seed).normal(size=(K, D)) * 2          # simulate_cohort's corners
    low = np.sort(Ztrue, axis=0)
    j = int(np.argmax(low[1] - low[0]))
    limit = float(df[FEATS[j]].quantile(share))
    cens = df.copy()
    cens[FEATS[j]] = cens[FEATS[j]].clip(lower=limit)
    return cens, df, FEATS[j], limit, Ztrue, int(np.argmin(Ztrue[:, j]))


def prep_of(df):
    return prepare(df, FEATS, outlier_method="robust_z", outlier_threshold=6.0)


# 1. the table functions --------------------------------------------------------------------
t0 = time.time()
cens, clean, feat, limit, Ztrue, aff = cohort(seed=0, share=0.15)
j = FEATS.index(feat)
det = detect_floors(cens, FEATS)
print(f"censored {feat} at {limit:.3f} (true lowest corner: archetype {aff}, {Ztrue[aff, j]:.2f})")
print(det.loc[[feat]].round(3).to_string())
sus = det.index[det["floor_suspected"]].tolist()
assert sus == [feat], sus
assert not det["ceiling_suspected"].any()
assert not detect_floors(clean, FEATS)["floor_suspected"].any()

flags = at_floor(cens, floors={feat: limit})
share = float(flags[feat].mean())
print(f"at_floor: {flags[feat].sum()} of {len(flags)} rows flagged ({share:.1%})")
assert flags.index.equals(cens.index) and 0.13 < share < 0.17

tiny = pd.DataFrame({"a": [0.0, 0.05, 1.0, np.nan, 9.0, 10.0], "b": [1.0, 2.0, 3.0, 4.0, np.nan, 5.0]})
ft = at_floor(tiny, floors={"a": 0.0}, ceilings={"a": 10.0, "b": 5.0}, tol=0.1)
assert ft["a"].tolist() == [True, True, False, False, False, True], ft["a"].tolist()
assert ft["b"].tolist() == [False, False, False, False, False, True]
assert not at_floor(tiny, floors={"a": 0.0}).loc[3, "a"]
s = floor_summary(ft)
assert s.index.tolist() == ["a", "b", "any"] and s["n_flagged"].tolist() == [3, 1, 3], s
print(floor_summary(flags).round(3).to_string())

# 2. floor_sensitivity on the censored table -------------------------------------------------
prep = prep_of(cens)
print(f"prepare: {len(prep.rows)} rows kept of {len(cens)}")
sens = floor_sensitivity(prep.X, flags, K, n_boot=20, groups=None, rows=prep.rows, names=FEATS,
                         n_jobs=3, progress=False)
tab = sens["table"]
assert set(tab["exclusion"]) == {feat} and len(tab) == K        # one flagged feature: no "any" row
lowest = int(np.argmin(sens["Z"][:, j]))
print(f"\ncensored table, rows flagged on {feat} left out ({tab['n_excluded'].iloc[0]} rows):")
print(tab[["archetype", "shift", f"shift_{feat}", "boot_sd", "shift_over_boot_sd"]].round(3).to_string(index=False))
print(f"lowest on {feat}: archetype {lowest}")
shift = tab.set_index("archetype")["shift"]
assert shift[lowest] > shift.drop(lowest).max(), shift.to_dict()

# a bad row mapping is caught
try:
    floor_sensitivity(prep.X, flags, K)
    raise AssertionError("flags of the wrong length accepted")
except ValueError:
    pass

# 3. the same on the uncensored table, 15% of rows flagged at random --------------------------
pc = prep_of(clean)
rng = np.random.default_rng(1)
rand = pd.DataFrame({feat: rng.random(len(clean)) < 0.15}, index=clean.index)
sr = floor_sensitivity(pc.X, rand, K, n_boot=20, rows=pc.rows, names=FEATS, n_jobs=3, progress=False)
tr = sr["table"]
print(f"\nuncensored table, {tr['n_excluded'].iloc[0]} random rows left out:")
print(tr[["archetype", "shift", "boot_sd", "shift_over_boot_sd"]].round(3).to_string(index=False))
print(f"median shift over bootstrap SD: random flags {tr['shift_over_boot_sd'].median():.2f}, "
      f"censored-feature flags {tab['shift_over_boot_sd'].median():.2f} "
      f"(affected corner {tab.set_index('archetype').loc[lowest, 'shift_over_boot_sd']:.2f})")
assert tr["shift_over_boot_sd"].max() < 5.0

# two flagged features: per-feature refits plus the union
f2 = [c for c in FEATS if c != feat][0]
lim2 = float(clean[f2].quantile(0.1))
c2 = cens.copy()
c2[f2] = c2[f2].clip(lower=lim2)
fl2 = at_floor(c2, floors={feat: limit, f2: lim2})
p2 = prep_of(c2)
s2 = floor_sensitivity(p2.X, fl2, K, rows=p2.rows, n_jobs=3, progress=False)
assert set(s2["table"]["exclusion"]) == {feat, f2, "any"} and len(s2["table"]) == 3 * K
print(f"two flagged features: exclusions {sorted(set(s2['table']['exclusion']))}, "
      f"rows left out {[int(s2['masks'][e].sum()) for e in ('any', feat, f2)]}")
print(f"part 1: {time.time() - t0:.0f} s")

# 4. --full: calibration ----------------------------------------------------------------------
if FULL:
    SEEDS, SHARES, N_BOOT = range(20), (0.05, 0.15, 0.30), 20
    t0 = time.time()

    def to_units(prep, Z):
        return Z * prep.scaling["scale"].to_numpy() + prep.scaling["center"].to_numpy()

    def err(Zunits, sd, a):
        """(distance of corner a from the truth in units of the uncensored SDs, signed error on the feature)."""
        e = (Zunits[a] - Ztrue[a]) / sd
        return float(np.sqrt((e ** 2).sum())), float(e[j])

    rows = []
    for share in SHARES:
        for seed in SEEDS:
            cens, clean, feat, limit, Ztrue, aff = cohort(seed, share)
            j = FEATS.index(feat)
            sd = clean[FEATS].std().to_numpy()
            pk, pc = prep_of(cens), prep_of(clean)
            fl = at_floor(cens, floors={feat: limit})
            out = floor_sensitivity(pk.X, fl, K, n_boot=N_BOOT, seed=seed, rows=pk.rows, n_jobs=3,
                                    progress=False)
            # corners in the order of the true ones
            Zf = align(Ztrue, to_units(pk, out["Z"]))
            Zd = align(Ztrue, to_units(pk, out["Z_refit"][feat]))
            Zu = align(Ztrue, to_units(pc, fit_archetypes(pc.X, K, progress=False, seed=seed, n_jobs=3).Z))
            sh = out["table"].set_index("archetype")
            idx_aff = int(np.argmin(out["Z"][:, j]))        # the fitted corner lowest on the feature
            shift_aff = sh.loc[idx_aff, "shift_over_boot_sd"]
            rng = np.random.default_rng(1000 + seed)
            n_out = int(out["masks"][feat].sum())
            rnd = np.zeros(len(pk.X), dtype=bool)
            rnd[rng.choice(len(rnd), n_out, replace=False)] = True
            sr = floor_sensitivity(pk.X, rnd, K, seed=seed, n_jobs=3, progress=False)
            r_aff = sr["table"].set_index("archetype").loc[idx_aff, "shift"] / out["boot_sd"][idx_aff]
            r_oth = np.delete(sr["table"]["shift"].to_numpy() / out["boot_sd"], idx_aff).mean()
            e_full, s_full = err(Zf, sd, aff)
            e_drop, s_drop = err(Zd, sd, aff)
            e_unc, s_unc = err(Zu, sd, aff)
            rows.append(dict(share=share, seed=seed, n_out=n_out, shift_flag=shift_aff, shift_rand=r_aff,
                             rand_other=r_oth, err_full=e_full, err_drop=e_drop, err_uncens=e_unc,
                             bias_full=s_full, bias_drop=s_drop, bias_uncens=s_unc,
                             lowest_is_true=bool(np.argmin(Zf[:, j]) == aff)))
    R = pd.DataFrame(rows)
    g = R.groupby("share")
    q = lambda c: g[c].median()
    print(f"\n--full: {len(SEEDS)} cohorts per share, n = {N}, k = {K}, bootstrap {N_BOOT}")
    summary = pd.DataFrame({
        "rows out": q("n_out"),
        "shift/SD flagged (med)": q("shift_flag"),
        "shift/SD flagged (min)": g["shift_flag"].min(),
        "shift/SD random (med)": q("shift_rand"),
        "shift/SD random (max)": g["shift_rand"].max(),
        "other corners, flagged": q("rand_other"),
    })
    print(summary.round(2).to_string())
    print(f"affected corner found as the lowest on the feature: {R['lowest_is_true'].mean():.0%} of fits")
    err_t = pd.DataFrame({"with flagged rows": q("err_full"), "without": q("err_drop"),
                          "uncensored table": q("err_uncens")})
    print("\ndistance of the affected corner from the true one (SDs of the uncensored table, median)")
    print(err_t.round(3).to_string())
    bias = pd.DataFrame({"with flagged rows": q("bias_full"), "without": q("bias_drop"),
                         "uncensored table": q("bias_uncens")})
    print("\nsigned error on the censored feature (fitted - true, SDs; positive = too high)")
    print(bias.round(3).to_string())
    above = (R["shift_flag"] > R["shift_rand"]).groupby(R["share"]).mean()
    print("\nseeds where the flagged-row shift exceeds the random-row shift:")
    print(above.round(2).to_string())
    print(f"--full: {time.time() - t0:.0f} s")
    # thresholds are set from the numbers printed above
    assert above.min() >= 0.8, above.to_dict()

print("ok")
