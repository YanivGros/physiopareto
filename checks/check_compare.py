"""Group comparison on the polytope: compare.compare_groups.

Part 1 (fast): a simulated k = 3 cohort whose `dx` is more common near true corner 1. The omnibus
p is small and the archetype with the largest positive difference for dx = 1 is the fitted corner
nearest true corner 1. Then the null on that fit: labels drawn at random (independent of the
weights), 200 times; the omnibus and the smallest per-archetype adjusted p reject at about 0.05.
Then repeated visits (5 per person) with a random label per person: shuffling participants keeps
the rejection rate at about 0.05, shuffling rows does not.
Part 2 (--full): power over 20 cohorts and three strengths of the dx dependence, n = 300 and 1000.

Run from the repo root: PHYSIOPARETO_JOBS=3 uv run python checks/check_compare.py [--full]
"""

import sys
import time

import numpy as np

from physiopareto.compare import compare_groups
from physiopareto.simulate import simulate_cohort, simulate_visits
from physiopareto.solver import fit_archetypes

FULL = "--full" in sys.argv
K, D = 3, 8
FEATS = [f"trait_{i}" for i in range(1, D + 1)]


def fit_cohort(n, seed):
    df = simulate_cohort(n=n, d=D, k=K, seed=seed)
    fit = fit_archetypes(df[FEATS].to_numpy(), K, seed=seed, progress=False)
    Ztrue = np.random.default_rng(seed).normal(size=(K, D)) * 2          # simulate_cohort's corners
    near1 = int(np.argmin(np.linalg.norm(fit.Z - Ztrue[1], axis=1)))
    return df, fit, near1


def null_rate(A, draw, n_rep, groups=None, seed=0):
    rng = np.random.default_rng(seed)
    om, tab = [], []
    for r in range(n_rep):
        res = compare_groups(A, draw(rng), groups=groups, n_perm=199, seed=r, progress=False)
        om.append(res["omnibus"]["p"] < 0.05)
        tab.append(res["table"]["p_bh"].min() < 0.05)
    return float(np.mean(om)), float(np.mean(tab))


t0 = time.time()
# 1a. a real difference -------------------------------------------------------------------------
df, fit, near1 = fit_cohort(1000, seed=0)
res = compare_groups(fit.A, df["dx"], n_perm=999, progress=False)
print("dx levels:", res["omnibus"]["levels"], " pseudo-F %.1f  p %.4f"
      % (res["omnibus"]["statistic"], res["omnibus"]["p"]))
print(res["means"].round(3).to_string())
print(res["table"].round(4).to_string())
top = res["table"].sort_values("diff", ascending=False).iloc[0]["archetype"]
print("largest positive difference at %s; fitted corner nearest true corner 1: A%d" % (top, near1))
assert res["omnibus"]["p"] < 0.01
assert top == "A%d" % near1

# 1b. null: random labels on the same weights -----------------------------------------------------
n = len(fit.A)
om, tab = null_rate(fit.A, lambda rng: rng.choice(["a", "b"], size=n, p=[0.7, 0.3]), 200)
print("random two-level label, 200 draws: omnibus rejects %.3f, any archetype (BH) %.3f" % (om, tab))
om3, tab3 = null_rate(fit.A, lambda rng: rng.choice(["a", "b", "c"], size=n), 200, seed=1)
print("random three-level label, 200 draws: omnibus rejects %.3f, any archetype-level (BH) %.3f" % (om3, tab3))
assert om < 0.1 and om3 < 0.1

# 1c. repeated visits: shuffle participants, not rows -------------------------------------------
vis, _ = simulate_visits(n_people=200, visits=5, d=6, k=K, seed=3)
vfeats = [c for c in vis.columns if c.startswith("trait_")]
vfit = fit_archetypes(vis[vfeats].to_numpy(), K, seed=0, progress=False)
person = vis["participant_id"].to_numpy()
people = np.unique(person)


def person_label(rng):
    lab = dict(zip(people, rng.choice(["a", "b"], size=len(people))))
    return np.array([lab[p] for p in person])


om_g, _ = null_rate(vfit.A, person_label, 200, groups=person, seed=2)
om_r, _ = null_rate(vfit.A, person_label, 200, groups=None, seed=2)
print("visits, random label per person, 200 draws: omnibus rejects %.3f shuffling participants, "
      "%.3f shuffling rows" % (om_g, om_r))
assert om_g < 0.1 and om_r > 0.2
print("part 1: %.1f s" % (time.time() - t0))

# 2. power -----------------------------------------------------------------------------------------
if FULL:
    t0 = time.time()
    print("\npower: dx = 1 with probability 0.10 + s * (true weight on corner 1 - 1/3), 20 cohorts")
    for n_rows in (300, 1000):
        for s in (0.0, 0.15, 0.3):
            hit, right = [], []
            for seed in range(20):
                df, fit, near1 = fit_cohort(n_rows, seed=100 + seed)
                # the true weights are not returned; the fitted weights on the corner nearest true
                # corner 1 stand in for them
                prob = np.clip(0.10 + s * (fit.A[:, near1] - 1 / 3), 0.01, 0.99)
                lab = (np.random.default_rng(seed).random(n_rows) < prob).astype(int)
                r = compare_groups(fit.A, lab, n_perm=499, seed=seed, progress=False)
                hit.append(r["omnibus"]["p"] < 0.05)
                t = r["table"]
                right.append(t.loc[t["p_bh"] < 0.05, "archetype"].eq("A%d" % near1).any())
            print("  n %4d  s %.2f  omnibus rejects %.2f  corner-1 archetype flagged (BH) %.2f"
                  % (n_rows, s, np.mean(hit), np.mean(right)))
    print("part 2: %.1f s" % (time.time() - t0))
