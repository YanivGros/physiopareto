"""Measurement noise and the size of the polytope (noise.py).

Part 1 (fast): the noise SD recovered from simulated repeats, volumes of known simplices, and one
cohort with known noise: the radius of the fit on the clean table, on the noisy table and the
SIMEX noise-free extrapolation.
Part 2 (--full): k = 3 and 4, three noise levels, 10 cohorts each: how far the extrapolation lands
from the fit on the clean table, in radius, volume and corner position, at degree 1 and 2, and
what happens when the supplied noise SD is half or twice the true one. The numbers are printed
as they come; nothing is tuned to make the extrapolation look good.

Run from the repo root: uv run python checks/check_noise.py [--full]
"""

import sys
import time

import numpy as np

from physiopareto._util import align
from physiopareto.noise import (noise_inflation, noise_sd_from_repeats, polytope_size,
                                reliability)
from physiopareto.simulate import simulate_visits
from physiopareto.solver import fit_archetypes

FULL = "--full" in sys.argv

# 1. noise SD from repeats -----------------------------------------------------------------
df, _ = simulate_visits(n_people=400, visits=5, d=6, k=3, within_sd=0.15, seed=3)
cols = [c for c in df.columns if c.startswith("trait_")]
Xv = df[cols].to_numpy()
sd_hat = noise_sd_from_repeats(Xv, df["participant_id"])
print("noise SD from repeats (true 0.15):", np.round(sd_hat, 4))
assert np.abs(sd_hat / 0.15 - 1).max() < 0.06

Xg = Xv.copy()
Xg[::7, 2] = np.nan                                          # gaps, and a column with no repeats
Xg[:, 5] = np.nan
Xg[np.arange(0, len(Xg), 5), 5] = Xv[np.arange(0, len(Xg), 5), 5]   # one value per person
sd_gap = noise_sd_from_repeats(Xg, df["participant_id"])
print("with gaps: column 2 %.4f, column 5 (one value per person) %s" % (sd_gap[2], sd_gap[5]))
assert abs(sd_gap[2] / 0.15 - 1) < 0.06 and np.isnan(sd_gap[5])
assert np.isnan(noise_sd_from_repeats(Xv[:3], ["a", "b", "c"])).all()

rel = reliability(Xv, sd_hat)
print("reliability of the visit table:", np.round(rel, 4))
assert np.allclose(rel, 1 - sd_hat ** 2 / Xv.var(axis=0, ddof=1)) and (rel < 1).all()
assert np.allclose(reliability(Xv[:, :1], [np.sqrt(np.var(Xv[:, 0], ddof=1) / 2)]), 0.5)

# 2. polytope size of known simplices ------------------------------------------------------
tri = polytope_size(np.array([[0.0, 0], [1, 0], [0, 1]]))
tet = polytope_size(np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]))
print("unit right triangle volume %.6f (0.5), unit tetrahedron %.6f (1/6)" % (tri["volume"], tet["volume"]))
assert abs(tri["volume"] - 0.5) < 1e-12 and abs(tet["volume"] - 1 / 6) < 1e-12
Q = np.linalg.qr(np.random.default_rng(0).normal(size=(6, 6)))[0][:, :2]    # triangle in 6 dimensions
emb = polytope_size(np.array([[0.0, 0], [1, 0], [0, 1]]) @ Q.T + 5)
assert abs(emb["volume"] - 0.5) < 1e-12 and abs(emb["radius"] - tri["radius"]) < 1e-12
assert np.isclose(polytope_size(np.array([[0.0, 0], [3, 4]]))["volume"], 5.0)   # a segment: its length
print("same triangle in 6 dimensions: volume %.6f; radius %.4f" % (emb["volume"], emb["radius"]))

flat = noise_inflation(np.random.default_rng(1).normal(size=(200, 2)), 4, 0.2, n_sim=2, n_jobs=1, progress=False)
print("k = 4 in 2 dimensions: volume %s, radius %.3f" % (flat["extrapolated"]["volume"], flat["extrapolated"]["radius"]))
assert flat["observed"]["volume"] == 0 and np.isnan(flat["extrapolated"]["volume"])
assert np.isfinite(flat["extrapolated"]["radius"])


# 3. one cohort with known noise -----------------------------------------------------------
def cohort(k, d, n, level, seed):
    """Clean simplex mixture, per-column noise SD (level x 0.6 to 1.4 of the column's SD) and the noisy table."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(k, d)) * 2
    Xc = rng.dirichlet(np.ones(k) * 0.8, size=n) @ Z
    sd = level * np.linspace(0.6, 1.4, d) * Xc.std(axis=0)
    return Z, Xc, Xc + sd * rng.normal(size=Xc.shape), sd


FIT = dict(n_restarts=2)
K, D, N = 3, 6, 600
Z0, Xc, X, sd = cohort(K, D, N, 0.6, seed=11)
t0 = time.time()
clean = fit_archetypes(Xc, K, n_jobs=1, progress=False, **FIT)
noisy = fit_archetypes(X, K, n_jobs=1, progress=False, **FIT)
res = noise_inflation(X, K, sd, n_sim=10, progress=False, **FIT)
r_true, r_clean = polytope_size(Z0)["radius"], polytope_size(clean.Z)["radius"]
r_noisy, r_ex = res["observed"]["radius"], res["extrapolated"]["radius"]
print(f"\nk = {K}, d = {D}, n = {N}, noise SD {sd.min():.2f} to {sd.max():.2f} "
      f"(reliability {reliability(X, sd).min():.2f} to {reliability(X, sd).max():.2f}), "
      f"{time.time() - t0:.0f} s")
print("radius: true corners %.3f | fit on clean table %.3f | fit on noisy table %.3f | "
      "SIMEX noise-free %.3f" % (r_true, r_clean, r_noisy, r_ex))
v_clean, v_noisy, v_ex = (polytope_size(clean.Z)["volume"], res["observed"]["volume"],
                          res["extrapolated"]["volume"])
print("volume: fit on clean %.3f | noisy %.3f | SIMEX %.3f; share from noise: radius %.2f, "
      "volume %.2f" % (v_clean, v_noisy, v_ex, res["share_from_noise"]["radius"],
                       res["share_from_noise"]["volume"]))
print(res["table"][["lam", "radius", "radius_sd", "volume"]].round(3).to_string(index=False))
assert res["table"]["radius"].is_monotonic_increasing      # more noise, larger polytope
assert r_noisy > r_clean and v_noisy > v_clean             # noise inflates the fit
assert r_ex < r_noisy and v_ex < v_noisy                   # and the extrapolation removes some
assert res["Z_noise_free"].shape == (K, D) and set(res["by_order"]) == {1, 2, 3}
assert np.allclose(res["by_order"][1]["radius"], r_ex) and res["order"] == 1

# 4. calibration ---------------------------------------------------------------------------
if FULL:
    N_SEED, N_SIM = 10, 10
    LEVELS = (0.3, 0.6, 1.0)

    def corner_error(Za, Zb):
        return float(np.linalg.norm(align(Zb, Za) - Zb, axis=1).mean())

    def trial(k, level, seed, scale=(1.0,)):
        """Ratios to the clean fit for one cohort; one noise_inflation run per SD scale."""
        Z, Xc, X, sd = cohort(k, D, N, level, seed)
        cf = fit_archetypes(Xc, k, n_jobs=1, progress=False, **FIT).Z
        sz = polytope_size(cf)
        out = []
        for s in scale:
            r = noise_inflation(X, k, s * sd, n_sim=N_SIM, seed=seed, progress=False, **FIT)
            row = dict(noisy_radius=r["observed"]["radius"] / sz["radius"],
                       noisy_volume=r["observed"]["volume"] / sz["volume"],
                       err_before=corner_error(r["fit"].Z, cf) / sz["radius"])
            for o in (1, 2):
                b = r["by_order"][o]
                row.update({f"radius{o}": b["radius"] / sz["radius"], f"volume{o}": b["volume"] / sz["volume"],
                            f"err{o}": corner_error(b["Z"], cf) / sz["radius"]})
            out.append(row)
        return out

    def summary(rows, keys):
        return "  ".join(f"{np.mean([r[k] for r in rows]):6.2f} ({np.std([r[k] for r in rows], ddof=1):.2f})"
                         for k in keys)

    print(f"\ncalibration: n = {N}, d = {D}, {N_SEED} cohorts per row, {N_SIM} simulations per level, "
          f"levels {[float(x) for x in res['levels']]}; clean = fit on the noise-free table; mean (SD) over cohorts")
    print("ratio of the radius / volume to the clean fit's, and corner error as a share of the clean "
          "radius; deg 1 and deg 2 are the extrapolation orders")
    t0 = time.time()
    keys = ["noisy_radius", "radius1", "radius2", "noisy_volume", "volume1", "volume2",
            "err_before", "err1", "err2"]
    print(f"{'k':>2} {'noise':>5}  " + " ".join(f"{h:>13}" for h in
          ["radius noisy", "radius deg 1", "radius deg 2", "volume noisy", "volume deg 1",
           "volume deg 2", "corner noisy", "corner deg 1", "corner deg 2"]))
    for k in (3, 4):
        for level in LEVELS:
            rows = [trial(k, level, 100 * k + s)[0] for s in range(N_SEED)]
            print(f"{k:2d} {level:5.1f}  " + summary(rows, keys), flush=True)
            if level == LEVELS[-1]:     # noisiest tables: noise has inflated the fit, the extrapolation removes some
                m = {key: np.mean([r[key] for r in rows]) for key in keys}
                assert m["noisy_radius"] > 1.1 and abs(m["radius1"] - 1) < abs(m["noisy_radius"] - 1)
                assert abs(m["volume1"] - 1) < abs(m["noisy_volume"] - 1)
    print(f"({time.time() - t0:.0f} s)")

    print("\nsupplied noise SD wrong (k = 3, noise 0.6): ratio to the clean fit, mean (SD)")
    print(f"{'scale':>6}  " + " ".join(f"{h:>13}" for h in
          ["radius noisy", "radius deg 1", "radius deg 2", "volume noisy", "volume deg 1",
           "volume deg 2", "corner noisy", "corner deg 1", "corner deg 2"]))
    scales = (0.5, 1.0, 2.0)
    rows = [trial(3, 0.6, 300 + s, scale=scales) for s in range(N_SEED)]
    for i, sc in enumerate(scales):
        print(f"{sc:6.1f}  " + summary([r[i] for r in rows], keys), flush=True)
    mr = [np.mean([r[i]["radius1"] for r in rows]) for i in range(len(scales))]
    assert mr[0] > mr[1] > mr[2]       # a larger supplied SD takes more off
    print(f"({time.time() - t0:.0f} s)")

print("ok")
