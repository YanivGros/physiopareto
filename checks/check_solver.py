"""Check the archetypal-analysis solver against the true corners of simulated simplices.

Run from the repo root: uv run python checks/check_solver.py   (a few seconds: one k and noise)
uv run python checks/check_solver.py --full   (a grid of k and noise, with timings)
Prints the tables, asserts loose sanity bounds and ends with "ok".
"""

import os
import sys
import time

FULL = "--full" in sys.argv
if not FULL:
    os.environ.setdefault("PHYSIOPARETO_JOBS", "1")     # quick run: no worker pool to start

import numpy as np

from physiopareto._util import align
from physiopareto.solver import fit_archetypes, fit_once, weights_on

N_RESTARTS = 5 if FULL else 2
N1 = 2000 if FULL else 1000        # rows in the simplex, relaxed-hull and weights sections
SEED = 42


def simulate(k, d, n, noise, seed):
    """Rows mixed from k true corners plus Gaussian noise, columns z-scored.

    Returns (X, Z_true) with Z_true moved into the same z-scored coordinates.
    """
    rng = np.random.default_rng(seed)
    Z = rng.normal(0.0, 2.0, size=(k, d))
    A = rng.dirichlet(np.full(k, 0.8), size=n)
    X = A @ Z + noise * rng.normal(size=(n, d))
    mu, sd = X.mean(axis=0), X.std(axis=0)
    return (X - mu) / sd, (Z - mu) / sd


def tss(X):
    return float(((X - X.mean(axis=0)) ** 2).sum())


def max_dist(Z1, Z2):
    """Largest distance between matched archetypes (z units)."""
    return float(np.sqrt(((Z1 - align(Z1, Z2)) ** 2).sum(axis=1)).max())


# --------------------------------------------------------------------------
# 1. known simplex: this solver vs the truth
# --------------------------------------------------------------------------
def ve_at(X, Z):
    """Variance explained by the best convex weights on fixed archetypes Z."""
    return 1 - float(((X - weights_on(X, Z) @ Z) ** 2).sum()) / tss(X)


if FULL:
    print(f"1. Known simplex, n = {N1}, d = 6, best of {N_RESTARTS} restarts each")
    print(f"{'k':>2} {'noise':>6} | {'VE ours':>9} {'VE true Z':>9} {'ours-true':>9} | {'d(ours,Z)':>9}")
    gaps = []
    for k, noise in [(k, nz) for k in (3, 4, 5) for nz in (0.05, 0.15, 0.4)]:
        X, Zt = simulate(k, 6, N1, noise, seed=100 * k + int(1000 * noise))
        ours = fit_archetypes(X, k, n_restarts=N_RESTARTS, seed=SEED, exact=True, progress=False)
        vet, d_ot = ve_at(X, Zt), max_dist(Zt, ours.Z)
        gaps.append(ours.varexpl - vet)
        print(f"{k:2d} {noise:6.2f} | {ours.varexpl:9.5f} {vet:9.5f} {ours.varexpl - vet:+9.5f} | {d_ot:9.3f}")
        assert ours.varexpl >= vet - 0.02, "explains clearly less variance than the true corners"
        assert d_ot < 3.0, "archetypes far from the true corners"
        assert np.allclose(ours.A.sum(axis=1), 1) and (ours.A >= 0).all()
    print(f"smallest margin over the true corners: {min(gaps):+.5f} (negative = less variance)")
else:
    X, Zt = simulate(4, 6, 1000, 0.15, seed=415)
    ours = fit_archetypes(X, 4, n_restarts=N_RESTARTS, seed=SEED, exact=True, progress=False)
    print(f"1. Known simplex, k = 4, noise 0.15, n = 1000: VE {ours.varexpl:.4f}, "
          f"largest distance to the true corners {max_dist(Zt, ours.Z):.3f}")
    assert ours.varexpl > 0.9 and max_dist(Zt, ours.Z) < 1.0
    assert np.allclose(ours.A.sum(axis=1), 1) and (ours.A >= 0).all()

# --------------------------------------------------------------------------
# 3. delta > 0: relaxed hull
# --------------------------------------------------------------------------
print(f"\n3. Relaxed hull, k = 4, noise = 0.15, n = {N1}")
X, Zt = simulate(4, 6, N1, 0.15, seed=7)
f0 = fit_archetypes(X, 4, n_restarts=N_RESTARTS, seed=SEED, exact=True, progress=False)
f3 = fit_archetypes(X, 4, n_restarts=N_RESTARTS, seed=SEED, exact=True, delta=0.3, progress=False)
centre = X.mean(axis=0)


def radius(Z):
    return np.sqrt(((Z - centre) ** 2).sum(axis=1))


r0, r3 = radius(f0.Z), radius(align(f0.Z, f3.Z))
print(f"{'':<14} {'VE':>9} {'distance from centroid':>26} {'d(.,Z)':>10}")
rows3 = [("delta=0", f0.varexpl, f0.Z), ("delta=.3", f3.varexpl, f3.Z)]
for label, ve, Z in rows3:
    r = str(np.round(radius(align(f0.Z, Z)), 3))
    print(f"{label:<14} {ve:9.5f} {r:>26} {max_dist(Zt, Z):10.3f}")
assert f3.delta == 0.3
assert (r3 >= r0 - 1e-6).all(), "delta > 0 pulled an archetype towards the centroid"
assert f3.varexpl >= f0.varexpl - 1e-6, "relaxing the hull lost variance"
assert max_dist(Zt, f3.Z) < 2.0, "delta = 0.3 archetypes far from the true corners"

# --------------------------------------------------------------------------
# 4. coreset path
# --------------------------------------------------------------------------
NC = 11000 if FULL else 3500
print(f"\n4. Coreset, k = 4, noise = 0.15, n = {NC}")
X, Zt = simulate(4, 6, NC, 0.15, seed=11)
t0 = time.perf_counter()
fe = fit_archetypes(X, 4, n_restarts=N_RESTARTS, seed=SEED, exact=True, progress=False)
te = time.perf_counter() - t0
t0 = time.perf_counter()
fc = fit_archetypes(X, 4, n_restarts=N_RESTARTS, seed=SEED, progress=False)
tc = time.perf_counter() - t0
print(f"{'':<12} {'mode':<16} {'VE':>9} {'d(.,Z)':>10} {'time':>8}")
for label, f, t in (("exact", fe, te), ("coreset", fc, tc)):
    print(f"{label:<12} {f.mode:<16} {f.varexpl:9.5f} {max_dist(Zt, f.Z):10.3f} {t:7.2f}s")
print("restarts (coreset):", fc.restarts_varexpl)
print(f"coreset - exact: VE {fc.varexpl - fe.varexpl:+.5f}, "
      f"largest matched distance {max_dist(fe.Z, fc.Z):.3f}")
assert fc.mode.startswith("coreset of") and fe.mode == "all rows"
assert abs(fc.varexpl - fe.varexpl) < 0.01, "coreset fit far from the exact fit"

# --------------------------------------------------------------------------
# 5. timing of one fit
# --------------------------------------------------------------------------
if FULL:
    print("\n5. One fit_once, k = 4, d = 6 (median of 3)")


    def timed(f):
        ts = []
        for _ in range(3):
            t0 = time.perf_counter()
            f()
            ts.append(time.perf_counter() - t0)
        return float(np.median(ts))


    X1, _ = simulate(4, 6, 1000, 0.15, seed=3)
    X11, _ = simulate(4, 6, 11000, 0.15, seed=4)
    rows = [
        ("n=1000, all rows", lambda: fit_once(X1, 4, 1)),
        ("n=11000, coreset 1500", lambda: fit_once(X11, 4, 1, coreset_size=1500)),
    ]
    print(f"{'':<24} {'time':>9}")
    for name, fo in rows:
        t_o = timed(fo)
        print(f"{name:<24} {t_o:8.3f}s")
        if name.startswith("n=1000"):
            assert t_o < 1.0, "one fit at n = 1000 should take well under a second"

# --------------------------------------------------------------------------
# 6. weights on fixed archetypes
# --------------------------------------------------------------------------
print("\n6. weights_on(X, Z) vs the fit's own A")
X5, _ = simulate(5, 6, N1, 0.15, seed=5)
f5 = fit_archetypes(X5, 5, n_restarts=2, seed=SEED, progress=False)
for label, X, f in ((f"n={N1} all rows", X5, f5), (f"n={NC} coreset", X, fc)):
    W = weights_on(X, f.Z)
    rss_w = float(((X - W @ f.Z) ** 2).sum())
    print(f"{label:<16} min {W.min():.2e}  |row sum - 1| {np.abs(W.sum(axis=1) - 1).max():.1e}  "
          f"max|A_w - A| {np.abs(W - f.A).max():.1e}  RSS rel diff {(rss_w - f.rss) / f.rss:+.2e}")
    assert (W >= 0).all() and np.allclose(W.sum(axis=1), 1, atol=1e-9)
    assert abs(rss_w - f.rss) / f.rss < 1e-3

# --------------------------------------------------------------------------
# 7. SISAL (method="sisal"): minimum-volume simplex
# --------------------------------------------------------------------------
print("\n7. SISAL against PCHA and the truth, n = 1000, d = 6 (largest corner error, z units)")
print(f"{'k':>2} {'noise':>6} {'PCHA':>8} {'SISAL':>8} {'SISAL VE':>9} {'weights min':>12} {'time':>7}")
for k in (3, 4, 5):
    for noise in (0.0, 0.15):
        X, Zt = simulate(k, 6, 1000, noise, seed=700 + 10 * k + int(100 * noise))
        fp = fit_archetypes(X, k, n_restarts=N_RESTARTS, seed=SEED, exact=True, progress=False)
        t0 = time.perf_counter()
        fs = fit_archetypes(X, k, method="sisal", seed=SEED, progress=False)
        dt = time.perf_counter() - t0
        ep, es = max_dist(Zt, fp.Z), max_dist(Zt, fs.Z)
        print(f"{k:>2} {noise:>6} {ep:>8.3f} {es:>8.3f} {fs.varexpl:>9.4f} {fs.A.min():>12.1e} {dt:>6.2f}s")
        assert fs.method == "sisal" and fs.volume > 0
        assert (fs.A >= 0).all() and np.allclose(fs.A.sum(axis=1), 1, atol=1e-9)
        if noise == 0:      # clean simplex: the smallest enclosing simplex is the true one
            assert es < 0.15, "SISAL missed the corners of a clean simplex"
Xn = X.copy()
Xn[0, 0] = np.nan
for bad, kw in ((Xn, {}), (X, {"delta": 0.2})):
    try:
        fit_archetypes(bad, 5, method="sisal", progress=False, **kw)
        raise AssertionError("SISAL accepted NaN or delta")
    except ValueError as e:
        print("refused:", str(e)[:60])

print("\nok")
