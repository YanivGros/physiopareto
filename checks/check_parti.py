"""Compare physiopareto with ComDePri ParTI-py, the reference package.

ParTI-py has no licence and no package, so it is not a dependency: it runs from a clone in
scratch/ in its own environment, through checks/_parti_runner.py. One-time setup, from the repo root:

    git clone https://github.com/ComDePri/ParTI-py scratch/parti-py
    uv venv --python 3.13 scratch/parti-py/.venv
    uv pip install --python scratch/parti-py/.venv/bin/python -r scratch/parti-py/requirements.txt
    # py-pcha 0.1.3 calls np.mat, removed in NumPy 2: patch it to np.asmatrix
    sed -i '' 's/np\\.mat(/np.asmatrix(/g' scratch/parti-py/.venv/lib/python3.13/site-packages/py_pcha/*.py

uv run python checks/check_parti.py          (seconds: one cohort, ParTI-py PCHA, no resampling)
uv run python checks/check_parti.py --full   (minutes: k = 3, 4 x two noise levels, both ParTI-py
                                              solvers, 50 permutations and 50 bootstraps each)

Everything runs on z-scored simulated cohorts with known corners. Per cohort it prints, for
ParTI-py SISAL, ParTI-py PCHA and physiopareto: chosen k, largest corner error against the
truth (z units, Hungarian-matched), t-ratio and p, bootstrap spread of the corners, and ParTI-py's
first-bin enrichment calls for the true weights. `read.bin_enrichment`, run on ParTI-py's own PCA
scores and archetypes, must give the same p-values, effects and BH calls (continuous, Spearman and
discrete families; the discrete columns are A > 0.5). A fourth row,
physiopareto SISAL (`fit_archetypes(method="sisal")`, given the true k), has the corner error
and, with --full, the largest distance to ParTI-py SISAL's corners and the bootstrap spread of
`bootstrap_archetypes(method="sisal")`; the spreads of both solvers are compared with ParTI-py's. With --full two more rows,
"physiopareto PCHA, PC null" and "physiopareto SISAL, PC null", run `t_ratio_test` in ParTI mode
(null="pc", all rows, ParTI-py's restart counts) beside ParTI-py's own test, and the largest gaps
in observed t-ratio and null median are printed. Ends with "ok".
"""

import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

FULL = "--full" in sys.argv
if not FULL:
    os.environ.setdefault("PHYSIOPARETO_JOBS", "1")

import numpy as np
import pandas as pd

from physiopareto._util import align, bar
from physiopareto.read import bin_enrichment
from physiopareto.select import bootstrap_archetypes, k_scan, suggest_k
from physiopareto.solver import fit_archetypes
from physiopareto.test import t_ratio_test

ROOT = Path(__file__).resolve().parents[1]
PARTI_DIR = ROOT / "scratch" / "parti-py"
PARTI_PY = PARTI_DIR / ".venv" / "bin" / "python"
RUNNER = ROOT / "checks" / "_parti_runner.py"

N = 1000 if FULL else 500
D = 6
GRID = [(k, noise) for k in (3, 4) for noise in (0.1, 0.3)] if FULL else [(3, 0.15)]
ALGS = ["ALG_SISAL_PY", "ALG_PCHA"] if FULL else ["ALG_PCHA"]
N_PERM = 50 if FULL else 0
N_BOOT = 50 if FULL else 2
SEED = 42

if not PARTI_PY.exists():
    sys.exit(f"ParTI-py environment not found at {PARTI_PY}; see the setup in this file's docstring")


def simulate(k, d, n, noise, seed):
    """Rows mixed from k true corners plus Gaussian noise, columns z-scored. Returns (X, Z_true, A)."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(0.0, 2.0, size=(k, d))
    A = rng.dirichlet(np.full(k, 0.8), size=n)
    X = A @ Z + noise * rng.normal(size=(n, d))
    mu, sd = X.mean(axis=0), X.std(axis=0)
    return (X - mu) / sd, (Z - mu) / sd, A


def max_err(Z_true, Z):
    return float(np.sqrt(((Z_true - align(Z_true, Z)) ** 2).sum(axis=1)).max())


def spread(boot, Z_ref):
    """Mean over corners of the RMS distance of the bootstrap corners from their mean (z units)."""
    if boot.ndim != 3 or len(boot) < 2:
        return np.nan
    B = np.stack([align(Z_ref, b) for b in boot])
    return float(np.sqrt(((B - B.mean(axis=0)) ** 2).sum(axis=2).mean(axis=0)).mean())


def run_parti(X, A, k, alg, seed):
    """ParTI-py on X with the true weights A as continuous enrichment columns and A > 0.5 as discrete
    (0/1) ones; k = -1 lets it choose."""
    with tempfile.TemporaryDirectory(dir=ROOT / "scratch") as tmp:
        f_in, f_out = Path(tmp) / "in.npz", Path(tmp) / "out.npz"
        np.savez(f_in, X=X, cont=A, disc=(A > 0.5).astype(float), k=k, alg=alg, n_perm=N_PERM, n_boot=N_BOOT, seed=seed, bin_size=0.1)
        t0 = time.time()
        r = subprocess.run([str(PARTI_PY), str(RUNNER), str(PARTI_DIR), str(f_in), str(f_out)],
                           capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"ParTI-py {alg} failed:\n{r.stderr[-2000:]}")
        out = {key: v for key, v in np.load(f_out).items()}
    out["seconds"] = time.time() - t0
    return out


def parti_row(out, Z_true):
    Zp = out["archetypes_original_"]
    Zm = align(Z_true, Zp)
    # enrichment: archetype matched to true corner j should show more weight on j in its nearest bin
    order = [int(np.argmin(((Zp - z) ** 2).sum(axis=1))) for z in Z_true]
    rej, diff = out["continuous_enrichment_rejections_"], out["continuous_enrichment_mean_diffs_"]
    hit = [bool(rej[order[j], j] and diff[order[j], j] > 0) for j in range(len(Z_true))]
    return dict(k_chosen=int(out["n_archetypes"]), corner_err=max_err(Z_true, Zm),
                t_ratio=float(out["real_t_ratio_"]),
                null_median=float(np.median(out["t_ratio_null_dist_"])) if N_PERM else np.nan,
                p=float(out["archetypes_p_val_"]) if N_PERM else np.nan,
                boot_spread=spread(out["all_boot_archs_orig_"], Zm) if N_BOOT >= 2 else np.nan,
                enrich_hits=f"{sum(hit)}/{len(hit)}", seconds=out["seconds"])


def enrichment_gap(out, A):
    """physiopareto's bin_enrichment on ParTI-py's own PCA scores and archetypes, against ParTI-py's
    EnrichmentCalculator: largest gap in each p-value and effect, and whether the BH calls agree."""
    dim = int(out["chosen_dim_"])
    P, Zp = out["data_pca_"][:, :dim], out["archetypes_"]
    D = np.sqrt(((P[:, None, :] - Zp[None]) ** 2).sum(axis=2))
    k = A.shape[1]
    meta = pd.DataFrame({**{f"c{j}": A[:, j] for j in range(k)}, **{f"d{j}": (A[:, j] > 0.5).astype(float) for j in range(k)}})
    be = bin_enrichment(D, meta, bin_size=0.1, discrete=[f"d{j}" for j in range(k)])
    be["a"] = be["archetype"].str[1:].astype(int)
    be["f"] = be["variable"].str[1:].astype(int)
    c, d = be[be["family"] == "continuous"], be[be["family"] == "discrete"]

    def grid(t, col):
        g = np.full((len(Zp), k), np.nan)
        g[t["a"], t["f"]] = t[col]
        return g

    gap = lambda ours, theirs: float(np.nanmax(np.abs(ours - theirs)))
    return dict(
        cont_p=gap(grid(c, "p"), out["continuous_enrichment_p_vals_"]),
        cont_mean_diff=gap(grid(c, "mean_diff"), out["continuous_enrichment_mean_diffs_"]),
        rho=gap(grid(c, "rho"), out["calc_cont_corr_rho_"]),
        rho_p=gap(grid(c, "rho_p"), out["calc_cont_corr_p_vals_"]),
        disc_p=gap(grid(d, "p"), out["discrete_enrichment_p_vals_"]),
        rank_biserial=gap(grid(d, "rank_biserial"), out["calc_disc_corr_"]),
        calls_agree=bool((grid(c, "significant") == out["continuous_enrichment_rejections_"]).all()
                         and (grid(d, "significant") == out["discrete_enrichment_rejections_"]).all()
                         and (grid(c, "rho_significant") == out["calc_cont_corr_rejections_"]).all()),
        n_calls=int(c["significant"].sum() + d["significant"].sum()))


def ours_row(X, Z_true, A, k):
    t0 = time.time()
    scan = k_scan(X, ks=range(2, 8), n_restarts=2, n_bootstrap=0, seed=SEED, progress=False)
    k_elbow = suggest_k(scan)["varexpl_elbow"]
    fit = fit_archetypes(X, k, n_restarts=5, seed=SEED, progress=False)
    # enrichment hits as in parti_row, from bin_enrichment on distances in our fit space (features)
    D = np.sqrt(((X[:, None, :] - fit.Z[None]) ** 2).sum(axis=2))
    be = bin_enrichment(D, pd.DataFrame({f"c{j}": A[:, j] for j in range(k)}), bin_size=0.1)
    order = [int(np.argmin(((fit.Z - z) ** 2).sum(axis=1))) for z in Z_true]
    hit = [bool(be[(be["archetype"] == f"A{order[j]}") & (be["variable"] == f"c{j}")]
                .eval("significant & mean_diff > 0").iloc[0]) for j in range(k)]
    row = dict(k_chosen=k_elbow, corner_err=max_err(Z_true, fit.Z), t_ratio=np.nan, p=np.nan,
               boot_spread=np.nan, enrich_hits=f"{sum(hit)}/{len(hit)}")
    if N_PERM:
        table, _ = t_ratio_test(X, k, n_iter=N_PERM, n_draws=1, seed=SEED, progress=False)
        row.update(t_ratio=float(table["t_ratio"].iloc[0]), null_median=float(table["null_median"].iloc[0]),
                   p=float(table["t_ratio_p"].iloc[0]))
    if N_BOOT >= 2:
        row["boot_spread"] = spread(bootstrap_archetypes(X, fit.Z, n_boot=N_BOOT, seed=SEED, progress=False),
                                    fit.Z)
    row["seconds"] = time.time() - t0
    return row


cohorts = {(k, noise): simulate(k, D, N, noise, SEED + 10 * k + int(100 * noise)) for k, noise in GRID}
jobs = [(k, noise, alg) for k, noise in GRID for alg in ALGS]
print(f"ParTI-py runs: {len(jobs)}, n = {N}, d = {D}, {N_PERM} permutations, {N_BOOT} bootstraps "
      f"(ParTI-py chooses k by its elbow; the fit uses that k)")
with ThreadPoolExecutor(max_workers=min(len(jobs), os.cpu_count() or 1)) as pool:
    futs = {j: pool.submit(run_parti, cohorts[j[:2]][0], cohorts[j[:2]][2], -1, j[2], SEED) for j in jobs}
    for _ in bar(as_completed(futs.values()), total=len(futs), desc="ParTI-py runs"):
        pass
    parti = {j: f.result() for j, f in futs.items()}

rows = []
for (k, noise) in bar(GRID, desc="physiopareto cohorts"):
    X, Z_true, A = cohorts[(k, noise)]
    for alg in ALGS:
        name = {"ALG_SISAL_PY": "ParTI-py SISAL", "ALG_PCHA": "ParTI-py PCHA"}[alg]
        out = parti[(k, noise, alg)]
        r = parti_row(out, Z_true) if int(out["n_archetypes"]) == k else \
            dict(k_chosen=int(out["n_archetypes"]), seconds=out["seconds"])
        rows.append(dict(k=k, noise=noise, package=name, **r))
    rows.append(dict(k=k, noise=noise, package="physiopareto", **ours_row(X, Z_true, A, k)))
    if N_PERM:
        # ParTI mode: PC-score null on all rows, ParTI-py's restart counts (step 9.4)
        for method, alg in (("pcha", "ALG_PCHA"), ("sisal", "ALG_SISAL_PY")):
            if alg not in ALGS:
                continue
            t0 = time.time()
            t = t_ratio_test(X, k, method=method, null="pc", n_subsample=N, n_iter=N_PERM, n_draws=1,
                             n_restarts=5 if method == "pcha" else 20, seed=SEED, progress=False)[0].iloc[0]
            rows.append(dict(k=k, noise=noise, package=f"physiopareto {method.upper()}, PC null",
                             k_chosen=k, t_ratio=t["t_ratio"], null_median=t["null_median"],
                             p=t["t_ratio_p"], seconds=time.time() - t0))
    t0 = time.time()
    fs = fit_archetypes(X, k, method="sisal", seed=SEED, progress=False)
    ref = parti.get((k, noise, "ALG_SISAL_PY"))
    same_k = ref is not None and int(ref["n_archetypes"]) == k
    rows.append(dict(k=k, noise=noise, package="physiopareto SISAL", k_chosen=k,
                     corner_err=max_err(Z_true, fs.Z),
                     vs_parti_sisal=max_err(ref["archetypes_original_"], fs.Z) if same_k else np.nan,
                     boot_spread=spread(bootstrap_archetypes(X, fs.Z, n_boot=N_BOOT, method="sisal", seed=SEED,
                                                             progress=False), fs.Z) if N_BOOT >= 2 else np.nan,
                     enrich_hits="n/a", seconds=time.time() - t0))

tab = pd.DataFrame(rows)
with pd.option_context("display.width", 160, "display.max_columns", 20, "display.float_format", "{:.3f}".format):
    print(tab.to_string(index=False))

# loose sanity bounds: the true k is recovered, and physiopareto's corners are no further from the
# truth than ParTI-py PCHA's (some cohorts are hard for both: k = 4, noise 0.1 is ~1.7 SD off in each)
pcha = tab[tab["package"].isin(["ParTI-py PCHA", "physiopareto"])]
assert (pcha["k_chosen"] == pcha["k"]).all(), "a PCHA run missed the true k"
err = pcha.pivot_table(index=["k", "noise"], columns="package", values="corner_err")
assert (err["physiopareto"] <= err["ParTI-py PCHA"] + 0.2).all(), "physiopareto corners worse than ParTI-py PCHA"
# physiopareto's SISAL overshoots as ParTI-py's does: further from the truth than PCHA, and (--full)
# on ParTI-py SISAL's corners: within 0.3 SD, or within twice ParTI-py's own bootstrap spread on a
# cohort where its corners are not stable (k = 4, noise 0.1: spread ~2.5 SD)
sis = tab[tab["package"] == "physiopareto SISAL"].set_index(["k", "noise"])
assert (sis["corner_err"] > err["physiopareto"]).all(), "SISAL corners closer to the truth than PCHA's"
if FULL:
    ref_spread = tab[tab["package"] == "ParTI-py SISAL"].set_index(["k", "noise"])["boot_spread"]
    assert (sis["vs_parti_sisal"] < np.maximum(0.3, 2 * ref_spread)).all(), \
        "physiopareto SISAL far from ParTI-py SISAL"
if N_PERM:
    # same test as ParTI-py on the same matrix: the observed t-ratio and the null median agree
    for method, name in (("PCHA", "ParTI-py PCHA"), ("SISAL", "ParTI-py SISAL")):
        ours = tab[tab["package"] == f"physiopareto {method}, PC null"].set_index(["k", "noise"])
        ref = tab[tab["package"] == name].set_index(["k", "noise"])
        both = pd.merge(ours, ref, left_index=True, right_index=True, suffixes=("_ours", "_parti"))
        both = both.dropna(subset=["t_ratio_parti"])
        if len(both):
            gap_t = (both["t_ratio_ours"] - both["t_ratio_parti"]).abs().max()
            gap_m = (both["null_median_ours"] - both["null_median_parti"]).abs().max()
            print(f"{method}, PC null vs {name}: largest gap in t-ratio {gap_t:.3f}, in null median {gap_m:.3f}")
            # 2026-12-17: 0.000 / 0.008 (PCHA), 0.017 / 0.043 (SISAL) at 50 permutations
            assert gap_t < 0.05 and gap_m < 0.1, f"ParTI mode differs from {name}"
            # both reject the corners-free null on every cohort (p at each package's floor)
            assert (both["p_ours"] <= 0.05).all() and (both["p_parti"] <= 0.05).all()
if FULL:
    # bootstrap errors (step 9.5): the spread of the corners over resamples is of the same size
    for ours_name, name in (("physiopareto", "ParTI-py PCHA"), ("physiopareto SISAL", "ParTI-py SISAL")):
        o = tab[tab["package"] == ours_name].set_index(["k", "noise"])["boot_spread"]
        r = tab[tab["package"] == name].set_index(["k", "noise"])["boot_spread"]
        ratio = (o / r).dropna()
        print(f"bootstrap spread, {ours_name} / {name}: " + ", ".join(f"{v:.2f}" for v in ratio))
        assert ((ratio > 0.5) & (ratio < 2)).all(), f"bootstrap spread differs from {name}"
# first-bin enrichment (step 9.6): physiopareto's bin_enrichment on ParTI-py's own scores and archetypes
gaps = pd.DataFrame([dict(k=j[0], noise=j[1], solver=j[2], **enrichment_gap(parti[j], cohorts[j[:2]][2]))
                     for j in jobs])
with pd.option_context("display.width", 160, "display.float_format", "{:.2e}".format):
    print("bin_enrichment vs ParTI-py's EnrichmentCalculator, largest gaps:")
    print(gaps.to_string(index=False))
assert gaps["calls_agree"].all(), "bin_enrichment calls differ from ParTI-py's"
assert (gaps[["cont_p", "cont_mean_diff", "rho", "rho_p", "disc_p", "rank_biserial"]] < 1e-8).all().all()
print("ok")
