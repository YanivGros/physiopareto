"""Run ComDePri ParTI-py on one matrix and save its results; called by check_parti.py.

Runs inside ParTI-py's own environment (scratch/parti-py/.venv), never in physiopareto's:
    <parti python> checks/_parti_runner.py <parti dir> in.npz out.npz

in.npz: X (n, d) features, cont (n, m) continuous and, optionally, disc (n, q) 0/1 enrichment columns,
and the settings
k (-1 = elbow), alg ("ALG_SISAL_PY" | "ALG_PCHA"), n_perm, n_boot, seed, bin_size.
out.npz: the fitted ParTI attributes listed in KEEP, in ParTI-py's own names.
"""
import sys

import numpy as np

parti_dir, path_in, path_out = sys.argv[1:4]
sys.path.insert(0, parti_dir)
from parti import ParTI  # noqa: E402

KEEP = ["n_archetypes", "chosen_dim_", "explained_vars_", "pcha_explained_vars_", "archetypes_",
        "archetypes_original_", "archetypes_cov_", "all_boot_archs_orig_", "archetypes_p_val_",
        "real_t_ratio_", "t_ratio_null_dist_", "continuous_enrichment_p_vals_",
        "continuous_enrichment_rejections_", "continuous_enrichment_mean_diffs_", "data_pca_",
        "pca_components_", "discrete_enrichment_p_vals_", "discrete_enrichment_rejections_"]
CALC = ["cont_corr_rho_", "cont_corr_p_vals_", "cont_corr_rejections_", "disc_corr_", "disc_corr_p_vals_",
        "cont_median_diffs_"]

d = np.load(path_in, allow_pickle=False)
X, cont = d["X"], d["cont"]
k = int(d["k"])
np.random.seed(int(d["seed"]))
p = ParTI(max_dim=min(X.shape[1], 20), simplex_alg=str(d["alg"]),
          n_archetypes=None if k < 0 else k, bin_size=float(d["bin_size"]),
          n_permutations=int(d["n_perm"]), n_bootstraps=int(d["n_boot"]), verbose=False)
disc = d["disc"] if "disc" in d.files else np.empty((X.shape[0], 0))
p.fit(X, cont, disc)
out = {a: np.asarray(getattr(p, a)) for a in KEEP}
out.update({"calc_" + a: np.asarray(getattr(p.enrichment_calculator, a)) for a in CALC})
np.savez(path_out, **out)
