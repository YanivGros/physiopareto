"""Example figures on a simulated cohort with three known archetypes.

    uv run python examples/example_simulated.py            # full run, ~2.5 min
    uv run python examples/example_simulated.py --quick    # fewer rows and resamples, ~25 s

Writes draft-mode PNGs (Nature size and type, a finding as title, a caption) to examples/out/
(git-ignored): the feature correlations, the scree against shuffled columns, the feature-PC correlations, how many
archetypes, the t-ratio test, the polytope on the first two principal components with the bootstrap
spread of each corner and the feature directions, the polytope on every pair of the first PCs, each
archetype's profile in SD and in original units against the cohort, held-out variables against
distance to each archetype and as one heatmap, the fit with missing values, each row placed by
its weights on the simplex, two new cohorts placed on the fixed archetypes, and each cohort's
enrichment near each archetype. The panels are drawn by
`physiopareto.plot`; every number in a title or caption is formatted from the run.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
sys.path.insert(0, os.path.expanduser("~/.claude/skills/plot/scripts"))
import style  # noqa: E402

import physiopareto as pp  # noqa: E402
from physiopareto._util import align  # noqa: E402

OUT = Path(__file__).parent / "out"
OUT.mkdir(exist_ok=True)
K_TRUE, D = 3, 6

# --quick: same figures with fewer rows, shuffles and refits; P values and spreads are coarser.
QUICK = "--quick" in sys.argv
S = (dict(n=1000, scree_perm=20, ks=range(2, 6), scan_boot=5, t_iter=20, t_draws=1, n_boot=20) if QUICK
     else dict(n=3000, scree_perm=50, ks=range(2, 7), scan_boot=15, t_iter=200, t_draws=3, n_boot=60))

df = pp.simulate_cohort(n=S["n"], d=D, k=K_TRUE, noise=0.15, seed=1)
features = [f"trait_{i + 1}" for i in range(D)]
prep = pp.prepare.prepare(df, features, outlier_method="robust_z")
X = prep.X
print("rows %d, removed as outliers %d" % (prep.info["n_fit"], prep.info["n_removed"]))

N = len(X)


def plural(n, word):
    return "%d %s%s" % (n, word, "" if n == 1 else "s")


def p_text(p):
    """BH-adjusted P for a caption; a value that underflowed to 0 is given as a bound."""
    return "P < 10$^{-300}$" if p == 0 else "P = %.1g" % p


# ---- 0. how the features move together -------------------------------------------------------
Rf = np.corrcoef(X, rowvar=False)
iu = np.triu_indices(D, 1)
top = np.argmax(np.abs(Rf[iu]))
pa, pb, r_top = features[iu[0][top]], features[iu[1][top]], Rf[iu][top]
n_dup = int((np.abs(Rf[iu]) >= 0.9).sum())
print("strongest pair %s-%s r = %.2f; pairs with |r| >= 0.9: %d" % (pa, pb, r_top, n_dup))
fig, ax = style.figure("draft", "single", 62)
pp.plot.correlation_heatmap(X, features, ax=ax)
style.finish(fig, str(OUT / "0_correlations"),
             title="Every feature correlates with every other; none duplicates another" if n_dup == 0
             else "%s correlate at |r| \u2265 0.9; the strongest is %s and %s"
             % (plural(n_dup, "feature pair"), pa, pb),
             caption="Figure 0. Pearson correlation between the %d features after preparation, ordered by "
                     "clustering on 1 - |r|. The strongest pair is %s and %s (r = %.2f); %s reach |r| "
                     "\u2265 0.9, the level at which a pair would pull the fit towards their shared direction "
                     "(outlined). n = %d simulated rows."
                     % (D, pa, pb, r_top, plural(n_dup, "pair"), N))

# ---- 1. is there correlation to find: scree against shuffled columns ---------------------
null = pp.scree_null(X, n_perm=S["scree_perm"])
print("PCs above the shuffled 95th percentile: %d" % null["n_signal"])
fig, ax = style.figure("draft", "single", 62)
pp.plot.scree(null, ax=ax)
ax.legend()
style.finish(fig, str(OUT / "1_scree"),
             title="%s rise above shuffled columns" % plural(null["n_signal"], "principal component"),
             caption="Figure 1. The first %s of the %d features explain %.0f%% of the variance, above "
                     "what %d column shuffles reach at the same rank (95th percentile, dashed). Shuffling "
                     "each column keeps its distribution and removes all correlation between features. "
                     "n = %d simulated rows." % (plural(null["n_signal"], "principal component"), D,
                                                 100 * null["real"][:null["n_signal"]].sum(),
                                                 null["n_perm"], N))

# ---- 2. what the principal components are made of ----------------------------------------
res = pp.pca(X)
R = pp.plot.feature_correlations(X, res)


def reading(r, cut=0.3):
    """What one PC does, in words: the features it moves up against those it moves down."""
    hi = [f for f, v in zip(features, r) if v > cut]
    lo = [f for f, v in zip(features, r) if v < -cut]
    if not hi or not lo:
        return "moves %s together" % ("all %d features" % D if len(hi + lo) == D else ", ".join(hi + lo))
    a, b = (hi, lo) if len(hi) <= len(lo) else (lo, hi)
    return "sets %s against %s" % (", ".join(a), "the rest" if len(a) + len(b) == D and len(a) == 1
                                   else ", ".join(b))


print("PC1 %s; PC2 %s" % (reading(R[:, 0]), reading(R[:, 1])))
fig, ax = style.figure("draft", "single", 58)
pp.plot.loadings_heatmap(X, pca_result=res, features=features, ax=ax)
style.finish(fig, str(OUT / "2_loadings"),
             title="PC1 %s; PC2 %s" % (reading(R[:, 0]), reading(R[:, 1])),
             caption="Figure 2. Correlation of each feature with each principal component (the loading "
                     "scaled by the component's SD over the feature's SD), with the share of variance "
                     "under each PC. PC1 (%.0f%% of the variance) correlates %.2f to %.2f with the features. "
                     "n = %d simulated rows."
                     % (100 * res.explained[0], R[:, 0].min(), R[:, 0].max(), N))

# ---- 3. how many archetypes ------------------------------------------------------------
scan = pp.k_scan(X, ks=S["ks"], n_restarts=3, n_bootstrap=S["scan_boot"])
pick = pp.suggest_k(scan)
print(scan.round(4).to_string(index=False), pick, sep="\n")
k = pick["suggested"]
fig, axs = style.figure("draft", "double", 55, ncols=3)
pp.plot.k_diagnostics(scan, k, axes=axs)
axs[0].legend(loc="lower right")
style.panel_labels(fig, axs)
agree = "All three diagnostics choose" if pick["agree"] else "The diagnostics together suggest"
style.finish(fig, str(OUT / "3_how_many_archetypes"),
             title="%s k = %d archetypes" % (agree, k),
             caption="Figure 3. %s k = %d (orange). (a) Variance explained by the fitted polytope; its elbow "
                     "is at k = %d. (b) Information criterion; its minimum is at k = %d. (c) Variance of "
                     "the archetype coordinates over %d bootstrap refits; it stays low up to k = %s and "
                     "jumps after. n = %d simulated rows, %d features."
                     % (agree, k, pick["varexpl_elbow"], pick["ic_minimum"], S["scan_boot"],
                        pick["bootstrap_stable"], N, D))

# ---- 4. is the polytope real: t-ratio against shuffled columns ---------------------------
table, nulls = pp.t_ratio_test(X, k, n_iter=S["t_iter"], n_draws=S["t_draws"])
sig = pp.summarize_significance(table)
print(table.round(4).to_string(index=False), sig, sep="\n")
fig, ax = style.figure("draft", "single", 58)
pp.plot.t_ratio_null(table, nulls, ax=ax)
style.finish(fig, str(OUT / "4_t_ratio"),
             title="The data fill a simplex more tightly than shuffled columns do" if sig["supported"]
             else "The t-ratio does not beat shuffled columns",
             caption="Figure 4. t-ratio of the k = %d polytope (volume of the polytope over the volume of the "
                     "data's convex hull) against column-shuffled data. Observed t-ratio %.3f (median of %s)"
                     " against a null median of %.3f; %s (%s). Shuffling keeps each feature's "
                     "distribution and removes correlation between features."
                     % (k, table["t_ratio"].median(), plural(len(table), "draw"), table["null_median"].median(),
                        "P \u2264 %.2g" % sig["resolution"] if sig["p"] <= sig["resolution"] * (1 + 1e-9)
                        else "P = %.3g" % sig["p"], sig["label"]))

# ---- 5. the polytope and how firmly each corner is placed ---------------------------------
fit = pp.fit_archetypes(X, k)
N_BOOT = S["n_boot"]
boot = pp.bootstrap_archetypes(X, fit.Z, n_boot=N_BOOT)
res = pp.pca(X)
spread = np.sqrt(boot.var(axis=0).sum(axis=1))       # RMS distance of each corner's refits, SD
fig, ax = style.figure("draft", "single", 70)
pp.plot.polytope(X, fit.Z, boot=boot, pca_result=res, ax=ax, features=features)
ax.legend(loc="upper right")
style.finish(fig, str(OUT / "5_polytope"),
             title="A triangle with firmly placed corners encloses the data",
             caption="Figure 5. The k = %d polytope explains %.0f%% of the variance, and its corners move "
                     "at most %.2f SD (root-mean-square, all %d features) over %d bootstrap refits. Rows "
                     "(grey) and corners (A0-A%d) on the first two principal components; ellipses cover "
                     "95%% of a Gaussian fitted to each corner's refits in this plane. Arrows: each "
                     "feature's correlation with PC1 and PC2. n = %d."
                     % (k, 100 * fit.varexpl, spread.max(), D, N_BOOT, k - 1, N))

# ---- 6. the polytope on every pair of the first PCs -----------------------------------------
n_grid = max(k, 3)
Zg = pp.plot.pc_plane(X, res, tuple(range(n_grid)))(fit.Z)
sd_pc = res.scores[:, :n_grid].std(axis=0)
off = np.abs(Zg[:, k - 1:]).max() / sd_pc[k - 1:].min() if n_grid >= k else 0.0
print("largest corner coordinate beyond PC%d: %.2f SD of that PC" % (k - 1, off))
fig, axs = style.figure("draft", "single", 85, nrows=n_grid, ncols=n_grid)
pp.plot.pc_grid(X, fit.Z, boot=boot, pca_result=res, n_pcs=n_grid, axes=axs)
style.finish(fig, str(OUT / "6_pc_grid"),
             title=("The corners lie in the plane of the first %d PCs" % (k - 1)) if off < 0.5
             else "The corners leave the plane of the first %d PCs" % (k - 1),
             caption="Figure 6. Rows (grey), the k = %d polytope (black edges, coloured corners) and %d "
                     "bootstrap refits of its corners on every pair of the first %d principal "
                     "components; the diagonal shows each PC's scores, with the corners as coloured ticks. "
                     "The corners' largest coordinate on PC%d and beyond is %.2f SD of that PC. n = %d."
                     % (k, N_BOOT, n_grid, k, off, N))

# ---- 7. what each archetype is -----------------------------------------------------------
z, units = pp.archetype_tables(fit, None, prep.scaling)
lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
top = {a: z.loc[a].abs().idxmax() for a in z.index}
desc = "; ".join("%s %s on %s" % (a, "high" if z.loc[a, f] > 0 else "low", f) for a, f in top.items())
fig, axs = style.figure("draft", "double", 50, ncols=k)
pp.plot.archetype_bars(z, lo, hi, axes=axs)
style.panel_labels(fig, axs)
style.finish(fig, str(OUT / "7_archetype_profiles"),
             title="Each archetype is extreme on a different trait" if len(set(top.values())) == k
             else "Archetype profiles across the %d features" % D,
             caption="Figure 7. Each archetype's value on every feature, in SD from the cohort mean; the "
                     "most extreme: %s. Bars span 95%% of %d bootstrap refits. n = %d." % (desc, N_BOOT, N))
print(units.round(2).to_string())

# ---- 8. the archetypes in original units against the cohort -------------------------------
cohort = df.iloc[prep.rows][features]
q5, q95 = cohort.quantile(0.05), cohort.quantile(0.95)
beyond = ((units < q5) | (units > q95))
n_beyond = int(beyond.any(axis=0).sum())
ulo, uhi = pp.archetype_intervals(boot, None, prep.scaling)
width_rel = ((uhi - ulo) / (q95 - q5)).to_numpy()   # interval width over the cohort 5-95th range
fig, axs = style.figure("draft", "single", 85, nrows=D)
pp.plot.archetype_units(units, cohort, unit_of={c: "simulated units" for c in features},
                        lo=ulo, hi=uhi, axes=axs)
style.finish(fig, str(OUT / "8_archetype_units"),
             title="On %d of %d features an archetype lies beyond 90%% of the cohort" % (n_beyond, D),
             caption="Figure 8. Each archetype's value in original units (dots) against the cohort's "
                     "spread (grey: 25th-75th percentile box, line from 5th to 95th, tick at the median). "
                     "%d of the %d x %d archetype values lie outside the 5th-95th percentile range: "
                     "archetypes are the corners of the cloud. Coloured lines: 95%% of %d bootstrap "
                     "refits, at most %.0f%% of the cohort's 5th-95th range wide (median %.0f%%); they "
                     "show how firmly the rows place each corner, not a correction for fit bias. "
                     "n = %d." % (int(beyond.values.sum()), k, D, N_BOOT, 100 * width_rel.max(),
                                  100 * np.median(width_rel), N))

# ---- 9. a held-out variable against distance to each archetype ----------------------------
meta = df.iloc[prep.rows][["age", "dx"]].reset_index(drop=True)
Dist = pp.distances(X, fit.Z)
stats, prof = pp.enrichment(Dist, meta, X=X)
print(stats[["archetype", "variable", "level", "effect", "spearman_rho", "p_bh", "shape", "is_control"]]
      .round(4).to_string(index=False))
real = stats[~stats["is_control"]]
age = real[real["variable"] == "age"].sort_values("spearman_rho").iloc[0]     # most negative rho
dx = real[real["variable"] == "dx"].sort_values("effect").iloc[-1]             # largest enrichment
nearest = prof[(prof["variable"] == "dx") & (prof["archetype"] == dx["archetype"]) & (prof["bin"] == 0)]
fig, axs = style.figure("draft", "double", 60, ncols=2)
pp.plot.distance_profiles(prof, ["age", "dx"], axes=axs,
                          ylabels=["Mean age (simulated units)", "Share with the diagnosis"])
style.panel_labels(fig, axs)
style.finish(fig, str(OUT / "9_enrichment"),
             title="Age rises towards %s and the diagnosis concentrates near %s" % (age["archetype"], dx["archetype"]),
             caption="Figure 9. Held-out variables against distance to each archetype, in %d equal-count "
                     "bins (1 = nearest). (a) Mean age is highest near %s (Spearman rho with distance %.2f, "
                     "BH-adjusted %s). (b) The share with the diagnosis is %.2f in the bin nearest %s "
                     "(%+.2f against the rest, hypergeometric test, BH-adjusted %s). n = %d."
                     % (prof["bin"].max() + 1, age["archetype"], age["spearman_rho"], p_text(age["p_bh"]),
                        nearest["value"].iloc[0], dx["archetype"], dx["effect"], p_text(dx["p_bh"]), N))

# ---- 10. every held-out variable against every archetype -----------------------------------
ALPHA = 0.05
hit = stats[(~stats["is_control"]) & (stats["p_bh"] < ALPHA)]
n_pairs = int((~stats["is_control"]).sum())
ctrl_ok = not (stats["is_control"] & (stats["p_bh"] < ALPHA)).any()
fig, ax = style.figure("draft", "single", 50)
pp.plot.enrichment_heatmap(stats, ax=ax, alpha=ALPHA)
style.finish(fig, str(OUT / "10_enrichment_heatmap"),
             title="%d of %d archetype-variable pairs differ near the archetype%s"
                   % (len(hit), n_pairs, "; the shuffled control does not" if ctrl_ok else ""),
             caption="Figure 10. Each held-out variable near each archetype. Cell text: the value in the "
                     "nearest of %d distance bins against the cohort (SD for age, percentage points for "
                     "the diagnosis); bold if BH-adjusted P < %.2g. Colour: signed -log10 of the "
                     "BH-adjusted P (Spearman test for age, hypergeometric for the diagnosis). Bottom "
                     "row: a shuffled copy of age, which should show nothing. n = %d."
                     % (prof["bin"].max() + 1, ALPHA, N))

# ---- 11. missing values ----------------------------------------------------------------
rng = np.random.default_rng(0)
gone = rng.random(X.shape) < 0.3
gone[gone.all(axis=1), 0] = False
Xm = np.where(gone, np.nan, X)
whole = ~gone.any(axis=1)
refits = {
    "measured entries, all %d rows" % len(X): pp.fit_archetypes(Xm, k).Z,
    "complete rows only (%d)" % whole.sum(): pp.fit_archetypes(X[whole], k).Z,
    "column-mean fill": pp.fit_archetypes(np.where(gone, np.nanmean(Xm, axis=0), X), k).Z,
}
Zs, shifts = {"complete table (reference)": fit.Z}, {}
for name, Z in refits.items():
    Za = align(fit.Z, Z)
    shifts[name] = np.sqrt(((Za - fit.Z) ** 2).sum(axis=1)).max()
    Zs["%s: %.2f SD" % (name, shifts[name])] = Za
best = min(shifts, key=shifts.get)
fig, ax = style.figure("draft", "single", 80)
pp.plot.polytopes(X, Zs, pca_result=res, ax=ax)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False)
style.finish(fig, str(OUT / "11_missing_values"),
             title="Fitting the measured entries recovers the polytope best" if best.startswith("measured")
             else "With 30% missing, %s recovers the polytope best" % best,
             caption="Figure 11. With 30%% of entries removed at random, fits of the same %d rows compared "
                     "with the complete-table fit (black). Legend values: largest corner shift, in SD over "
                     "all %d features. Fitting only the measured entries moves the corners least (%.2f SD)."
                     % (len(X), D, shifts[[n for n in shifts if n.startswith("measured")][0]]))

# ---- 12. every row on the simplex --------------------------------------------------------
owner = fit.A.argmax(axis=1)
age_at = {j: meta["age"].to_numpy()[owner == j].mean() for j in range(k)}
old = max(age_at, key=age_at.get)
fig, ax = style.figure("draft", "single", 70)
pp.plot.simplex(fit.A, values=meta["age"].to_numpy(), label="Age (simulated units)", ax=ax)
style.finish(fig, str(OUT / "12_simplex"),
             title="Rows nearest A%d are the oldest" % old,
             caption="Figure 12. Each row placed by its weights on the %d archetypes and coloured by age. "
                     "Mean age of the rows whose largest weight is on each archetype: %s. n = %d."
                     % (k, ", ".join("A%d %.0f" % (j, a) for j, a in age_at.items()), N))

# ---- 13. a new cohort on the fixed archetypes ----------------------------------------------
# Two new cohorts drawn from the same archetypes: one with another mix of them, one whose
# trait_1 reads 1 reference SD high (an assay that is calibrated differently).
OFFSET = 1.0
n_new = S["n"] // 3
mix = pp.simulate_cohort(n=n_new, d=D, k=K_TRUE, noise=0.15, seed=1, rows_seed=2, alpha=(3.0, 0.8, 0.8))
off = pp.simulate_cohort(n=n_new, d=D, k=K_TRUE, noise=0.15, seed=1, rows_seed=3)
off["trait_1"] += OFFSET * prep.scaling.at["trait_1", "scale"]
labels = {"mix": "another mix", "off": "trait_1 offset"}
names = ["A%d" % j for j in range(k)]
A_ref = pp.simplex_weights(X, fit.Z)                    # the reference placed the way new rows are
out_ref = pp.project.outside_distance(X, A_ref, fit.Z)
placed = {key: pp.project.project(d, prep, fit.Z) for key, d in (("mix", mix), ("off", off))}
A_new = np.vstack([placed[key]["A"] for key in placed])
out_new = np.concatenate([placed[key]["outside"] for key in placed])
grp = np.concatenate([np.full(len(placed[key]["rows"]), labels[key]) for key in placed])
summary, tests = pp.project.projection_summary(A_ref, out_ref, A_new, out_new, grp, names)
print(summary.round(3).to_string(index=False), tests.round(4).to_string(index=False), sep="\n")
by = summary.set_index("group")
beyond = by["% beyond reference"]
gain = (by.loc[labels["mix"], names] - by.loc["reference", names]).astype(float)
a_gain = gain.idxmax()
p_gain = tests[(tests["archetype"] == a_gain)
               & (tests["comparison"] == "%s vs reference" % labels["mix"])]["p_adj"].iloc[0]
drift = (by.loc[labels["off"], names] - by.loc["reference", names]).astype(float)
a_drift = drift.abs().idxmax()        # the offset cohort has the reference's mix: any shift is spurious
p_drift = tests[(tests["archetype"] == a_drift)
                & (tests["comparison"] == "%s vs reference" % labels["off"])]["p_adj"].iloc[0]
on = {key: beyond[labels[key]] < 5 for key in labels}       # 2.5% expected on the same simplex
fig, axs = style.figure("draft", "double", 70, ncols=2)
pp.plot.projection(A_ref, out_ref, A_new, out_new, grp, axes=axs)
axs[1].legend(loc="upper right")
style.panel_labels(fig, axs)
style.finish(fig, str(OUT / "13_new_cohort"),
             title="A cohort with another mix of archetypes stays on the simplex; a %.1f SD offset in "
                   "one trait takes a cohort off it" % OFFSET if on["mix"] and not on["off"]
             else "Rows beyond the reference's polytope: %s"
             % ", ".join("%s %.0f%%" % (g, beyond[g]) for g in labels.values()),
             caption="Figure 13. Two new cohorts placed on the %d archetypes fitted on the reference, "
                     "with nothing refitted. (a) Each row at its weights on the archetypes: reference "
                     "(grey), a cohort with another mix of the same archetypes (blue) and a cohort "
                     "whose trait_1 reads %.1f reference SD high (orange). The other mix carries %+.2f "
                     "mean weight on %s (Mann-Whitney against the reference, BH-adjusted %s). (b) "
                     "Distance of each row outside the polytope. Beyond the reference's 97.5th "
                     "percentile (dashed) lie %.1f%% of the other mix and %.0f%% of the offset cohort "
                     "(median distance %.2f, %.2f and %.2f SD for reference, other mix and offset). "
                     "Panel a draws every row at its nearest point of the polytope, so only b shows "
                     "the offset. The offset cohort was drawn with the reference's mix, yet its mean "
                     "weight on %s differs by %+.2f (BH-adjusted %s): a cohort that lies off the simplex "
                     "shows apparent weight differences, so b is read before the weight tests. "
                     "n = %d reference, %d and %d new rows."
                     % (k, OFFSET, gain[a_gain], a_gain, p_text(p_gain), beyond[labels["mix"]],
                        beyond[labels["off"]], by.at["reference", "median outside"],
                        by.at[labels["mix"], "median outside"], by.at[labels["off"], "median outside"],
                        a_drift, drift[a_drift], p_text(p_drift),
                        N, len(placed["mix"]["rows"]), len(placed["off"]["rows"])))

# ---- 14. which cohort is over-represented near which archetype -----------------------------
# The cohorts pooled into one table, with the cohort as a held-out category: the same test as
# figures 9 and 10, on the rows nearest each fixed archetype.
order14 = ["reference"] + list(labels.values())
X_pool = np.vstack([X] + [placed[key]["Xfit"] for key in placed])
who = pd.DataFrame({"cohort": np.concatenate([np.full(len(X), "reference"), grp])})
st14, prof14 = pp.enrichment(pp.distances(X_pool, fit.Z), who)
print(st14[["archetype", "variable", "level", "near_value", "cohort_value", "effect", "p_bh", "is_control"]]
      .round(4).to_string(index=False))
real14 = st14[~st14["is_control"]].copy()
real14["fold"] = real14["near_value"] / real14["cohort_value"]
real14 = real14.sort_values("level", key=lambda c: c.map(order14.index), kind="stable")   # rows in panel order
ctrl_p = st14.loc[st14["is_control"], "p_bh"].min()
best = real14[real14["level"] == labels["mix"]].sort_values("fold").iloc[-1]
off14 = real14[real14["level"] == labels["off"]].sort_values("archetype")
ref14 = real14[real14["level"] == "reference"].sort_values("archetype")


def enriched(t):
    """The archetypes a cohort is over-represented near, in words."""
    hit = list(t.loc[(t["fold"] > 1) & (t["p_bh"] < ALPHA), "archetype"])
    return "no archetype" if not hit else " and ".join(hit)


n_bins14 = prof14["bin"].max() + 1
fig, axs = style.figure("draft", "double", 112, nrows=2, ncols=3)
gs = axs[0, 0].get_gridspec()
for ax in axs[0]:
    ax.remove()
ax_h = fig.add_subplot(gs[0, :])
pp.plot.enrichment_heatmap(real14, ax=ax_h, alpha=ALPHA, title="Share of the nearest bin against share of all rows")
pp.plot.enrichment_curves(real14, prof14, "cohort", levels=order14, axes=axs[1])
style.panel_labels(fig, [ax_h, *axs[1]])
style.finish(fig, str(OUT / "14_cohort_enrichment"),
             title="The other mix is %.1f-fold enriched near %s; the offset cohort near %s"
                   % (best["fold"], best["archetype"], enriched(off14)),
             caption="Figure 14. The three cohorts pooled (n = %d) and ranked by distance to each fixed "
                     "archetype, in %d equal-count bins. (a) Each cohort's share of the nearest bin "
                     "against its share of all rows, in percentage points; colour: signed -log10 of the "
                     "BH-adjusted P (hypergeometric test), bold if P < %.2g. (b-d) Each cohort's share "
                     "of every bin over its share of all rows (1, dashed: as common as anywhere). The "
                     "other mix makes up %.0f%% of the bin nearest %s against %.0f%% of all rows "
                     "(BH-adjusted %s). The offset cohort, drawn with the reference's mix, is enriched "
                     "near %s (nearest-bin share over overall share: %s). Enrichment is relative among "
                     "the pooled cohorts: the reference comes out enriched near %s because the other "
                     "mix fills the bin nearest %s. A shuffled copy of the cohort label gives no "
                     "BH-adjusted P below %.2g."
                     % (len(X_pool), n_bins14, ALPHA, 100 * best["near_value"], best["archetype"],
                        100 * best["cohort_value"], p_text(best["p_bh"]), enriched(off14),
                        ", ".join("%s %.2f" % (a, f) for a, f in zip(off14["archetype"], off14["fold"])),
                        enriched(ref14), best["archetype"], ctrl_p))
