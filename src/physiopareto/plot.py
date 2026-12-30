"""Figures of a fit: scree against shuffled columns, the cost of a
pursued plane, k diagnostics, the t-ratio test against its
null, the polytope on two PCs (with bootstrap ellipses and feature directions), a grid of PC
pairs, feature-feature and feature-PC correlations as heatmaps, archetype profiles
(z-scores, and original units against the cohort), distance profiles, an enrichment heatmap, enrichment curves of a category, the
simplex layout, a second cohort on fixed archetypes.

Each function draws on axes you pass (`ax=` or `axes=`) or makes its own figure, and returns the
axes. Each panel gets a short title computed from its inputs: `title=False` drops it, a string
replaces it. Figure titles, captions and saving are left to the caller. Archetype j is drawn in
colour "C<j>" unless `colors=` says otherwise, and is labelled on the plot itself where it can be.

Line widths, marker and point sizes are read from matplotlib's rcParams when a function is
called, so a style set beforehand (the plot skill's `style.figure("draft")`, Nature sizes) scales
every mark; nothing here fixes a size in points.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MUTED = "0.35"          # feature arrows, secondary text
CLOUD = "0.78"          # rows of the data


# ---- helpers ------------------------------------------------------------------------------

def _new_axes(axes, ncols: int, width: float, height: float, **kw):
    """The axes passed in, or a new constrained-layout row of `ncols` panels without top and
    right spines."""
    if axes is not None:
        return np.atleast_1d(axes)
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, ncols, figsize=(width, height), layout="constrained", squeeze=False,
                            **kw)
    for ax in axs[0]:
        ax.spines[["top", "right"]].set_visible(False)
    return axs[0]


def _sz() -> dict:
    """Mark sizes derived from the current rcParams (lines, markers, axes)."""
    import matplotlib as mpl

    lw, ms = mpl.rcParams["lines.linewidth"], mpl.rcParams["lines.markersize"]
    return dict(lw=lw, ms=ms, thin=mpl.rcParams["axes.linewidth"],
                cloud=(0.35 * ms) ** 2,      # scatter area (pt^2) of the rows
                refit=(0.45 * ms) ** 2)      # scatter area of bootstrap corners


def _colors(colors, k: int) -> list:
    return list(colors) if colors is not None else ["C%d" % (j % 10) for j in range(k)]


def _title(ax, title, default: str):
    """title=True draws `default`, a string draws itself, False or None draws nothing."""
    if title is True:
        ax.set_title(default)
    elif title:
        ax.set_title(str(title))


def _outward(u) -> dict:
    """Text alignment that makes a label grow away from the centre along unit vector u."""
    return dict(ha="left" if u[0] > 0.3 else "right" if u[0] < -0.3 else "center",
                va="bottom" if u[1] > 0.3 else "top" if u[1] < -0.3 else "center")


def _row_xlabel(axs, owns: bool, label: str):
    """One x label for a row of panels: under the figure if we made it, else on the middle panel."""
    if owns:
        axs[0].figure.supxlabel(label, fontsize=axs[0].xaxis.label.get_fontsize())
    else:
        axs[len(axs) // 2].set_xlabel(label)


def _plural(n: int, word: str) -> str:
    return "%d %s%s" % (n, word, "" if n == 1 else "s")


# ---- is there correlation to find ---------------------------------------------------------

def scree(null: dict, ax=None, title=True):
    """Share of variance per PC in the data against the 95th percentile of column-shuffled data.

    `null` is `prepare.scree_null(X)`. Filled points are the PCs above the shuffled line (counted
    from PC1), open points the rest: only the filled ones carry correlation between features.
    """
    ax = _new_axes(ax, 1, 4.5, 3.8)[0]
    sz = _sz()
    real, q95, n = 100 * null["real"], 100 * null["q95"], int(null["n_signal"])
    pcs = np.arange(1, len(real) + 1)
    ax.plot(pcs, q95, "--", color=MUTED, lw=sz["lw"],
            label="Shuffled columns, 95th percentile (%d shuffles)" % null["n_perm"])
    ax.plot(pcs, real, "-", color="k", lw=sz["lw"], zorder=3)
    ax.plot(pcs[:n], real[:n], "o", color="k", ms=sz["ms"], zorder=4, label="Data, above shuffled")
    ax.plot(pcs[n:], real[n:], "o", mfc="white", mec="k", mew=sz["thin"], ms=sz["ms"], zorder=4,
            label="Data, within shuffled")
    ax.set_xticks(pcs)
    ax.set_xlabel("Principal component")
    ax.set_ylabel("Variance explained (%)")
    ax.set_ylim(bottom=0)
    _title(ax, title, "Scree: %s above shuffled columns" % _plural(n, "PC"))
    return ax


# ---- a plane pushed towards a polytope ------------------------------------------------------

def pursuit_path(table: pd.DataFrame, chosen: float | None = None, ax=None, title=True):
    """What triangularity costs in variance: one point per lam of `pursue.pursuit_path`.

    x is the share of the plane's variance outside the polytope, y the share of the table's
    variance the plane keeps; lam = 0 (the PCA plane) is the open point and each point carries
    its lam. `chosen` draws that lam as a coloured point.
    """
    ax = _new_axes(ax, 1, 4.5, 3.8)[0]
    sz = _sz()
    t = table.sort_values("lam")
    x, y, lam = 100 * t["outside"].to_numpy(), 100 * t["var_kept"].to_numpy(), t["lam"].to_numpy()
    ax.plot(x, y, "-", color=MUTED, lw=sz["lw"], zorder=2)
    ax.plot(x, y, "o", color="k", ms=sz["ms"], zorder=3)
    pca_row = lam == 0
    ax.plot(x[pca_row], y[pca_row], "o", mfc="white", mec="k", mew=sz["thin"], ms=sz["ms"], zorder=4)
    if chosen is not None and np.isclose(lam, chosen).any():
        j = int(np.flatnonzero(np.isclose(lam, chosen))[0])
        ax.plot(x[j], y[j], "o", color="C1", mec="k", mew=sz["thin"], ms=1.5 * sz["ms"], zorder=5)
    for xi, yi, li in zip(x, y, lam):
        ax.annotate("PCA" if li == 0 else "\u03bb = %g" % li, (xi, yi), xytext=(0.6 * sz["ms"], 0.6 * sz["ms"]),
                    textcoords="offset points", ha="left", va="bottom", color=MUTED)
    ax.set_xlabel("Variance outside the polytope (% of the plane's)")
    ax.set_ylabel("Variance kept by the plane (%)")
    ax.margins(x=0.18, y=0.15)
    _title(ax, title, "Cost of the polytope in variance")
    return ax


# ---- how many archetypes -----------------------------------------------------------------

DIAGNOSTICS = [("varexpl", "Variance explained (%)", 100, "Elbow"),
               ("IC", "Information criterion", 1, "Minimum"),
               ("boot_var", "Corner variance (SD$^2$)", 1, "Jump in corner variance")]


def k_diagnostics(scan: pd.DataFrame, suggested: int | None = None, axes=None, title=True):
    """The three diagnostics of `select.k_scan` against k, one panel each: variance explained
    (read its elbow), the information criterion (its minimum), and the corner variance, the
    variance of the archetype coordinates over bootstrap refits (`boot_var`; the last k before
    it jumps). `suggested` (e.g. `suggest_k(scan)["suggested"]`) is drawn as a coloured point.
    """
    owns = axes is None
    axs = _new_axes(axes, 3, 11, 3.6)
    sz = _sz()
    ks = scan["n_archetypes"].to_numpy()
    for i, (ax, (col, lab, factor, what)) in enumerate(zip(axs, DIAGNOSTICS)):
        y = factor * scan[col].to_numpy(dtype=float)
        ax.plot(ks, y, "o-", color="k", lw=sz["lw"], ms=0.8 * sz["ms"])
        if suggested is not None and suggested in ks:
            j = int(np.flatnonzero(ks == suggested)[0])
            ax.plot(ks[j], y[j], "o", color="C1", mec="k", mew=sz["thin"], ms=1.5 * sz["ms"],
                    zorder=4, label="Suggested k = %d" % suggested if i == 0 else None)
        ax.set_ylabel(lab)
        ax.set_xticks(ks)
        ax.margins(y=0.12)
        _title(ax, title, what)
    _row_xlabel(axs, owns, "Number of archetypes, k")
    return axs


# ---- is the polytope real ----------------------------------------------------------------

def _p_text(p: float, resolution: float) -> str:
    """P for a title: at the permutation floor it is a bound, not a value."""
    return "P \u2264 %.2g" % resolution if p <= resolution * (1 + 1e-9) else "P = %.3g" % p


def t_ratio_null(table: pd.DataFrame, nulls: dict, ax=None, title=True, bins: int = 30):
    """The observed t-ratio against the t-ratios of column-shuffled data (`test.t_ratio_test`).

    The t-ratio is the polytope's volume over the convex hull's (1 = the data fill a simplex).
    Nulls of all draws are pooled into one histogram; each draw's observed t-ratio is a vertical
    line (all draws use every row when the cohort is smaller than the subsample, and then the
    lines coincide). The default title gives P from `test.summarize_significance`.
    """
    from physiopareto.test import summarize_significance

    ax = _new_axes(ax, 1, 4.5, 3.6)[0]
    sz = _sz()
    t_null = np.concatenate([np.asarray(v["t_null"], dtype=float) for v in nulls.values()])
    t_null = t_null[np.isfinite(t_null)]
    if not len(t_null):
        raise ValueError("no t-ratio to draw: every null is NaN (statistic='varexpl' computes none)")
    t_obs = np.array([v["t_obs"] for v in nulls.values()], dtype=float)
    both = np.concatenate([t_null, t_obs[np.isfinite(t_obs)]])
    lo, hi = both.min(), both.max()
    edges = np.linspace(lo - 0.02 * (hi - lo), hi + 0.02 * (hi - lo), bins + 1)
    counts, _, _ = ax.hist(t_null, bins=edges, color=CLOUD, ec="white", lw=sz["thin"],
                           label="Shuffled columns (%d)" % len(t_null))
    obs = np.unique(t_obs[np.isfinite(t_obs)])
    for i, t in enumerate(obs):
        ax.axvline(t, color="C1", lw=1.5 * sz["lw"], zorder=3, label="Data" if i == 0 else None)
    ax.set_xlabel("t-ratio (polytope volume / convex hull volume)")
    ax.set_ylabel("Shuffles")
    ax.margins(y=0.15)
    # direct labels instead of a legend: above the histogram's peak, and beside the data line(s)
    peak = int(np.argmax(counts))
    ax.annotate("Shuffled columns\n(%d)" % len(t_null), ((edges[peak] + edges[peak + 1]) / 2, counts[peak]),
                xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", color=MUTED)
    if len(obs):
        ax.annotate("Data" if len(obs) == 1 else "Data\n(%d draws)" % len(obs), (obs.max(), counts.max()),
                    xytext=(4, 0), textcoords="offset points", ha="left", va="top", color="C1",
                    fontweight="bold", annotation_clip=False)
    sig = summarize_significance(table)
    _title(ax, title, "t-ratio test: %s" % (_p_text(sig["p"], sig["resolution"]) if np.isfinite(sig["p"])
                                            else "not computable for the data"))
    return ax


# ---- the polytope on two principal components --------------------------------------------

def pc_plane(X: np.ndarray, pca_result, pcs=(0, 1)):
    """A function taking points of the fit space to their coordinates on two principal components.

    `pca_result` is `prepare.pca(X)`; points are centred on the column means of X (NaN ignored).
    """
    mu = np.nanmean(X, axis=0)
    W = pca_result.components[list(pcs)]
    return lambda P: (np.asarray(P) - mu) @ W.T


def _pc_axes(ax, pca_result, pcs):
    for setter, i in ((ax.set_xlabel, pcs[0]), (ax.set_ylabel, pcs[1])):
        setter("PC%d (%.0f%% of variance)" % (i + 1, 100 * pca_result.explained[i]))
    ax.set_aspect("equal", adjustable="datalim")


def _edges(ax, P2: np.ndarray, **kw):
    """All edges of the simplex with vertices P2 (its 2-D shadow for any k), one legend entry."""
    k = len(P2)
    first = True
    for i in range(k):
        for j in range(i + 1, k):
            ax.plot(P2[[i, j], 0], P2[[i, j], 1], **(kw if first else {**kw, "label": None}))
            first = False


def _ellipse(ax, P: np.ndarray, level: float, **kw):
    """The `level` coverage ellipse of a 2-D Gaussian fitted to the points P."""
    from matplotlib.patches import Ellipse
    from scipy.stats import chi2

    r = np.sqrt(chi2.ppf(level, 2))
    w, U = np.linalg.eigh(np.cov(P.T))
    ang = np.degrees(np.arctan2(U[1, 1], U[0, 1]))
    ax.add_patch(Ellipse(P.mean(0), 2 * r * np.sqrt(max(w[1], 0)), 2 * r * np.sqrt(max(w[0], 0)),
                         angle=ang, fill=False, **kw))


def feature_correlations(X: np.ndarray, pca_result) -> np.ndarray:
    """Correlation of each feature (rows) with each PC score (columns), from the PCA's eigenvalues."""
    sd = np.nanstd(X, axis=0, ddof=1)
    return pca_result.components.T * np.sqrt(pca_result.variances)[None, :] / np.where(sd > 0, sd, 1)[:, None]


def arrow_layout(X, res, pcs, S):
    """Tips of the feature arrows (each feature's correlation with the two PCs, scaled to the
    cloud S) and the groups of features within 12 degrees of each other, which share a label."""
    R = feature_correlations(X, res)[:, list(pcs)]
    # the longest arrow on each axis reaches 70% of the cloud's extent on that axis
    scale = 0.7 * min(np.abs(S[:, i]).max() / max(np.abs(R[:, i]).max(), 1e-12) for i in (0, 1))
    T = R * scale
    ang = np.degrees(np.arctan2(T[:, 1], T[:, 0]))
    order = np.argsort(ang)
    groups = [[order[0]]]
    for i in order[1:]:
        (groups[-1].append(i) if ang[i] - ang[groups[-1][-1]] < 12 else groups.append([i]))
    if len(groups) > 1 and ang[groups[0][0]] + 360 - ang[groups[-1][-1]] < 12:
        groups[0] = groups.pop() + groups[0]
    return T, groups


def _feature_arrows(ax, X, res, pcs, S, features, color, lw, ms):
    """The arrows of `arrow_layout` from the centre; a group's label sits at its longest tip."""
    T, groups = arrow_layout(X, res, pcs, S)
    for dx, dy in T:
        ax.annotate("", xy=(dx, dy), xytext=(0, 0), zorder=2,
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, shrinkA=0, shrinkB=0,
                                    mutation_scale=1.6 * ms))
    for g in groups:
        tip = T[max(g, key=lambda i: np.hypot(*T[i]))]
        u = tip / max(np.hypot(*tip), 1e-12)
        ax.annotate(", ".join(str(features[i]) for i in g), tip, xytext=tuple(3 * u),
                    textcoords="offset points", color=color, fontsize="small",
                    annotation_clip=False, **_outward(u))


def _corner_labels(ax, Zp, col, names=None):
    """A0, A1, ... next to each vertex, pushed away from the polytope's centre, in its colour."""
    c = Zp.mean(axis=0)
    for j, p in enumerate(Zp):
        u = (p - c) / max(np.hypot(*(p - c)), 1e-12)
        ax.annotate(names[j] if names is not None else "A%d" % j, p, xytext=tuple(7 * u),
                    textcoords="offset points", color=col[j], fontweight="bold",
                    annotation_clip=False, zorder=6, **_outward(u))


def polytope(X: np.ndarray, Z: np.ndarray, boot: np.ndarray | None = None, pca_result=None,
             pcs=(0, 1), ax=None, colors=None, point_color=CLOUD, ellipse: float | None = 0.95,
             features=None, arrow_color=MUTED, title=True):
    """Rows of X and the fitted polytope on two principal components.

    The archetypes are labelled at their corners. `boot` (n_boot x k x d, from
    `bootstrap_archetypes`) adds each refit's corners as a cloud around its archetype and, unless
    `ellipse` is None, the ellipse that covers that share of a Gaussian fitted to the cloud in this
    plane. `features` (names, one per column of X) draws each feature's direction as an arrow from
    the centre: its correlation with the two PCs, scaled to the cloud. Edges join every pair of
    archetypes, so k > 3 draws the full shadow. Failed (NaN) refits are left out.
    """
    from physiopareto.prepare import pca

    if boot is not None:
        boot = boot[np.isfinite(boot).all(axis=(1, 2))]
        boot = boot if len(boot) else None
    res = pca(X) if pca_result is None else pca_result
    ax = _new_axes(ax, 1, 5, 5)[0]
    plane = pc_plane(X, res, pcs)
    k = len(Z)
    col = _colors(colors, k)
    sz = _sz()
    S = res.scores[:, list(pcs)]
    ax.scatter(S[:, 0], S[:, 1], s=sz["cloud"], c=point_color, lw=0, rasterized=True, zorder=1)
    if features is not None:
        _feature_arrows(ax, X, res, pcs, S, features, arrow_color, 0.6 * sz["lw"], sz["ms"])
        ax.margins(0.1)
    Zp = plane(Z)
    _edges(ax, Zp, color="k", lw=sz["lw"], zorder=3)
    if boot is not None:
        for j in range(k):
            Bp = plane(boot[:, j, :])
            ax.scatter(Bp[:, 0], Bp[:, 1], s=sz["refit"], color=col[j], alpha=0.45, lw=0, zorder=4)
            if ellipse is not None:
                _ellipse(ax, Bp, ellipse, ec=col[j], lw=sz["lw"], zorder=4)
        # one neutral legend entry each, not one per archetype
        ax.plot([], [], "o", color="0.45", alpha=0.6, ms=0.6 * sz["ms"], ls="none",
                label="Bootstrap refits (%d)" % len(boot))
        if ellipse is not None:
            ax.plot([], [], "o", mfc="none", mec="0.25", mew=sz["lw"], ms=1.6 * sz["ms"], ls="none",
                    label="%.0f%% ellipse of the refits" % (100 * ellipse))
    for j in range(k):
        ax.plot(*Zp[j], "o", color=col[j], mec="k", mew=sz["thin"], ms=1.4 * sz["ms"], zorder=5)
    _corner_labels(ax, Zp, col)
    _pc_axes(ax, res, pcs)
    _title(ax, title, "PC%d vs PC%d, n = %d" % (pcs[0] + 1, pcs[1] + 1, len(X)))
    return ax


DASHES = ["--", ":", "-.", (0, (5, 1, 1, 1, 1, 1))]


def polytopes(X: np.ndarray, Zs: dict, pca_result=None, pcs=(0, 1), ax=None, point_color=CLOUD,
              title=True):
    """Several fits of the same k overlaid on two principal components of X.

    `Zs` maps a legend label to an archetype matrix, or to (Z, line keywords). The first entry is
    the reference, drawn solid black on top; the others take the colour cycle and distinct dashes.
    """
    from physiopareto.prepare import pca

    res = pca(X) if pca_result is None else pca_result
    ax = _new_axes(ax, 1, 5, 5)[0]
    plane = pc_plane(X, res, pcs)
    S = res.scores[:, list(pcs)]
    sz = _sz()
    ax.scatter(S[:, 0], S[:, 1], s=sz["cloud"], c=point_color, lw=0, rasterized=True, zorder=1)
    for i, (label, val) in enumerate(Zs.items()):
        Z, kw = val if isinstance(val, tuple) else (val, {})
        base = (dict(color="k", ls="-", lw=1.3 * sz["lw"], zorder=4) if i == 0 else
                dict(color="C%d" % (i - 1), ls=DASHES[(i - 1) % len(DASHES)], lw=sz["lw"], zorder=3))
        _edges(ax, plane(Z), **{**base, **kw, "label": label})
    _pc_axes(ax, res, pcs)
    _title(ax, title, "PC%d vs PC%d, n = %d" % (pcs[0] + 1, pcs[1] + 1, len(X)))
    return ax


def correlation_heatmap(data, features=None, ax=None, method: str = "pearson",
                        order: str | None = "cluster", threshold: float | None = 0.9,
                        annotate: bool | None = None, cmap="RdBu_r", title=True):
    """Correlations between the features as a lower triangle.

    `data` is a DataFrame (its `features` columns, or all) or a matrix (`features` names its
    columns). Correlations are pairwise-complete, so NaN is allowed. `order="cluster"` reorders
    the features by average-linkage clustering on 1 - |r|, so blocks of related features sit
    together; None keeps the given order. Pairs with |r| >= `threshold` are outlined: such
    near-duplicates pull the fit towards their shared direction (`prepare.prune_correlated`).
    Each cell prints r when `annotate` is True (default: up to 12 features).
    """
    import matplotlib.colors as mcolors
    from matplotlib.patches import Rectangle

    if isinstance(data, pd.DataFrame):
        cols = list(features) if features is not None else list(data.columns)
        df = data[cols].apply(pd.to_numeric, errors="coerce")
    else:
        V = np.asarray(data, dtype=float)
        cols = [str(f) for f in features] if features is not None else ["f%d" % i for i in range(V.shape[1])]
        df = pd.DataFrame(V, columns=cols)
    R = df.corr(method=method).to_numpy()
    d = len(cols)
    if order == "cluster" and d > 2:
        from scipy.cluster.hierarchy import leaves_list, linkage
        from scipy.spatial.distance import squareform

        D_ = np.clip(1 - np.abs(np.nan_to_num(R)), 0, None)
        np.fill_diagonal(D_, 0)
        idx = leaves_list(linkage(squareform(D_, checks=False), "average"))
    else:
        idx = np.arange(d)
    R = R[np.ix_(idx, idx)]
    names = [str(cols[i]) for i in idx]
    M = np.where(np.tril(np.ones((d, d), bool), -1), R, np.nan)[1:, :-1]
    ax = _new_axes(ax, 1, 1.5 + 0.45 * d, 1 + 0.4 * d)[0]
    im = ax.imshow(M, cmap=cmap, norm=mcolors.TwoSlopeNorm(0, -1, 1), aspect="equal")
    if annotate is None:
        annotate = d <= 12
    thin = _sz()["thin"]
    for (i, j), v in np.ndenumerate(M):
        if np.isnan(v):
            continue
        if annotate:
            ax.text(j, i, "%.2f" % v if round(v, 2) != 0 else "0.00", ha="center", va="center",
                    fontsize="small", color="white" if abs(v) > 0.6 else "k")
        if threshold is not None and abs(v) >= threshold:
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="k", lw=2 * thin))
    ax.set_xticks(range(d - 1), names[:-1], rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(d - 1), names[1:])
    ax.tick_params(length=0)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    cb = ax.figure.colorbar(im, ax=ax, shrink=0.8, aspect=20, ticks=[-1, -0.5, 0, 0.5, 1])
    cb.set_label("%s correlation" % method.capitalize())
    cb.outline.set_visible(False)
    _title(ax, title, "Feature correlations, n = %d" % len(df))
    return ax


def pc_grid(X: np.ndarray, Z: np.ndarray | None = None, boot: np.ndarray | None = None,
            pca_result=None, n_pcs: int | None = None, axes=None, colors=None,
            point_color=CLOUD, title=True):
    """Every pair of the first `n_pcs` principal components as a lower-triangle grid.

    Below the diagonal, panel (i, j) is PC j+1 against PC i+1 with the rows, and, if given, the
    polytope's edges, its corners and the bootstrap refits' corners; the corners are labelled in
    the PC1-PC2 panel only, and keep their colour everywhere. The diagonal is the
    distribution of each PC's scores, with each archetype's position as a tick in its colour.
    Columns share x and the off-diagonal panels of a row share y, so one PC has one scale
    throughout; aspect is not forced equal. `n_pcs` defaults to max(k, 3) (k archetypes span k-1
    PCs, so the extra one shows whether anything is left), capped at the number of features.
    `axes` is an n_pcs x n_pcs array; the upper triangle is hidden.
    """
    from physiopareto.prepare import pca

    res = pca(X) if pca_result is None else pca_result
    d = res.components.shape[0]
    k = 0 if Z is None else len(Z)
    n = min(d, n_pcs if n_pcs is not None else max(k, 3))
    if n < 2:
        raise ValueError("pc_grid needs at least two PCs")
    col = _colors(colors, max(k, 1))
    sz = _sz()
    if axes is None:
        import matplotlib.pyplot as plt

        fig, axs = plt.subplots(n, n, figsize=(2 * n, 2 * n), layout="constrained", squeeze=False)
    else:
        axs = np.asarray(axes).reshape(n, n)
        fig = axs[0, 0].figure
    S = res.scores[:, :n]
    plane = pc_plane(X, res, tuple(range(n)))
    Zp = plane(Z) if Z is not None else None
    Bp = None if boot is None else plane(boot.reshape(-1, boot.shape[-1])).reshape(len(boot), k, n)
    lims = []
    for i in range(n):
        pts = [S[:, i]] + ([Zp[:, i]] if Zp is not None else []) + \
            ([Bp[:, :, i].ravel()] if Bp is not None else [])
        v = np.concatenate(pts)
        lo, hi = np.nanmin(v), np.nanmax(v)
        pad = (0.2 if Zp is not None else 0.05) * (hi - lo)
        lims.append((lo - pad, hi + pad))
    for r in range(n):
        for c in range(n):
            ax = axs[r, c]
            if c > r:
                ax.set_visible(False)
                continue
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_xlim(lims[c])
            if r == c:
                ax.hist(S[:, c], bins=30, range=lims[c], color=CLOUD, lw=0)
                ax.set_yticks([])
                ax.spines["left"].set_visible(False)
                if Zp is not None:
                    for j in range(k):
                        ax.axvline(Zp[j, c], ymax=0.25, color=col[j], lw=1.5 * sz["lw"])
            else:
                ax.set_ylim(lims[r])
                ax.scatter(S[:, c], S[:, r], s=sz["cloud"], c=point_color, lw=0, rasterized=True,
                           zorder=1)
                if Zp is not None:
                    P2 = Zp[:, [c, r]]
                    _edges(ax, P2, color="k", lw=sz["lw"], zorder=3)
                    if Bp is not None:
                        for j in range(k):
                            ax.scatter(Bp[:, j, c], Bp[:, j, r], s=sz["refit"], color=col[j],
                                       alpha=0.45, lw=0, zorder=4)
                    for j in range(k):
                        ax.plot(*P2[j], "o", color=col[j], mec="k", mew=sz["thin"],
                                ms=1.2 * sz["ms"], zorder=5)
                    if (r, c) == (1, 0):          # colour identifies them elsewhere
                        _corner_labels(ax, P2, col)
            lab = "PC%d (%.0f%%)" % (c + 1, 100 * res.explained[c])
            if r == n - 1:
                ax.set_xlabel(lab)
            else:
                ax.tick_params(labelbottom=False)
            if c == 0 and r > 0:
                ax.set_ylabel("PC%d (%.0f%%)" % (r + 1, 100 * res.explained[r]))
            elif r != c:
                ax.tick_params(labelleft=False)
    if title is not False and axes is None:
        fig.suptitle("First %d PCs, n = %d" % (n, len(X)) if title is True else str(title),
                     fontsize=axs[0, 0].title.get_fontsize())
    return axs


def loadings_heatmap(X: np.ndarray, pca_result=None, features=None, n_pcs: int | None = None,
                     ax=None, cmap="RdBu_r", title=True):
    """Each feature's correlation with each of the first `n_pcs` principal components.

    The correlation is the loading scaled by the PC's SD over the feature's SD, so it lies in
    [-1, 1] and reads the same for every PC (a raw unit loading shrinks as d grows). Each cell
    prints its value; columns are headed by the PC and its share of variance. `n_pcs` defaults to
    all PCs up to 6.
    """
    import matplotlib.colors as mcolors

    from physiopareto.prepare import pca

    res = pca(X) if pca_result is None else pca_result
    d = res.components.shape[0]
    n = min(d, n_pcs if n_pcs is not None else 6)
    R = feature_correlations(X, res)[:, :n]
    names = [str(f) for f in features] if features is not None else ["f%d" % i for i in range(d)]
    ax = _new_axes(ax, 1, 1.4 + 0.6 * n, 0.8 + 0.3 * d)[0]
    im = ax.imshow(R, cmap=cmap, norm=mcolors.TwoSlopeNorm(0, -1, 1), aspect="auto")
    for (i, j), v in np.ndenumerate(R):
        ax.text(j, i, "%.2f" % v if round(v, 2) != 0 else "0.00", ha="center", va="center",
                fontsize="small", color="white" if abs(v) > 0.6 else "k")
    ax.set_xticks(range(n), ["PC%d\n(%.0f%%)" % (j + 1, 100 * res.explained[j]) for j in range(n)])
    ax.set_yticks(range(d), names)
    ax.tick_params(length=0)
    ax.xaxis.tick_top()
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    cb = ax.figure.colorbar(im, ax=ax, shrink=0.8, aspect=20, ticks=[-1, -0.5, 0, 0.5, 1])
    cb.set_label("Correlation of feature with PC")
    cb.outline.set_visible(False)
    _title(ax, title, "Features on the PCs")
    return ax


# ---- what each archetype is ---------------------------------------------------------------

def archetype_bars(z: pd.DataFrame, lo: np.ndarray | None = None, hi: np.ndarray | None = None,
                   axes=None, colors=None, xlabel: str = "Archetype value (SD from the cohort mean)",
                   title=True):
    """One panel of horizontal bars per archetype: its value on each feature, on one shared,
    symmetric x scale so panels compare. Feature names are shown on the first panel only.

    `z` has one row per archetype and one column per feature (`archetype_tables`); `lo`, `hi`
    (k x d, same space) draw an interval, e.g. bootstrap percentiles; it is drawn where it lies,
    also when it does not contain the bar's end.
    """
    k = len(z)
    owns = axes is None
    axs = _new_axes(axes, k, 3.6 * k, 3.6, sharey=True)
    col = _colors(colors, k)
    features = [str(c) for c in z.columns]
    names = [str(z.index[j]) if not isinstance(z.index, pd.RangeIndex) else "A%d" % j for j in range(k)]
    sz = _sz()
    vals = z.to_numpy(dtype=float)
    m = np.nanmax(np.abs(vals if lo is None else np.concatenate([vals, lo, hi])))
    for j, ax in enumerate(axs[:k]):
        v = vals[j]
        ax.barh(features, v, color=col[j], height=0.7)
        if lo is not None:
            ax.errorbar((lo[j] + hi[j]) / 2, features, xerr=(hi[j] - lo[j]) / 2, fmt="none", ecolor="k",
                        elinewidth=sz["thin"], capthick=sz["thin"], capsize=0.6 * sz["ms"])
        ax.axvline(0, color="k", lw=sz["thin"])
        ax.set_xlim(-1.1 * m, 1.1 * m)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        if j > 0:
            ax.tick_params(labelleft=False)
        if title is True:
            ax.set_title(names[j], color=col[j], fontweight="bold")
        elif title:
            ax.set_title(str(title) if k == 1 else "%s %s" % (title, names[j]))
    for ax in axs[:k]:                                   # first feature on top
        if ax.get_ylim()[0] < ax.get_ylim()[1]:
            ax.invert_yaxis()
    _row_xlabel(axs[:k], owns, xlabel)
    return axs


def archetype_units(units: pd.DataFrame, cohort: pd.DataFrame, unit_of: dict | None = None,
                    lo: pd.DataFrame | None = None, hi: pd.DataFrame | None = None,
                    axes=None, colors=None, title=True, whis=(5, 95), legend: bool = True):
    """Each archetype's value on each feature in original units, against the cohort's spread.

    One thin panel per feature (units differ, so each has its own x axis): the cohort as a grey
    box (25th-75th percentile, whiskers at `whis` percentiles, median tick), each archetype as a
    dot in its colour. `units` is the second output of `archetype_tables` (archetypes x features);
    `cohort` holds the fitted rows in original units (e.g. `df.iloc[prep.rows][features]`);
    `unit_of` maps a feature to its unit, printed under its name. A dot past the whiskers is an
    archetype more extreme than almost every row: archetypes are corners, so this is expected on
    the features that define them. `lo`, `hi` (same shape as `units`, e.g. from
    `read.archetype_intervals`) draw each archetype's interval as a line through its dot; the dots
    are then set slightly apart vertically so overlapping intervals stay readable. `legend` puts
    one key for the archetype colours and the cohort box under the last panel.
    """
    feats = [str(c) for c in units.columns]
    d, k = len(feats), len(units)
    owns = axes is None
    if owns:
        import matplotlib.pyplot as plt

        fig, axs = plt.subplots(d, 1, figsize=(5, 0.55 * d + 0.8), layout="constrained")
        axs = np.atleast_1d(axs)
        for ax in axs:
            ax.spines[["top", "right", "left"]].set_visible(False)
    else:
        axs = np.atleast_1d(axes)
    col = _colors(colors, k)
    names = [str(n) for n in units.index]
    sz = _sz()
    for i, (ax, f) in enumerate(zip(axs, feats)):
        v = pd.to_numeric(cohort[f], errors="coerce").dropna().to_numpy()
        q = np.percentile(v, [whis[0], 25, 50, 75, whis[1]])
        ax.plot([q[0], q[4]], [0, 0], color=CLOUD, lw=sz["lw"], solid_capstyle="butt", zorder=1)
        ax.plot([q[1], q[3]], [0, 0], color=CLOUD, lw=4 * sz["lw"], solid_capstyle="butt", zorder=1)
        ax.plot([q[2], q[2]], [-0.18, 0.18], color="0.45", lw=sz["thin"], zorder=2)
        a = units[f].to_numpy(dtype=float)
        y = np.zeros(k) if lo is None else np.linspace(0.22, -0.22, k) if k > 1 else np.zeros(1)
        if lo is not None:
            ax.hlines(y, lo[f].to_numpy(dtype=float), hi[f].to_numpy(dtype=float), colors=col[:k],
                      lw=1.5 * sz["lw"], zorder=2.5)
        ax.scatter(a, y, s=(1.2 * sz["ms"]) ** 2, c=col[:k], edgecolors="k",
                   linewidths=sz["thin"], zorder=3)
        ax.set_ylim(-0.6, 0.6)
        ax.set_yticks([0])
        ax.set_yticklabels([f if not (unit_of and f in unit_of) else "%s\n(%s)" % (f, unit_of[f])])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.locator_params(axis="x", nbins=5)
        ax.margins(x=0.06)
    if legend:
        from matplotlib.lines import Line2D

        ms = 1.2 * sz["ms"]
        handles = [Line2D([], [], ls="none", marker="o", ms=ms, mfc=col[j], mec="k",
                          mew=sz["thin"], label=names[j]) for j in range(k)]
        if lo is not None:
            handles.append(Line2D([], [], color="0.3", lw=1.5 * sz["lw"], label="Interval"))
        handles.append(Line2D([], [], color=CLOUD, lw=4 * sz["lw"],
                              label="Cohort: 25-75th (box), %d-%dth percentile" % whis))
        # under the last panel's tick labels; constrained layout makes room for it
        axs[-1].legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0), ncol=len(handles),
                       borderaxespad=2.2, frameon=False, handlelength=1.5, columnspacing=1.2)
    _title(axs[0], title, "Archetypes against the cohort, in original units")
    return axs


# ---- held-out variables against distance ---------------------------------------------------

def _end_labels(ax, lines, color_of):
    """Label each line at its right end, in its colour, instead of a legend.

    Labels whose line ends are closer than a line of text are spread about their common
    centre, so call this once the y limits are final.
    """
    import matplotlib as mpl

    ends = {}
    for name, (x, y) in lines.items():
        ok = np.isfinite(y)
        if ok.any():
            ends[name] = (x[ok][-1], y[ok][-1])
    if not ends:
        return
    names = list(ends)
    at = ax.transData.transform([ends[n] for n in names])[:, 1] * 72.0 / ax.figure.dpi    # points
    gap = 1.15 * mpl.rcParams["font.size"]
    order = np.argsort(at)
    shift = np.zeros(len(names))
    start = 0
    for stop in range(1, len(order) + 1):       # a run of ends each closer than `gap` to the next
        if stop == len(order) or at[order[stop]] - at[order[stop - 1]] >= gap:
            run = order[start:stop]
            want = at[run].mean() + gap * (np.arange(len(run)) - (len(run) - 1) / 2)
            shift[run] = want - at[run]
            start = stop
    for name, dy in zip(names, shift):
        ax.annotate(name, ends[name], xytext=(4, dy), textcoords="offset points",
                    ha="left", va="center", color=color_of[name], fontweight="bold",
                    annotation_clip=False)


def distance_profiles(prof: pd.DataFrame, variables, ylabels=None, levels=None, axes=None,
                      colors=None, title=True):
    """Mean of each held-out variable in distance bins, one line per archetype, one panel per variable.

    `prof` is the second output of `read.enrichment`. For a categorical variable the line is
    the share of rows at `levels[var]` (default: the first level in `prof`). Bin 1 is nearest.
    Lines are labelled at their right end.
    """
    variables = list(variables)
    owns = axes is None
    axs = _new_axes(axes, len(variables), 4.5 * len(variables), 3.8)
    archs = list(dict.fromkeys(prof["archetype"]))
    col = dict(zip(archs, _colors(colors, len(archs))))
    sz = _sz()
    for i, (ax, var) in enumerate(zip(axs, variables)):
        p = prof[prof["variable"] == var]
        level = (levels or {}).get(var, p["level"].unique()[0])
        p = p[p["level"] == level]
        lines = {}
        for a in archs:
            q = p[p["archetype"] == a].sort_values("bin")
            x, y = q["bin"].to_numpy() + 1, q["value"].to_numpy(dtype=float)
            ax.plot(x, y, "o-", color=col[a], lw=sz["lw"], ms=0.7 * sz["ms"], label=a)
            lines[a] = (x, y)
        _end_labels(ax, lines, col)
        nb = int(p["bin"].max()) + 1 if len(p) else 0
        ax.set_xticks(np.arange(1, nb + 1))
        ax.margins(x=0.04)
        ax.set_ylabel(ylabels[i] if ylabels is not None else
                      ("Mean %s" % var if level == "" else "Share with %s = %s" % (var, level)))
        name = str(var)[:1].upper() + str(var)[1:]
        _title(ax, title, name if level == "" else "%s = %s" % (var, level))
    _row_xlabel(axs[:len(variables)], owns, "Distance to the archetype (bin, 1 = nearest)")
    return axs


def _effect_text(r) -> str:
    if r["kind"] == "categorical":
        v = round(100 * r["effect"])
        return "0 pp" if v == 0 else "%+d pp" % v
    v = round(r["effect"], 1)
    return "0.0 SD" if v == 0 else "%+.1f SD" % v


def enrichment_heatmap(stats: pd.DataFrame, ax=None, alpha: float = 0.05, cap: float = 20,
                       title=True, cmap="RdBu_r"):
    """Every held-out variable against every archetype in one grid (`read.enrichment` stats).

    Colour is the signed significance, sign(effect) x -log10(BH-adjusted P), capped at `cap`:
    red = higher (or more frequent) near the archetype, blue = lower. Each cell prints its effect
    in its own unit: SD from the cohort mean in the nearest distance bin for a number, percentage
    points over the cohort share for a category level. Cells with BH-adjusted P < `alpha` are
    printed bold; the shuffled control, if present, is the bottom row.
    """
    import matplotlib.colors as mcolors

    st = stats.copy()
    st["row"] = np.where(st["level"].astype(str) == "", st["variable"].astype(str),
                         st["variable"].astype(str) + " = " + st["level"].astype(str))
    rows = list(dict.fromkeys(st.loc[~st["is_control"], "row"])) + \
        list(dict.fromkeys(st.loc[st["is_control"], "row"]))
    archs = sorted(st["archetype"].unique(), key=lambda a: (len(a), a))
    S = np.full((len(rows), len(archs)), np.nan)
    cell = {}
    for _, r in st.iterrows():
        i, j = rows.index(r["row"]), archs.index(r["archetype"])
        logp = -np.log10(max(r["p_bh"], 1e-300))
        S[i, j] = np.sign(r["effect"]) * min(logp, cap)
        cell[i, j] = r
    ax = _new_axes(ax, 1, 1.2 + 0.9 * len(archs), 0.8 + 0.35 * len(rows))[0]
    vmax = max(np.nanmax(np.abs(S)), -np.log10(alpha) * 1.5)
    im = ax.imshow(S, cmap=cmap, norm=mcolors.TwoSlopeNorm(0, -vmax, vmax), aspect="auto")
    for (i, j), r in cell.items():
        strong = abs(S[i, j]) > 0.6 * vmax
        ax.text(j, i, _effect_text(r), ha="center", va="center", fontsize="small",
                color="white" if strong else "k",
                fontweight="bold" if r["p_bh"] < alpha else "normal")
    ax.set_xticks(range(len(archs)), archs)
    ax.set_yticks(range(len(rows)), rows)
    ax.tick_params(length=0)
    ax.xaxis.tick_top()
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    n_ctrl = int(st.loc[st["is_control"], "row"].nunique())
    if n_ctrl:
        ax.axhline(len(rows) - n_ctrl - 0.5, color="k", lw=_sz()["thin"])
    cb = ax.figure.colorbar(im, ax=ax, shrink=0.8, aspect=20)
    cb.set_label("Signed $-\\log_{10}$ BH-adjusted P\n(+ = higher near the archetype)")
    cb.outline.set_visible(False)
    _title(ax, title, "Held-out variables near each archetype")
    return ax


def enrichment_curves(stats: pd.DataFrame, prof: pd.DataFrame, variable: str, levels=None, axes=None,
                      colors=None, title=True):
    """How over-represented each level of a category is by distance to each archetype.

    One panel per level of `variable` (the cohorts of a pooled table, a diagnosis), one line per
    archetype: the level's share of the rows in each distance bin over its share of all rows
    (`read.enrichment` outputs). 1 (dashed) = as common as anywhere; a level enriched at an
    archetype starts above 1 in bin 1 and falls. Shares are divided by the overall share so
    that levels of different size are on one scale; every panel gets the same y range. Lines
    are labelled at their right end.
    """
    st = stats[(stats["variable"] == variable) & (stats["kind"] == "categorical")]
    overall = st.groupby("level")["cohort_value"].first()
    levels = list(levels) if levels is not None else list(dict.fromkeys(
        prof.loc[prof["variable"] == variable, "level"]))
    owns = axes is None
    axs = _new_axes(axes, len(levels), 3.6 * len(levels), 3.6)
    top, drawn = 1.0, []
    archs = list(dict.fromkeys(prof["archetype"]))
    col = dict(zip(archs, _colors(colors, len(archs))))
    sz = _sz()
    for i, (ax, level) in enumerate(zip(axs, levels)):
        p = prof[(prof["variable"] == variable) & (prof["level"] == str(level))]
        lines = {}
        for a in archs:
            q = p[p["archetype"] == a].sort_values("bin")
            x, y = q["bin"].to_numpy() + 1, q["value"].to_numpy(dtype=float) / overall[str(level)]
            ax.plot(x, y, "o-", color=col[a], lw=sz["lw"], ms=0.7 * sz["ms"], label=a)
            lines[a] = (x, y)
            top = max(top, float(np.nanmax(y))) if np.isfinite(y).any() else top
        drawn.append(lines)
        ax.axhline(1.0, color="k", ls="--", lw=sz["thin"], zorder=0)
        nb = int(p["bin"].max()) + 1 if len(p) else 0
        ax.set_xticks(np.arange(1, nb + 1))
        ax.margins(x=0.04)
        if i == 0:
            ax.set_ylabel("Share in the bin / overall share")
        _title(ax, title, str(level))
    for ax, lines in zip(axs, drawn):
        ax.set_ylim(0, 1.08 * top)
        _end_labels(ax, lines, col)
    _row_xlabel(axs[:len(levels)], owns, "Distance to the archetype (bin, 1 = nearest)")
    return axs


# ---- every row on the simplex -------------------------------------------------------------

def simplex(A: np.ndarray, values=None, label: str | None = None, ax=None, colors=None,
            cmap="viridis", s=None, title=True, point_color=CLOUD):
    """Rows drawn by their weights on a regular polygon (a triangle for k = 3); corners labelled.

    `values` (one per row) colours the points, with `label` on the colour bar; otherwise they
    are drawn in `point_color`, one colour or one per row.
    """
    from physiopareto.read import simplex_layout

    ax = _new_axes(ax, 1, 5, 5)[0]
    P, corners = simplex_layout(A)
    k = len(corners)
    col = _colors(colors, k)
    sz = _sz()
    sc = ax.scatter(P[:, 0], P[:, 1], s=sz["cloud"] if s is None else s, lw=0, rasterized=True,
                    zorder=2, c=point_color if values is None else values,
                    cmap=None if values is None else cmap)
    ax.fill(corners[:, 0], corners[:, 1], fill=False, ec="k", lw=sz["thin"], zorder=3)
    for j, (x, y) in enumerate(corners):
        u = np.array([x, y])
        ax.annotate("A%d" % j, (x, y), xytext=tuple(6 * u), textcoords="offset points",
                    color=col[j], fontweight="bold", annotation_clip=False, **_outward(u))
    ax.set_aspect("equal")
    ax.margins(0.08)
    ax.set_axis_off()
    if values is not None:
        ax.figure.colorbar(sc, ax=ax, shrink=0.6, label=label, aspect=25)
    _title(ax, title, "Archetype weights, n = %d" % len(A))
    return ax


# ---- a second cohort on fixed archetypes ----------------------------------------------------

def projection(A_ref: np.ndarray, out_ref: np.ndarray, A_new: np.ndarray, out_new: np.ndarray,
               groups=None, axes=None, colors=None, ref_label: str = "reference", bins: int = 30,
               s=None, title=True):
    """Does a second cohort sit on the reference's simplex: two panels from `project.project`.

    Left: reference rows (grey) and projected rows (one colour per level of `groups`) by their
    weights on the fixed archetypes. Every row is drawn at its nearest point of the polytope, so
    this panel shows where a cohort sits on the simplex and cannot show that it lies off it.
    Right: how far each row lies outside the polytope, as the share of each group's rows per
    bin, with the reference's 97.5th percentile as a dashed line (2.5% of a group that looks
    like the reference falls beyond it). The top 1% of the widest group is gathered in the
    last bin. Histograms and the line carry legend labels; call `axes[1].legend()`.
    """
    from physiopareto.read import simplex_layout

    axs = _new_axes(axes, 2, 9, 4.2)
    A_ref, A_new = np.asarray(A_ref, dtype=float), np.asarray(A_new, dtype=float)
    out_ref, out_new = np.asarray(out_ref, dtype=float), np.asarray(out_new, dtype=float)
    groups = np.full(len(A_new), "new") if groups is None else np.asarray(groups).astype(str)
    levels = sorted(pd.unique(groups))
    col = _colors(colors, len(levels))
    sz = _sz()
    size = sz["cloud"] if s is None else s

    ax = axs[0]
    P, corners = simplex_layout(A_ref)
    ax.scatter(P[:, 0], P[:, 1], s=size, lw=0, c=CLOUD, rasterized=True, zorder=2)
    for g, c in zip(levels, col):
        Pg = A_new[groups == g] @ corners
        ax.scatter(Pg[:, 0], Pg[:, 1], s=size, lw=0, color=c, alpha=0.6, rasterized=True, zorder=3)
    ax.fill(corners[:, 0], corners[:, 1], fill=False, ec="k", lw=sz["thin"], zorder=4)
    for j, (x, y) in enumerate(corners):
        u = np.array([x, y])
        ax.annotate("A%d" % j, (x, y), xytext=tuple(6 * u), textcoords="offset points",
                    fontweight="bold", annotation_clip=False, **_outward(u))
    ax.set_aspect("equal")
    ax.margins(0.08)
    ax.set_axis_off()
    _title(ax, title, "Weights on the %s's archetypes" % ref_label)

    ax = axs[1]
    parts = [(ref_label, out_ref, None)] + [(g, out_new[groups == g], c) for g, c in zip(levels, col)]
    top = max([float(np.quantile(o, 0.99)) for _, o, _ in parts if len(o)], default=0.0)
    edges = np.linspace(0.0, top if top > 0 else 1.0, bins + 1)
    for name, o, c in parts:
        if not len(o):
            continue
        kw = dict(color=CLOUD) if c is None else dict(histtype="step", color=c, lw=sz["lw"])
        ax.hist(np.clip(o, 0, edges[-1]), edges, weights=np.full(len(o), 1.0 / len(o)),
                label="%s, n = %d" % (name, len(o)), **kw)
    if len(out_ref):
        ax.axvline(float(np.quantile(out_ref, 0.975)), color="k", ls="--", lw=sz["thin"],
                   label="97.5%% of the %s" % ref_label)
    ax.set_xlabel("Distance outside the polytope (SD)")
    ax.set_ylabel("Share of rows")
    _title(ax, title, "Distance outside the polytope")
    return axs
