"""Every figure of a run, drawn from (cfg, res) by `physiopareto.plot`. No streamlit here.

    fig, caption = figures.draw("polytope", cfg, res)

`FIGURES` lists them with the steps each needs. A figure that cannot be drawn for this run
raises `Unavailable` with the reason. The GUI shows these; the exported script saves them.
Figures are `matplotlib.figure.Figure` objects with their own Agg canvas, not pyplot figures,
so nothing accumulates in pyplot's registry while the app runs.
"""

import os
import sys
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

import physiopareto as pp
from physiopareto.gui import pipeline as pl

MM = 1 / 25.4
SINGLE, DOUBLE = 89, 183          # column widths, mm
DPI = 200

_FALLBACK_RC = {
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7, "xtick.labelsize": 6,
    "ytick.labelsize": 6, "legend.fontsize": 6, "axes.linewidth": 0.5, "lines.linewidth": 0.75,
    "lines.markersize": 3, "figure.facecolor": "white", "savefig.facecolor": "white",
}
_safeplot = None


class Unavailable(Exception):
    """This figure does not exist for this run; the message says why."""


def use_style() -> str:
    """Draft-mode rcParams from the plot skill when it is installed, a small fallback otherwise."""
    global _safeplot
    import matplotlib

    path = os.path.expanduser("~/.claude/skills/plot/scripts")
    try:
        if path not in sys.path:
            sys.path.insert(0, path)
        import safeplot
        import style

        style.use("draft")
        _safeplot = safeplot
        return "plot skill, draft mode"
    except Exception:
        matplotlib.rcParams.update(_FALLBACK_RC)
        return "fallback style"


def new_figure(width_mm: float, height_mm: float, nrows: int = 1, ncols: int = 1, squeeze: bool = True):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(width_mm * MM, height_mm * MM), layout="constrained")
    FigureCanvasAgg(fig)
    return fig, fig.subplots(nrows, ncols, squeeze=squeeze)


def finalize(fig):
    """Move legends and labels off the data (plot skill's geometry check), when it is installed."""
    if _safeplot is not None:
        try:
            _safeplot.finalize(fig, None, dpi=DPI, verbose=False)
        except Exception:
            pass
    return fig


def _n(res) -> int:
    return len(res["prep"].X)


def _plural(n: int, word: str) -> str:
    return "%d %s%s" % (n, word, "" if n == 1 else "s")


def _feature_Z(res):
    sp = res["space"]
    boot = res.get("boot")
    return sp.to_features(res["fit"].Z), None if boot is None else sp.to_features(boot)


# ---------------------------------------------------------------------------------------------


def correlations(cfg, res):
    prep = res["prep"]
    d = len(prep.features)
    side = min(SINGLE + 6 * max(d - 8, 0), DOUBLE)
    fig, ax = new_figure(side, side * 0.75)
    pp.plot.correlation_heatmap(prep.X, prep.features, ax=ax)
    pairs = pp.prepare.high_correlation_pairs(prep.values, prep.features)
    return fig, ("Pearson correlation between the %d prepared features, ordered by clustering on 1 - |r|; "
                 "%s at |r| ≥ 0.9 (outlined). n = %d." % (d, _plural(len(pairs), "pair"), _n(res)))


def scree(cfg, res):
    null = res["scree"]["null"]
    fig, ax = new_figure(SINGLE, 62)
    pp.plot.scree(null, ax=ax)
    ax.legend()
    return fig, ("%s above the 95th percentile of %d column shuffles (dashed). n = %d."
                 % (_plural(null["n_signal"], "principal component"), null["n_perm"], _n(res)))


def loadings(cfg, res):
    prep = res["prep"]
    d = len(prep.features)
    fig, ax = new_figure(min(SINGLE + 5 * max(d - 8, 0), DOUBLE), 40 + 4 * d)
    pp.plot.loadings_heatmap(prep.X, pca_result=res["scree"]["pca"], features=prep.features, ax=ax)
    return fig, "Correlation of each feature with each principal component. n = %d." % _n(res)


def k_diagnostics(cfg, res):
    scan, pick = res["scan"]["scan"], res["scan"]["pick"]
    fig, axs = new_figure(DOUBLE, 55, ncols=3)
    pp.plot.k_diagnostics(scan, cfg["fit"]["k"], axes=axs)
    axs[0].legend(loc="lower right")
    return fig, ("Variance explained (elbow at k = %s), information criterion (minimum at k = %s) and "
                 "corner variance over %d bootstrap refits (stable up to k = %s); suggested k = %s, "
                 "chosen k = %d (orange). n = %d."
                 % (pick["varexpl_elbow"], pick["ic_minimum"], cfg["scan"]["n_bootstrap"],
                    pick["bootstrap_stable"], pick["suggested"], cfg["fit"]["k"], _n(res)))


def pursuit_path(cfg, res):
    table = res["pursuit_path"]["table"]
    lam = cfg["space"]["pursuit"]["lam"]
    fig, ax = new_figure(SINGLE, 62)
    pp.plot.pursuit_path(table, chosen=lam if lam in set(table["lam"]) else None, ax=ax)
    return fig, ("Variance kept against the share outside the polytope for each lam (k = %d). The plane "
                 "is chosen to look like a polytope: test it only with the rerun search." % cfg["fit"]["k"])


def t_ratio(cfg, res):
    t = res["test"]
    if cfg["test"]["statistic"] == "varexpl":
        raise Unavailable("the test ran on variance explained only; there is no t-ratio to draw")
    if not np.isfinite(t["table"]["t_ratio"]).any():
        raise Unavailable("the t-ratio is NaN (the convex hull fails above about 8 dimensions); "
                          "use PCA space or the variance-explained statistic")
    fig, ax = new_figure(SINGLE, 58)
    pp.plot.t_ratio_null(t["table"], t["nulls"], ax=ax)
    s = t["summary"]
    return fig, ("t-ratio of the k = %d polytope against shuffled data: observed %.3f, null median %.3f; "
                 "P = %.3g (%s)." % (cfg["fit"]["k"], t["table"]["t_ratio"].median(),
                                    t["table"]["null_median"].median(), s["p"], s["label"]))


# levels of a category: away from the blue, orange and green of the first archetypes' corners
LEVEL_COLORS = ["#7b3294", "#e0b400", "#17becf", "#b2182b", "#e377c2", "#8c564b", "#9acd32", "#222222"]


@dataclass
class RowColor:
    """How view.row_color colours the prepared rows: by number (`values`) or by level (`codes` into
    `levels`, -1 for other or missing). `rgba` has one colour per row; rows without a value are grey."""
    label: str
    rgba: np.ndarray
    values: np.ndarray | None = None
    codes: np.ndarray | None = None
    levels: tuple = ()          # (legend entry, colour) of each level

    @property
    def missing(self) -> np.ndarray:
        return self.codes < 0 if self.values is None else ~np.isfinite(self.values)

    @property
    def caption(self) -> str:
        n = int(self.missing.sum())
        what = "no value" if self.values is not None else "another level or no value"
        return " Rows are coloured by %s%s." % (self.label, " (grey: %s, %d)" % (what, n) if n else "")


def _column(res, col: str):
    """(label, values, is it a number) of a column on the prepared rows: a feature as prepared (in its
    units), or another column of the table. None when there is no such column."""
    prep = res["prep"]
    if col in prep.features:
        label, v = pl.feature_values(prep, list(prep.features).index(col))
        return label, pd.Series(v), True
    if col not in res["table"].columns:
        return None
    v = res["table"][col].iloc[prep.rows].reset_index(drop=True)
    if not pd.api.types.is_numeric_dtype(v) or pd.api.types.is_bool_dtype(v):
        return col, v, False
    v = pd.Series(v.astype("Float64").to_numpy(dtype=float, na_value=np.nan))
    return col, v.where(np.isfinite(v)), True


def row_color(cfg, res) -> RowColor | None:
    """The colours of view.row_color: a feature as prepared (in its units), or another column of the
    table. A number with more than two values gets a colour scale, anything else its 8 commonest levels."""
    from matplotlib.colors import Normalize, to_rgba

    col = cfg["view"]["row_color"]
    found = _column(res, col) if col else None
    if found is None:
        return None
    label, v, numeric = found
    grey = to_rgba(pp.plot.CLOUD)
    if numeric and v.nunique() > 2:
        x = v.to_numpy()
        rgba = matplotlib_cmap("viridis")(Normalize(np.nanmin(x), np.nanmax(x))(np.nan_to_num(x, nan=np.nanmin(x))))
        rgba[np.isnan(x)] = grey
        return RowColor(label, rgba, values=x)
    names = v.map(lambda a: "%g" % a, na_action="ignore") if numeric else v
    names = names.astype("string")
    counts = names.value_counts()
    top = list(counts.index[:8])
    if numeric:
        top.sort(key=float)
    codes = names.map({a: i for i, a in enumerate(top)}).astype("Float64").to_numpy(dtype=float, na_value=-1).astype(int)
    colors = [to_rgba(c) for c in LEVEL_COLORS[:len(top)]]
    return RowColor(label, np.array(colors + [grey])[codes], codes=codes,
                    levels=tuple(("%s (%d)" % (a, counts[a]), c) for a, c in zip(top, colors)))


def _color_key(fig, ax, rc: RowColor, **kw):
    """The colour bar of a RowColor on `ax` (one or several), or its levels as legend handles."""
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from matplotlib.lines import Line2D

    if rc.values is not None:
        norm = Normalize(np.nanmin(rc.values), np.nanmax(rc.values))
        fig.colorbar(ScalarMappable(norm, "viridis"), ax=ax, label=rc.label, **kw)
        return []
    entries = list(rc.levels) + ([("other or missing", pp.plot.CLOUD)] if rc.missing.any() else [])
    return [Line2D([], [], ls="none", marker="o", mew=0, color=c, label=name) for name, c in entries]


def _color_legend(fig, rc: RowColor, handles) -> None:
    """The levels in a row under the figure, off the data."""
    fig.legend(handles=handles, title=rc.label, loc="outside lower center", ncols=min(len(handles), 4))


def polytope(cfg, res):
    prep, fit = res["prep"], res["fit"]
    Z, boot = _feature_Z(res)
    pcs = tuple(cfg["view"]["pcs"])
    rc = row_color(cfg, res)
    fig, ax = new_figure(SINGLE, 70 if rc is None or rc.values is not None else 82)
    pp.plot.polytope(prep.X, Z, boot=boot, pca_result=pp.pca(prep.X), pcs=pcs, ax=ax,
                     point_color=pp.plot.CLOUD if rc is None else rc.rgba,
                     features=prep.features if len(prep.features) <= 12 else None)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="upper right")
    if rc is not None and (handles := _color_key(fig, ax, rc, shrink=0.8)):
        _color_legend(fig, rc, handles)
    cap = "The k = %d polytope on PC%d and PC%d; it explains %.0f%% of the variance of the fit space" % (
        fit.k, pcs[0] + 1, pcs[1] + 1, 100 * fit.varexpl)
    if boot is not None:
        cap += "; ellipses cover 95%% of %d bootstrap refits of each corner" % len(boot)
    return fig, cap + "." + (rc.caption if rc else "") + " n = %d." % _n(res)


def pc_grid(cfg, res):
    prep, fit = res["prep"], res["fit"]
    Z, boot = _feature_Z(res)
    rc = row_color(cfg, res)
    n_grid = min(max(fit.k, 3), len(prep.features), 5)
    fig, axs = new_figure(SINGLE + 20 * (n_grid - 3), 85 + 20 * (n_grid - 3), nrows=n_grid, ncols=n_grid)
    pp.plot.pc_grid(prep.X, Z, boot=boot, pca_result=pp.pca(prep.X), n_pcs=n_grid, axes=axs,
                    point_color=pp.plot.CLOUD if rc is None else rc.rgba)
    if rc is not None and (handles := _color_key(fig, axs, rc, shrink=0.6)):
        _color_legend(fig, rc, handles)
    return fig, ("Rows, the k = %d polytope and its bootstrap refits on every pair of the first %d "
                 "principal components.%s n = %d." % (fit.k, n_grid, rc.caption if rc else "", _n(res)))


def archetype_bars(cfg, res):
    t = pl.tables(res)
    k = res["fit"].k
    d = t["z"].shape[1]
    fig, axs = new_figure(DOUBLE, 30 + 4 * d, ncols=k)
    pp.plot.archetype_bars(t["z"], t.get("lo"), t.get("hi"), axes=axs)
    cap = "Each archetype's value on every feature, in SD from the cohort mean"
    if "lo" in t:
        cap += "; bars span 95%% of %d bootstrap refits" % len(res["boot"])
    return fig, cap + ". n = %d." % _n(res)


def archetype_units(cfg, res):
    t = pl.tables(res)
    d = t["units"].shape[1]
    fig, axs = new_figure(SINGLE, min(20 + 13 * d, 240), nrows=d, squeeze=False)
    pp.plot.archetype_units(t["units"], pl.cohort_of(res), lo=t.get("ulo"), hi=t.get("uhi"), axes=axs[:, 0])
    cap = ("Each archetype in original units (dots) against the cohort (box: 25th-75th percentile, "
           "line: 5th-95th)")
    if "ulo" in t:
        cap += ("; coloured lines: 95% of the bootstrap refits, the sampling spread of the corner, "
                "not an interval that covers the true one")
    return fig, cap + ". n = %d." % _n(res)


def simplex(cfg, res):
    fit = res["fit"]
    rc = row_color(cfg, res)
    fig, ax = new_figure(SINGLE, 70 if rc is None or rc.values is not None else 82)
    pp.plot.simplex(fit.A, ax=ax, point_color=pp.plot.CLOUD if rc is None else rc.rgba)
    if rc is not None and (handles := _color_key(fig, ax, rc, shrink=0.6, aspect=25)):
        _color_legend(fig, rc, handles)
    return fig, ("Each row placed by its weights on the %d archetypes.%s n = %d."
                 % (fit.k, rc.caption if rc else "", _n(res)))


MAX_DISTANCE_PANELS = 6


def distance_trends(cfg, res):
    """Any columns against the distance to each archetype; a look, with no test."""
    prep, fit, view = res["prep"], res["fit"], cfg["view"]
    have = list(prep.features) + list(res["table"].columns)
    want = [c for c in view["distance_variables"] if c in have][:MAX_DISTANCE_PANELS] or \
        [c for c in dict.fromkeys(cfg["roles"]["held_out"] + list(prep.features)) if c in have][:3]
    D = pp.distances(res["space"].Xfit, fit.Z, fit.A)
    ncols = min(len(want), 3)
    nrows = -(-len(want) // ncols)
    fig, axs = new_figure(DOUBLE if ncols > 1 else SINGLE, 60 * nrows, nrows=nrows, ncols=ncols, squeeze=False)
    axs = axs.ravel()
    colors = dict(zip(["A%d" % j for j in range(fit.k)], pp.plot._colors(None, fit.k)))
    sz = pp.plot._sz()
    for ax, col in zip(axs, want):
        label, v, numeric = _column(res, col)
        ok = v.notna().to_numpy()
        ylabel = "Mean %s" % label
        if not numeric or v.nunique() <= 2:         # a category: the share of rows at one level
            if not ok.any():
                raise Unavailable("%s has no values" % col)
            level = v.max() if v.nunique() <= 2 and numeric else v.value_counts().index[0]
            ylabel = "Share with %s = %s" % (label, "%g" % level if numeric else level)
            y = (v == level).fillna(False).to_numpy(dtype=float)
        else:
            y = v.to_numpy(dtype=float)
        n_bins = int(max(1, min(view["distance_bins"], ok.sum() // 2)))
        lines = {}
        for j, name in enumerate(colors):
            order = np.flatnonzero(ok)[np.argsort(D[ok, j], kind="stable")]
            parts = np.array_split(order, n_bins)
            lines[name] = (np.array([D[p, j].mean() for p in parts]), np.array([y[p].mean() for p in parts]))
            ax.plot(*lines[name], "o-", color=colors[name], lw=sz["lw"], ms=0.7 * sz["ms"], label=name)
        ax.margins(x=0.08)
        pp.plot._end_labels(ax, lines, colors)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Distance to the archetype")
        ax.set_title(label)
    for ax in axs[len(want):]:
        ax.remove()
    cap = ("Columns against the distance to each archetype in the fit space: means in up to %d bins with equal "
           "numbers of rows, at the bin's mean distance (left is nearest). No test is made here."
           % view["distance_bins"])
    fitted = [c for c in want if c in prep.features]
    if fitted:
        cap += (" %s %s fitted, so a trend with distance is expected."
                % (", ".join(fitted), "was" if len(fitted) == 1 else "were"))
    return fig, cap + " n = %d." % _n(res)


def groups(cfg, res):
    """Rows on the simplex coloured by group, and each group's mean weight on each archetype."""
    from physiopareto.read import simplex_layout

    r, fit = res["compare"], res["fit"]
    lab = pl.labels_of(cfg, res).astype("string")
    levels = list(r["means"].index)
    fig, (ax0, ax1) = new_figure(DOUBLE, 70, ncols=2)
    P, corners = simplex_layout(fit.A)
    cmap = matplotlib_cmap("tab10")
    for i, lev in enumerate(levels):
        m = (lab == lev).fillna(False).to_numpy()
        ax0.scatter(P[m, 0], P[m, 1], s=3, lw=0, alpha=0.6, color=cmap(i % 10), label="%s" % lev,
                    rasterized=True)
    ax0.fill(corners[:, 0], corners[:, 1], fill=False, ec="k", lw=0.5)
    for j, (x, y) in enumerate(corners):
        ax0.annotate("A%d" % j, (x, y), xytext=(6 * x, 6 * y), textcoords="offset points",
                     ha="center", va="center", fontweight="bold")
    ax0.set_aspect("equal")
    ax0.margins(0.08)
    ax0.set_axis_off()
    ax0.legend(title=cfg["compare"]["label"], loc="upper left", bbox_to_anchor=(1.0, 1.0))
    k, L = fit.k, len(levels)
    width = 0.8 / L
    for i, lev in enumerate(levels):
        ax1.bar(np.arange(k) + (i - (L - 1) / 2) * width, r["means"].loc[lev].to_numpy(), width,
                color=cmap(i % 10), label=str(lev))
    ax1.axhline(1 / k, color="0.5", lw=0.5, ls="--")
    ax1.set_xticks(np.arange(k), ["A%d" % j for j in range(k)])
    ax1.set_ylabel("Mean weight")
    om = r["omnibus"]
    return fig, ("Left: each row placed by its weights on the %d archetypes, coloured by %s. Right: each "
                 "group's mean weight on each archetype (dashed: 1/k). Omnibus permutation P = %.3g over "
                 "%d %s. n = %d."
                 % (k, cfg["compare"]["label"], om["p"], om["n_units"],
                    "participants" if om["clustered"] else "rows", _n(res)))


def matplotlib_cmap(name):
    import matplotlib

    return matplotlib.colormaps[name]


def _need(e, key, method):
    if key not in e:
        raise Unavailable("run the enrichment with the %r method" % method)
    return e[key]


def enrichment_heatmap(cfg, res):
    stats = _need(res["enrich"], "stats", "spearman")
    alpha = cfg["view"]["alpha"]
    n_rows = stats.groupby(["variable", "level"], dropna=False).ngroups
    fig, ax = new_figure(SINGLE, max(50, 25 + 6 * n_rows))
    pp.plot.enrichment_heatmap(stats, ax=ax, alpha=alpha)
    real = stats[~stats["is_control"]]
    hit = int((real["p_bh"] < alpha).sum())
    return fig, ("Each held-out variable near each archetype: effect in the nearest of %d distance bins, "
                 "colour = signed -log10 BH-adjusted P, bold if P < %.2g; %d of %d pairs. Bottom row: a "
                 "shuffled control. n = %d." % (cfg["enrich"]["n_bins"], alpha, hit, len(real), _n(res)))


def distance_profiles(cfg, res):
    prof = _need(res["enrich"], "prof", "spearman")
    have = list(dict.fromkeys(prof["variable"]))
    want = [v for v in cfg["view"]["profile_variables"] if v in have] or \
        [v for v in res["enrich"]["variables"] if v in have][:3]
    if not want:
        raise Unavailable("no held-out variable to draw")
    fig, axs = new_figure(DOUBLE if len(want) > 1 else SINGLE, 60, ncols=len(want), squeeze=False)
    pp.plot.distance_profiles(prof, want, axes=axs[0])
    return fig, ("Held-out variables against distance to each archetype, in %d equal-count bins "
                 "(1 = nearest). n = %d." % (prof["bin"].max() + 1, _n(res)))


def enrichment_curves(cfg, res):
    e = res["enrich"]
    stats, prof = _need(e, "stats", "spearman"), _need(e, "prof", "spearman")
    cat = list(dict.fromkeys(stats.loc[(stats["kind"] == "categorical") & ~stats["is_control"], "variable"]))
    var = cfg["view"]["curve_variable"] or (cat[0] if cat else None)
    if var not in cat:
        raise Unavailable("choose a categorical held-out variable")
    levels = list(dict.fromkeys(stats.loc[(stats["variable"] == var) & (stats["kind"] == "categorical"), "level"]))
    fig, axs = new_figure(DOUBLE if len(levels) > 1 else SINGLE, 60, ncols=len(levels), squeeze=False)
    pp.plot.enrichment_curves(stats, prof, var, axes=axs[0])
    return fig, ("Share of each level of %s in every distance bin over its share of all rows "
                 "(1, dashed: as common as anywhere). n = %d." % (var, _n(res)))


def projection(cfg, res):
    p = res["project"]
    fig, axs = new_figure(DOUBLE, 70, ncols=2)
    pp.plot.projection(p["A_ref"], p["out_ref"], p["placed"]["A"], p["placed"]["outside"], p["groups"], axes=axs)
    axs[1].legend(loc="upper right")
    by = p["summary"].set_index("group")
    label = cfg["project"]["label"]
    return fig, ("%d new rows placed on the fixed archetypes (%d of %d rows usable). %.1f%% lie further "
                 "outside the polytope than 97.5%% of the reference; read this before the weights."
                 % (len(p["groups"]), len(p["placed"]["rows"]), p["placed"]["n_input"],
                    by.at[label, "% beyond reference"]))


def floors(cfg, res):
    f = res["floors"]
    prep, sp = res["prep"], res["space"]
    table = f["table"]
    Zs = {"all rows": sp.to_features(f["Z"])}
    for lab, Zr in f["Z_refit"].items():
        worst = table.loc[table["exclusion"] == lab, "shift"].max()
        Zs["without rows at the limit of %s: %.2f SD" % (lab, worst)] = sp.to_features(Zr)
    fig, ax = new_figure(SINGLE, 85)
    pp.plot.polytopes(prep.X, Zs, pca_result=pp.pca(prep.X), ax=ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False)
    return fig, ("The polytope refitted without the rows at an assay limit (legend: largest corner shift). "
                 "A large shift says the corner is framed by those rows; the refit is not a correction.")


def noise(cfg, res):
    r = res["noise"]
    t = r["table"]
    lam = t["lam"].to_numpy()
    fig, ax = new_figure(SINGLE, 62)
    ax.errorbar(lam[1:], t["radius"].to_numpy()[1:], yerr=t["radius_sd"].to_numpy()[1:], fmt="o", color="0.35",
                capsize=2, label="noise added (mean, SD of %d simulations)" % cfg["noise"]["n_sim"])
    ax.plot(0, r["observed"]["radius"], "o", color="k", label="the fit")
    grid = np.linspace(-1, lam.max(), 100)
    ax.plot(grid, np.polyval(np.polyfit(lam, t["radius"].to_numpy(), r["order"]), grid), color="0.35", lw=0.75)
    ax.plot(-1, r["extrapolated"]["radius"], "o", color="#D55E00", label="noise taken out")
    ax.axvline(0, color="0.8", lw=0.5, zorder=0)
    ax.set_xlabel("Added noise variance (multiples of the measurement noise)")
    ax.set_ylabel("Polytope radius (SD)")
    ax.legend()
    return fig, ("Radius of the k = %d polytope as noise is added, extrapolated (degree %d) to no measurement "
                 "noise at -1: %.2f against %.2f as fitted, so %.0f%% of the radius is noise. The size is "
                 "the result; the extrapolated corners are no closer to the noise-free ones than the fit's."
                 % (cfg["fit"]["k"], r["order"], r["extrapolated"]["radius"], r["observed"]["radius"],
                    100 * r["share_from_noise"]["radius"]))


def glance_pca(cfg, res):
    g = res["glance"]
    pc, X = g["pca"], g["X"]
    fig, ax = new_figure(SINGLE, 70)
    sz = pp.plot._sz()
    S = pc.scores[:, :2]
    ax.scatter(S[:, 0], S[:, 1], s=sz["cloud"], c=pp.plot.CLOUD, lw=0, rasterized=True, zorder=1)
    if len(g["features"]) <= 12:
        pp.plot._feature_arrows(ax, X, pc, (0, 1), S, g["features"], pp.plot.MUTED, 0.6 * sz["lw"], sz["ms"])
        ax.margins(0.1)
    pp.plot._pc_axes(ax, pc, (0, 1))
    ax.set_title("The table as loaded, on its first two PCs")
    return fig, ("A first impression, not the prepared table: the %d feature columns, transformed and "
                 "standardised, complete rows only, no outlier step and nothing removed. Arrows are each "
                 "feature's correlation with the two components. n = %d." % (len(g["features"]), len(X)))


VIS_STYLES = {"points": "Points", "hexagons": "Hexagons (count)", "mean": "Mean and error bars"}


def _vis_note(res) -> str:
    removed = res["prep"].info.get("removed_pcs")
    if not removed:
        return ""
    return (" %s of the full table removed in the preparation; a component named here is one of what is left."
            % ", ".join("PC%d" % i for i in removed))


def _p_text(p: float) -> str:
    return "P < 1e-300" if p < 1e-300 else "P = %.2g" % p


def _bins_p(parts) -> float:
    """P of Welch's one-way ANOVA across the bins. NaN when a bin has no spread."""
    from scipy.stats import f_oneway

    if min(np.ptp(p) for p in parts) == 0:
        return np.nan
    return float(f_oneway(*parts, equal_var=False).pvalue)


def scatter(cfg, res):
    v = cfg["view"]
    cols = pl.vis_columns(cfg, res)
    names = list(cols)
    x = v["scatter_x"] if v["scatter_x"] in cols else names[0]
    y = v["scatter_y"] if v["scatter_y"] in cols else names[1]
    (xl, xv), (yl, yv) = cols[x], cols[y]
    ok = np.isfinite(xv) & np.isfinite(yv)
    if ok.sum() < 3:
        raise Unavailable("fewer than three rows have both %s and %s" % (x, y))
    style = v["scatter_style"] if v["scatter_style"] in VIS_STYLES else "points"
    fig, ax = new_figure(SINGLE, 68)
    sz = pp.plot._sz()
    r = float(np.corrcoef(xv[ok], yv[ok])[0, 1])
    cap = "%s against %s on the prepared rows; Pearson r = %.2f." % (yl, xl, r)
    if style == "hexagons":
        hb = ax.hexbin(xv[ok], yv[ok], gridsize=35, mincnt=1, cmap="viridis", linewidths=0)
        fig.colorbar(hb, ax=ax, label="Rows per hexagon")
        cap += " Colour is the number of rows in each hexagon."
    elif style == "mean":
        n_bins = int(max(2, min(v["scatter_bins"], ok.sum() // 2)))
        order = np.argsort(xv[ok], kind="stable")
        xs, ys = xv[ok][order], yv[ok][order]
        parts = np.array_split(np.arange(len(xs)), n_bins)
        mx = np.array([xs[p].mean() for p in parts])
        my = np.array([ys[p].mean() for p in parts])
        sd = np.array([ys[p].std(ddof=1) for p in parts])
        sem = v["scatter_error"] == "sem"
        err = sd / np.sqrt([len(p) for p in parts]) if sem else sd
        ax.scatter(xs, ys, s=sz["cloud"], c=pp.plot.CLOUD, lw=0, rasterized=True, zorder=1)
        ax.errorbar(mx, my, yerr=err, fmt="o-", color="k", capsize=2, ms=sz["ms"], lw=sz["lw"], zorder=3,
                    label="Mean, %s" % ("SEM" if sem else "SD"))
        ax.legend()
        cap += (" Black: the mean of y in %d bins of x with equal numbers of rows (about %d each), at the mean "
                "x of the bin; bars are the %s." % (n_bins, len(xs) // n_bins,
                                                    "standard error of the mean" if sem else "SD of the rows"))
        if x != y and np.ptp(xs) > 0 and np.ptp(ys) > 0:
            from scipy.stats import linregress

            fit = linregress(xs, ys)
            ax.set_title("Linear trend: r = %.2f, %s" % (r, _p_text(fit.pvalue)))
            cap += (" Linear regression of y on x over the rows, not the bins: slope %.3g, %s."
                    % (fit.slope, _p_text(fit.pvalue)))
            p = _bins_p([ys[q] for q in parts])
            if np.isfinite(p):
                cap += " Any difference between the bin means (Welch's one-way ANOVA): %s." % _p_text(p)
            who = pl.groups_of(cfg, res)
            if who is not None and len(set(who[ok])) < ok.sum():
                cap += (" Repeated rows of one %s are counted as independent, so P is too small."
                        % cfg["roles"]["group"])
    else:
        colour = v["scatter_color"]
        meta = pl.meta_of(cfg, res)
        if colour in cols and colour not in (x, y):
            cv = cols[colour][1]
            m = ok & np.isfinite(cv)
            pts = ax.scatter(xv[m], yv[m], s=2 * sz["cloud"], c=cv[m], cmap="viridis", lw=0, rasterized=True)
            fig.colorbar(pts, ax=ax, label=cols[colour][0])
            cap += " Colour: %s." % cols[colour][0]
        elif colour in meta.columns:
            lev = meta[colour].astype("string")
            levels = [str(a) for a in lev.dropna().value_counts().index[:8]]
            ax.scatter(xv[ok], yv[ok], s=sz["cloud"], c=pp.plot.CLOUD, lw=0, rasterized=True, zorder=1)
            for a, col in zip(levels, pp.plot._colors(None, len(levels))):
                m = ok & (lev == a).fillna(False).to_numpy()
                ax.scatter(xv[m], yv[m], s=2 * sz["cloud"], color=col, lw=0, rasterized=True, zorder=2,
                           label="%s (%d)" % (a, m.sum()))
            ax.legend(title=colour, markerscale=2.5)
            cap += " Colour: %s." % colour
        else:
            ax.scatter(xv[ok], yv[ok], s=2 * sz["cloud"], c="0.35", lw=0, rasterized=True)
    ax.set_xlabel(xl)
    ax.set_ylabel(yl)
    return fig, cap + _vis_note(res) + " n = %d." % ok.sum()


def histogram(cfg, res):
    from scipy.stats import skew

    v = cfg["view"]
    cols = pl.vis_columns(cfg, res)
    name = v["hist"] if v["hist"] in cols else next(iter(cols))
    label, x = cols[name]
    x = x[np.isfinite(x)]
    if len(x) < 3:
        raise Unavailable("fewer than three rows have %s" % name)
    fig, ax = new_figure(SINGLE, 60)
    ax.hist(x, bins=int(max(5, v["hist_bins"])), color="0.6", ec="white", lw=0.3)
    ax.axvline(x.mean(), color="k", lw=0.75)
    ax.set_xlabel(label)
    ax.set_ylabel("Rows")
    return fig, ("%s on the prepared rows: mean %.3g (line), SD %.3g, skew %.2f.%s n = %d."
                 % (label, x.mean(), x.std(ddof=1), float(skew(x)), _vis_note(res), len(x)))


@dataclass(frozen=True)
class Spec:
    fn: Callable
    needs: tuple
    label: str


FIGURES: dict[str, Spec] = {
    "glance_pca": Spec(glance_pca, ("glance",), "Quick PCA of the table as loaded"),
    "correlations": Spec(correlations, ("prep",), "Feature correlations"),
    "scatter": Spec(scatter, ("prep",), "One variable against another"),
    "histogram": Spec(histogram, ("prep",), "Histogram"),
    "scree": Spec(scree, ("scree",), "Scree against shuffled columns"),
    "loadings": Spec(loadings, ("scree",), "Feature-PC correlations"),
    "pursuit_path": Spec(pursuit_path, ("pursuit_path",), "Pursuit path"),
    "k_diagnostics": Spec(k_diagnostics, ("scan",), "How many archetypes"),
    "polytope": Spec(polytope, ("fit",), "Polytope"),
    "pc_grid": Spec(pc_grid, ("fit",), "Polytope on every PC pair"),
    "archetype_bars": Spec(archetype_bars, ("fit",), "Archetype profiles (SD)"),
    "archetype_units": Spec(archetype_units, ("fit",), "Archetypes in original units"),
    "simplex": Spec(simplex, ("fit",), "Rows on the simplex"),
    "distance_trends": Spec(distance_trends, ("fit",), "Columns against distance to each archetype"),
    "t_ratio": Spec(t_ratio, ("test",), "t-ratio test"),
    "enrichment_heatmap": Spec(enrichment_heatmap, ("enrich",), "Enrichment heatmap"),
    "distance_profiles": Spec(distance_profiles, ("enrich",), "Distance profiles"),
    "enrichment_curves": Spec(enrichment_curves, ("enrich",), "Enrichment curves"),
    "groups": Spec(groups, ("compare",), "Groups on the simplex"),
    "floors": Spec(floors, ("floors",), "Assay floors"),
    "noise": Spec(noise, ("noise",), "Measurement noise"),
    "projection": Spec(projection, ("project",), "Second table on the archetypes"),
}


def build(name: str, cfg: dict, res: dict):
    """(figure, caption) as `draw`, before the label placement: for reading what a figure shows."""
    spec = FIGURES[name]
    missing = [s for s in spec.needs if s not in res]
    if missing:
        raise Unavailable("needs %s first" % ", ".join(pl.STEPS[s].label for s in missing))
    return spec.fn(cfg, res)


def draw(name: str, cfg: dict, res: dict):
    """(figure, caption) of one figure. Raises `Unavailable` when it cannot be drawn for this run."""
    fig, caption = build(name, cfg, res)
    return finalize(fig), caption


LOOKS = ("glance_pca", "scatter", "histogram")      # looks at the table, not results of the run


def drawable(res: dict) -> list[str]:
    """The figures whose steps are in `res`."""
    return [n for n, s in FIGURES.items() if all(x in res for x in s.needs)]
