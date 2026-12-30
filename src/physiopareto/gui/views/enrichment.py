"""Enrichment page: which held-out variables sit near which archetype.

Variables that were not fitted are profiled against the distance to each archetype; three methods
are on offer and any can be run together.
"""

import pandas as pd
import streamlit as st

from physiopareto.gui import pipeline as pl
from physiopareto.gui import state

METHODS = {
    "spearman": "Spearman correlation of a number with distance, binned means, and a hypergeometric test "
                "of the nearest bin for each category.",
    "bin": "ParTI's first bin (the nearest rows) against all the others.",
    "curve": "A smooth curve against distance, with a permutation test of its slope near the archetype.",
}
R2_LIMIT = 0.5
STATS_COLUMNS = ["archetype", "variable", "level", "effect", "spearman_rho", "p_bh", "shape",
                 "first_bin_max", "r2_from_fitted"]
BIN_COLUMNS = ["archetype", "variable", "level", "family", "n", "n_bin", "p", "p_bh", "significant",
               "mean_diff", "median_diff", "rho", "share_bin", "share_all", "rank_biserial"]
CURVE_COLUMNS = ["archetype", "variable", "level", "family", "n", "effect", "near_slope", "monotone_share",
                 "extreme_at_archetype", "p", "p_bh", "significant", "enriched", "depleted"]


def _show(df: pd.DataFrame, columns: list, alt: str) -> None:
    """A result table with the columns it has; levels as text (they mix numbers and names)."""
    out = df[[col for col in columns if col in df]].round(4)
    if "level" in out:
        out = out.assign(level=out["level"].map(lambda v: "" if pd.isna(v) else str(v)))
    state.table(out, alt)


def _held_out(profile: pd.DataFrame) -> None:
    c = state.cfg()
    fitted = set(c["prepare"]["features"])
    options = [col for col in profile.index if col not in fitted and col != c["roles"]["group"]]
    state.multiselect("roles.held_out", "Held-out variables", options,
                      help="Columns that were not fitted. A fitted feature is not offered: its enrichment "
                           "would be circular.")


def _settings() -> None:
    state.multiselect("enrich.methods", "Methods", list(METHODS), format_func=lambda m: m.capitalize())
    methods = state.get("enrich.methods")
    for m in methods:
        st.caption("**%s**: %s" % (m.capitalize(), METHODS[m]))
    cols = st.columns(5)
    with cols[0]:
        if "spearman" in methods:
            state.number("enrich.n_bins", "Distance bins", min_value=2, step=1,
                         help="Equal-count bins of the rows by distance to the archetype.")
    with cols[1]:
        if "bin" in methods:
            state.number("enrich.bin_size", "First bin (share of rows)", min_value=0.01, max_value=0.5,
                         step=0.05, format="%.2f")
    with cols[2]:
        if "bin" in methods or "curve" in methods:
            state.number("enrich.fdr", "FDR", min_value=0.001, max_value=0.5, step=0.05, format="%.3f",
                         help="Calls a bin or curve result significant when its adjusted P is at most this.")
    with cols[3]:
        if "curve" in methods:
            state.number("enrich.n_perm", "Permutations (curve)", min_value=10, step=100)
    with cols[4]:
        state.number("enrich.seed", "Seed", min_value=0, step=1)
    state.number("view.alpha", "Mark adjusted P below", min_value=0.001, max_value=0.5, step=0.01, format="%.3f",
                 help="Draws the heatmap's bold cells and counts the control. Changes no result.")


def _controls_caveat(stats: pd.DataFrame) -> None:
    alpha = state.get("view.alpha")
    ctrl = stats[stats["is_control"]]
    if not len(ctrl):
        return
    hit = int((ctrl["p_bh"] < alpha).sum())
    if hit:
        state.caveat("The shuffled control is significant at %.2g (%d of %d rows): distrust the rest."
                     % (alpha, hit, len(ctrl)))
    else:
        state.caveat("A shuffled copy of the first variable is the negative control; it is not significant "
                     "at %.2g (smallest adjusted P %.3g). If it were, the rest would not be trusted."
                     % (alpha, ctrl["p_bh"].min()))


def _caveats(res: dict, r: dict) -> None:
    c = state.cfg()
    if "stats" in r:
        _controls_caveat(r["stats"])
        real = r["stats"][~r["stats"]["is_control"]]
        high = list(dict.fromkeys(real.loc[real["r2_from_fitted"] > R2_LIMIT, "variable"]))
        if high:
            state.caveat("The fitted features predict %s linearly with R2 above %.1f, so the enrichment of "
                         "%s partly restates the fit." % (", ".join(high), R2_LIMIT,
                                                           "it" if len(high) == 1 else "these"))
    if c["roles"]["group"]:
        state.caveat("With a group column (%s) the Spearman and curve P-values count participants, not rows."
                     % c["roles"]["group"])
    if c["space"]["kind"] == "pursuit":
        state.caveat("In a pursued plane the enrichment of variables that were not fitted stays valid; that of "
                     "fitted features would be circular, which is why only held-out columns are offered.")
    if "curve" in r:
        state.caveat("The curve's slope test looks at the shape at the archetype and has less power than the "
                     "other two methods on an effect that is monotone over the whole range.")
    if pl.has_gaps(res):
        state.caveat("The table has missing entries: distances use the fit's value for a missing entry.")


def _stats_tables(stats: pd.DataFrame) -> None:
    real = stats[~stats["is_control"]].sort_values("p_bh", na_position="last")
    st.caption("Spearman method: one row per archetype and variable (level), sorted by adjusted P")
    _show(real, STATS_COLUMNS, "Enrichment by the Spearman method")
    ctrl = stats[stats["is_control"]]
    if len(ctrl):
        st.caption("Negative control: a shuffled copy of the first variable")
        _show(ctrl, STATS_COLUMNS, "Enrichment of the shuffled control")


def _figures(r: dict) -> None:
    st.subheader("Figures")
    if "stats" not in r:
        st.info("The enrichment figures are drawn from the Spearman method: add it above and run again.")
        return
    state.show_figure("enrichment_heatmap")
    st.markdown("**Distance profiles**")
    state.multiselect("view.profile_variables", "Variables to profile", r["variables"],
                      help="Empty draws the first three.")
    state.show_figure("distance_profiles")
    stats = r["stats"]
    cat = list(dict.fromkeys(stats.loc[(stats["kind"] == "categorical") & ~stats["is_control"], "variable"]))
    st.markdown("**Enrichment curves**")
    if cat:
        state.select("view.curve_variable", "Categorical variable", cat)
        state.show_figure("enrichment_curves")
    else:
        state.put("view.curve_variable", None)
        st.caption("No categorical held-out variable: the curves are drawn for those.")


def _tables(r: dict) -> None:
    st.subheader("Tables")
    if "stats" in r:
        _stats_tables(r["stats"])
    if "bin" in r:
        b = r["bin"].sort_values("p_bh", na_position="last")
        st.caption("Bin method: first bin against the rest, adjusted within each family at FDR %.3g"
                   % state.get("enrich.fdr"))
        _show(b, BIN_COLUMNS, "Enrichment by the bin method")
    if "curve" in r:
        cv = r["curve"].sort_values("p_bh", na_position="last")
        st.caption("Curve method: slope near the archetype, permutation P (smallest possible %.3g)"
                   % (1 / (state.get("enrich.n_perm") + 1)))
        _show(cv, CURVE_COLUMNS, "Enrichment by the curve method")


def render() -> None:
    st.title("Enrichment")
    fit = state.ensure("fit")
    if fit is None:
        return
    profile = state.ensure("profile")
    if profile is None:
        return
    res = state.view()
    st.caption("Held-out variables against the distance to each of the %d archetypes of the %s-space fit."
               % (fit.k, state.get("space.kind")))
    _held_out(profile)
    _settings()
    none = not state.get("roles.held_out")
    if none:
        st.info("Choose at least one held-out variable: a column that was not fitted.")
    r = state.run_button("enrich", disabled=none)
    if r is None:
        return
    _caveats(res, r)
    _figures(r)
    _tables(r)
