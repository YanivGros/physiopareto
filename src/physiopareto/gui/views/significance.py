"""Significance page: is the polytope a property of the data (t-ratio test), and do its corners
sit in the same directions over resamples (localization test)?
"""

import numpy as np
import pandas as pd
import streamlit as st

from physiopareto.gui import pipeline as pl
from physiopareto.gui import state

STATISTICS = {"t_ratio": "t-ratio", "varexpl": "variance explained", "both": "both"}
NULLS = {"features": "shuffle each feature", "pc": "shuffle PC scores"}
ALPHA = 0.05


def _p_text(p: float, resolution: float) -> str:
    """P as a number, or as a bound when it sits at the smallest value the permutations can give."""
    if not np.isfinite(p):
        return "not available"
    if p <= resolution * (1 + 1e-9):
        return "P <= %.3g" % resolution
    return "P = %.3g" % p


def _setup(prep) -> None:
    c = state.cfg()
    solver = "pcha" if c["space"]["kind"] == "pursuit" else c["fit"]["method"]
    st.caption("Tested: k = %d archetypes, %s space, solver %s, on %d rows and %d features. "
               "Change them on the Space and k and Fit pages."
               % (c["fit"]["k"], c["space"]["kind"], solver, len(prep.X), prep.X.shape[1]))


def _ttest_settings(pursued: bool) -> None:
    cols = st.columns(4)
    with cols[0]:
        state.number("test.n_subsample", "Rows per draw", min_value=50, step=100,
                     help="Each draw fits a random subsample of this many rows. A table with fewer rows "
                          "is used whole.")
    with cols[1]:
        state.number("test.n_iter", "Shuffles per draw", min_value=1, step=100)
    with cols[2]:
        state.number("test.n_draws", "Draws", min_value=1, step=1)
    with cols[3]:
        state.number("test.n_restarts", "Restarts per fit", min_value=1, step=1)
    cols = st.columns(4)
    with cols[0]:
        state.select("test.statistic", "Statistic", list(STATISTICS), format_func=STATISTICS.get)
    with cols[1]:
        if pursued:
            st.caption("Null: shuffle each feature (fixed for a pursued plane)")
        else:
            state.select("test.null", "Null", list(NULLS), format_func=NULLS.get)
    with cols[2]:
        state.number("test.seed", "Seed", min_value=0, step=1)


def _ttest_caveats(res: dict, prep) -> None:
    c = state.cfg()
    t = c["test"]
    pursued = c["space"]["kind"] == "pursuit"
    group = c["roles"]["group"]
    if pl.has_gaps(res):
        state.caveat("With missing values the t-ratio is closer to 1 than a complete table's and is not "
                     "comparable with it; the p is, because the shuffled copies are filled the same way.")
    if pursued:
        state.caveat("In a pursued plane the test reruns the plane search on the observed subsample and on every "
                     "shuffle, with solver pcha and the feature null whatever is chosen here. It is slow, "
                     "and it is the only valid P for a plane chosen to look like a polytope.")
    if c["space"]["kind"] == "features" and prep.X.shape[1] > 8 and t["statistic"] != "varexpl":
        state.caveat("In feature space with more than about 8 features the convex hull fails and the t-ratio is "
                     "NaN: use PCA space or the variance-explained statistic.")
    if t["statistic"] in ("varexpl", "both") and not (t["null"] == "pc" and not pursued):
        state.caveat("Variance explained tests more low-dimensional structure than independently shuffled "
                     "columns, not a polytope: a correlated cloud with no corners can pass it.")
    if group:
        state.caveat("With a group column (%s) the draws take whole participants and the nulls shuffle whole "
                     "participants, which costs some power." % group)
    if len(prep.X) < t["n_subsample"]:
        state.caveat("The table has fewer rows (%d) than rows per draw (%d), so nothing is subsampled and the "
                     "draws are pooled into one full-data test." % (len(prep.X), t["n_subsample"]))


def _ttest_result(r: dict) -> None:
    s = r["summary"]
    which = "variance explained" if state.cfg()["test"]["statistic"] == "varexpl" else "t-ratio"
    m = st.columns(3)
    m[0].metric("P (%s)" % which, _p_text(s["p"], s["resolution"]))
    m[1].metric("Supported at %.2f" % ALPHA, "yes" if s["supported"] else "no")
    m[2].metric("Smallest P the shuffles allow", "%.3g" % s["resolution"])
    st.caption(s["label"])
    if not np.isfinite(s["p"]):
        st.warning("No P: the statistic is NaN for every draw. See the note on the t-ratio above.")
    st.caption("Per draw")
    table = r["table"].copy()
    keep = ["draw", "n_rows", "n_iter", "t_ratio", "null_median", "t_ratio_p", "rss_p",
            "varexpl", "varexpl_null_median", "varexpl_p"]
    state.table(table[[col for col in keep if col in table]].round(4), "Test result per draw")


def _ttest(res: dict, prep) -> None:
    c = state.cfg()
    st.subheader("t-ratio test")
    st.write("Is the polytope a property of the data, or what a cloud of this shape returns? The k-corner "
             "polytope is fitted to random subsamples and its t-ratio (polytope volume over the hull's) is "
             "compared with copies whose columns were shuffled.")
    _ttest_settings(c["space"]["kind"] == "pursuit")
    r = state.run_button("test")
    _ttest_caveats(res, prep)
    if r is None:
        return
    _ttest_result(r)
    state.show_figure("t_ratio")


def _localize_result(r: dict, res: dict) -> None:
    c = state.cfg()
    m = st.columns(3)
    m[0].metric("P (%s)" % r["statistic"], _p_text(r["p"], r["resolution"]))
    m[1].metric("Smallest P the copies allow", "%.3g" % r["resolution"])
    m[2].metric("Points per hull fit (median)", "%.1f" % r["n_hull"])
    rows = [dict(statistic=name, data=value, null_median=float(np.median(r["null"][name])),
                 null_max=float(np.max(r["null"][name])),
                 p=r["p"] if name == r["statistic"] else r["p_other"].get(name, np.nan))
            for name, value in r["observed"].items()]
    st.caption("Observed statistics against %d copula copies" % r["n_null"])
    state.table(pd.DataFrame(rows).round(4), "Localization statistics against the copula null")
    other = [n for n in r["p_other"] if n != r["statistic"]]
    if other:
        st.caption("P of %s is shown for reference only: it is not corrected for having looked at two "
                   "statistics. %s was chosen first." % (", ".join(other), r["statistic"]))
    st.caption("Lowest median |cos| of a corner direction with the PCs kept: data %.3f, copula copies %.3f. "
               "%d resamples of the data."
               % (r["cos"]["data"], r["cos"]["null"], r["n_boot"]))
    if pl.has_gaps(res):
        state.caveat("With missing values (here %.0f%% of entries) the power of this test is lower: it roughly "
                     "halves at 30%% missing entries."
                     % (100 * float(np.isnan(res["prep"].X).mean())))
    if c["roles"]["group"]:
        state.caveat("With a group column (%s) every resample draws whole participants and each copy keeps "
                     "their rows together." % c["roles"]["group"])


def _localize(res: dict) -> None:
    c = state.cfg()
    k = c["fit"]["k"]
    st.subheader("Localization test")
    st.write("Do the archetypes land in the same directions over resamples more than those of a Gaussian-"
             "copula null (same correlations, no corners) do? This is a test of how well the corners are "
             "located, not of the polytope itself.")
    if k not in (3, 4):
        st.info("The localization test is defined for k = 3 or 4; the chosen k is %d." % k)
        return
    cols = st.columns(4)
    with cols[0]:
        options = ["entropy", "threefold"] if k == 3 else ["entropy"]
        if c["localize"]["statistic"] not in options:
            state.put("localize.statistic", "entropy")
        state.select("localize.statistic", "Statistic", options,
                     help="Chosen before the run. Threefold needs k = 3.")
    with cols[1]:
        state.number("localize.n_boot", "Resamples", min_value=2, step=50)
    with cols[2]:
        state.number("localize.n_null", "Copula copies", min_value=1, step=50)
    with cols[3]:
        state.number("localize.seed", "Seed", min_value=0, step=1)
    r = state.run_button("localize")
    if r is not None:
        _localize_result(r, res)


def render() -> None:
    st.title("Significance")
    prep = state.ensure("prep")
    if prep is None:
        return
    res = state.view()
    _setup(prep)
    _ttest(res, prep)
    _localize(res)
