"""Space and k page: how many components carry signal, the space the archetypes are fitted in,
and how many archetypes to fit."""

import pandas as pd
import streamlit as st

from physiopareto.gui import pipeline as pl
from physiopareto.gui import state

SPACES = {"features": "Standardised features", "pca": "Leading principal components",
          "pursuit": "Pursued plane (looks for a polytope)"}


def _scree() -> None:
    st.subheader("Scree")
    cols = st.columns(4)
    with cols[0]:
        state.number("scree.n_perm", "Column shuffles", min_value=5, step=10,
                     help="Each shuffle breaks the correlations between features and keeps every column's values.")
    scree = state.ensure("scree")
    if scree is None:
        return
    n = scree["null"]["n_signal"]
    st.write("%d principal component%s above the shuffled line." % (n, "" if n == 1 else "s"))
    left, right = st.columns([1, 1])
    with left:
        state.show_figure("scree")
    with right:
        state.show_figure("loadings")


def _pursuit_settings() -> None:
    c = state.cfg()
    st.caption("Pursuit searches for the plane in which the cloud looks most like a polytope with "
               "%d corners (k below). It depends on k." % c["fit"]["k"])
    cols = st.columns(4)
    with cols[0]:
        state.number("space.pursuit.lam", "lam", min_value=0.0, step=1.0,
                     help="Weight of the share of the cloud outside the polytope against the variance kept.")
    with cols[1]:
        state.number("space.pursuit.n_pcs", "Search inside this many PCs", min_value=2, step=1, optional=True)
    with cols[2]:
        state.number("space.pursuit.n_starts", "Starts", min_value=1, step=1)
    with cols[3]:
        state.number("space.pursuit.seed", "Seed", min_value=0, step=1)
    state.caveat("The plane is chosen to look like a polytope, so it does, also in a Gaussian cloud. A t-ratio "
                 "p for a pursued plane is valid only from the test that reruns the search on every shuffle "
                 "(the Significance page does that). lam works around 10. Every corner mixes at least 1% of the rows.")


def _search_again() -> None:
    """Find plane was pressed: search, also when the plane in use came from the path."""
    state.put("space.pursuit.from_path", False)


def _use_path_plane(lam: float) -> None:
    """Button callback: the fit space becomes the plane the path found at this lam."""
    state.put("space.pursuit.lam", float(lam))
    state.put("space.pursuit.from_path", True)
    st.session_state[state.key("space.pursuit.lam")] = float(lam)


def _pursuit_path() -> None:
    c = state.cfg()
    st.markdown("**Path over lam**")
    state.number_list("space.pursuit.lams", "lam values (comma-separated)")
    path = state.run_button("pursuit_path", help="Refits the pursuit at each lam to show what is kept and what is gained.")
    if path is not None:
        state.show_figure("pursuit_path")
        state.table(path["table"].round(3), "Variance kept and share outside, per lam")
        in_use = float(c["space"]["pursuit"]["lam"]) if pl.from_path(c) else None
        with st.container(horizontal=True):
            for lam in path["fits"]:
                st.button("Use lam = %g" % lam, key="use_lam.%g" % lam, on_click=_use_path_plane, args=(lam,),
                          disabled=lam == in_use)
        st.caption("Takes the plane found above, without a new search. Each lam of the path also starts from the "
                   "plane before it, so its plane can differ from the one Find plane gives.")
        if in_use is not None and state.fresh("space") is None and state.ensure("space") is not None:
            st.rerun()      # the path in use has just been run again: show its plane above


def _space(res: dict) -> None:
    st.subheader("Fit space")
    gaps = pl.has_gaps(res)
    kinds = [k for k in SPACES if not (gaps and k == "pursuit")]
    kind = state.radio("space.kind", "Fit the archetypes in", kinds, format_func=SPACES.get)
    if gaps:
        st.caption("The prepared table has missing entries; pursuit takes no missing values and is not offered.")
    if kind == "pca":
        cols = st.columns(4)
        with cols[0]:
            state.number("space.n_components", "Components", min_value=1, step=1, optional=True,
                         max_value=pl.n_dims(res["prep"]))
        n_signal = state.fresh("scree")
        guide = (" The scree above puts %d above the shuffled line." % n_signal["null"]["n_signal"]) if n_signal else ""
        st.caption("Empty keeps all components (the same space as the features, rotated).%s" % guide)
    elif kind == "pursuit":
        _pursuit_settings()
        if pl.from_path(state.cfg()) and state.fresh("pursuit_path") is not None:
            state.ensure("space")       # the plane is already there
        state.run_button("space", label="Find plane", on_click=_search_again,
                         help="Searches with the settings above. Changing a setting does not start a search.")
        if pl.from_path(state.cfg()):
            st.caption("The plane in use is the one the path found at lam = %g." % state.get("space.pursuit.lam"))
    space = state.fresh("space") if kind == "pursuit" else state.ensure("space")
    if space is not None:
        _space_summary(space)
    if kind == "pursuit":
        _pursuit_path()


def _space_summary(space) -> None:
    st.caption("The fit space has %d rows and %d dimensions." % space.Xfit.shape)
    pur = space.pursuit
    if pur is not None:
        m = st.columns(5)
        m[0].metric("Variance kept", "%.1f%%" % (100 * pur.var_kept))
        m[1].metric("Kept by the PCA plane", "%.1f%%" % (100 * pur.var_kept_pca))
        m[2].metric("Outside the polytope", "%.1f%%" % (100 * pur.outside))
        m[3].metric("Outside, PCA plane", "%.1f%%" % (100 * pur.outside_pca))
        m[4].metric("Angle to the PCA plane", "%.0f°" % pur.angle_to_pca)
        st.caption("Variance kept is the share of the features' variance in the plane; the PCA plane is the most "
                   "any plane of this size can keep. Outside is the share of the plane's (whitened) variance "
                   "outside the polytope. Angle is the largest principal angle to the PCA plane.")


def _use_suggested(k: int) -> None:
    """Button callback: runs before the next script run, so the number box takes the new value."""
    state.put("fit.k", k)
    st.session_state[state.key("fit.k")] = k


def _k_changed() -> None:
    """The box is at the foot of the page: hand its value over before the plane above is drawn."""
    state.put("fit.k", st.session_state[state.key("fit.k")])


def _votes(pick: dict) -> None:
    def show(v):
        return "none" if v is None else str(v)

    m = st.columns(5)
    m[0].metric("Variance explained: elbow", show(pick["varexpl_elbow"]))
    m[1].metric("Information criterion: minimum", show(pick["ic_minimum"]))
    m[2].metric("Bootstrap: stable up to", show(pick["bootstrap_stable"]),
                help="None: the corners are equally stable at every k scanned, so this vote abstains.")
    m[3].metric("Suggested k", show(pick["suggested"]),
                help="The middle of three votes, the smaller of two.")
    m[4].metric("PCA elbow (not a vote)", show(pick["pca_elbow"]))
    st.caption("The three diagnostics %s." % ("agree" if pick["agree"] else "do not all agree"))


def _scan(res: dict) -> None:
    c = state.cfg()
    st.subheader("How many archetypes")
    cols = st.columns(4)
    with cols[0]:
        state.number_list("scan.ks", "k values (comma-separated)", kind=int)
    with cols[1]:
        state.number("scan.n_restarts", "Restarts per k", min_value=1, step=1)
    with cols[2]:
        state.number("scan.n_bootstrap", "Bootstrap refits per k", min_value=2, step=5)
    with cols[3]:
        state.number("scan.seed", "Seed", min_value=0, step=1)
    group = c["roles"]["group"]
    if group:
        st.caption("The bootstrap resamples whole participants (%s), not rows." % group)
    result = state.run_button("scan")
    if result is not None:
        pick = result["pick"]
        _votes(pick)
        state.show_figure("k_diagnostics")
        scan = result["scan"]
        state.table(scan.round(4) if isinstance(scan, pd.DataFrame) else scan, "Fit diagnostics for each k")
        if pl.has_gaps(res):
            state.caveat("With missing values variance explained is over the measured entries and is higher at "
                         "every k than a complete table's; its elbow still reads the same way.")
        if state.fresh("space") is not None and c["space"]["kind"] == "pursuit":
            state.caveat("The scan fits the pursued plane found for the current k; it does not search again "
                         "at each k.")
    st.markdown("**Chosen k**")
    left, right = st.columns([1, 3], vertical_alignment="bottom")
    with left:
        state.number("fit.k", "Archetypes to fit", min_value=2, step=1, on_change=_k_changed)
    with right:
        if result is not None:
            k = int(result["pick"]["suggested"])
            st.button("Use the suggested k (%d)" % k, key="use_suggested", on_click=_use_suggested, args=(k,),
                      disabled=k == c["fit"]["k"])


def render() -> None:
    st.title("Space and k")
    if state.ensure("prep") is None:
        return
    _scree()
    res = state.view()
    _space(res)
    _scan(state.view())
