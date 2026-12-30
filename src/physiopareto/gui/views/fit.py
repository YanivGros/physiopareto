"""Fit page: fit k archetypes in the chosen space, bootstrap them, look at the polytope and the
archetypes in units."""

import streamlit as st

from physiopareto.gui import figures as fg
from physiopareto.gui import pipeline as pl
from physiopareto.gui import state


def _settings(gaps: bool) -> None:
    c = state.cfg()
    pursued = c["space"]["kind"] == "pursuit"
    cols = st.columns(5)
    with cols[0]:
        state.number("fit.k", "Archetypes (k)", min_value=2, step=1)
    if pursued:
        st.caption("The space is the pursued plane: the fit is the pursuit's own, so method, delta and restarts "
                   "do not apply (the pursuit's starts are set on the Space and k page).")
        return
    if gaps:
        state.put("fit.method", "pcha")
    with cols[1]:
        method = state.radio(
            "fit.method", "Method", ["pcha"] if gaps else ["pcha", "sisal"], horizontal=True,
            help="**PCHA** (archetypal analysis): each corner is a mix of rows, so the corners stay "
                 "inside the data cloud. Handles missing values.\n\n"
                 "**SISAL**: the smallest simplex that encloses the data. Corners can lie outside the "
                 "cloud, and do under measurement noise. Needs a complete table.")
    with cols[2]:
        if method == "pcha":
            state.number("fit.delta", "delta", min_value=0.0, step=0.1,
                         help="Relaxation of the hull: 0 is standard archetypal analysis.")
        else:
            state.put("fit.delta", 0.0)
            st.caption("SISAL takes no delta.")
    with cols[3]:
        state.number("fit.n_restarts", "Restarts", min_value=1, step=1, optional=True,
                     help="Empty: 5 for PCHA, 20 for SISAL.")
    with cols[4]:
        state.number("fit.seed", "Seed", min_value=0, step=1)
    if gaps:
        st.caption("The prepared table has missing entries; SISAL takes no missing values and is not offered.")


def _summary(fit) -> None:
    c = state.cfg()
    m = st.columns(4)
    m[0].metric("Archetypes", fit.k)
    m[1].metric("Variance explained", "%.1f%%" % (100 * fit.varexpl),
                help="In whitened plane units for a pursued plane." if c["space"]["kind"] == "pursuit" else None)
    m[2].metric("Rows used", fit.mode)
    m[3].metric("Entries measured", "%.1f%%" % (100 * fit.observed))
    if c["space"]["kind"] == "pursuit":
        st.caption("Variance explained is in the units of the whitened pursued plane, not of the features.")
    if fit.observed < 1:
        state.caveat("With missing values variance explained is over the measured entries and is inflated; it is "
                     "not comparable with a complete table's.")
    if fit.method == "sisal":
        state.caveat("SISAL corners can sit outside the data, and do under measurement noise.")


def _bootstrap(res: dict) -> None:
    c = state.cfg()
    st.subheader("Bootstrap")
    cols = st.columns(4)
    with cols[0]:
        state.number("boot.n_boot", "Resamples", min_value=2, step=10)
    with cols[1]:
        state.number("boot.seed", "Seed", min_value=0, step=1)
    if c["roles"]["group"]:
        st.caption("Whole participants (%s) are resampled, not rows." % c["roles"]["group"])
    boot = state.run_button("boot")
    st.caption("The percentile intervals show how firmly the rows place each corner (sampling spread). They do not "
               "cover the true corner at their nominal level.")
    if boot is not None and c["space"]["kind"] == "pursuit":
        state.caveat("In a pursued plane the bootstrap holds the plane fixed, so the spread is understated.")


def pc_choice(d: int, cols=None, labels=("Horizontal axis", "Vertical axis")) -> None:
    """The two components of the polytope figure. `cols`: two columns for the axes, one for the warning."""
    v = state.cfg()["view"]
    pcs = list(v["pcs"])
    if len(pcs) != 2 or max(pcs) >= d or pcs[0] == pcs[1]:
        pcs = [0, 1]
        v["pcs"] = pcs
    ver = st.session_state.ver
    cols = cols or st.columns([1, 1, 4])
    new = []
    for i, label in enumerate(labels):
        with cols[i]:
            new.append(st.selectbox(label, list(range(d)), index=pcs[i], format_func=lambda j: "PC%d" % (j + 1),
                                    key="view.pcs.%d.v%d" % (i, ver)))
    if new[0] == new[1]:
        cols[2].warning("Choose two different components.")
    else:
        v["pcs"] = new


def _columns(res: dict) -> list:
    """The columns a figure can show: held-out ones, features, then the rest of the table but ids."""
    c = state.cfg()
    profile = state.ensure("profile")
    if profile is None:
        return []
    features = list(res["prep"].features)
    first = list(c["roles"]["held_out"]) + features
    rest = [col for col in profile.index
            if col not in first and profile.at[col, "kind"] in ("continuous", "binary", "categorical")]
    return first + rest


def colour_by(res: dict, col=None) -> None:
    """One setting for every figure that draws the rows."""
    with col or st.columns([1, 2])[0]:
        state.select("view.row_color", "Colour by", [None] + _columns(res),
                     format_func=lambda x: "nothing" if x is None else x,
                     help="A feature (as prepared, in its units) or any other column of the table; held-out columns "
                          "are listed first. Numbers get a colour scale, categories one colour per level (the 8 "
                          "commonest). The same choice colours the Polytope, Every PC pair and Simplex figures.")


def _distance_settings(res: dict) -> None:
    cols = st.columns([3, 1])
    with cols[0]:
        state.multiselect("view.distance_variables", "Columns", _columns(res), max_selections=fg.MAX_DISTANCE_PANELS,
                          help="Up to %d columns, one panel each. Empty draws the first three. A category is drawn "
                               "as the share of rows at one level: the higher of two numbers, else the commonest."
                               % fg.MAX_DISTANCE_PANELS)
    with cols[1]:
        state.number("view.distance_bins", "Distance bins", min_value=2, max_value=100, step=1)
    st.caption("A look at the trends. For tests on held-out columns use the Enrichment page.")


def _figures(res: dict) -> None:
    d = len(res["prep"].features)
    names = {"Polytope": "polytope", "Every PC pair": "pc_grid", "Profiles (SD)": "archetype_bars",
             "Profiles (units)": "archetype_units", "Simplex": "simplex",
             "Distance to archetypes": "distance_trends"}
    # only the open tab's figure is drawn
    for tab, name in zip(st.tabs(list(names), key="fit.figures", on_change="rerun"), names.values()):
        if not tab.open:
            continue
        with tab:
            if name == "polytope":
                pc_choice(d)
            if name in ("polytope", "pc_grid", "simplex"):
                colour_by(res)
            if name == "distance_trends":
                _distance_settings(res)
            state.show_figure(name)


def _tables(res: dict) -> None:
    st.subheader("Archetypes")
    t = pl.tables(res)
    st.caption("Archetypes in original units (rows are archetypes, columns are features).")
    state.table(t["units"].round(3).rename_axis("archetype").reset_index(), "Archetypes in original units")
    if "ulo" in t:
        iv = t["ulo"].round(3).astype(str) + " to " + t["uhi"].round(3).astype(str)
        st.caption("95%% of the %d bootstrap refits, in original units." % len(res["boot"]))
        state.table(iv.rename_axis("archetype").reset_index(), "Bootstrap intervals of the archetypes")
    st.caption("Archetypes in SD of the prepared features.")
    state.table(t["z"].round(3).rename_axis("archetype").reset_index(), "Archetypes in SD")


def render() -> None:
    st.title("Fit")
    if state.ensure("prep") is None:
        return
    gaps = pl.has_gaps(state.view())
    _settings(gaps)
    fit = state.ensure("fit")
    if fit is None:
        return
    _summary(fit)
    _bootstrap(state.view())
    res = state.view()
    st.subheader("Figures")
    _figures(res)
    _tables(res)
