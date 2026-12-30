"""Preparation page: covariates, outliers, missing values and removed components; the matrix the fit runs on,
and its PCA with the archetypes."""

import numpy as np
import pandas as pd
import streamlit as st

import physiopareto as pp
from physiopareto.gui import pipeline as pl
from physiopareto.gui import state
from physiopareto.gui.views.fit import colour_by, pc_choice


def _regress_out() -> None:
    """The covariates, chosen here as well as by role on the Data page (one setting)."""
    c = state.cfg()
    profile = state.ensure("profile")
    if profile is None:
        return
    taken = set(c["prepare"]["features"]) | {c["roles"]["group"]}
    options = [col for col in profile.index if col not in taken
               and (profile.at[col, "kind"] not in ("id", "constant") or col in c["prepare"]["covariates"])]
    chosen = state.multiselect(
        "prepare.covariates", "Regress out", options, placeholder="Nothing regressed out",
        help="Each chosen column is regressed out of every feature (ordinary least squares, after the "
             "transforms and before the outlier step); a categorical column enters as dummies. "
             "A feature keeps its mean, so its units stay readable. Rows that lack a chosen column are left "
             "out. This is the covariate role of the Data page: a held-out column chosen here stops being "
             "held out.")
    state.put("roles.held_out", [col for col in c["roles"]["held_out"] if col not in chosen])


def _preparation() -> None:
    c = state.cfg()
    _regress_out()
    cols = st.columns(4)
    with cols[0]:
        method = state.select("prepare.outlier_method", "Outliers", ["none", "robust_z", "mahalanobis"])
    if method == "mahalanobis" and c["prepare"]["outlier_threshold"] >= 1:
        state.put("prepare.outlier_threshold", 0.001)        # a tail probability, not a number of SDs
    if method == "robust_z" and c["prepare"]["outlier_threshold"] < 1:
        state.put("prepare.outlier_threshold", 5.0)
    with cols[1]:
        if method == "robust_z":
            state.number("prepare.outlier_threshold", "Threshold (robust SD)", min_value=2.0, step=0.5)
        elif method == "mahalanobis":
            state.number("prepare.outlier_threshold", "Tail probability", min_value=1e-6, max_value=0.05,
                         step=0.001, format="%.4f")
    with cols[2]:
        if method == "robust_z":
            state.select("prepare.outlier_action", "Flagged values", ["remove", "winsorize"])
        else:
            state.put("prepare.outlier_action", "remove")
    with cols[3]:
        state.number("prepare.max_missing", "Largest share of a row's features missing",
                     min_value=0.0, max_value=0.9, step=0.1,
                     help="0 keeps complete rows only. Above 0 the fit counts measured entries only.")
    n = len(c["prepare"]["features"])
    state.multiselect("prepare.drop_pcs", "Remove principal components", range(1, n + 1),
                      format_func=lambda i: "PC%d" % i, placeholder="None removed",
                      help="Takes the chosen components out of the prepared table, for a component that is a "
                           "nuisance axis (overall size, age, a batch). Every later step sees the table "
                           "without them. Components are those of the table after the steps above.")
    if method == "mahalanobis" and c["prepare"]["max_missing"] > 0:
        st.warning("Mahalanobis outliers need complete rows: use robust_z, or keep complete rows only.")


def _polytope(prep) -> None:
    """The Fit page's polytope figure, with its settings: what the choices on this page do to the corners."""
    if pl.has_gaps(state.view()):
        state.put("fit.method", "pcha")          # as on the Fit page: SISAL takes no missing values
    cols = st.columns([3, 2, 2, 3])
    with cols[0]:
        state.number("fit.k", "Archetypes", min_value=2, step=1,
                     help="The same setting as on the Fit page, where the method and the restarts are.")
    if state.ensure("fit") is None:
        return
    pc_choice(len(prep.features), cols[1:], labels=("Across", "Up"))
    colour_by(state.view(), cols[3])
    state.show_figure("polytope")


def _figures(prep) -> None:
    # only the open tab's figure is drawn, so the archetypes are not refitted behind the other one
    pca, corr = st.tabs(["PCA with archetypes", "Correlations"], key="preparation.figures", on_change="rerun")
    if pca.open:
        with pca:
            _polytope(prep)
    if corr.open:
        with corr:
            state.show_figure("correlations")


def render() -> None:
    st.title("Preparation")
    c = state.cfg()
    if state.ensure("table") is None:
        return
    st.caption("%d features; transforms: %s. Columns and transforms are chosen on the Data page."
               % (len(c["prepare"]["features"]),
                  ", ".join("%s %s" % (t, f) for f, t in c["prepare"]["transforms"].items()) or "none"))
    _preparation()
    prep = state.ensure("prep")
    if prep is None:
        return
    res = state.view()
    info = prep.info
    m = st.columns(4)
    m[0].metric("Rows in the fit", info["n_fit"])
    m[1].metric("Rows removed as outliers", info.get("n_removed", 0))
    m[2].metric("Features", len(prep.features))
    m[3].metric("Entries measured", "%.1f%%" % (100 * (1 - pd.isna(prep.X).mean())))
    left, right = st.columns([2, 3])
    with left:
        state.table(pl.preparation_counts(res), "Rows left after each preparation step")
        if info.get("removed_pcs"):
            names = ["PC%d" % i for i in info["removed_pcs"]]
            st.caption("Removed: %s, %.0f%% of the variance. Loadings of what was removed; the scree, the fit "
                       "and the tests run on what is left, in %d dimensions."
                       % (", ".join(names), 100 * float(np.sum(info["removed_explained"])), pl.n_dims(prep)))
            state.table(pd.DataFrame(info["removed_components"].T, columns=names,
                                     index=pd.Index(prep.features, name="feature")).round(2).reset_index(),
                        "Loadings of the removed components")
        if info.get("covariate_r2"):
            st.caption("Variance explained by the covariates, per feature")
            state.table(pd.DataFrame({"feature": list(info["covariate_r2"]), "R2": list(info["covariate_r2"].values())}),
                        "Variance explained by the covariates, per feature")
        pairs = pp.prepare.high_correlation_pairs(prep.values, prep.features)
        if len(pairs):
            st.caption("Feature pairs at |r| ≥ 0.9: a near-duplicate pulls the fit towards the shared direction")
            state.table(pairs.round(3), "Highly correlated feature pairs")
    with right:
        _figures(prep)
    if pl.has_gaps(res):
        state.caveat("The prepared table has missing entries. Fits count measured entries only; variance "
                     "explained and the t-ratio are then not comparable with a complete table's, and SISAL "
                     "and the pursued plane are not available.")
    if info.get("removed_pcs"):
        state.caveat("With components removed, variance explained and the t-ratio are of the reduced table "
                     "and are not comparable with the full table's. Archetypes are still given in every "
                     "feature, but they do not differ along a removed component.")
