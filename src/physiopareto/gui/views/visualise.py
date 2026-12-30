"""Visualise page: plots of the prepared table, one variable against another and a histogram."""

import streamlit as st

from physiopareto.gui import figures as fg
from physiopareto.gui import pipeline as pl
from physiopareto.gui import state

UNITS = {"units": "Units of the table", "standardised": "Standardised (SD)"}
ERRORS = {"sd": "SD of the rows", "sem": "Standard error of the mean"}


def render() -> None:
    st.title("Visualise")
    prep = state.ensure("prep")
    if prep is None:
        return
    c = state.cfg()
    removed = prep.info.get("removed_pcs")
    st.caption("The prepared table: %d rows, %d features%s."
               % (len(prep.X), len(prep.features),
                  ", %s removed" % ", ".join("PC%d" % i for i in removed) if removed else ""))
    state.radio("view.vis_units", "Feature values in", list(UNITS), format_func=UNITS.get,
                help="Units are those of the table after transforms (a log1p feature is shown as log1p) and "
                     "covariates. Standardised values are the matrix the fit runs on.")
    cols = pl.vis_columns(c, state.view())
    names = list(cols)
    label = lambda n: n if n in prep.features else cols[n][0]
    if c["view"]["scatter_x"] not in names:
        state.put("view.scatter_x", names[0])
    if c["view"]["scatter_y"] not in names:
        state.put("view.scatter_y", names[1])
    if c["view"]["hist"] not in names:
        state.put("view.hist", names[0])

    st.subheader("One variable against another")
    w = st.columns(4)
    with w[0]:
        state.select("view.scatter_x", "x", names, format_func=label,
                     help="A feature, a principal component of the prepared table, or a numeric held-out column.")
    with w[1]:
        state.select("view.scatter_y", "y", names, format_func=label)
    with w[2]:
        style = state.select("view.scatter_style", "Drawn as", list(fg.VIS_STYLES), format_func=fg.VIS_STYLES.get,
                             help="Hexagons for a large table: colour is the number of rows in each hexagon. "
                                  "Mean and error bars: y averaged in bins of x with equal numbers of rows, "
                                  "with the P value of a linear regression of y on x over all rows.")
    with w[3]:
        if style == "points":
            options = [None] + c["roles"]["held_out"] + [n for n in names if n not in c["roles"]["held_out"]]
            state.select("view.scatter_color", "Colour by", options,
                         format_func=lambda n: "nothing" if n is None else label(n) if n in cols else n)
        elif style == "mean":
            a, b = st.columns(2)
            with a:
                state.number("view.scatter_bins", "Bins", min_value=2, max_value=100, step=1)
            with b:
                state.select("view.scatter_error", "Bars", list(ERRORS), format_func=ERRORS.get)
    left, _ = st.columns([3, 2])
    with left:
        state.show_figure("scatter")

    st.subheader("Histogram")
    w = st.columns(4)
    with w[0]:
        state.select("view.hist", "Variable", names, format_func=label)
    with w[1]:
        state.number("view.hist_bins", "Bins", min_value=5, max_value=200, step=5)
    left, _ = st.columns([3, 2])
    with left:
        state.show_figure("histogram")
