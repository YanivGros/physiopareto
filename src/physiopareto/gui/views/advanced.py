"""Advanced page: assay floors, measurement noise and a second table on the fixed archetypes.

Three tabs, each a question about the fit already made: how far do the corners move when rows at
a detection limit are left out, how much of the polytope's size is measurement noise, and where do
the rows of another table fall on these archetypes.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from physiopareto.gui import pipeline as pl
from physiopareto.gui import state

NOISE_SOURCES = {"repeats": "Repeated visits (within-participant SD)", "manual": "Entered by hand"}
PROJECT_SOURCES = {"demo": "Simulated cohort with another mix", "file": "A file on this machine"}


def _label(a: int) -> str:
    return "A%d" % a


# ---------------------------------------------------------------------------------------------
# assay floors


def _limits_frame(det: pd.DataFrame) -> pd.DataFrame:
    """The detection table with the floor and ceiling the config gives each feature."""
    fl, ce = state.get("floors.floors"), state.get("floors.ceilings")

    def suspected(f):
        a, b = bool(det.at[f, "floor_suspected"]), bool(det.at[f, "ceiling_suspected"])
        return "floor and ceiling" if a and b else "floor" if a else "ceiling" if b else ""

    return pd.DataFrame({
        "feature": det.index,
        "min": det["min"].to_numpy(),
        "n at min": det["n_at_min"].to_numpy(),
        "share at min": det["share_at_min"].to_numpy(),
        "floor": [fl.get(f, np.nan) for f in det.index],
        "max": det["max"].to_numpy(),
        "n at max": det["n_at_max"].to_numpy(),
        "share at max": det["share_at_max"].to_numpy(),
        "ceiling": [ce.get(f, np.nan) for f in det.index],
        "suspected": [suspected(f) for f in det.index],
    })


def _apply_limits(frame: pd.DataFrame) -> None:
    """Floors and ceilings of the config from the editor's frame (an empty cell is no limit)."""
    state.put("floors.floors", {f: float(v) for f, v in zip(frame["feature"], frame["floor"]) if pd.notna(v)})
    state.put("floors.ceilings", {f: float(v) for f, v in zip(frame["feature"], frame["ceiling"]) if pd.notna(v)})


def _use_suspected(det: pd.DataFrame) -> None:
    """Add floor = min for the suspected floors and ceiling = max for the suspected ceilings."""
    fl, ce = dict(state.get("floors.floors")), dict(state.get("floors.ceilings"))
    for f in det.index:
        if bool(det.at[f, "floor_suspected"]):
            fl[f] = float(det.at[f, "min"])
        if bool(det.at[f, "ceiling_suspected"]):
            ce[f] = float(det.at[f, "max"])
    state.put("floors.floors", fl)
    state.put("floors.ceilings", ce)


def _limits(det: pd.DataFrame) -> None:
    ss = st.session_state
    for path in ("floors.floors", "floors.ceilings"):      # limits of features that are no longer fitted
        state.put(path, {f: v for f, v in state.get(path).items() if f in det.index})
    base = _limits_frame(det)
    ss.setdefault("floors_edit", 0)
    edited = st.data_editor(
        base, hide_index=True, key="floors.%d.%d" % (ss.ver, ss.floors_edit),
        alt="Assay limits per feature, editable",
        disabled=[col for col in base.columns if col not in ("floor", "ceiling")],
        column_config={
            "min": st.column_config.NumberColumn(format="%.4g"),
            "max": st.column_config.NumberColumn(format="%.4g"),
            "share at min": st.column_config.NumberColumn(format="%.3f"),
            "share at max": st.column_config.NumberColumn(format="%.3f"),
            "floor": st.column_config.NumberColumn("floor", help="Values at or below this are at the limit. "
                                                                 "In the table's original units. Empty: none."),
            "ceiling": st.column_config.NumberColumn("ceiling", help="Values at or above this are at the limit. "
                                                                     "In the table's original units. Empty: none."),
        })
    if not edited[["floor", "ceiling"]].equals(base[["floor", "ceiling"]]):
        _apply_limits(edited)
        ss.floors_edit += 1                  # rebuild the editor from the config, so it holds no pending edit
        st.rerun()
    left, mid, right = st.columns([1, 1, 4], vertical_alignment="center")
    if left.button("Use the suspected limits", help="Floor = lowest value where it is suspected, "
                                                    "ceiling = highest value where it is suspected."):
        _use_suspected(det)
        ss.floors_edit += 1
        st.rerun()
    if mid.button("Clear the limits"):
        state.put("floors.floors", {})
        state.put("floors.ceilings", {})
        ss.floors_edit += 1
        st.rerun()
    right.caption("%d floors, %d ceilings named" % (len(state.get("floors.floors")), len(state.get("floors.ceilings"))))
    state.caveat("Rows tied at the lowest or highest value are only a suggestion: a variable rounded coarsely, "
                 "or a count, ties at its extremes without any detection limit. Confirm each limit.")


def _floor_tables(f: dict) -> None:
    table = f["table"].copy()
    main = ["exclusion", "archetype", "n_excluded", "share_excluded", "shift", "boot_sd", "shift_over_boot_sd"]
    main = [col for col in main if col in table.columns]
    table = table[main + [col for col in table.columns if col not in main]]
    table["archetype"] = [_label(a) for a in table["archetype"]]
    st.caption("Rows flagged per feature, among the rows in the fit")
    state.table(f["summary"].rename_axis("feature").reset_index().round(3), "Rows flagged per feature")
    st.caption("Corner shift when the flagged rows are left out (units of the fit space; signed shift per column)")
    state.table(table.round(3), "Corner shifts without the flagged rows")


def _floors_tab() -> None:
    c = state.cfg()
    st.caption("Some assays report a value at a detection limit instead of a measurement. This refits the "
               "archetypes with the rows at a limit left out and measures how far each corner moves.")
    state.number("floors.min_share", "Smallest share of rows tied at an extreme to suggest a limit",
                 min_value=0.0, max_value=1.0, step=0.01)
    det = state.ensure("floors_detect")
    if det is None:
        return
    _limits(det)
    cols = st.columns(3)
    with cols[0]:
        state.number("floors.tol", "Tolerance (original units)", min_value=0.0, step=0.1, format="%g",
                     help="A value is at the limit when it is within this of it.")
    with cols[1]:
        state.number("floors.n_boot", "Bootstrap resamples (0: none)", min_value=0, step=10,
                     help="With resamples, each shift is also given in bootstrap SDs of the corner.")
    with cols[2]:
        state.number("floors.seed", "Seed", min_value=0, step=1)
    none_named = not c["floors"]["floors"] and not c["floors"]["ceilings"]
    f = state.run_button("floors", disabled=none_named)
    if none_named:
        st.caption("Name at least one floor or ceiling above to run this.")
    if f is None:
        return
    _floor_tables(f)
    state.show_figure("floors")
    if state.get("space.kind") != "features":
        st.caption("The shifts are in fit-space dimensions (dim_1, ...); the figure shows the corners in feature space.")
    state.caveat("A large shift says the corner is framed by the rows at the limit. The refit is not a correction: "
                 "leaving those rows out cuts the cloud at the limit.")
    if "shift_over_boot_sd" in f["table"].columns:
        state.caveat("A shift of a few bootstrap SDs is more than resampling moves the corner; a refit also differs "
                     "by restart noise and by having fewer rows, which the bootstrap SD only partly covers.")


# ---------------------------------------------------------------------------------------------
# measurement noise


def _noise_frame(features) -> pd.DataFrame:
    sd = state.get("noise.sd")
    return pd.DataFrame({"feature": list(features), "noise SD": [float(sd.get(f, 0.0)) for f in features]})


def _apply_noise(frame: pd.DataFrame) -> None:
    """The manual noise SDs of the config from the editor's frame (an empty cell is 0)."""
    state.put("noise.sd", {f: float(v) for f, v in zip(frame["feature"], frame["noise SD"])
                           if pd.notna(v) and v > 0})


def _manual_noise(features) -> None:
    ss = st.session_state
    state.put("noise.sd", {f: v for f, v in state.get("noise.sd").items() if f in features})
    base = _noise_frame(features)
    ss.setdefault("noise_edit", 0)
    edited = st.data_editor(
        base, hide_index=True, key="noise.%d.%d" % (ss.ver, ss.noise_edit),
        alt="Noise SD per feature, editable", disabled=["feature"],
        column_config={"noise SD": st.column_config.NumberColumn(
            "noise SD", min_value=0.0, format="%.3g",
            help="SD of the measurement noise, in SDs of the prepared column. Empty: 0.")})
    if not edited["noise SD"].fillna(0.0).equals(base["noise SD"]):
        _apply_noise(edited)
        ss.noise_edit += 1                   # rebuild the editor from the config, so it holds no pending edit
        st.rerun()
    st.caption("Noise SD per feature, in SDs of the prepared column: 0.3 means the noise has 0.3 of the column's SD.")


def _noise_problem(c: dict, view: dict, has_group: bool) -> str | None:
    """Why the noise step cannot run now, or None."""
    n = c["noise"]
    if any(x <= 0 for x in n["levels"]):
        return "Every noise level must be above 0."
    if len(n["levels"]) + 1 <= n["order"]:
        return "Degree %d needs more than %d noise levels." % (n["order"], len(n["levels"]))
    if n["source"] == "manual":
        if not any(n["sd"].get(f, 0.0) > 0 for f in view["prep"].features):
            return "Enter a noise SD above 0 for at least one feature."
    elif has_group:
        try:
            sd = pl.noise_sd(c, view)
        except ValueError as e:
            return str(e)
        if not np.isfinite(sd).all():
            return ("Some feature has no participant with two measured values, so its SD cannot be "
                    "estimated from repeats: enter the SDs by hand.")
    return None


def _noise_tables(r: dict, features) -> None:
    obs, ext, share = r["observed"], r["extrapolated"], r["share_from_noise"]
    st.caption("Size of the polytope, as fitted and with the noise taken out (degree %d)" % r["order"])
    state.table(pd.DataFrame({
        "": ["radius", "volume"],
        "observed": [obs["radius"], obs["volume"]],
        "extrapolated": [ext["radius"], ext["volume"]],
        "share from noise (%)": [100 * share["radius"], 100 * share["volume"]],
    }).round(3), "Polytope radius and volume with the noise taken out")
    state.show_figure("noise")
    left, right = st.columns(2)
    with left:
        st.caption("By noise level (0 is the fit itself)")
        state.table(r["table"].round(3), "Polytope size by noise level")
    with right:
        st.caption("Noise SD and reliability per feature")
        state.table(pd.DataFrame({"feature": list(features), "noise SD": r["noise_sd"],
                                  "reliability": r["reliability"]}).round(3), "Noise SD and reliability per feature")
        st.caption("Extrapolation degree")
        state.table(pd.DataFrame({"degree": list(r["by_order"]),
                                  "radius": [v["radius"] for v in r["by_order"].values()],
                                  "volume": [v["volume"] for v in r["by_order"].values()]}).round(3),
                    "Polytope size by extrapolation degree")


def _noise_tab() -> None:
    c = state.cfg()
    view = state.view()
    features = view["prep"].features
    group = c["roles"]["group"]
    has_group = bool(group) and group in view["table"].columns
    st.caption("How much of the polytope's size is measurement noise, by simulation-extrapolation (SIMEX): noise "
               "is added at growing levels, the archetypes are refitted, and the size is extrapolated back "
               "to a level below zero. It always runs in feature space, whatever the fit space.")
    if has_group:
        state.radio("noise.source", "Noise SD", list(NOISE_SOURCES), format_func=NOISE_SOURCES.get)
    else:
        state.put("noise.source", "manual")
        st.caption("No group column is set on the Data page, so the noise SD cannot be taken from repeated "
                   "visits: enter it by hand.")
    if c["noise"]["source"] == "repeats":
        st.caption("Pooled within-participant SD of each feature. True change between visits counts as noise, "
                   "so with visits far apart this is an upper bound.")
    else:
        _manual_noise(features)
    cols = st.columns(4)
    with cols[0]:
        state.number_list("noise.levels", "Noise levels (multiples of the SD variance)")
    with cols[1]:
        state.number("noise.n_sim", "Simulations per level", min_value=1, step=5)
    with cols[2]:
        state.select("noise.order", "Extrapolation degree", [1, 2, 3],
                     help="Needs more noise levels than the degree.")
    with cols[3]:
        state.number("noise.seed", "Seed", min_value=0, step=1)
    problem = _noise_problem(c, view, has_group)
    r = state.run_button("noise", disabled=problem is not None)
    if problem:
        st.caption(problem)
    if r is None:
        return
    _noise_tables(r, features)
    state.caveat("The extrapolated size is the result to quote; the extrapolated corners are no closer to the "
                 "noise-free ones than the fit's. An SD that is too small or too large removes too little or too "
                 "much noise.")
    state.caveat("The line (degree 1) leaves some inflation in; the quadratic removes more, with about twice the "
                 "spread, and can overshoot.")
    if np.nanmin(r["reliability"]) < 0:
        state.caveat("A reliability below 0 means the noise estimate exceeds the variance of that column.")


# ---------------------------------------------------------------------------------------------
# second table


def _project_problem(c: dict) -> str | None:
    p = c["project"]
    if p["source"] != "file":
        return None
    if not p["path"]:
        return "Give the path of the second table to run this."
    if not Path(p["path"]).expanduser().is_file():
        return "No file at that path."
    return None


def _project_counts(placed: dict) -> None:
    m = st.columns(5)
    m[0].metric("Rows in", placed["n_input"])
    m[1].metric("Placed", len(placed["rows"]))
    m[2].metric("Left out: features missing", placed["n_missing"])
    m[3].metric("Left out: negative under log or sqrt", placed["n_negative"])
    m[4].metric("Left out: unseen covariate level", placed["n_covariate"])


def _project_tab() -> None:
    c = state.cfg()
    p = c["project"]
    st.caption("Rows of another table are placed on the archetypes already fitted. Nothing is refitted.")
    if c["table"]["source"] == "demo":
        state.radio("project.source", "Second table", list(PROJECT_SOURCES), format_func=PROJECT_SOURCES.get)
    else:
        state.put("project.source", "file")
    cols = st.columns(3)
    if p["source"] == "file":
        state.text("project.path", "Path (csv, tsv, parquet, xlsx)", placeholder="~/projects/.../second_table.csv")
        st.caption("The table is read from disk by this process and stays on this machine. It needs the fitted "
                   "features and covariates under the same names, in the same units.")
    else:
        st.caption("Another draw from the simulated simplex, with another mix of the archetypes.")
        with cols[2]:
            state.number("project.demo.n", "Rows", min_value=50, step=100)
    with cols[0]:
        state.text("project.label", "Label")
    with cols[1]:
        state.number("project.max_missing", "Largest share of a row's features missing",
                     min_value=0.0, max_value=0.9, step=0.1,
                     help="0 places complete rows only. Above 0 a row is placed by the features it has.")
    if not p["label"]:
        state.put("project.label", "new cohort")
    problem = _project_problem(c)
    r = state.run_button("project", disabled=problem is not None)
    if problem:
        st.caption(problem)
    if r is None:
        return
    _project_counts(r["placed"])
    st.caption("Weights, and distance outside the polytope, per group")
    state.table(r["summary"].round(3), "Weights and distance outside, per group")
    if len(r["tests"]):
        st.caption("Weights of the new rows against the reference")
        state.table(r["tests"], "Weights of the new rows against the reference", column_config={
            "difference": st.column_config.NumberColumn(format="%.3f"),
            "p": st.column_config.NumberColumn(format="%.3g"),
            "p_adj": st.column_config.NumberColumn(format="%.3g")})
    else:
        st.caption("No test: it needs at least 5 placed rows.")
    state.show_figure("projection")
    state.caveat("Read the distance outside the polytope before the weights: a cohort that lies off the simplex "
                 "shows apparent weight differences.")
    state.caveat("New rows get the reference's transforms, covariate model, centre and scale, and no outlier "
                 "handling. The left panel draws every row at its nearest point of the polytope, so only the "
                 "right panel can show that a cohort lies off it.")


# ---------------------------------------------------------------------------------------------


def render() -> None:
    st.title("Advanced")
    fit = state.ensure("fit")
    if fit is None:
        return
    sp = state.view()["space"]
    st.caption("k = %d archetypes, fit space: %s (%d dimensions)" % (fit.k, sp.kind, sp.Xfit.shape[1]))
    tab_floors, tab_noise, tab_project = st.tabs(["Assay floors", "Measurement noise", "Second table"])
    with tab_floors:
        _floors_tab()
    with tab_noise:
        _noise_tab()
    with tab_project:
        _project_tab()
