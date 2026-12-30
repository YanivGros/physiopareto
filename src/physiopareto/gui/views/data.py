"""Data page: load a table, give every column a role, and take a first look at it.

This is the pattern page. A page is `render()`: settings through `state` widgets bound to the
config, results through `state.ensure` (cheap) or `state.run_button` (slow), figures through
`state.show_figure`, and a `state.caveat` line where a limit of the method applies.
"""

import pandas as pd
import streamlit as st

from physiopareto.gui import state

ROLES = ["feature", "held-out", "covariate", "group", "ignore"]
TRANSFORMS = ["none", "log1p", "sqrt"]
SOURCES = {"demo": "Simulated cohort", "demo_visits": "Simulated repeated visits", "file": "A file on this machine"}


def _source() -> None:
    c = state.cfg()
    state.radio("table.source", "Table", list(SOURCES), format_func=SOURCES.get)
    if c["table"]["source"] == "file":
        state.text("table.path", "Path (csv, tsv, parquet, xlsx)", placeholder="~/projects/.../table.parquet")
        st.caption("The table is read from disk by this process and stays on this machine.")
        return
    cols = st.columns(4)
    if c["table"]["source"] == "demo":
        with cols[0]:
            state.number("table.demo.n", "Rows", min_value=200, step=500)
        with cols[3]:
            state.number("table.demo.noise", "Noise (SD)", min_value=0.0, step=0.05)
    else:
        with cols[0]:
            state.number("table.demo.n_people", "People", min_value=30, step=50)
        with cols[3]:
            state.number("table.demo.visits", "Visits each", min_value=2, step=1)
    with cols[1]:
        state.number("table.demo.k", "True archetypes", min_value=2, max_value=6, step=1)
    with cols[2]:
        state.number("table.demo.missing", "Share of entries blanked", min_value=0.0, max_value=0.6, step=0.1)


def _roles_frame(profile: pd.DataFrame) -> pd.DataFrame:
    """The column profile with the role and transform the config gives each column."""
    c = state.cfg()
    p, r = c["prepare"], c["roles"]

    def role(col):
        if col in p["features"]:
            return "feature"
        if col == r["group"]:
            return "group"
        if col in p["covariates"]:
            return "covariate"
        return "held-out" if col in r["held_out"] else "ignore"

    out = pd.DataFrame({
        "column": profile.index,
        "role": [role(col) for col in profile.index],
        "transform": [p["transforms"].get(col, "none") for col in profile.index],
        "kind": profile["kind"].to_numpy(),
        "missing %": profile["missing_pct"].to_numpy(),
        "mean": profile["mean"].to_numpy(),
        "sd": profile["sd"].to_numpy(),
        "skew": profile["skew"].to_numpy(),
        "log proposed": profile["suggest_log"].fillna(False).to_numpy(dtype=bool),
    })
    return out


def _apply_roles(frame: pd.DataFrame) -> None:
    c = state.cfg()
    by = {role: list(frame.loc[frame["role"] == role, "column"]) for role in ROLES}
    c["prepare"]["features"] = by["feature"]
    c["prepare"]["covariates"] = by["covariate"]
    c["prepare"]["transforms"] = {col: t for col, role, t in zip(frame["column"], frame["role"], frame["transform"])
                                  if role == "feature" and t != "none"}
    c["roles"]["held_out"] = by["held-out"]
    c["roles"]["group"] = by["group"][0] if by["group"] else None


def _roles(profile: pd.DataFrame) -> None:
    c = state.cfg()
    ss = st.session_state
    named = c["prepare"]["features"] + c["prepare"]["covariates"] + c["roles"]["held_out"] + [c["roles"]["group"] or profile.index[0]]
    state.first_roles(profile)               # nothing chosen yet in this session: the profile's proposal
    if any(col not in profile.index for col in named):                         # another table's columns
        state.propose_roles(profile)
    base = _roles_frame(profile)
    ss.setdefault("roles_edit", 0)
    edited = st.data_editor(
        base, hide_index=True, key="roles.%d.%d" % (ss.ver, ss.roles_edit),
        alt="Columns of the table and their roles, editable",
        disabled=[col for col in base.columns if col not in ("role", "transform")],
        column_config={
            "role": st.column_config.SelectboxColumn("role", options=ROLES, required=True,
                                                     help="feature: fitted. held-out: tested for enrichment. "
                                                          "covariate: regressed out of every feature. "
                                                          "group: the participant id of repeated visits."),
            "transform": st.column_config.SelectboxColumn("transform", options=TRANSFORMS, required=True),
            "missing %": st.column_config.NumberColumn(format="%.1f"),
            "mean": st.column_config.NumberColumn(format="%.3g"),
            "sd": st.column_config.NumberColumn(format="%.3g"),
            "skew": st.column_config.NumberColumn(format="%.2f"),
        })
    if not edited[["role", "transform"]].equals(base[["role", "transform"]]):
        if (edited["role"] == "group").sum() > 1:       # one group column: the one just chosen wins
            was = base.loc[base["role"] == "group", "column"]
            edited.loc[edited["column"].isin(was), "role"] = "ignore"
        _apply_roles(edited)
        ss.roles_edit += 1                   # rebuild the editor from the config, so it holds no pending edit
        st.rerun()
    left, right = st.columns([1, 5], vertical_alignment="center")
    if left.button("Use the proposal", help="Continuous columns as features, log1p where proposed, "
                                            "binary and categorical columns held out."):
        state.propose_roles(profile)
        ss.roles_edit += 1
        st.rerun()
    right.caption("%d features, %d held-out, %d covariates, group: %s"
                  % (len(c["prepare"]["features"]), len(c["roles"]["held_out"]),
                     len(c["prepare"]["covariates"]), c["roles"]["group"] or "none"))


def render() -> None:
    st.title("Data")
    _source()
    table = state.ensure("table")
    profile = state.ensure("profile") if table is not None else None
    if profile is None:
        return
    st.caption("%d rows, %d columns" % table.shape)

    st.subheader("Columns")
    _roles(profile)

    if len(state.cfg()["prepare"]["features"]) < 2:
        return
    st.subheader("Quick PCA")
    if state.ensure("glance") is not None:
        left, _ = st.columns([3, 2])
        with left:
            state.show_figure("glance_pca")
    st.caption("Outliers, missing values and removing components are on the Preparation page; plots of the "
               "prepared table are on Visualise.")
