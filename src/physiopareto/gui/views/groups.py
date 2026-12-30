"""Groups page: do groups of rows (cases / controls, sites, sexes) sit nearer different archetypes?

A permutation test on the archetype weights (`compare.compare_groups`): one omnibus P, and one P
per archetype and group.
"""

import streamlit as st

from physiopareto.gui import state

TABLE_COLUMNS = ["archetype", "level", "n_units", "mean_weight", "rest_weight", "diff", "p", "p_bh"]


def _label(profile) -> None:
    c = state.cfg()
    fitted = set(c["prepare"]["features"])
    options = [col for col in profile.index if col not in fitted and col != c["roles"]["group"]]
    state.select("compare.label", "Group column", [None] + options,
                 format_func=lambda v: "choose a column" if v is None else v,
                 help="A column that was not fitted, with a few levels (diagnosis, site, sex). Rows with "
                      "no value are left out. A fitted feature is not offered: its difference would be "
                      "built into the fit.")


def _settings() -> None:
    cols = st.columns(4)
    with cols[0]:
        state.number("compare.n_perm", "Shuffles", min_value=99, step=100,
                     help="The labels are shuffled across rows (or participants) this many times; the "
                          "smallest P is 1 / (shuffles + 1).")
    with cols[1]:
        state.number("compare.min_units", "Smallest group", min_value=2, step=1,
                     help="Groups with fewer rows (or participants) are left out.")
    with cols[2]:
        state.number("compare.seed", "Seed", min_value=0, step=1)


def _result(r: dict) -> None:
    om = r["omnibus"]
    unit = "participants" if om["clustered"] else "rows"
    a, b, c = st.columns(3)
    a.metric("Omnibus P", "%.3g" % om["p"],
             help="Do the groups differ anywhere on the polytope? Pseudo-F of the weight vectors "
                  "(between-group over within-group sum of squares) against shuffled labels.")
    b.metric("Pseudo-F", "%.2f" % om["statistic"])
    c.metric("Units", "%d %s" % (om["n_units"], unit))
    st.caption("Groups: " + ", ".join("%s (%d)" % (k, v) for k, v in om["levels"].items()))
    state.show_figure("groups")
    st.subheader("Per archetype")
    st.caption("Each group's mean weight on each archetype against the other units; two-sided "
               "permutation P, Benjamini-Hochberg adjusted across the table. With two groups only the "
               "second is listed: the first is its mirror.")
    state.table(r["table"][TABLE_COLUMNS].round(4), "Each group against the other units, per archetype")
    st.caption("Mean weight of each group on each archetype")
    state.table(r["means"].round(3).reset_index(), "Mean weight of each group on each archetype")


def _caveats(r: dict) -> None:
    state.caveat("A difference can come from a covariate that differs between the groups (age, sex, "
                 "site): adjust for it on the Preparation page, or compare within its levels.")
    state.caveat("The test asks where the groups sit on the fitted polytope, not whether each group has "
                 "its own polytope.")
    if r["omnibus"]["clustered"]:
        state.caveat("With a group column (%s) a participant's weights are averaged over their rows and the "
                     "shuffle moves participants." % state.get("roles.group"))


def render() -> None:
    st.title("Groups")
    fit = state.ensure("fit")
    if fit is None:
        return
    profile = state.ensure("profile")
    if profile is None:
        return
    st.caption("Do groups of rows sit nearer different archetypes of the %d-archetype fit? The labels are "
               "shuffled; the weights stay put." % fit.k)
    _label(profile)
    _settings()
    none = not state.get("compare.label")
    if none:
        st.info("Choose a column that splits the rows into groups.")
    r = state.run_button("compare", disabled=none)
    if r is None:
        return
    _result(r)
    _caveats(r)
