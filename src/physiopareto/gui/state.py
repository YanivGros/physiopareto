"""What every page shares: the session's config and results, widgets bound to the config,
running steps, and showing figures. The only module besides `app` and `views/` that imports streamlit.

A page reads and writes one config dict (`cfg()`), asks for results by step name and draws
figures by name:

    state.number("boot.n_boot", "Resamples", min_value=2)   # a widget bound to cfg["boot"]["n_boot"]
    fit = state.ensure("fit")                                # cheap step: (re)computed when its config changed
    boot = state.run_button("boot")                          # slow step: runs on a click; None until fresh
    state.show_figure("polytope")                            # drawn from the fresh results only

A result is fresh when the config it was computed from (its own part and everything upstream)
is the current one. Stale results are kept but never drawn or passed on: `view()` holds the
fresh ones only.
"""

import io
import json
import os

import streamlit as st

from physiopareto._util import listen
from physiopareto.gui import figures as fg
from physiopareto.gui import interactive
from physiopareto.gui import pipeline as pl

BACKENDS = {"plotly": "Plotly", "matplotlib": "Matplotlib"}
CONFIG_ENV = "PHYSIOPARETO_GUI_CONFIG"    # the opening config as JSON, set by `gui/__main__.py`
STYLE = fg.use_style()
_ICON = {"fresh": ":material/check_circle:", "stale": ":material/history:", "missing": ":material/radio_button_unchecked:"}


# ---------------------------------------------------------------------------------------------
# session


def init() -> None:
    ss = st.session_state
    if "cfg" not in ss:
        ss.cfg = pl.merge_config(json.loads(os.environ.get(CONFIG_ENV, "{}")))
    for name, empty in (("res", {}), ("hashes", {}), ("figs", {}), ("ver", 0),
                        ("backend", "plotly")):
        ss.setdefault(name, empty)


def cfg() -> dict:
    return st.session_state.cfg


def propose_roles(profile) -> None:
    """Set features, transforms, held-out columns and the group column from the column profile."""
    s = pl.suggest_roles(profile, len(ensure("table")))
    c = cfg()
    c["prepare"].update(features=s["features"], transforms=s["transforms"], covariates=[])
    c["roles"].update(held_out=s["held_out"], group=s["group"])


def first_roles(profile=None) -> None:
    """The proposal, once per session and only when no feature is chosen: a page opened
    before the Data page (a reload, a bookmark) then has something to work on."""
    ss = st.session_state
    if ss.get("roles_ver") == ss.ver:
        return
    if not cfg()["prepare"]["features"]:
        profile = ensure("profile") if profile is None else profile
        if profile is None:
            return
        propose_roles(profile)
    ss.roles_ver = ss.ver


def reset(new_cfg: dict | None = None) -> None:
    """Start over, or load a saved config; every widget is rebuilt from it."""
    ss = st.session_state
    ss.cfg = pl.merge_config(new_cfg)
    ss.res, ss.hashes, ss.figs = {}, {}, {}
    ss.ver += 1


def status(name: str) -> str:
    """"fresh", "stale" (computed from settings that have changed since) or "missing"."""
    ss = st.session_state
    if name not in ss.res:
        return "missing"
    return "fresh" if ss.hashes.get(name) == pl.step_hash(name, ss.cfg) else "stale"


def view() -> dict:
    """The fresh results, {step: value}. Figures and derived tables take this, never stale results."""
    return {n: v for n, v in st.session_state.res.items() if status(n) == "fresh"}


def _run(name: str) -> bool:
    ss = st.session_state
    slot = st.empty()

    def report(desc, done, total):      # the innermost loop that shows a bar
        if total:
            slot.progress(min(done / total, 1.0), "%s: %d of %d" % (desc or pl.STEPS[name].label, done, total))

    try:
        with st.spinner("Running: %s" % pl.STEPS[name].label), listen(report):
            pl.run_step(name, ss.cfg, ss.res, progress=True)       # tqdm bars also go to the terminal
    except Exception as e:      # a step's own message is the useful one: "choose at least two features"
        ss.res.pop(name, None)
        ss.hashes.pop(name, None)
        st.error("%s: %s" % (pl.STEPS[name].label.capitalize(), e))
        return False
    finally:
        slot.empty()
    ss.hashes[name] = pl.step_hash(name, ss.cfg)
    return True


def ensure(name: str):
    """The result of a cheap step, recomputed (with its upstream steps) when its config changed.
    None when it, or a step upstream, failed or waits for its button (a pursued plane); the
    reason is shown where this was called."""
    for n in pl.upstream(name, cfg()):
        if status(n) == "fresh":
            continue
        if pl.is_slow(n, cfg()):
            st.info("The pursued plane has not been searched with the current settings: press **Find plane** "
                    "on the Space and k page.")
            return None
        if not _run(n):
            return None
    return st.session_state.res[name]


def run_button(name: str, label: str | None = None, disabled: bool = False, help: str | None = None,
               on_click=None):
    """A Run button for a slow step, with its state beside it. Returns the result when it is fresh
    (just run, or run earlier with the settings as they are now), otherwise None."""
    step = pl.STEPS[name]
    left, right = st.columns([1, 3], vertical_alignment="center")
    clicked = left.button(label or "Run %s" % step.label, key="run.%s" % name, type="primary",
                          disabled=disabled, help=help, on_click=on_click)
    if clicked and all(ensure(n) is not None for n in pl.needs(name, cfg())):
        _run(name)
    s = status(name)
    right.caption({"fresh": "%s up to date" % _ICON["fresh"],
                   "stale": "%s settings changed since this ran: run it again" % _ICON["stale"],
                   "missing": "%s not run yet" % _ICON["missing"]}[s])
    return st.session_state.res[name] if s == "fresh" else None


def fresh(name: str):
    """The result of a step if it is fresh, else None. Runs nothing."""
    return st.session_state.res[name] if status(name) == "fresh" else None


# ---------------------------------------------------------------------------------------------
# widgets bound to the config ("section.key" or "section.sub.key")


def _at(path: str):
    node = cfg()
    *head, last = path.split(".")
    for p in head:
        node = node[p]
    return node, last


def get(path: str):
    node, last = _at(path)
    return node[last]


def put(path: str, value) -> None:
    node, last = _at(path)
    node[last] = value


def key(path: str) -> str:
    """The session-state key of the widget bound to `path` (for a callback that sets its value)."""
    return "%s.v%d" % (path, st.session_state.ver)


def number(path: str, label: str, **kw):
    """A number input. An int setting stays an int; a setting that may be None (automatic) shows
    empty: pass `optional=True` and `step=1` for an int."""
    optional = kw.pop("optional", False)
    value = get(path)
    if optional:
        kw.setdefault("placeholder", "automatic")
    v = st.number_input(label, value=value, key=key(path), **kw)
    put(path, v)
    return v


def select(path: str, label: str, options, **kw):
    options = list(options)
    value = get(path)
    v = st.selectbox(label, options, index=options.index(value) if value in options else 0,
                     key=key(path), **kw)
    put(path, v)
    return v


def radio(path: str, label: str, options, **kw):
    options = list(options)
    value = get(path)
    v = st.radio(label, options, index=options.index(value) if value in options else 0,
                 key=key(path), horizontal=kw.pop("horizontal", True), **kw)
    put(path, v)
    return v


def multiselect(path: str, label: str, options, **kw):
    options = list(options)
    v = st.multiselect(label, options, default=[x for x in get(path) if x in options], key=key(path), **kw)
    put(path, list(v))
    return v


def checkbox(path: str, label: str, **kw):
    v = st.checkbox(label, value=bool(get(path)), key=key(path), **kw)
    put(path, v)
    return v


def text(path: str, label: str, **kw):
    v = st.text_input(label, value=get(path) or "", key=key(path), **kw)
    put(path, v or None)
    return v or None


def number_list(path: str, label: str, kind=float, **kw):
    """A comma-separated list of numbers ("2, 3, 4"). An entry that does not parse keeps the old list."""
    old = get(path)
    raw = st.text_input(label, value=", ".join("%g" % x for x in old), key=key(path), **kw)
    try:
        new = [kind(float(x)) for x in raw.replace(";", ",").split(",") if x.strip()]
    except ValueError:
        st.warning("%s: numbers separated by commas" % label)
        return old
    if new:
        put(path, new)
    return get(path)


# ---------------------------------------------------------------------------------------------
# showing things


def show_figure(name: str) -> bool:
    """Draw a figure of `figures.FIGURES` from the fresh results, with its caption. Returns
    whether it was drawn; when it cannot be, the reason is shown instead. The sidebar chooses the
    matplotlib or the Plotly version; one without a Plotly version is shown static."""
    ss = st.session_state
    plotly = ss.backend == "plotly" and name in interactive.FIGURES
    slot = "%s.plotly" % name if plotly else name
    res = view()
    key = json.dumps([sorted((n, ss.hashes[n]) for n in res), ss.cfg["view"], ss.cfg["fit"]["k"]], default=str)
    hit = ss.figs.get(slot)
    if hit is None or hit[0] != key:
        try:
            fig, caption = (interactive if plotly else fg).draw(name, ss.cfg, res)
        except fg.Unavailable as e:
            st.info("%s: %s." % (fg.FIGURES[name].label, e))
            return False
        except Exception as e:
            st.error("%s could not be drawn: %s" % (fg.FIGURES[name].label, e))
            return False
        if plotly:
            hit = (key, fig, caption, None)
        else:
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=fg.DPI)
            hit = (key, buf.getvalue(), caption, fig.get_size_inches()[0])
        ss.figs[slot] = hit
    alt = "%s; described in the caption below" % fg.FIGURES[name].label      # for screen readers
    if plotly:
        st.plotly_chart(hit[1], width="content", theme=None, key="plotly.%s" % name,
                        config=interactive.CONFIG, alt=alt)
    else:
        # shown at 150 px per inch: an 89 mm figure is about 525 px wide whatever the window
        st.image(hit[1], width=int(hit[3] * 150), alt=alt)
    st.caption(hit[2] + (" Static: no Plotly version yet." if ss.backend == "plotly" and not plotly else ""))
    return True


def caveat(text_: str) -> None:
    """A limit of the method that applies to what is shown just above."""
    st.caption(":material/warning: %s" % text_)


def table(df, alt: str, **kw) -> None:
    """A table as wide as its content. `alt` says what it holds, for screen readers."""
    kw.setdefault("hide_index", True)
    st.dataframe(df, width=kw.pop("width", "content"), alt=alt, **kw)


def _set_backend() -> None:
    st.session_state.backend = st.session_state["backend.widget"]


def sidebar() -> None:
    """How figures are shown, and the run at a glance: table, features, k, and which results are fresh."""
    c = cfg()
    with st.sidebar:
        # drawn after the page, so the choice reaches `show_figure` through the callback; it is a
        # display setting of the session, not part of the run's config
        st.radio("Figures", list(BACKENDS), index=list(BACKENDS).index(st.session_state.backend),
                 format_func=BACKENDS.get, key="backend.widget", on_change=_set_backend, horizontal=True,
                 help="Plotly: hover, zoom, and click a legend entry to hide it. Export always writes Matplotlib.")
        src = c["table"]["path"] if c["table"]["source"] == "file" else "simulated (%s)" % c["table"]["source"]
        st.caption("**Table** %s" % src)
        st.caption("**Features** %d  ·  **space** %s  ·  **k** %d"
                   % (len(c["prepare"]["features"]), c["space"]["kind"], c["fit"]["k"]))
        if c["roles"]["group"]:
            st.caption("**Rows grouped by** %s" % c["roles"]["group"])
        done = [(n, status(n)) for n in pl.STEPS if pl.is_slow(n, c) and status(n) != "missing"]
        if done:
            st.caption("  \n".join("%s %s" % (_ICON[s], pl.STEPS[n].label) for n, s in done))
        if st.button("Start over", key="reset", type="tertiary"):
            reset()
            st.rerun()
