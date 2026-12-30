"""The Streamlit app, driven headless: uv run python checks/check_gui_app.py [page ...]

Opens every page (or the named ones: data, space_k, fit, significance, enrichment, advanced,
export_page) on the simulated demo with small iteration counts, presses every Run button on it,
and asserts that no page raises and no error box is shown. Needs the `gui` extra.
"""

import sys
import time
from pathlib import Path

from streamlit.testing.v1 import AppTest

from physiopareto.gui import pipeline

APP = Path(pipeline.__file__).with_name("app.py")
PAGES = ["data", "preparation", "visualise", "space_k", "fit", "significance", "enrichment", "groups", "advanced", "export_page"]
KEEP = ("cfg", "res", "hashes", "figs", "ver")      # the session, carried from page to page


def page_script(module: str) -> None:
    """One page as the app runs it (AppTest cannot follow st.navigation to a function page)."""
    import importlib

    from physiopareto.gui import state

    state.init()
    importlib.import_module("physiopareto.gui.views." + module).render()
    state.sidebar()


def small_config() -> dict:
    cfg = pipeline.default_config()
    cfg["prepare"]["features"] = ["trait_%d" % (i + 1) for i in range(6)]
    cfg["roles"]["held_out"] = ["age", "dx", "sex"]
    cfg["scree"]["n_perm"] = 5
    cfg["scan"].update(ks=[2, 3, 4], n_bootstrap=3)
    cfg["boot"]["n_boot"] = 10
    cfg["test"].update(n_iter=10, n_draws=1)
    cfg["localize"].update(n_boot=10, n_null=5)
    cfg["enrich"].update(methods=["spearman", "bin", "curve"], n_perm=50)
    cfg["compare"].update(label="dx", n_perm=99)
    cfg["floors"].update(floors={"trait_1": -1.5}, n_boot=0)
    cfg["noise"].update(source="manual", sd={f: 0.3 for f in cfg["prepare"]["features"]}, n_sim=2)
    cfg["space"]["pursuit"].update(lams=[0, 16], n_starts=2)
    cfg["project"]["demo"]["n"] = 200
    return cfg


def check(at: AppTest, where: str) -> None:
    assert not at.exception, "%s raised: %s" % (where, [e.value for e in at.exception])
    assert not at.error, "%s shows an error: %s" % (where, [e.value for e in at.error])


def main(pages) -> None:
    at = AppTest.from_file(str(APP), default_timeout=300)       # the app itself starts
    at.run()
    check(at, "app")
    session = {"cfg": small_config()}
    for page in pages:
        t0 = time.time()
        at = AppTest.from_function(page_script, args=(page,), default_timeout=600)
        for key, value in session.items():
            at.session_state[key] = value
        at.run()
        check(at, page)
        pressed = []
        while True:                                   # a Run button can reveal another one
            todo = [b for b in at.button if str(b.key).startswith("run.") and b.key not in pressed and not b.disabled]
            if not todo:
                break
            pressed.append(todo[0].key)
            todo[0].click().run()
            check(at, "%s after %s" % (page, todo[0].key))
        session = {key: at.session_state[key] for key in KEEP}
        print("%-13s ok  %5.1f s  pressed: %s  figures: %d"
              % (page, time.time() - t0, ", ".join(pressed) or "-", len(session["figs"])))
    print("results in the session: %s" % ", ".join(sorted(session["res"])))


if __name__ == "__main__":
    main(sys.argv[1:] or PAGES)
