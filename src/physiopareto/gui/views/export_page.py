"""Export page: write the session to a folder (config, tables, figures, a script that reruns it),
and load a saved config back.

Only fresh results are exported. The tables are aggregates; each row's weights are written only
when asked for. Nothing is written until the folder is named and the button is pressed.
"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from physiopareto.gui import export, state
from physiopareto.gui import figures as fg
from physiopareto.gui import pipeline as pl

NO_OUTPUT = ("table", "profile")     # read again by the script, never written


def _steps() -> None:
    """What will be exported: the fresh steps, the stale ones left out, the ones not run."""
    names = [n for n in pl.STEPS if n not in NO_OUTPUT]
    by = {s: [pl.STEPS[n].label for n in names if state.status(n) == s] for s in ("fresh", "stale", "missing")}
    st.subheader("What will be exported")
    st.markdown("**Fresh, exported:** %s" % (", ".join(by["fresh"]) or "none"))
    if by["stale"]:
        st.markdown("**Stale, left out:** %s" % ", ".join(by["stale"]))
        st.caption("Their settings changed since they ran. Run them again on their pages to include them.")
    if by["missing"]:
        st.caption("Not run: %s." % ", ".join(by["missing"]))


def _figures(res: dict) -> list[str]:
    st.subheader("Figures")
    names = fg.drawable(res)
    if not names:
        st.caption("No figure can be drawn from the fresh results yet.")
        return []
    chosen = st.multiselect("Figures to write (pdf and png, with captions.json)", names, default=[n for n in names if n not in fg.LOOKS],
                            format_func=lambda n: fg.FIGURES[n].label,
                            key="export.figures.%d.%s" % (st.session_state.ver, ",".join(names)))
    st.caption("A figure that cannot be drawn for this run is skipped.")
    return chosen


def _tables(c: dict, res: dict) -> bool:
    """The tables that will be written. Returns the per-row choice."""
    st.subheader("Tables")
    per_row = st.checkbox("Also write each row's weights on the archetypes (`row_weights.csv`)",
                          key="export.per_row", disabled="fit" not in res)
    if per_row:
        state.caveat("This file has one row per person or visit and is as identifiable as the source "
                     "table. Keep it on this machine.")
    tables = export.result_tables(c, res, per_row)
    if tables:
        state.table(pd.DataFrame(dict(file=[s + ".csv" for s in tables], rows=[len(t) for t in tables.values()])),
                    "Tables that will be written")
        st.caption("Aggregates: archetypes, scans, tests and enrichment. Rows of the source table are not written.")
    return per_row


def _write(c: dict, res: dict, figures: list[str], per_row: bool) -> None:
    st.subheader("Folder")
    st.text_input("Output folder", key="export.folder", placeholder="~/projects/<project>/gui-export")
    raw = st.session_state.get("export.folder", "").strip()
    folder = Path(raw).expanduser() if raw else None
    if folder is not None and folder.is_dir() and any(folder.iterdir()):
        st.caption(":material/warning: %s is not empty: files of the same name are overwritten." % folder)
    if st.button("Write the export", key="export.write", type="primary", disabled=folder is None):
        try:
            with st.spinner("Writing %s" % folder):
                paths = export.write(folder, c, res, figures=figures, per_row=per_row)
        except Exception as e:
            st.error("The export could not be written: %s" % e)
            return
        st.success("Wrote %d files to %s" % (len(paths), folder))
        with st.expander("Files"):
            st.code("\n".join(str(p.relative_to(folder)) for p in paths), language=None)


def _script(c: dict, res: dict, figures: list[str], per_row: bool) -> None:
    st.subheader("The script")
    steps = [n for n in pl.STEPS if n in res]
    text = export.script_text(c, steps, figures, per_row)
    config = json.dumps(c, indent=2, sort_keys=True)
    st.markdown("`run.py` reruns these steps with these settings and writes the same tables and figures: "
                "`uv run python run.py [output folder]`, from an environment with physiopareto installed.")
    if c["table"]["source"] == "file":
        st.caption("The config holds the table's path, not its rows: the script reads the file again, "
                   "so the file must still be there.")
    with st.expander("run.py"):
        st.code(text, language="python")
    left, right, _ = st.columns([1, 1, 4])
    left.download_button("Download run.py", text, file_name="run.py", mime="text/x-python", key="export.dl_script")
    right.download_button("Download config.json", config, file_name="config.json", mime="application/json",
                          key="export.dl_config")


def _load() -> None:
    st.subheader("Load a config")
    st.caption("A `config.json` from an export. The file is read by this local process only. "
               "Loading replaces the settings and clears every result.")
    up = st.file_uploader("config.json", type="json", key="export.upload.%d" % st.session_state.ver)
    if st.button("Load it", key="export.load", disabled=up is None):
        try:
            new = json.loads(up.getvalue().decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as e:
            st.error("That file is not valid JSON: %s" % e)
            return
        if not isinstance(new, dict):
            st.error("That file is not a config: a JSON object (settings by name) is expected.")
            return
        try:
            state.reset(new)
        except Exception as e:
            st.error("That config could not be loaded: %s" % e)
            return
        st.rerun()


def render() -> None:
    st.title("Export")
    c, res = state.cfg(), state.view()
    if "prep" not in res:
        st.info("There is nothing to export yet: prepare a table on the Data page first.")
    else:
        _steps()
        figures = _figures(res)
        per_row = _tables(c, res)
        _write(c, res, figures, per_row)
        _script(c, res, figures, per_row)
    _load()
