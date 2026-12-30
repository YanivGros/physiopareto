"""Write a run to a folder: config, result tables, figures and a script that reproduces it.

    export.write(folder, cfg, res)            # config.json, tables/*.csv, figures/*.pdf|png, run.py

The tables are aggregates (archetypes, scans, tests, enrichment). Per-row output (each row's
weights on the archetypes) is written only with `per_row=True`. No streamlit here.
"""

import datetime
import json
from pathlib import Path

import pandas as pd

from physiopareto.gui import figures as fg
from physiopareto.gui import pipeline as pl

_SCRIPT = '''"""Reproduces a physiopareto GUI session (exported {date}).

    uv run python run.py [output folder]

Runs the same steps with the same settings through `physiopareto.gui.pipeline`, then writes
the tables and figures to the output folder (default: `rerun/` beside this file).
"""

import json
import sys
from pathlib import Path

from physiopareto.gui import export, pipeline

CONFIG = json.loads(r"""
{config}
""")
STEPS = {steps}
FIGURES = {figures}

if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "rerun"
    res = pipeline.run_all(CONFIG, STEPS)
    if "fit" in res:
        print(pipeline.tables(res)["units"].round(3).to_string())
    for path in export.write(out, CONFIG, res, figures=FIGURES, script=False, per_row={per_row}):
        print(path)
'''


def script_text(cfg: dict, steps, figures, per_row: bool = False) -> str:
    """The text of `run.py` for this config."""
    return _SCRIPT.format(date=datetime.date.today().isoformat(),
                          config=json.dumps(cfg, indent=2, sort_keys=True),
                          steps=json.dumps(list(steps)), figures=json.dumps(list(figures)),
                          per_row=bool(per_row))


def result_tables(cfg: dict, res: dict, per_row: bool = False) -> dict[str, pd.DataFrame]:
    """{file stem: table} of everything in `res` that is a table of aggregates."""
    out: dict[str, pd.DataFrame] = {}
    if "prep" in res:
        out["preparation_rows"] = pl.preparation_counts(res)
        out["scaling"] = res["prep"].scaling.reset_index()
    if "scan" in res:
        out["k_scan"] = res["scan"]["scan"]
    if "pursuit_path" in res:
        out["pursuit_path"] = res["pursuit_path"]["table"]
    if "fit" in res:
        t = pl.tables(res)
        for key, stem in (("z", "archetypes_sd"), ("units", "archetypes_units"),
                          ("ulo", "archetypes_units_lower"), ("uhi", "archetypes_units_upper")):
            if key in t:
                out[stem] = t[key].rename_axis("archetype").reset_index()
        if per_row:
            A = pd.DataFrame(res["fit"].A, columns=["A%d" % j for j in range(res["fit"].k)])
            A.insert(0, "row", res["prep"].rows)
            out["row_weights"] = A
    if "test" in res:
        out["t_ratio_test"] = res["test"]["table"]
        out["t_ratio_summary"] = pd.DataFrame([res["test"]["summary"]])
    if "localize" in res:
        loc = res["localize"]
        out["localization_test"] = pd.DataFrame([dict(
            statistic=loc["statistic"], p=loc["p"], resolution=loc["resolution"], n_boot=loc["n_boot"],
            n_null=loc["n_null"], **{"observed_" + s: v for s, v in loc["observed"].items()})])
    if "enrich" in res:
        for key, stem in (("stats", "enrichment"), ("prof", "enrichment_profiles"),
                          ("bin", "bin_enrichment"), ("curve", "curve_enrichment")):
            if key in res["enrich"]:
                out[stem] = res["enrich"][key]
    if "compare" in res:
        cmp_ = res["compare"]
        out["group_comparison"] = cmp_["table"]
        out["group_means"] = cmp_["means"].reset_index()
        om = cmp_["omnibus"]
        out["group_omnibus"] = pd.DataFrame([dict(statistic=om["statistic"], p=om["p"], n_units=om["n_units"],
                                                  clustered=om["clustered"])])
    if "floors" in res:
        out["floor_sensitivity"] = res["floors"]["table"]
        out["floor_rows"] = res["floors"]["summary"].rename_axis("feature").reset_index()
    if "noise" in res:
        n = res["noise"]
        out["noise_levels"] = n["table"]
        out["noise_per_feature"] = pd.DataFrame(dict(feature=res["prep"].features, noise_sd=n["noise_sd"],
                                                     reliability=n["reliability"]))
    if "project" in res:
        out["projection_summary"] = res["project"]["summary"]
        out["projection_tests"] = res["project"]["tests"]
    return out


def write(folder, cfg: dict, res: dict, figures=None, script: bool = True, per_row: bool = False,
          formats=("pdf", "png")) -> list[Path]:
    """Write config.json, tables/, figures/ and (with `script`) run.py to `folder`.

    `figures` names the figures to draw (default: every one the results allow); one that is
    unavailable for this run is skipped. Returns the paths written.
    """
    folder = Path(folder).expanduser()
    (folder / "tables").mkdir(parents=True, exist_ok=True)
    (folder / "figures").mkdir(exist_ok=True)
    written = []
    path = folder / "config.json"
    path.write_text(json.dumps(cfg, indent=2, sort_keys=True))
    written.append(path)
    for stem, table in result_tables(cfg, res, per_row).items():
        path = folder / "tables" / (stem + ".csv")
        table.to_csv(path, index=False)
        written.append(path)
    names = fg.drawable(res) if figures is None else [n for n in figures if n in fg.FIGURES]
    fg.use_style()
    captions = {}
    for name in names:
        try:
            fig, caption = fg.draw(name, cfg, res)
        except fg.Unavailable:
            continue
        captions[name] = caption
        for ext in formats:
            path = folder / "figures" / ("%s.%s" % (name, ext))
            fig.savefig(path, dpi=300)
            written.append(path)
    if captions:
        path = folder / "figures" / "captions.json"
        path.write_text(json.dumps(captions, indent=2))
        written.append(path)
    if script:
        path = folder / "run.py"
        path.write_text(script_text(cfg, [s for s in pl.STEPS if s in res], names, per_row))
        written.append(path)
    return written

