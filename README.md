# physiopareto

Archetypal analysis and Pareto task inference for physiological data tables.

Fits the polytope that encloses a data cloud, chooses the number of archetypes, tests whether the
shape is real by permutation, reads each archetype in original units, tests held-out variables
against distance to each archetype, and places a second cohort on fixed archetypes.

```bash
uv run python checks/check_solver.py
```

## GUI

A local Streamlit app over the same functions, as an optional extra:

```bash
uv sync --extra gui
```

```bash
uv run physiopareto-gui                  # simulated demo
```

```bash
uv run physiopareto-gui table.parquet    # a csv / tsv / parquet / xlsx table
```

### From the command line, or by an AI assistant

The app can be opened on a table with the columns already set, so an assistant such as Claude Code can be
told "open physiopareto on labs.csv". Without a clone of the repo (`uv` and access to it are needed):

```bash
uvx --from "physiopareto[gui] @ git+https://github.com/YanivGros/physiopareto.git" physiopareto-gui labs.csv
```

From a clone, start with `uv run physiopareto-gui` instead. The steps for an assistant:

1. `physiopareto-gui labs.csv --describe` prints each column's kind, missing share, mean, SD and proposed role, and
   stops. It prints no rows, so there is no need to open the table itself, which may hold personal data.
2. Choose the columns with the user, then start the app in the background (the command runs until it is stopped):
   `physiopareto-gui labs.csv --features glucose,insulin,crp --log insulin,crp --held-out sex,diabetes --k 3`
3. Give the user the printed address (`http://localhost:8501`, or the next free port). A browser tab opens by itself.

`--covariates` names columns to regress out, `--group` the participant id of repeated visits, and `--config` a
`config.json` from the Export page. Roles left out are proposed from the columns. A wrong path or column name stops
the command with a message. `--help` lists everything.

The server listens on localhost only and Streamlit's usage statistics are off, so a table that is
loaded stays on this machine. Pages: Data (columns, roles, a quick PCA), Preparation (regressing out covariates, outliers, missing values, removing principal
components, and the PCA with the archetypes), Visualise (one variable against another as points, hexagons or binned means; histograms),
Space and k, Fit,
Significance, Enrichment, Groups, Advanced (assay floors, measurement noise, a second table) and Export.
Slow steps run on a button and are marked stale when a setting upstream of them changes.

The sidebar shows figures as Plotly (the default: hover, zoom, a click on a legend entry hides it) or
Matplotlib (as exported). Export always writes the Matplotlib figures.

Export writes `config.json`, the result tables, the figures and `run.py`, a script that reruns
the same steps with the same settings (`uv run python run.py [output folder]`). The script calls
`physiopareto.gui.pipeline`, which the app calls too, and needs no streamlit.

```bash
uv run python checks/check_gui.py        # the pipeline layer and the exported script
```

```bash
uv run python checks/check_gui_app.py    # every page, headless, every Run button
```
