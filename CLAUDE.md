# physiopareto

Archetypal analysis / Pareto task inference for physiological data tables (labs, hormones, imaging
measures; rows = people or person-visits).

## Environment
- Python 3.13 under `uv`. Runtime deps: numpy, scipy, pandas, joblib, matplotlib, tqdm. Nothing else.
  The GUI's streamlit and plotly are the optional extra `gui` (`uv sync --extra gui`); `import physiopareto` never imports it.
- Long loops (restarts, resamples, permutations) show a tqdm bar through `_util.bar` / `_util.run_parallel`,
  switched by a `progress=True` argument; a function called inside another one gets `progress=False`.
- The reference package is ComDePri ParTI-py, cloned into `scratch/parti-py/` and run by
  `checks/check_parti.py --full` in its own environment. saezlab ParTIpy is no longer a dependency.

## Layout
- `src/physiopareto/` - `solver` (PCHA fit; `method="sisal"` calls `_sisal`, the minimum-volume simplex), `prepare` (transforms, covariates, outliers, PCA),
  `select` (k scan), `test` (t-ratio permutation test),
  `pursue` (a linear projection pushed towards a polytope: PCA loss plus lam x share outside the polytope),
  `localize` (archetype directions over resamples against a copula null), `read` (archetypes in units, enrichment),
  `project` (new rows on fixed archetypes), `floors` (rows at an assay limit: corner shifts when they are left out),
  `noise` (SIMEX: how much of the polytope's size is measurement noise),
  `compare` (do groups of rows sit nearer different archetypes: a permutation test on the weights), `plot` (figures on axes you pass; the example uses it),
  `simulate`, `_util` (shared helpers).
- `src/physiopareto/gui/` - a local Streamlit app (`uv run physiopareto-gui [table]`, localhost only, usage
  statistics off). `pipeline` (a run as one config dict and a table of steps; `step_hash` says when a result is
  stale), `figures` (every figure from (config, results), through `plot`) and `export` (config, tables, figures and
  a `run.py` that reruns the steps) import no streamlit. `__main__` turns the command line into the opening config (`pipeline.start_config`)
  and hands it to the app in `PHYSIOPARETO_GUI_CONFIG`. `state` (widgets bound to the config, `ensure` for cheap
  steps, `run_button` for slow ones, `show_figure`), `app` and `views/` (one module per page, `render()`) do.
  `interactive` holds a Plotly version of each figure for the screen only, never written to a file: one would carry
  a record per person, and Plotly's "Share chart" upload button is off in `interactive.CONFIG`; keep it off. Titles,
  labels, captions and most drawn values are read from the matplotlib figure, so change those there.
  The sidebar switch Plotly (default) / Matplotlib is `st.session_state.backend`, not part of the config; a figure without a Plotly version is shown static, and Export always uses matplotlib.
  A new analysis step goes into `pipeline.STEPS` first, its figure into `figures.FIGURES`, with a Plotly version in
  `interactive.FIGURES`, and only then onto a page.
  A step's `needs` and `slow` may depend on the config (`pipeline.needs`, `pipeline.is_slow`): a pursued plane runs on
  the Find plane button only, or is taken from the pursuit path when `space.pursuit.from_path` is set and lam is in `lams`.
  `_util.listen` sends every tqdm bar's progress to the page.
  `prepare.drop_pcs` in the config removes principal components in the preparation step (`pipeline.remove_pcs`):
  `prep.X` keeps its features but has no variance along them, and a PCA fit space is capped at the dimensions left.
- `checks/` - plain scripts that print numbers and assert: `uv run python checks/<name>.py`. Each
  runs in a few seconds, in one process, on fixed seeds. The calibration studies (rejection rates,
  the ParTI-py comparison, the missing-value pattern table, timings) run only with `--full`
  (minutes) in `check_solver`, `check_missing`, `check_null`, `check_localize`, `check_clustered`, `check_intervals`, `check_repeated`,
  `check_pursue`, `check_read`, `check_floors`, `check_noise`, `check_compare`, `check_parti`.
  `check_gui` (the pipeline layer and the exported script, about 25 s; more steps with `--full`) and
  `check_gui_app` (every page headless, every Run button) need the `gui` extra.
- `scratch/` - throwaway, git-ignored.

## Rules
- Input is a pandas DataFrame or a numpy matrix. No AnnData, no custom container.
- No data in this repo: checks use `simulate`. A check on a real table reads it from another project
  by path and prints aggregates only.
- No pytest suite; a changed function gets its `checks/` script re-run.
- No domain knowledge (column-name rules for a specific cohort) in the package.

## Missing values (merged to main 2026-12-09)
- `prepare(..., max_missing=0.5)` keeps rows that lack some features; X then holds NaN.
- `solver.fit_once` / `fit_archetypes` / `weights_on` accept NaN and count measured entries only;
  `solver.completed(X, A, Z)` fills the gaps with the fit's values for plots and distances.
- Also NaN-aware: `pca` / `fit_space` / `scree_null` (pairwise-complete covariance), `select.k_scan`
  and its IC, `test.t_ratio_test` (shuffles measured values within a column), `read.distances` /
  `kernel_weights` / `enrichment`, `project.project(..., max_missing=)`.
- In PCA space a row with gaps gets its expected scores given the features it has
  (`prepare.pca_scores`), which pulls it towards the centre. Least-squares scores were tried and
  rejected: they turn gaps into extreme points.
- `localize` takes NaN too (the copula copy keeps the gap pattern); its power halves at 30% missing.
- With gaps, a t-ratio and an `outside` distance are not comparable with complete-table values.
- Variance explained over measured entries is inflated by missingness; do not compare it with a
  complete-table value. Numbers: `checks/check_missing.py --full`.

## Pursued planes (`pursue`, 2026-12-19)
- `pursue.pursue(X, k, lam)` chooses the plane to look like a polytope, so it does, also in a
  Gaussian cloud. A t-ratio p of a pursued plane is valid only from
  `t_ratio_test(X, k, space_cfg=dict(pursuit=...))`, which reruns the search on every shuffle.
- On Gaussian clouds (`checks/check_pursue.py --full`, 40 clouds of 400 x 6, 39 shuffles) the
  rerun test rejected 0.025, shuffling the pursued coordinates rejected 0.200, and 0.058 of 600
  independent held-out variables had raw enrichment p < 0.05.
- Enrichment of variables that were not fitted stays valid; of fitted features it is circular.
- The share outside the polytope is measured in whitened plane coordinates. Unwhitened, the
  search converges on a plane where the cloud is a thin line.
- The search takes one gradient step on the plane per round; more steps overshoot and stall.
- Every corner mixes at least `min_rows` rows (default 1% of the rows, at least 10;
  `solver.fit_once(min_rows=)`). With corners free to sit on single rows the search picked a
  plane where three outlying people framed a round cloud.
- The starts and restarts of `pursue` / `pursuit_path` run in `n_jobs` processes with a random stream each, so the
  result does not depend on `n_jobs`. Keep one `n_jobs` through a call: joblib restarts its workers when it changes.
  `pursue_space` stays in one process, because the permutation test calls it inside its workers.
- `lam` works around 10 (the term is about 0.06 for a Gaussian cloud, 0.003 for a noisy
  triangle); raises on NaN.
