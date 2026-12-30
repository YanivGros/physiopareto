"""The GUI's pipeline layer, without the GUI: uv run python checks/check_gui.py [--full]

Runs the core steps from one config on a simulated cohort, draws their figures, exports the run
to a temporary folder, runs the exported run.py and compares its archetypes with the session's.
With --full (about 1.5 min) also the localization test, floors, noise, projection, PCA space,
a pursued plane, a table with gaps and repeated visits.
"""

import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

import physiopareto as pp  # noqa: F401

assert "streamlit" not in sys.modules, "import physiopareto pulled streamlit in"

from physiopareto._util import align
from physiopareto.gui import export, figures, interactive, pipeline

assert "streamlit" not in sys.modules, "the pipeline layer pulled streamlit in"

K, D, SEED = 3, 6, 1
FULL = "--full" in sys.argv
t0 = time.time()

cfg = pipeline.default_config()
cfg["table"]["demo"].update(n=1000, d=D, k=K, seed=SEED)
res = pipeline.run_all(cfg, ["profile"], progress=False)
roles = pipeline.suggest_roles(res["profile"])
print("suggested roles:", {k: v for k, v in roles.items()})
assert [f for f in roles["features"] if f.startswith("trait_")] == ["trait_%d" % (i + 1) for i in range(D)]
assert roles["transforms"] == {"skewed_trait": "log1p"} and "dx" in roles["held_out"]

cfg["prepare"]["features"] = ["trait_%d" % (i + 1) for i in range(D)]
cfg["roles"]["held_out"] = ["age", "dx"]
cfg["view"]["row_color"] = "age"
cfg["scan"].update(ks=[2, 3, 4, 5], n_bootstrap=5)
cfg["boot"]["n_boot"] = 20
cfg["test"].update(n_iter=20, n_draws=1)
cfg["localize"].update(n_boot=20, n_null=9)
cfg["enrich"].update(methods=["spearman", "bin", "curve"], n_perm=100)
cfg["compare"].update(label="dx", n_perm=199)
cfg["floors"].update(floors={"trait_1": float(res["table"]["trait_1"].quantile(0.05))}, n_boot=0)
cfg["noise"].update(source="manual", sd={f: 0.3 for f in cfg["prepare"]["features"]}, n_sim=3)

steps = ["scree", "scan", "boot", "test", "enrich", "compare"]
if FULL:
    steps += ["localize", "floors_detect", "floors", "noise", "project"]
res = pipeline.run_all(cfg, steps, progress=False, res=res)
print("steps run: %s  (%.1f s)" % (", ".join(res), time.time() - t0))
assert set(steps) <= set(res)

# the fit finds the simulated corners
true = np.random.default_rng(SEED).normal(size=(K, D)) * 2
units = pipeline.tables(res)["units"].to_numpy()
err = np.sqrt(((align(true, units) - true) ** 2).sum(axis=1))
print("corner error against the simulated corners (units):", err.round(3))
assert err.max() < 0.5
pick = res["scan"]["pick"]
print("k votes:", pick, "| t-ratio p %.3g" % res["test"]["summary"]["p"])
assert pick["suggested"] == K

# a result goes stale when its config, or an upstream one, changes; and only then
h = {s: pipeline.step_hash(s, cfg) for s in pipeline.STEPS}
c2 = pipeline.merge_config(cfg)
c2["boot"]["n_boot"] = 21
changed = {s for s in h if pipeline.step_hash(s, c2) != h[s]}
print("changing boot.n_boot makes stale:", sorted(changed))
assert changed == {"boot"}
c2 = pipeline.merge_config(cfg)
c2["prepare"]["outlier_threshold"] = 4.0
changed = {s for s in h if pipeline.step_hash(s, c2) != h[s]}
print("changing prepare.outlier_threshold makes stale:", sorted(changed))
assert changed == set(pipeline.STEPS) - {"table", "profile", "glance", "floors_detect"}
c2 = pipeline.merge_config(cfg)
c2["view"]["pcs"] = [0, 2]
assert all(pipeline.step_hash(s, c2) == h[s] for s in h), "a view setting changed a result's hash"

# every figure draws, and its Plotly version with the same caption
figures.use_style()
drawn, skipped = [], {}
for name in figures.FIGURES:
    try:
        fig, caption = figures.draw(name, cfg, res)
        fig.canvas.draw()
        assert caption
        assert interactive.draw(name, cfg, res)[1].startswith(caption)
        drawn.append(name)
    except figures.Unavailable as e:
        skipped[name] = str(e)
print("figures drawn: %d  skipped: %s" % (len(drawn), skipped))
assert set(skipped) == {"glance_pca", "pursuit_path"} | (set() if FULL else {"floors", "noise", "projection"}), skipped

# the fit's figures coloured by a feature, a category and a column with holes; an old config's simplex_color loads
assert pipeline.merge_config({"view": {"simplex_color": "age"}})["view"]["row_color"] == "age"
rc = dict(res, table=res["table"].assign(holes=res["table"]["age"].where(res["table"]["age"] > res["table"]["age"].median()),
                                         flag=(res["table"]["age"] > res["table"]["age"].median()).astype(int)))
for col in ("trait_1", "dx", "holes", "flag"):
    c2 = pipeline.merge_config(cfg)
    c2["view"]["row_color"] = col
    color = figures.row_color(c2, rc)
    assert len(color.rgba) == len(rc["prep"].X) and (color.values is None) == (col in ("dx", "flag"))
    assert color.missing.any() == (col == "holes")
    for name in ("polytope", "pc_grid", "simplex"):
        caption = figures.draw(name, c2, rc)[1]
        assert "coloured by %s" % col in caption
        fig = interactive.draw(name, c2, rc)[0]
        assert sum(bool(t.marker.showscale) for t in fig.data) == (color.values is not None)
    print("  coloured by %s:" % col, caption)

# columns against distance: a held-out number, a category, a feature and a column with holes
c2 = pipeline.merge_config(cfg)
c2["view"].update(distance_variables=["age", "dx", "trait_1", "holes"], distance_bins=8)
fig, caption = figures.build("distance_trends", c2, rc)
ax = fig.axes[2]
D_ = np.linalg.norm(rc["space"].Xfit - rc["fit"].Z[0], axis=1)
near = np.array_split(np.argsort(D_, kind="stable"), 8)[0]
want = rc["table"]["trait_1"].to_numpy()[rc["prep"].rows][near].mean()
print("  trait_1 in the bin nearest A0: drawn %.4f, by hand %.4f" % (ax.lines[0].get_ydata()[0], want))
assert np.isclose(ax.lines[0].get_ydata()[0], want) and len(fig.axes) == 4
assert len(interactive.draw("distance_trends", c2, rc)[0].data) == 4 * K and "trait_1 was fitted" in caption

# PC1 removed in the preparation: the table has no variance along it, nor do the archetypes
c2 = pipeline.merge_config(cfg)
c2["prepare"]["drop_pcs"] = [1]
r2 = pipeline.run_all(c2, ["scree", "fit"], progress=False)
pc1 = res["scree"]["pca"].components[0]
along = lambda r: np.ptp(r["space"].to_features(r["fit"].Z) @ pc1)      # noqa: E731
print("PC1 removed (%.0f%% of the variance): variance of the table along it %.1e, archetype extent %.1e "
      "(%.2f with it); %d dimensions left, top PC now holds %.0f%%"
      % (100 * r2["prep"].info["removed_explained"][0], np.var(r2["prep"].X @ pc1), along(r2), along(res),
         pipeline.n_dims(r2["prep"]), 100 * r2["scree"]["pca"].explained[0]))
assert np.var(r2["prep"].X @ pc1) < 1e-12 and along(r2) < 1e-8 and pipeline.n_dims(r2["prep"]) == D - 1
assert r2["prep"].X.shape == res["prep"].X.shape
stale = [n for n in pipeline.STEPS if pipeline.step_hash(n, c2) != pipeline.step_hash(n, cfg)]
assert "prep" in stale and "fit" in stale and "test" in stale and "table" not in stale and "glance" not in stale
for name in figures.drawable(r2):
    figures.draw(name, c2, r2)

# the looks: quick PCA of the table as loaded, and the Visualise plots in each style
rg = pipeline.run_all(cfg, ["glance"], progress=False, res=dict(res))
figures.draw("glance_pca", cfg, rg)
cv = pipeline.merge_config(c2)
cols = pipeline.vis_columns(cv, r2)
assert "PC1" in cols and "trait_1" in cols and "PC%d" % D not in cols      # one component is gone
for view in (dict(scatter_x="trait_1", scatter_y="trait_2", scatter_color="dx"),
             dict(scatter_x="PC1", scatter_y="trait_3", scatter_style="hexagons"),
             dict(scatter_x="trait_1", scatter_y="PC2", scatter_style="mean", scatter_error="sem", scatter_bins=8),
             dict(scatter_x="age", scatter_y="trait_1", scatter_color="PC1", vis_units="standardised")):
    cv["view"].update(scatter_style="points", scatter_color=None, vis_units="units")
    cv["view"].update(view)
    interactive.draw("scatter", cv, r2)
    print("  scatter:", figures.draw("scatter", cv, r2)[1])
print("  histogram:", figures.draw("histogram", cv, r2)[1])

if FULL:      # PCA space and a pursued plane, gaps, and visits
    c3 = pipeline.merge_config(cfg)
    c3["space"].update(kind="pca", n_components=2)
    r3 = pipeline.run_all(c3, ["fit"], progress=False)
    assert r3["space"].Xfit.shape[1] == 2 and pipeline.tables(r3)["units"].shape == (K, D)
    c3["space"]["kind"] = "pursuit"
    c3["space"]["pursuit"].update(lams=[0, 16], n_starts=2)
    r3 = pipeline.run_all(c3, ["fit", "pursuit_path"], progress=False)
    assert pipeline.space_cfg(c3)["pursuit"]["k"] == K and r3["fit"] is r3["space"].pursuit.fit
    figures.draw("pursuit_path", c3, r3)
    figures.draw("polytope", c3, r3)

    c4 = pipeline.merge_config(cfg)
    c4["table"]["demo"]["missing"] = 0.2
    c4["prepare"]["max_missing"] = 0.5
    r4 = pipeline.run_all(c4, ["fit"], progress=False)
    print("with 20%% of entries blanked: %d rows kept, gaps %s" % (len(r4["prep"].X), pipeline.has_gaps(r4)))
    assert pipeline.has_gaps(r4) and len(r4["prep"].X) > 900

    c5 = pipeline.default_config()
    c5["table"].update(source="demo_visits")
    c5["table"]["demo"].update(n_people=120, visits=3)
    c5["prepare"]["features"] = ["trait_%d" % (i + 1) for i in range(D)]
    c5["roles"]["group"] = "participant_id"
    c5["boot"]["n_boot"] = 5
    c5["noise"].update(n_sim=2)
    r5 = pipeline.run_all(c5, ["boot", "noise"], progress=False)
    g = pipeline.groups_of(c5, r5)
    print("visits: %d rows of %d people; reliability from repeats %s"
          % (len(g), len(set(g)), r5["noise"]["reliability"].round(2)))
    assert len(g) == len(r5["prep"].X) and len(set(g)) == 120


# export, then the exported script gives the same archetypes
with tempfile.TemporaryDirectory() as tmp:
    out = Path(tmp) / "session"
    written = export.write(out, cfg, res, figures=None if FULL else ["polytope", "archetype_units"])
    names = sorted(p.relative_to(out).as_posix() for p in written)
    print("exported %d files, e.g. %s" % (len(names), ", ".join(names[:4])))
    assert "run.py" in names and "tables/archetypes_units.csv" in names and "figures/polytope.pdf" in names
    assert "tables/row_weights.csv" not in names, "per-row output was written without being asked for"
    run = subprocess.run([sys.executable, str(out / "run.py"), str(out / "rerun")],
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-2000:]
    a = pd.read_csv(out / "tables" / "archetypes_units.csv", index_col=0)
    b = pd.read_csv(out / "rerun" / "tables" / "archetypes_units.csv", index_col=0)
    diff = float(np.abs(a.to_numpy() - b.to_numpy()).max())
    print("largest difference between the session's archetypes and the exported script's: %.2e" % diff)
    assert diff < 1e-8

print("ok  (%.1f s)" % (time.time() - t0))
