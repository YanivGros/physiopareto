"""Figures that must survive awkward inputs (plot.py): intervals that miss the fitted corner, failed
bootstrap refits, and t-ratio tables with no observed value or no nulls.

Run from the repo root: uv run python checks/check_plot.py
"""

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd

from physiopareto import plot

rng = np.random.default_rng(0)
X = rng.normal(size=(100, 3))
Z = X[:3]

# 1. an interval that does not contain the value is drawn where it lies
z = pd.DataFrame(Z, index=["A0", "A1", "A2"], columns=["a", "b", "c"])
axs = plot.archetype_bars(z, Z + 0.1, Z + 0.3)
seg = np.array(axs[0].collections[0].get_segments())[:, :, 0]
print("interval ends, first archetype:", np.round(seg, 3).tolist())
assert np.allclose(seg, np.column_stack([Z[0] + 0.1, Z[0] + 0.3]))

# 2. a failed refit is left out of the clouds and the ellipses
boot = Z + 0.1 * rng.normal(size=(20, 3, 3))
boot[4] = np.nan
ax = plot.polytope(X, Z, boot=boot)
w = [p.width for p in ax.patches]
print("ellipse widths with one failed refit of 20:", np.round(w, 3).tolist())
assert len(w) == 3 and np.isfinite(w).all()
assert "Bootstrap refits (19)" in ax.get_legend_handles_labels()[1]

# 3. t_ratio_null: no observed value is said in the title, no nulls at all raises
tab = pd.DataFrame(dict(t_ratio_p=[np.nan], n_iter=[50], subsampled=[False], n_rows=[100]))
ax = plot.t_ratio_null(tab, {0: dict(t_obs=np.nan, t_null=rng.random(50))})
print("title:", ax.get_title())
assert "not computable" in ax.get_title()
try:
    plot.t_ratio_null(tab, {0: dict(t_obs=np.nan, t_null=np.full(50, np.nan))})
    raise AssertionError("drew a table with no t-ratios")
except ValueError as e:
    print("raises:", e)

print("ok")
