"""Reading a fitted set of archetypes.

    archetype_tables, z_to_units, archetype_profiles
                        the corners in z-scores and in original units, and a short
                        description of each
    archetype_intervals bootstrap percentile bounds of each corner in original units
    distances, simplex_layout
                        row-to-archetype distances; 2-D positions for plotting weights
    enrichment          held-out variables against distance to each archetype
    kernel_weights, kernel_enrichment
                        distance-kernel profiles of held-out variables, with a permutation p
    bin_enrichment      ParTI's test: the rows nearest each archetype against the rest
    curve_enrichment    a smooth curve of each held-out variable against distance rank from each
                        archetype, with a permutation test of its slope near the archetype
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from physiopareto._util import bar, bh, block_permutation, group_members
from physiopareto.prepare import inverse_transform
from physiopareto.solver import completed, weights_on

# --------------------------------------------------------------------------
# Reading the archetypes
# --------------------------------------------------------------------------

def archetype_tables(fit: Any, basis: np.ndarray | None, scaling: pd.DataFrame
                     ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(z-scores, original units), archetypes as rows and features as columns.

    `fit` is anything with `.Z` (k x n_fit_dims) and `.k`.
    """
    Zf = fit.Z if basis is None else fit.Z @ basis
    names = ["A%d" % i for i in range(fit.k)]
    z = pd.DataFrame(Zf, index=names, columns=scaling.index)
    return z, z_to_units(z, scaling)


def z_to_units(z: pd.DataFrame, scaling: pd.DataFrame) -> pd.DataFrame:
    """Standardised feature values (columns = features) back to original units."""
    raw = z * scaling.loc[z.columns, "scale"] + scaling.loc[z.columns, "center"]
    for f in z.columns:
        raw[f] = inverse_transform(raw[f].to_numpy(), scaling.loc[f, "transform"])
    return raw


def archetype_intervals(boot: np.ndarray, basis: np.ndarray | None, scaling: pd.DataFrame,
                        level: float = 0.95, names=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(lower, upper) percentile bounds of each archetype in original units, over bootstrap refits.

    `boot` is (n_boot, k, n_fit_dims) from `select.bootstrap_archetypes`, matched to the fit's
    archetypes; `basis` and `scaling` are those given to `archetype_tables`, and the outputs
    have the same shape as its units table (archetypes x features). Every refit is taken to
    original units first and the percentiles are read there, so the bounds are those of the
    refits' own values whatever the transform (with "sqrt", a corner below 0 on the transformed
    scale squares to a positive value, and the order of the refits is not kept on that feature).

    The interval is the spread of the corner over resamples of the rows. It shows how firmly the
    data place the corner, not where a population's true corner lies: a fitted corner sits a
    little outside the noise-free one, and the interval does not correct for it. With repeated
    visits, make `boot` with `bootstrap_archetypes(..., groups=participant_ids)`; resampled row
    by row, the interval is too narrow.
    """
    boot = np.asarray(boot, dtype=float)
    n_boot, k = boot.shape[:2]
    Zf = boot if basis is None else boot @ basis
    feats = scaling.index
    if Zf.shape[2] != len(feats):
        raise ValueError("boot has %d feature dimensions, scaling has %d features"
                         % (Zf.shape[2], len(feats)))
    raw = Zf * scaling["scale"].to_numpy() + scaling["center"].to_numpy()
    for i, f in enumerate(feats):
        raw[..., i] = inverse_transform(raw[..., i], scaling.loc[f, "transform"])
    a = 100 * (1 - level) / 2
    lo, hi = np.nanpercentile(raw, [a, 100 - a], axis=0)
    names = list(names) if names is not None else ["A%d" % j for j in range(k)]
    return (pd.DataFrame(lo, index=names, columns=feats),
            pd.DataFrame(hi, index=names, columns=feats))


def archetype_profiles(z: pd.DataFrame, top: int = 3, min_abs: float = 0.5) -> dict:
    """A short description of each corner from its z-scored vertex: 'high X, low Y'."""
    out = {}
    for name, row in z.iterrows():
        hi = row[row >= min_abs].sort_values(ascending=False).index[:top].tolist()
        lo = row[row <= -min_abs].sort_values().index[:top].tolist()
        parts = []
        if hi:
            parts.append("high " + ", ".join(hi))
        if lo:
            parts.append("low " + ", ".join(lo))
        out[name] = "; ".join(parts) if parts else "near the cohort mean on every feature"
    return out


def distances(Xfit: np.ndarray, Z: np.ndarray, A: np.ndarray | None = None) -> np.ndarray:
    """Euclidean distance from every row to every archetype, in the fit space.

    Xfit may hold NaN: a missing entry is then given the fit's value for it,
    (A @ Z)[i, j], before the distance is taken (`solver.completed`). Pass the
    fit's weights as `A`; without them they are solved here on the fixed Z.
    """
    if not np.isfinite(Xfit).all():
        Xfit = completed(Xfit, weights_on(Xfit, Z) if A is None else A, Z)
    d2 = (Xfit ** 2).sum(1)[:, None] - 2 * Xfit @ Z.T + (Z ** 2).sum(1)[None, :]
    return np.sqrt(np.clip(d2, 0, None))


def simplex_layout(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """2-D positions that draw the weights as a regular polygon (a triangle for k = 3)."""
    k = A.shape[1]
    ang = np.pi / 2 + 2 * np.pi * np.arange(k) / k
    corners = np.column_stack([np.cos(ang), np.sin(ang)])
    return A @ corners, corners


# --------------------------------------------------------------------------
# Held-out variables against distance to each archetype
# --------------------------------------------------------------------------

def _cluster_slope_p(x: np.ndarray, y: np.ndarray, g: np.ndarray, cr2: bool = True) -> float:
    """Two-sided p of the slope of y on x, with standard errors clustered by participant.

    The default is the CR2 estimator with Satterthwaite degrees of freedom (Bell & McCaffrey
    2002), which keeps its size with few or unequal participants. `cr2=False` gives the
    earlier CR1 estimator on G - 1 degrees of freedom, which rejects too often there
    (checks/check_clustered.py).
    """
    from scipy import stats as sps

    codes = pd.factorize(g)[0]
    G, n = int(codes.max()) + 1, len(x)
    if G < 3 or n < 4:
        return np.nan
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    Xd = np.column_stack([np.ones(n), x])
    bread = np.linalg.pinv(Xd.T @ Xd)
    beta = bread @ Xd.T @ y
    resid = y - Xd @ beta
    if not cr2:
        score = np.zeros((G, 2))
        np.add.at(score, codes, Xd * resid[:, None])
        V = (G / (G - 1)) * ((n - 1) / (n - 2)) * bread @ (score.T @ score) @ bread
        se = float(np.sqrt(max(V[1, 1], 0.0)))
        if se == 0:
            return np.nan
        return float(2 * sps.t.sf(abs(beta[1] / se), G - 1))

    # CR2: each participant's residuals are rescaled by (I - H_gg)^(-1/2), which undoes the
    # shrinkage least squares puts on them. The degrees of freedom are Satterthwaite's:
    # (sum of eigenvalues)^2 / (sum of squared eigenvalues) of the matrix
    # diag(a_g'a_g) - U M U', of which only the two trace moments are needed.
    order = np.argsort(codes, kind="stable")
    sizes = np.bincount(codes, minlength=G)
    starts = np.cumsum(sizes) - sizes
    m_c = bread[:, 1]                                   # (X'X)^-1 c for the slope
    var, sum_d, sum_d2, cross = 0.0, 0.0, 0.0, 0.0
    UtU = np.zeros((2, 2))
    for m in np.unique(sizes):
        idx = order[starts[sizes == m][:, None] + np.arange(m)]          # participants x m rows
        Xg = Xd[idx]
        lam, vec = np.linalg.eigh(np.eye(m) - Xg @ bread @ Xg.transpose(0, 2, 1))
        root = np.where(lam > 1e-10, 1.0 / np.sqrt(np.clip(lam, 1e-10, None)), 0.0)
        A = (vec * root[:, None, :]) @ vec.transpose(0, 2, 1)
        a = np.einsum("gij,gj->gi", A, Xg @ m_c)
        var += float((np.einsum("gi,gi->g", a, resid[idx]) ** 2).sum())
        d = np.einsum("gi,gi->g", a, a)
        U = np.einsum("gi,gij->gj", a, Xg)
        sum_d += float(d.sum())
        sum_d2 += float((d ** 2).sum())
        cross += float((d * np.einsum("gi,ij,gj->g", U, bread, U)).sum())
        UtU += U.T @ U
    MU = bread @ UtU
    tr1 = sum_d - float(np.trace(MU))
    tr2 = sum_d2 - 2.0 * cross + float(np.trace(MU @ MU))
    if var <= 0 or tr2 <= 0:
        return np.nan
    return float(2 * sps.t.sf(abs(beta[1]) / np.sqrt(var), tr1 ** 2 / tr2))


def _participant_p(x: np.ndarray, y: np.ndarray, g: np.ndarray) -> float:
    """Two-sided p of the correlation, across participants, of their mean x with their mean y (G - 2 df).

    Used for "share in the nearest bin" with repeated rows. The nearest bin can
    hold few participants, and a row-level cluster-robust test (CR1, or CR2
    with Bell-McCaffrey df) then gives p-values that are too small when the
    category is fixed within a participant; one point per participant does not.
    """
    from scipy import stats as sps

    per = pd.DataFrame({"x": x, "y": y}).groupby(pd.factorize(g)[0]).mean()
    G = len(per)
    if G < 4 or per["x"].std() == 0 or per["y"].std() == 0:
        return np.nan
    r = float(np.corrcoef(per["x"], per["y"])[0, 1])
    t = r * np.sqrt((G - 2) / max(1 - r ** 2, 1e-12))
    return float(2 * sps.t.sf(abs(t), G - 2))


def enrichment(D: np.ndarray, meta: pd.DataFrame, X: np.ndarray | None = None,
               n_bins: int = 10, seed: int = 0, add_control: bool = True,
               groups: np.ndarray | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Held-out variables against distance to each archetype.

    For every (archetype, variable) pair the rows are ranked by distance to the
    archetype. Continuous variables get a Spearman correlation with distance
    and the mean in each of `n_bins` equal-count distance bins; each level of a
    categorical variable gets its share in the nearest bin against the rest of
    the cohort (hypergeometric tail). A two-level variable is tested on one
    level only - the other is its mirror image. All p-values are
    Benjamini-Hochberg adjusted across the whole family.

    `groups` (a participant id per row): when some participant has several
    rows, the rows are not independent, and the p-values come instead from
    tests that count participants: for a number, a regression of value rank on
    distance rank with standard errors clustered by participant (G - 1 df);
    for a category, the correlation across participants of their share of
    rows in the nearest bin with their share of rows at that level (G - 2 df).

    `r2_from_fitted` is how well the fitted features predict the variable
    linearly; above ~0.5 an enrichment is partly a restatement of the fit.
    If `X` holds NaN it is computed on the rows of X that are complete (NaN
    when there are fewer than 20 + the number of features); pass
    `solver.completed(X, A, Z)` to use every row.
    A shuffled copy of the first variable is added as a negative control - if
    it comes out significant, distrust the rest. With repeated rows it is
    shuffled between participants (one value per participant, kept on all of
    their rows), so it carries the same within-participant correlation as a
    real variable and checks the clustered tests.

    `first_bin_max` is ParTI's criterion that the value is highest in the bin
    nearest the archetype (`_first_bin_max`); read it with p_bh and a positive
    effect. It says nothing about a variable that is depleted at the archetype.

    Returns (stats, profiles): one row per test, and the binned curves.
    """
    from scipy import stats as sps

    n, k = D.shape
    rng = np.random.default_rng(seed)
    meta = meta.copy()
    g_all = None
    if groups is not None:                            # a row without an id counts as its own participant
        g_all = pd.factorize(pd.Series(groups), use_na_sentinel=True)[0]
        g_all = np.where(g_all < 0, g_all.max() + 1 + np.arange(n), g_all)
    clustered = g_all is not None and bool(pd.Series(g_all).duplicated().any())
    control = None
    if add_control and meta.shape[1]:
        control = "shuffled control (%s)" % meta.columns[0]
        first = meta.iloc[:, 0]
        if clustered:
            per_person = first.groupby(g_all).first()
            shuffled = pd.Series(rng.permutation(per_person.to_numpy()), index=per_person.index)
            meta[control] = shuffled.reindex(g_all).to_numpy()
        else:
            meta[control] = rng.permutation(first.to_numpy())

    order = np.argsort(D, axis=0)
    bins = np.empty_like(order)
    for a in range(k):
        bins[order[:, a], a] = (np.arange(n) * n_bins) // n
    Drank = sps.rankdata(D, axis=0)

    stat_rows, prof_rows = [], []
    Xd = None if X is None else np.column_stack([np.ones(len(X)), X])
    x_ok = np.ones(n, dtype=bool) if X is None else np.isfinite(X).all(axis=1)
    if Xd is not None and x_ok.sum() < 20 + X.shape[1]:
        Xd = None
    for col in meta.columns:
        s = meta[col]
        numeric = pd.api.types.is_numeric_dtype(s) and s.nunique(dropna=True) > 8
        valid = s.notna().to_numpy()
        if valid.sum() < 20:
            continue
        if numeric:
            v = s.to_numpy(dtype=float)
            r2 = np.nan
            if Xd is not None:
                u = valid & x_ok
                beta, *_ = np.linalg.lstsq(Xd[u], v[u], rcond=None)
                tss = ((v[u] - v[u].mean()) ** 2).sum()
                r2 = float(1 - ((v[u] - Xd[u] @ beta) ** 2).sum() / tss) if tss > 0 else np.nan
            mu, sd = np.nanmean(v), np.nanstd(v) or 1.0
            vr = sps.rankdata(v[valid])
            for a in range(k):
                dr = sps.rankdata(Drank[valid, a])
                rho = float(np.corrcoef(dr, vr)[0, 1])
                m = int(valid.sum())
                if clustered:
                    p = _cluster_slope_p(dr, vr, g_all[valid])
                else:
                    t = rho * np.sqrt(max(m - 2, 1) / max(1 - rho ** 2, 1e-12))
                    p = float(2 * sps.t.sf(abs(t), max(m - 2, 1)))
                means = np.array([np.nanmean(v[valid & (bins[:, a] == b)]) if
                                  (valid & (bins[:, a] == b)).any() else np.nan
                                  for b in range(n_bins)])
                near = float(means[0])
                stat_rows.append(dict(
                    archetype="A%d" % a, variable=col, level="", kind="continuous",
                    effect=(near - mu) / sd, near_value=near, cohort_value=float(mu),
                    spearman_rho=rho, p=p, r2_from_fitted=r2,
                    shape=_ramp_or_step(means), first_bin_max=_first_bin_max(means),
                    is_control=(col == control)))
                for b in range(n_bins):
                    prof_rows.append(dict(archetype="A%d" % a, variable=col, level="",
                                          bin=b, value=means[b]))
        else:
            labels = s.astype("string")
            r2_levels = {}
            counts = labels.dropna().value_counts()
            levels = list(counts.index[:12])
            if len(counts) == 2:            # the second level is the mirror image of the first
                levels = [max(levels)]
            for lev in levels:
                hit = (labels == lev).fillna(False).to_numpy()
                total_hit, total = int(hit[valid].sum()), int(valid.sum())
                if total_hit < 5 or total_hit > total - 5:
                    continue
                if Xd is not None:
                    u = valid & x_ok
                    y = hit[u].astype(float)
                    beta, *_ = np.linalg.lstsq(Xd[u], y, rcond=None)
                    tss = ((y - y.mean()) ** 2).sum()
                    r2_levels[lev] = float(1 - ((y - Xd[u] @ beta) ** 2).sum() / tss) if tss > 0 else np.nan
                for a in range(k):
                    near_mask = valid & (bins[:, a] == 0)
                    near_n, near_hit = int(near_mask.sum()), int(hit[near_mask].sum())
                    frac = np.array([hit[valid & (bins[:, a] == b)].mean() if
                                     (valid & (bins[:, a] == b)).any() else np.nan
                                     for b in range(n_bins)])
                    if clustered:
                        p_two = _participant_p((bins[valid, a] == 0).astype(float), hit[valid].astype(float),
                                               g_all[valid])
                    else:
                        p_over = sps.hypergeom.sf(near_hit - 1, total, total_hit, near_n)
                        p_under = sps.hypergeom.cdf(near_hit, total, total_hit, near_n)
                        p_two = min(1.0, 2 * min(p_over, p_under))
                    stat_rows.append(dict(
                        archetype="A%d" % a, variable=col, level=str(lev), kind="categorical",
                        effect=float(frac[0] - total_hit / total), near_value=float(frac[0]),
                        cohort_value=total_hit / total, spearman_rho=np.nan,
                        p=float(p_two),
                        r2_from_fitted=r2_levels.get(lev, np.nan),
                        shape=_ramp_or_step(frac), first_bin_max=_first_bin_max(frac),
                        is_control=(col == control)))
                    for b in range(n_bins):
                        prof_rows.append(dict(archetype="A%d" % a, variable=col,
                                              level=str(lev), bin=b, value=frac[b]))
    stats = pd.DataFrame(stat_rows)
    if len(stats):
        stats["p_bh"] = bh(stats["p"].to_numpy())
        stats = stats.sort_values("p").reset_index(drop=True)
    return stats, pd.DataFrame(prof_rows)


def _first_bin_max(values: np.ndarray) -> bool:
    """Is the bin nearest the archetype the highest of all the distance bins?

    ParTI's second criterion for an enriched feature (Hart et al. 2015): next to a
    significant nearest bin, the value must peak AT the archetype, not somewhere along
    the way to it. ParTI takes the bin medians of a continuous feature; here it is the
    bin means, the same curve `profiles` returns. Empty bins are skipped and a tie
    counts for the nearest bin, as in ParTI. One-sided: a variable depleted at the
    archetype (lowest in the nearest bin) reads False.
    """
    v = np.asarray(values, dtype=float)
    return bool(np.isfinite(v[0]) and np.nanargmax(v) == 0)


def _ramp_or_step(means: np.ndarray) -> str:
    """Is the gradient spread over every distance bin (a continuum) or confined to the corner?"""
    m = np.asarray(means, dtype=float)
    if not np.isfinite(m).all() or np.ptp(m) == 0:
        return "flat"
    total = m[0] - m[-1]
    if total == 0:
        return "flat"
    first = (m[0] - m[2]) / total if len(m) > 2 else 1.0
    diffs = np.sign(np.diff(m))
    monotone = abs(diffs.sum()) >= len(diffs) - 2
    if first > 0.6:
        return "step at the corner"
    return "ramp across all bins" if monotone else "mixed"


# --------------------------------------------------------------------------
# Distance-kernel profiles (ParTIpy's compute_archetype_weights / _expression)
# --------------------------------------------------------------------------

def kernel_weights(Xfit: np.ndarray, Z: np.ndarray, length_scale: float | None = None,
                   A: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """ParTIpy's squared-exponential archetype weights: (rows x k, length scale used).

    w = exp(-d^2 / (2 l^2)) on the distance d from each row to each archetype in
    the fit space, normalised so every row sums to 1 and then every archetype
    sums to 1 - each column is a weighting of the rows centred on one corner.
    The automatic length scale is half the median distance from the data
    centroid to the archetypes, as in `partipy.compute_archetype_weights`.
    Computed in log space, so a row far from every corner does not underflow
    to 0 / 0 (the result is otherwise identical). Xfit may hold NaN; the gaps
    are filled as in `distances` (`A` = the fit's weights).
    """
    Xfit, Z = np.asarray(Xfit, dtype=float), np.asarray(Z, dtype=float)
    if length_scale is None:
        length_scale = float(np.median(np.linalg.norm(Z - np.nanmean(Xfit, axis=0), axis=1)) / 2)
    L = -distances(Xfit, Z, A) ** 2 / (2 * length_scale ** 2)
    W = np.exp(L - L.max(axis=1, keepdims=True))
    W /= W.sum(axis=1, keepdims=True)
    W /= W.sum(axis=0, keepdims=True)
    return W, float(length_scale)


def _kernel_null(Wu: np.ndarray, vu: np.ndarray, n_perm: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """Observed kernel means (k,) and their permutation null (k, n_perm) for one variable."""
    obs = Wu.T @ vu
    null = np.empty((Wu.shape[1], n_perm))
    step = max(1, int(2e7 // max(len(vu), 1)))          # bound the permuted block to ~160 MB
    for s in range(0, n_perm, step):
        m = min(step, n_perm - s)
        P = np.column_stack([vu[rng.permutation(len(vu))] for _ in range(m)])
        null[:, s:s + m] = Wu.T @ P
    return obs, null


def kernel_enrichment(W: np.ndarray, meta: pd.DataFrame, n_perm: int = 1000, seed: int = 0,
                      groups: np.ndarray | None = None, add_control: bool = True,
                      progress: bool = True) -> pd.DataFrame:
    """Kernel-weighted mean of every held-out variable at every archetype, with a permutation p.

    The profile is ParTIpy's `compute_archetype_expression`: for archetype j,
    sum_i W[i, j] * value_i, a weighted average dominated by the rows nearest
    that corner. Rows missing the variable are dropped and the column is
    renormalised. A categorical level is profiled as the weighted share of rows
    at that level (one level only for a two-level variable).

    ParTIpy reports the profile without a test. The p-value here is a
    permutation test added on top: the variable's values are shuffled across
    rows (the weights stay put), and p is the share of `n_perm` shuffles whose
    weighted mean lies at least as far from the cohort mean as the observed one
    ((b + 1) / (n_perm + 1), two-sided), Benjamini-Hochberg adjusted across the
    whole table. `n_eff` = 1 / sum(w^2) is how many rows the kernel effectively
    averages over.

    `groups` (a participant id per row): when some participant has several rows
    the rows are not exchangeable, so everything is computed per participant -
    a participant's weight is the sum of their rows' weights and their value
    the mean over their rows - and the shuffle moves participants, not rows.
    A shuffled copy of the first variable is added as a negative control.
    """
    n, k = W.shape
    rng = np.random.default_rng(seed)
    meta = meta.reset_index(drop=True).copy()
    g_all = None
    if groups is not None:
        g_all = pd.factorize(pd.Series(groups), use_na_sentinel=True)[0]
        g_all = np.where(g_all < 0, g_all.max() + 1 + np.arange(n), g_all)
    clustered = g_all is not None and bool(pd.Series(g_all).duplicated().any())
    control = None
    if add_control and meta.shape[1]:
        control = "shuffled control (%s)" % meta.columns[0]
        first = meta.iloc[:, 0]
        if clustered:
            per_person = first.groupby(g_all).first()
            shuffled = pd.Series(rng.permutation(per_person.to_numpy()), index=per_person.index)
            meta[control] = shuffled.reindex(g_all).to_numpy()
        else:
            meta[control] = rng.permutation(first.to_numpy())

    def units(v, valid):
        """Weights and values per exchangeable unit (row, or participant), columns summing to 1."""
        Wv = W[valid]
        if clustered:
            codes, _ = pd.factorize(g_all[valid])
            G = codes.max() + 1
            Wu = np.column_stack([np.bincount(codes, weights=Wv[:, j], minlength=G) for j in range(k)])
            vu = np.bincount(codes, weights=v[valid], minlength=G) / np.bincount(codes, minlength=G)
        else:
            Wu, vu = Wv, v[valid]
        tot = Wu.sum(axis=0, keepdims=True)
        return Wu / np.where(tot > 0, tot, 1.0), vu

    rows = []

    def add(col, level, kind, v, valid, scale):
        Wu, vu = units(v, valid)
        obs, null = _kernel_null(Wu, vu, int(n_perm), rng)
        centre = float(vu.mean())
        n_eff = 1.0 / (Wu ** 2).sum(axis=0)
        for j in range(k):
            b = int(np.sum(np.abs(null[j] - centre) >= abs(obs[j] - centre) - 1e-12))
            rows.append(dict(
                archetype="A%d" % j, variable=col, level=level, kind=kind,
                kernel_value=float(obs[j]), cohort_value=centre,
                effect=float((obs[j] - centre) / scale) if kind == "continuous" else float(obs[j] - centre),
                n_eff=float(n_eff[j]), n_units=len(vu),
                p=(b + 1) / (int(n_perm) + 1), is_control=(col == control)))

    for col in bar(meta.columns, desc="kernel enrichment", progress=progress):
        s = meta[col]
        valid = s.notna().to_numpy()
        if valid.sum() < 20:
            continue
        if pd.api.types.is_numeric_dtype(s) and s.nunique(dropna=True) > 8:
            v = s.to_numpy(dtype=float)
            _, vu = units(v, valid)
            add(col, "", "continuous", v, valid, float(vu.std()) or 1.0)
        else:
            labels = s.astype("string")
            counts = labels.dropna().value_counts()
            levels = list(counts.index[:12])
            if len(counts) == 2:
                levels = [max(levels)]
            for lev in levels:
                hit = (labels == lev).fillna(False).to_numpy().astype(float)
                if hit[valid].sum() < 5 or hit[valid].sum() > valid.sum() - 5:
                    continue
                add(col, str(lev), "categorical", hit, valid, 1.0)
    out = pd.DataFrame(rows)
    if len(out):
        out["p_bh"] = bh(out["p"].to_numpy())
        out = out.sort_values(["p", "archetype"]).reset_index(drop=True)
    return out


def bin_enrichment(D: np.ndarray, meta: pd.DataFrame, bin_size: float = 0.1, fdr: float = 0.1,
                   discrete: list | None = None) -> pd.DataFrame:
    """ParTI's first-bin enrichment: the rows nearest each archetype against all the others.

    For archetype j the rows with the variable measured are ranked by D[:, j] and the
    nearest round(bin_size * n) form the first bin (Hart et al. 2015; ComDePri ParTI-py).

    - A continuous variable (numeric with more than 8 values, or not listed in `discrete`):
      Mann-Whitney U of the first bin against the rest (two-sided), with the differences in
      mean and median, and the Spearman correlation of the value with D[:, j]. A constant
      variable gets p = 1.
    - A discrete variable (any other column, or the columns named in `discrete`): one test
      per level (one-hot; a two-level variable is tested at its higher level only, 1 or
      True or the later name, as ParTI-py tests a 0/1 column), the hypergeometric tail of the count at that
      level in the first bin (enrichment only), and the rank-biserial correlation of D[:, j]
      between rows at that level and the rest, with its Mann-Whitney p; it is negative when
      the level sits nearer the archetype.

    Benjamini-Hochberg is applied separately to each family, as ParTI-py does: continuous
    first-bin p, continuous Spearman p, discrete hypergeometric p (the rank-biserial p is
    not adjusted). `significant` is p_bh <= fdr. ParTI-py measures D in the first k - 1 PCs;
    `distances(Xfit, Z)` on a PCA-space fit gives the same thing. ParTI-py's own default bin
    holds about 10 rows whatever n is (bin_size = 1 / round(n / 10)); pass bin_size =
    1 / max(round(n / 10), 2) to reproduce it.

    Returns one row per (archetype, variable, level) with family, n, n_bin, p, p_bh,
    significant and the family's effect columns.
    """
    from scipy import stats as sps

    D = np.asarray(D, dtype=float)
    n, k = D.shape
    if len(meta) != n:
        raise ValueError("meta has %d rows, D has %d" % (len(meta), n))
    discrete = set(discrete or [])
    rows = []
    for col in meta.columns:
        s = meta[col].reset_index(drop=True)
        valid = s.notna().to_numpy()
        nv = int(valid.sum())
        if nv < 3:
            continue
        m = int(round(nv * bin_size))
        Dv = D[valid]
        order = np.argsort(Dv, axis=0)
        cont = col not in discrete and pd.api.types.is_numeric_dtype(s) and s.nunique(dropna=True) > 8
        if cont:
            v = s.to_numpy(dtype=float)[valid]
            for j in range(k):
                first, rest = v[order[:m, j]], v[order[m:, j]]
                row = dict(archetype="A%d" % j, variable=col, level=None, family="continuous",
                           n=nv, n_bin=m, p=1.0, mean_diff=0.0, median_diff=0.0,
                           rho=np.nan, rho_p=np.nan)
                if np.ptp(v) > 0:
                    row["p"] = float(sps.mannwhitneyu(first, rest).pvalue)
                    row["mean_diff"] = float(first.mean() - rest.mean())
                    row["median_diff"] = float(np.median(first) - np.median(rest))
                    rho, rp = sps.spearmanr(Dv[:, j], v)
                    row["rho"], row["rho_p"] = float(rho), float(rp)
                rows.append(row)
        else:
            sv = s[valid].to_numpy()
            levels = pd.unique(sv)
            if len(levels) == 2:
                levels = [sorted(levels)[1]]
            for level in levels:
                hit = sv == level
                n1 = int(hit.sum())
                for j in range(k):
                    in_bin = int(hit[order[:m, j]].sum())
                    row = dict(archetype="A%d" % j, variable=col, level=level, family="discrete",
                               n=nv, n_bin=m, p=float(sps.hypergeom(nv, n1, m).sf(in_bin - 1)),
                               share_bin=in_bin / m if m else np.nan, share_all=n1 / nv,
                               rank_biserial=np.nan, rank_biserial_p=np.nan)
                    if 0 < n1 < nv:
                        u, up = sps.mannwhitneyu(Dv[hit, j], Dv[~hit, j])
                        row["rank_biserial"] = float(2 * u / (n1 * (nv - n1)) - 1)
                        row["rank_biserial_p"] = float(up)
                    rows.append(row)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["p_bh"] = np.nan
    for fam in ("continuous", "discrete"):
        sel = (out["family"] == fam).to_numpy()
        if sel.any():
            out.loc[sel, "p_bh"] = bh(out.loc[sel, "p"].to_numpy())
    out["significant"] = out["p_bh"] <= fdr
    if "rho_p" in out:
        sel = (out["family"] == "continuous").to_numpy()
        out["rho_p_bh"] = np.nan
        out.loc[sel, "rho_p_bh"] = bh(out.loc[sel, "rho_p"].to_numpy())
        out["rho_significant"] = out["rho_p_bh"] <= fdr
    return out


# --------------------------------------------------------------------------
# Smooth curves against distance rank, with a slope test
# --------------------------------------------------------------------------

def _curve_operator(u: np.ndarray, grid: np.ndarray, bandwidth: float, exact_max: int = 20000,
                    n_bins: int = 200) -> tuple[np.ndarray, np.ndarray, bool]:
    """Linear operators (grid x rows) of a local-linear Gaussian-kernel fit of y on u.

    `Lval @ y` is the fitted value and `Lslope @ y` the fitted slope at every grid point, so
    anything linear in the curve is one product with y. With more than `exact_max` rows the
    fit is made on the means of `n_bins` equal-count bins of u (weighted by their counts)
    and the operators are spread back over the rows; the third output says which was used.
    Rows are in the order of `u`, which is assumed to be a rank quantile (equal-count bins
    are then runs of consecutive ranks).
    """
    n = len(u)
    binned = n > exact_max
    if binned:
        pos = np.argsort(np.argsort(u, kind="stable"), kind="stable")
        b = (pos * n_bins) // n
        cnt = np.bincount(b, minlength=n_bins).astype(float)
        x = np.bincount(b, weights=u, minlength=n_bins) / cnt
        mass = cnt
    else:
        x, mass = np.asarray(u, dtype=float), np.ones(n)
    d = x[None, :] - grid[:, None]
    w = mass[None, :] * np.exp(-0.5 * (d / bandwidth) ** 2)
    s0, s1, s2 = w.sum(1), (w * d).sum(1), (w * d * d).sum(1)
    det = (s0 * s2 - s1 ** 2)[:, None]
    Lval = w * (s2[:, None] - s1[:, None] * d) / det
    Lslope = w * (s0[:, None] * d - s1[:, None]) / det
    if binned:                                   # bin mean = row values summed / count
        Lval, Lslope = Lval[:, b] / cnt[b], Lslope[:, b] / cnt[b]
    return Lval, Lslope, binned


def curve_enrichment(D: np.ndarray, meta: pd.DataFrame, groups: np.ndarray | None = None,
                     bandwidth: float = 0.3, n_grid: int = 41, near: float = 0.3,
                     n_perm: int = 1000, fdr: float = 0.1, seed: int = 0,
                     progress: bool = True) -> tuple[pd.DataFrame, dict]:
    """A smooth curve of each held-out variable against distance from each archetype, with a slope test.

    A variable enriched at an archetype has its highest (or lowest) value AT the archetype and
    moves towards the cohort value monotonically with distance. Fixed bins (`bin_enrichment`)
    test that coarsely and depend on the bin edges; here the curve is a local-linear
    Gaussian-kernel regression of the value on u, the distance RANK quantile from the
    archetype (0 = nearest row, 1 = furthest, taken among the rows with the variable
    measured), evaluated on `n_grid` points. u makes curves comparable between archetypes
    and variables; `bandwidth` is in u units. With more than 20,000 rows the fit is made on
    the means of 200 equal-count bins instead (`binned` is True in the table).

    `D` is the rows x k matrix from `distances`; `meta` holds the variables on the same rows
    (any index). A column is continuous, and used as it is, when it is numeric with more than
    8 values; otherwise it is discrete and every level gets a 0/1 indicator (a two-level
    column only its higher level), as in `bin_enrichment`. Rows with the variable missing are
    dropped for that variable; a variable with fewer than 20 rows is skipped, and so is an
    indicator that is constant.

    Per (variable or level, archetype): `value_near` and `value_far`, the fitted value at u = 0
    and u = 1; `effect`, `value_near` minus the variable's mean, in SDs of the variable (for an
    indicator, the share near the archetype minus the overall share); `near_slope`, the mean
    fitted slope over grid points with u <= `near`; `monotone_share`, the share of grid points
    whose slope has the sign of `near_slope`; `extreme_at_archetype`, whether the curve's
    maximum (when `near_slope` < 0) or minimum (when > 0) lies at u <= 0.05.

    `p` is a permutation p of |near_slope|, two-sided: the variable is shuffled across rows
    `n_perm` times (the ranks stay put) and p = (count + 1) / (n_perm + 1). near_slope is linear
    in the values, so it is one product per archetype with a precomputed row of weights, applied
    to all shuffled copies at once. With `groups` (one participant label per row) whole
    participants are moved (`_util.block_permutation`), so a value held constant within a
    participant keeps that structure under the null. A constant variable gets p = 1.

    `p_bh` is Benjamini-Hochberg adjusted within each family (continuous, discrete) across all
    archetypes, the family `bin_enrichment` uses, so the two `p_bh` are comparable;
    `significant` is p_bh <= `fdr`. `enriched` = significant, near_slope < 0 and
    extreme_at_archetype (the value falls with distance from the highest point, which is the
    archetype); `depleted` is the mirror image. A significant slope with the extreme further
    out (a bump at mid distance) is neither.

    Returns (table, curves). `curves` holds `grid` (u values), `value` and `slope` (each a dict
    from (variable, level, archetype) to an array over the grid; level is None for a continuous
    variable) and `binned`.

    The near-slope test has less power than `bin_enrichment` and `enrichment`'s Spearman on a
    monotone effect: it tests the shape at the archetype, not the trend over the whole range.
    """
    D = np.asarray(D, dtype=float)
    n, k = D.shape
    if len(meta) != n:
        raise ValueError("meta has %d rows, D has %d" % (len(meta), n))
    if not np.isfinite(D).all():
        raise ValueError("D holds NaN or infinite distances")
    rng = np.random.default_rng(seed)
    grid = np.linspace(0.0, 1.0, int(n_grid))
    near_sel = grid <= near + 1e-12
    meta = meta.reset_index(drop=True)
    g_all = None
    if groups is not None:                            # a row without an id counts as its own participant
        if len(groups) != n:
            raise ValueError("groups has %d labels for %d rows" % (len(groups), n))
        g_all = pd.factorize(pd.Series(np.asarray(groups)), use_na_sentinel=True)[0]
        g_all = np.where(g_all < 0, g_all.max() + 1 + np.arange(n), g_all)
    clustered = g_all is not None and bool(pd.Series(g_all).duplicated().any())

    # variables sharing the same measured rows share the kernel weights and the shuffles
    batches: dict = {}
    for col in meta.columns:
        s = meta[col]
        valid = s.notna().to_numpy()
        nv = int(valid.sum())
        if nv < 20:
            continue
        entries = batches.setdefault(valid.tobytes(), (valid, []))[1]
        if pd.api.types.is_numeric_dtype(s) and s.nunique(dropna=True) > 8:
            entries.append((col, None, "continuous", s.to_numpy(dtype=float)[valid]))
        else:
            sv = s[valid].to_numpy()
            levels = pd.unique(sv)
            if len(levels) == 2:
                levels = [sorted(levels)[1]]
            for level in levels:
                hit = (sv == level).astype(float)
                if 0 < hit.sum() < nv:
                    entries.append((col, level, "discrete", hit))

    rows, vals, slopes, binned_any = [], {}, {}, False
    for valid, entries in batches.values():
        if not entries:
            continue
        nv = int(valid.sum())
        Y = np.column_stack([e[3] for e in entries])
        m = Y.shape[1]
        Dv = D[valid]
        Lv, Ls, C = [], [], np.empty((k, nv))
        for j in range(k):
            pos = np.empty(nv, dtype=int)
            pos[np.argsort(Dv[:, j], kind="stable")] = np.arange(nv)
            lv, ls, binned = _curve_operator(pos / max(nv - 1, 1), grid, bandwidth)
            Lv.append(lv)
            Ls.append(ls)
            C[j] = ls[near_sel].mean(axis=0)
        binned_any = binned_any or binned
        obs = C @ Y                                                       # k x m
        tol = 1e-9 * np.maximum(np.abs(obs), 1e-12)
        members = group_members(g_all[valid], nv) if clustered else None
        count = np.zeros((k, m))
        chunk = max(1, int(1e7 // (nv * m)))
        starts = range(0, int(n_perm), chunk)
        for s0 in bar(starts, desc="curve enrichment", progress=progress):
            c = min(chunk, int(n_perm) - s0)
            if members is None:
                P = np.argsort(rng.random((nv, c)), axis=0)
            else:
                P = np.column_stack([block_permutation(rng, members) for _ in range(c)])
            null = (C @ Y[P].reshape(nv, c * m)).reshape(k, c, m)
            count += (np.abs(null) >= (np.abs(obs) - tol)[:, None, :]).sum(axis=1)
        p = (count + 1) / (int(n_perm) + 1)
        for i, (col, level, family, y) in enumerate(entries):
            mu = float(y.mean())
            sd = (float(y.std()) or 1.0) if family == "continuous" else 1.0
            const = np.ptp(y) == 0
            for j in range(k):
                value, slope = Lv[j] @ y, Ls[j] @ y
                ns = 0.0 if const else float(obs[j, i])
                sign = np.sign(ns)
                falling = ns < 0
                top = grid[int(np.argmax(value) if falling else np.argmin(value))]
                rows.append(dict(
                    archetype="A%d" % j, variable=col, level=level, family=family, n=nv,
                    near_slope=ns, value_near=float(value[0]), value_far=float(value[-1]),
                    cohort_value=mu, effect=(float(value[0]) - mu) / sd,
                    monotone_share=float(np.mean(np.sign(slope) == sign)) if sign else 0.0,
                    extreme_at_archetype=bool(ns != 0 and top <= 0.05 + 1e-9),
                    p=1.0 if const else float(p[j, i]), binned=binned))
                vals[(col, level, "A%d" % j)] = value
                slopes[(col, level, "A%d" % j)] = slope
    out = pd.DataFrame(rows)
    curves = dict(grid=grid, value=vals, slope=slopes, binned=binned_any)
    if out.empty:
        return out, curves
    out["p_bh"] = np.nan
    for fam, idx in out.groupby("family").groups.items():
        out.loc[idx, "p_bh"] = bh(out.loc[idx, "p"].to_numpy())
    out["significant"] = out["p_bh"] <= fdr
    out["enriched"] = out["significant"] & (out["near_slope"] < 0) & out["extreme_at_archetype"]
    out["depleted"] = out["significant"] & (out["near_slope"] > 0) & out["extreme_at_archetype"]
    return out, curves
