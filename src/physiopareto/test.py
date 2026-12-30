"""Is the polytope real? The t-ratio permutation test.

    t_ratio             volume of the archetype polytope over the volume of the data's hull
    t_ratio_test        observed t-ratio against column-shuffled nulls, over row-subsample draws
                        (participants kept whole with `groups=`); `statistic=` swaps in the
                        variance explained, which needs no hull; `subsample="geometry"` picks
                        the rows by farthest-point selection
    farthest_point_sample
                        n rows spread over the cloud by greedy k-center selection
    summarize_significance
                        the sentence the per-draw table licenses
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from physiopareto._util import N_JOBS, block_permutation, group_members, group_subsample, run_parallel
from physiopareto.prepare import fit_space
from physiopareto.solver import completed, fit_once

# --------------------------------------------------------------------------
# Significance: permutation t-ratio
# --------------------------------------------------------------------------

def _affine_coords(P: np.ndarray, Z: np.ndarray) -> np.ndarray:
    basis = (Z[1:] - Z[0]).T
    return (P - Z[0]) @ np.linalg.pinv(basis).T


def t_ratio(X: np.ndarray, Z: np.ndarray) -> float:
    """Volume of the archetype polytope over the volume of the data's convex hull.

    With k < d + 1 both are measured inside the (k-1)-dimensional affine
    subspace the archetypes span, which is also what keeps the hull cheap.
    X must be complete; `t_ratio_test` fills the gaps of a table with NaN first.
    """
    from scipy.spatial import ConvexHull, QhullError

    k, d = Z.shape
    if d == 1:          # qhull has no 1-D hull; both volumes are lengths
        span = float(np.ptp(X))
        return float(np.ptp(Z)) / span if span > 0 else float("nan")
    try:
        if k < d + 1:
            PX, PZ = _affine_coords(X, Z), _affine_coords(Z, Z)
            if k == 2:
                return float(abs(PZ[1, 0] - PZ[0, 0]) / (PX[:, 0].max() - PX[:, 0].min()))
            return float(ConvexHull(PZ).volume / ConvexHull(PX).volume)
        return float(ConvexHull(Z).volume / ConvexHull(X).volume)
    except (QhullError, ValueError):
        return float("nan")


def _space_from_features(Xz, space_cfg):
    if space_cfg is None:
        return Xz
    if "pursuit" in space_cfg:      # the plane is searched again on this copy of the data
        from physiopareto.pursue import pursue_space

        return pursue_space(Xz, **space_cfg["pursuit"])[0]
    Xfit, _ = fit_space(Xz, "pca", space_cfg["n_components"], space_cfg["drop_pcs"])
    return Xfit


def _fit_for_test(Xfit, k, seed, delta, n_restarts, method, with_weights, min_rows=1):
    """(Z, A or None, rss) of the best of `n_restarts` fits: lowest RSS for PCHA, lowest SISAL
    objective for SISAL. SISAL gives no RSS here (nan): weights for every row would cost more
    than the fit, and the t-ratio does not need them."""
    if method == "sisal":
        from physiopareto._sisal import sisal_once
        runs = []
        for r in range(int(n_restarts)):
            try:
                runs.append(sisal_once(Xfit, k, seed + r))
            except (ValueError, np.linalg.LinAlgError):    # a degenerate copy: t-ratio nan
                pass
        Z = min(runs, key=lambda r: r[2])[0] if runs else np.full((k, Xfit.shape[1]), np.nan)
        return Z, None, float("nan")
    return min((fit_once(Xfit, k, seed + r, None, with_weights=with_weights, delta=delta,
                         min_rows=min_rows)
                for r in range(int(n_restarts))), key=lambda f: f[2])


def _fit_dims(d, k, space_cfg, null):
    """Number of dimensions the test's fits run in, for a table of d features."""
    if space_cfg is not None and "pursuit" in space_cfg:
        return int(space_cfg["pursuit"].get("k", k)) - 1
    if space_cfg is None:
        return min(k - 1, d) if null == "pc" else d
    kept = min(int(space_cfg["n_components"] or d), d)
    return len(set(range(kept)) - set(space_cfg["drop_pcs"]))


def _shuffle_columns(X, rng, members=None):
    """Each column permuted on its own; with NaN, the measured values of a column move among
    the rows that have that column, so the pattern of gaps is kept. With `members` a column
    is shuffled by moving whole participants (`_util.block_permutation`)."""
    if members is not None:
        return np.column_stack([X[block_permutation(rng, members), j] for j in range(X.shape[1])])
    if np.isfinite(X).all():
        return np.column_stack([rng.permutation(X[:, j]) for j in range(X.shape[1])])
    Xp = X.copy()
    for j in range(X.shape[1]):
        have = np.flatnonzero(np.isfinite(X[:, j]))
        Xp[have, j] = X[rng.permutation(have), j]
    return Xp


def _total_ss(X):
    """Total sum of squares of X about its column means, over the measured entries."""
    return float(np.nansum((X - np.nanmean(X, axis=0)) ** 2))


def _perm_task(Xz, k, seed, space_cfg, observed, delta=0.0, n_restarts=1, method="pcha", members=None,
               hull=True):
    """(t-ratio, RSS, total SS) of one fit: the observed data, or a column-shuffled copy.

    With null="features" (`t_ratio_test`'s default) Xz is the feature matrix: in PCA space
    the shuffle happens on the FEATURES and the PCA is recomputed for every copy, so the
    null is 'no joint structure among the features'. With null="pc" Xz arrives as the PC
    scores, computed once, and `space_cfg` is None: the columns shuffled are the scores
    (ParTI-py, and Matlab ParTI for k >= 3). The PCs are uncorrelated by construction, so
    shuffling their scores keeps the variance ordering of the real data and tests a
    narrower null; it is cheaper, since no PCA is redone. The feature shuffle is the
    better test.

    The observed data and every shuffled copy go through the SAME fit (same solver,
    restarts, iteration cap, tolerance and delta). Fitting the observed data harder than
    the nulls would hand it a larger polytope, a larger t-ratio and a p-value that is too
    small.

    With NaN in Xz every shuffled copy keeps the observed pattern of gaps. In feature space
    the hull is then taken of the rows with their gaps filled by the fit
    (`solver.completed`), for the observed data and for every shuffled copy alike.

    With `members` (row indices of each participant) a column is shuffled by moving whole
    participants (`_util.block_permutation`): each person's visits stay together and only
    trade places with another person's visits on that feature. Gaps then move with the values
    they sit among, so the pattern of gaps of a shuffled copy is not the observed one.

    The total SS is that of the matrix the fit ran on (the features, or the PC scores of this
    copy), about its column means over the measured entries, so 1 - RSS / SS is the variance
    the k archetypes explain of the copy's own total. In feature space a shuffle leaves the
    column variances alone and the total is the same for every copy; in PCA space it is
    recomputed with the PCA. With `hull` False the t-ratio is not computed (NaN).
    """
    Xp = Xz if observed else _shuffle_columns(Xz, np.random.default_rng(seed), members)
    Xfit = _space_from_features(Xp, space_cfg)
    gaps = not np.isfinite(Xfit).all()          # feature space with NaN; PCA scores are complete
    tss = _total_ss(Xfit)
    min_rows = space_cfg["pursuit"]["min_rows"] if space_cfg and "pursuit" in space_cfg else 1
    Z, A, rss = _fit_for_test(Xfit, k, seed, delta, n_restarts, method, gaps, min_rows)
    if not hull:
        return float("nan"), rss, tss
    if gaps:
        Xfit = completed(Xfit, A, Z)
    return t_ratio(Xfit, Z), rss, tss


def farthest_point_sample(X: np.ndarray, m: int, rng: np.random.Generator) -> np.ndarray:
    """Indices of `m` distinct rows of X by greedy farthest-point (k-center) selection.

    The first row is random; each next row is the one farthest from all rows chosen so far
    (a running minimum-distance array, O(n m) in all). Returned in the order chosen. The
    sample keeps the sparse extreme rows that a random one tends to lose, and over-represents
    the tails. X must be complete.
    """
    X = np.asarray(X, dtype=float)
    n = len(X)
    if not np.isfinite(X).all():
        raise ValueError("farthest_point_sample needs a complete matrix")
    m = min(int(m), n)
    idx = np.empty(m, dtype=int)
    idx[0] = rng.integers(n)
    mind = ((X - X[idx[0]]) ** 2).sum(axis=1)
    mind[idx[0]] = -1.0                     # chosen rows are never picked again
    for i in range(1, m):
        j = int(np.argmax(mind))
        idx[i] = j
        mind = np.minimum(mind, ((X - X[j]) ** 2).sum(axis=1))
        mind[j] = -1.0
    return idx


def t_ratio_test(Xz: np.ndarray, k: int, space_cfg: dict | None = None,
                 n_subsample: int = 1000, n_iter: int = 1000, n_draws: int = 3,
                 seed: int = 0, n_jobs: int = N_JOBS, delta: float = 0.0,
                 n_restarts: int = 1, groups=None, method: str = "pcha", null: str = "features",
                 progress: bool = True, statistic: str = "t_ratio",
                 subsample: str = "random") -> tuple[pd.DataFrame, dict]:
    """Is the polytope a property of the data, or what any cloud this shape returns?

    Each draw takes a random row subsample (the t-ratio is a ratio of two volumes
    from the same point set, so ~1,000 rows estimate it about as well as all of
    them), fits the archetypes there, and compares the observed t-ratio with
    `n_iter` column-shuffled nulls. Returns (per-draw table, null distributions).

    `method` is the solver, "pcha" or "sisal" (`solver.fit_archetypes`); the observed data
    and the nulls use the same one. `null` is what gets shuffled: "features" (default) or
    "pc", the PC scores of each draw, computed once, as ParTI-py does (see `_perm_task`).
    With null="pc" the fit runs on the first `space_cfg["n_components"]` PCs, k - 1 when
    `space_cfg` is None. The default of 1000 permutations per draw is ParTI-py's.

    The statistic is closeness to 1, |1 - t|, which gives the right direction for both
    solvers: a PCHA polytope (delta = 0) lies inside the hull, t <= 1, and closer to 1 is
    'larger t'; a SISAL simplex wraps the cloud, t >= 1, and closer to 1 is 'smaller t'
    (ParTI-py flips its comparison by solver to the same effect). With delta > 0 a PCHA
    polytope can overshoot the hull and t > 1 is not better.
    p is (b + 1) / (n_iter + 1) with b the number of nulls at least as close to 1
    as the observed t-ratio, so its floor is 1 / (n_iter + 1). Observed and null
    data are fitted identically (`n_restarts`, `delta`). When the cohort is
    smaller than `n_subsample` nothing is subsampled: the draws differ only in
    their permutation seed and pooled they are one full-data test.

    The space the fit runs in needs at least 2 dimensions, or the test raises: in one (k = 2
    with null="pc" and no `space_cfg`, or a single PC) every cloud fills its own hull.

    Xz may hold NaN (see `_perm_task`). A filled entry lies inside the polytope, so
    the t-ratio of a table with gaps is closer to 1 than the complete table's and
    is not comparable with it; the p-value is, because the nulls are filled the
    same way.

    `groups` (one label per row, e.g. a participant id) is for repeated visits. A draw then
    takes whole participants until it has `n_subsample` rows, and the nulls shuffle whole
    participants within each column, so a person's visits stay together in every null copy.
    Shuffled row by row, the visits of one person scatter, so the nulls have more independent
    points than the observed cloud. On clouds with no corners (120 people x 5 near-identical
    visits) a single draw then has p <= 0.05 in 13% of draws, against 7% with participants
    shuffled; `summarize_significance` combines the draws conservatively enough that both stay
    below 5% (3% and 0%). Shuffling participants costs power: 0.65 against 0.75 on a 3-corner
    simplex (`checks/check_repeated.py --full ttest`).

    `space_cfg = dict(pursuit=dict(k=, lam=, n_pcs=, n_starts=, ...))` (arguments of
    `pursue.pursue_space`) tests a pursued plane: the plane is searched again on the
    observed subsample and on every shuffled copy, with the same freedom (`n_pcs`, taken
    from the whole table when not given). This is the only valid t-ratio p for a
    plane that was chosen to look like a polytope; passing the pursued coordinates as Xz
    shuffles them after the choice and rejects far too often. The corners of the test's
    own fit mix the same minimum number of rows as the pursuit's (`min_rows`)
    (`checks/check_pursue.py --full`). No NaN on this path, and only with
    method="pcha" and null="features".

    `statistic` is "t_ratio" (default), "varexpl" or "both". "varexpl" is the variance the k
    archetypes explain, 1 - RSS / TSS, of the data against the same quantity of the shuffled
    copies; p = (copies explaining at least as much + 1) / (n_iter + 1). It needs no convex
    hull, so it works in feature space with many features, where qhull cannot (about 8
    dimensions is its limit) and the t-ratio is NaN; "varexpl" skips the hull altogether.
    The total SS is that of the matrix each fit ran on, about its column means: in feature
    space it is the same for every copy, so the p equals `rss_p`; in PCA space the PCA is redone
    per copy and each copy is compared as a share of its own total in that space. With "varexpl"
    or "both" the table gains `varexpl`, `varexpl_null_median`, `varexpl_p` and
    `varexpl_n_iter`, and `nulls[d]` gains `varexpl_obs` and `varexpl_null`; with "varexpl" the
    t-ratio columns are NaN. SISAL gives no RSS, so with it these are NaN and "varexpl" raises.
    What the statistic tests is "more low-dimensional structure than the same columns shuffled
    independently", not "a polytope": a cloud whose columns are correlated but has no corners
    (a correlated Gaussian) loses its correlation when shuffled, becomes rounder, and is
    explained less well. With null="pc" the PC scores are shuffled, and a correlated cloud
    that has no corners is no longer told from its own shuffle; `checks/check_null.py --full`
    measures both.

    `subsample` is "random" (default) or "geometry". "geometry" picks each draw's rows by
    farthest-point selection in the space the fit runs in (`farthest_point_sample`): the
    features, or the PCA scores of the whole table with `space_cfg` (or k - 1 components with
    null="pc" and no `space_cfg`); a table with NaN is therefore accepted only in PCA space,
    where the rows with gaps have expected scores; in feature space it raises. `groups` with
    "geometry" raises, and so does a pursued plane. EXPERIMENTAL. A farthest-point sample spreads over the support, so it keeps
    the extreme rows but flattens the density (its marginals have lower kurtosis than the table's),
    for the fit and for the shuffled copies. Measured on tables of 10,000 rows, d = 4, k = 3
    (`checks/check_null.py --full geometry`): on a 3-corner simplex the t-ratio varies several
    times less across draws and the fitted corners sit closer to those fitted on all rows, and
    power is higher at the same `n_subsample`; but on Gaussian clouds with no corners the
    rejection rate at 0.05 was higher than with random rows at one of the two sizes, so the
    calibration is not established. Do not read a small p from it without a random-subsample run.
    """
    from joblib import delayed

    if method not in ("pcha", "sisal"):
        raise ValueError("method must be 'pcha' or 'sisal', not %r" % (method,))
    if null not in ("features", "pc"):
        raise ValueError("null must be 'features' or 'pc', not %r" % (null,))
    if method == "sisal" and delta:
        raise ValueError("delta applies to method='pcha' only")
    if statistic not in ("t_ratio", "varexpl", "both"):
        raise ValueError("statistic must be 't_ratio', 'varexpl' or 'both', not %r" % (statistic,))
    if subsample not in ("random", "geometry"):
        raise ValueError("subsample must be 'random' or 'geometry', not %r" % (subsample,))
    if statistic == "varexpl" and method == "sisal":
        raise ValueError("SISAL gives no RSS, so statistic='varexpl' needs method='pcha'")
    if subsample == "geometry" and groups is not None:
        raise ValueError("subsample='geometry' is not defined with groups")
    if subsample == "geometry" and space_cfg is not None and "pursuit" in space_cfg:
        raise ValueError("subsample='geometry' is not defined for a pursued plane")
    Xz = np.ascontiguousarray(Xz)
    if method == "sisal" and null == "features" and space_cfg is None and not np.isfinite(Xz).all():
        raise ValueError("SISAL needs complete rows: with missing values use method='pcha', "
                         "a space_cfg in PCA space, or null='pc'")
    if space_cfg is not None and "pursuit" in space_cfg:
        if method != "pcha" or null != "features":
            raise ValueError("a pursued plane is tested with method='pcha' and null='features'")
        from physiopareto.pursue import _resolve_n_pcs, resolve_min_rows

        cfg = dict(space_cfg["pursuit"])
        cfg.setdefault("k", k)
        cfg["n_pcs"] = _resolve_n_pcs(Xz - Xz.mean(axis=0), int(cfg["k"]) - 1, cfg.get("n_pcs"))
        cfg["min_rows"] = resolve_min_rows(min(int(n_subsample), len(Xz)), cfg.get("min_rows"))
        space_cfg = dict(pursuit=cfg)
    if _fit_dims(Xz.shape[1], k, space_cfg, null) < 2:
        raise ValueError("the test needs a fit space of at least 2 dimensions: on a line every cloud "
                         "fills its own segment and the t-ratio is 1 whatever the data. With k = 2 fit "
                         "in the features, or keep 2 or more PCs")
    n = len(Xz)
    members_all = group_members(groups, n)
    m = min(int(n_subsample), n)
    subsampled = m < n
    tasks, subs, mems = [], [], []
    stride = max(7919, int(n_iter) + 1)      # seeds between draws: no shuffle is used twice
    Xsel = None
    if subsample == "geometry" and subsampled:
        cfg = space_cfg or ({"n_components": k - 1, "drop_pcs": ()} if null == "pc" else None)
        Xsel = Xz if cfg is None else fit_space(Xz, "pca", cfg["n_components"], cfg["drop_pcs"])[0]
        if not np.isfinite(Xsel).all():
            raise ValueError("subsample='geometry' needs complete rows: with missing values use "
                             "a space_cfg in PCA space")
    for d in range(n_draws):
        rng = np.random.default_rng(seed + d)
        if not subsampled:
            idx = np.arange(n)
        elif Xsel is not None:
            idx = np.sort(farthest_point_sample(Xsel, m, rng))
        elif members_all is None:
            idx = np.sort(rng.choice(n, m, replace=False))
        else:
            idx = group_subsample(rng, members_all, m)
        sub = np.ascontiguousarray(Xz[idx])
        if null == "pc":        # the scores are computed once per draw and shuffled as they are
            cfg = space_cfg or {"n_components": k - 1, "drop_pcs": ()}
            sub = fit_space(sub, "pca", cfg["n_components"], cfg["drop_pcs"])[0]
        subs.append(sub)
        mems.append(None if members_all is None else group_members(np.asarray(groups)[idx], len(idx)))
        tasks.append((d, seed + stride * (d + 1), True))
        for i in range(n_iter):
            tasks.append((d, seed + stride * (d + 1) + 1 + i, False))
    cfg_task = None if null == "pc" else space_cfg
    hull = statistic != "varexpl"
    res = run_parallel((delayed(_perm_task)(subs[d], k, s, cfg_task, obs, delta, n_restarts, method,
                                            mems[d], hull)
                        for d, s, obs in tasks), len(tasks), n_jobs, "t-ratio test", progress)

    rows, nulls = [], {}
    for d in range(n_draws):
        mine = [r for (dd, _, _), r in zip(tasks, res) if dd == d]
        t_obs, rss_obs, tss_obs = mine[0]
        t_null = np.array([r[0] for r in mine[1:]], dtype=float)
        rss_null = np.array([r[1] for r in mine[1:]], dtype=float)
        tss_null = np.array([r[2] for r in mine[1:]], dtype=float)
        ok = np.isfinite(t_null) if hull else np.isfinite(rss_null)    # nulls the table counts
        rows.append(dict(
            draw=d, n_rows=len(subs[d]), n_iter=int(ok.sum()), subsampled=subsampled, t_ratio=t_obs,
            null_median=float(np.nanmedian(t_null)) if np.isfinite(t_null).any() else np.nan,
            # a failed observed hull must not read as 'no null beat it'
            t_ratio_p=float((np.sum(np.abs(1 - t_null[ok]) <= np.abs(1 - t_obs)) + 1) / (ok.sum() + 1))
            if np.isfinite(t_obs) else np.nan,
            rss_p=float((np.sum(rss_null <= rss_obs) + 1) / (len(rss_null) + 1))
            if np.isfinite(rss_obs) else np.nan,           # SISAL reports no RSS
            method=method, null=null))
        nulls[d] = dict(t_obs=t_obs, t_null=t_null)
        if statistic != "t_ratio":
            ve_obs = 1 - rss_obs / tss_obs
            ve_null = 1 - rss_null / tss_null
            good = np.isfinite(ve_null)
            rows[-1].update(
                varexpl=float(ve_obs),
                varexpl_null_median=float(np.median(ve_null[good])) if good.any() else np.nan,
                varexpl_p=float((np.sum(ve_null[good] >= ve_obs) + 1) / (good.sum() + 1))
                if np.isfinite(ve_obs) else np.nan,
                varexpl_n_iter=int(good.sum()))
            nulls[d].update(varexpl_obs=float(ve_obs), varexpl_null=ve_null)
    return pd.DataFrame(rows), nulls


def summarize_significance(table: pd.DataFrame, statistic: str = "t_ratio") -> dict:
    """The sentence the result licenses, with the pass that produced it named.

    `statistic` names the p-values combined: "t_ratio" (default) or "varexpl", the columns
    `varexpl_p` and `varexpl_n_iter` of a table made with `t_ratio_test(statistic="varexpl" |
    "both")`. The combination across draws is the same for both.

    A draw whose observed statistic could not be computed (p is NaN, e.g. a flat hull because
    one feature is a combination of the others) is left out with its permutations and counted in
    the label. When no draw is left, p is NaN and `supported` is False.
    """
    if statistic not in ("t_ratio", "varexpl"):
        raise ValueError("statistic must be 't_ratio' or 'varexpl', not %r" % (statistic,))
    pcol, ncol = ("t_ratio_p", "n_iter") if statistic == "t_ratio" else ("varexpl_p", "varexpl_n_iter")
    if pcol not in table:
        raise ValueError("the table has no %r: run t_ratio_test with statistic='varexpl' or 'both'" % pcol)
    n_all = len(table)
    table = table[np.isfinite(table[pcol].to_numpy(dtype=float))]
    if not len(table):
        return dict(p=np.nan, p_min=np.nan, p_max=np.nan, resolution=np.nan, supported=False,
                    label="no result: the observed statistic could not be computed in any of %d draws" % n_all)
    p = table[pcol].to_numpy(dtype=float)
    n_iter = int(table[ncol].min())
    if bool(table["subsampled"].iloc[0]):
        # The draws share rows, so their p-values are dependent and their median is not a
        # p-value. (n / j) times the j-th smallest is one under any dependence (Rueger 1978);
        # with j the middle draw this is the median times at most 2.
        ps = np.sort(p)
        n_p = len(ps)
        j = int(np.ceil(n_p / 2))
        factor = n_p / j
        p_report = float(min(1.0, factor * ps[j - 1]))
        resolution = factor / (n_iter + 1)
        label = "survey: %d draws of %d rows x %d permutations, p = %.3g x the middle draw's" % (
            len(table), int(table["n_rows"].iloc[0]), n_iter, factor)
    else:
        # every draw is the full dataset: pool the permutations into one test
        total = int(table[ncol].sum())
        b = int(np.round(((table[pcol] * (table[ncol] + 1)) - 1).sum()))
        p_report, resolution = (b + 1) / (total + 1), 1 / (total + 1)
        label = "full data: all %d rows, %d pooled permutations" % (
            int(table["n_rows"].iloc[0]), total)
    if statistic == "varexpl":
        label += " (variance explained)"
    if len(table) < n_all:
        label += "; %d of %d draws left out, statistic not computable" % (n_all - len(table), n_all)
    return dict(p=p_report, p_min=float(p.min()), p_max=float(p.max()), label=label,
                resolution=resolution, supported=bool(p_report < 0.05))
