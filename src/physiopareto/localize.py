"""Are the archetype positions localized? Resampled fits against a Gaussian-copula null.

    copula_null             a table with the data's marginals and rank correlations, nothing more
    resampled_archetypes    archetypes of bootstrap resamples, each in its own first k - 1 PCs
    angular_concentration   1 - entropy of the archetype directions (0 = ring, higher = peaks)
    threefold               |mean exp(3 i theta)|, for k = 3 (0 = ring, 1 = three peaks 120 deg apart)
    localization_test       the data's statistic against copula draws put through the same steps

The question is whether the archetypes keep landing in the same few directions across
resamples MORE than the marginals and correlations alone make them. A fixed table localizes
under any null (the same extreme rows return in every resample), and a column-shuffled null
has no stable axes, so it mostly tests whether correlations exist. The copula null keeps
both and removes only joint structure beyond correlations.

Localization is not the whole claim: a simplex also fills its polytope. That is the t-ratio
in the same space, `test.t_ratio_test(Xz, k, space_cfg=dict(n_components=k - 1, drop_pcs=()))`.

Repeated visits: with `groups` (a participant id per row) resamples draw whole participants
and the copula copy keeps the person structure. On person-visit tables without corners and
with strong within-person correlation, resampling rows singly rejects far above 0.05; with
`groups` it does not (rates: `checks/check_localize.py --full`).

Missing values: NaN is accepted. Each resample's PCA is pairwise-complete and a row with gaps
sits nearer the centre of the PC plane, as in `prepare.pca`; the copula copy keeps the gap
pattern, so gaps are assumed unrelated to the values. The test finds a simplex less often as
the share of gaps grows (rates: `checks/check_localize.py --full`); compare a statistic only
with copies of the same table.

Limits: k = 3 (PC1-2) and k = 4 (PC1-3) only; a row or column with no measured value is
refused. With `hull_only` the result rests on a handful of extreme rows: report it with and
without the outlier filter.
"""

from __future__ import annotations

import itertools
import warnings

import numpy as np

from physiopareto._util import N_JOBS, bar, group_members, resample_index, run_parallel
from physiopareto.prepare import pca
from physiopareto.solver import fit_once

N_ANGLE_BINS = 36       # 2-D: 10 degree bins
N_SPHERE_BINS = 60      # 3-D: near-uniform directions on the sphere
STATISTICS = ("entropy", "threefold")


def _normal_scores(X: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Normal scores of each column from the ranks among its measured values (NaN elsewhere)."""
    from scipy.stats import norm, rankdata

    S = np.full(X.shape, np.nan)
    for j in range(X.shape[1]):
        m = M[:, j]
        S[m, j] = norm.ppf((rankdata(X[m, j]) - 0.5) / m.sum())
    return S


def _pairwise_corr(S: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Correlation of the columns of S, each pair over the rows that have both."""
    S0, Mf = np.where(M, S, 0.0), M.astype(float)
    n = Mf.T @ Mf                                   # rows with both i and j
    sx = S0.T @ Mf                                  # [i, j]: sum of S_i over rows with j
    sxx = (S0 ** 2).T @ Mf
    n = np.maximum(n, 1)
    cov = (S0.T @ S0) / n - sx * sx.T / n ** 2
    var = sxx / n - (sx / n) ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        R = cov / np.sqrt(var * var.T)
    R = np.where(np.isfinite(R), np.clip(R, -1, 1), 0.0)
    np.fill_diagonal(R, 1.0)
    return R


def copula_null(X: np.ndarray, rng: np.random.Generator, groups=None) -> np.ndarray:
    """A Gaussian-copula copy of X: same values in every column, same rank correlations.

    Normal scores of each column give a correlation matrix R. Rows are drawn from N(0, R)
    and each column of the draw is replaced by the data's own sorted values in the drawn
    rank order. Skew, bounds and outliers of every column are kept exactly; structure
    beyond pairwise correlation is not.

    X may hold NaN. The normal scores then come from the ranks among the measured values
    of each column, R from pairwise-complete scores, and the copy has NaN exactly where X
    has: column j's sorted measured values go to the rows that have column j, in the drawn
    rank order among those rows. Gaps are copied as they are, so missingness stays
    independent of the values.

    With `groups` (one label per row, e.g. a participant id) the copy keeps the row order
    and the labels, and a person's rows stay close together as they do in X: the copula
    copy is made of the table of person means (`nanmean` of each column), and each person
    gets the visit deviations (visit minus person mean) of a person drawn at random among
    those with the same number of rows. Every column is then mapped back onto the data's
    own sorted values by rank, in the rows that have it, so values and gaps are the data's. Drawing the rows independently instead would give a copy
    with no person structure, which a resample of whole persons then treats differently
    from the data. With one row per person this is the plain copula copy.
    """
    from scipy.stats import norm, rankdata

    X = np.asarray(X, dtype=float)
    n, d = X.shape
    M = np.isfinite(X)
    if groups is not None:
        return _person_copula_null(X, group_members(groups, n), rng)
    if M.all():
        scores = norm.ppf((rankdata(X, axis=0) - 0.5) / n)
        R = np.atleast_2d(np.corrcoef(scores, rowvar=False))
    else:
        R = np.atleast_2d(_pairwise_corr(_normal_scores(X, M), M))
    evals, evecs = np.linalg.eigh(R)                    # R can be singular: no Cholesky
    G = rng.standard_normal((n, d)) @ (evecs * np.sqrt(np.clip(evals, 0, None))).T
    out = np.full_like(X, np.nan)
    for j in range(d):
        rows = np.flatnonzero(M[:, j])
        out[rows[np.argsort(G[rows, j])], j] = np.sort(X[rows, j])
    return out


def _check_table(X: np.ndarray, dim: int) -> None:
    """Raise when X cannot give `dim` PCs: too few features, or a row or column with no value."""
    M = np.isfinite(X)
    if X.shape[1] < dim:
        raise ValueError("k = %d needs at least %d features" % (dim + 1, dim))
    if not M.any(axis=0).all():
        raise ValueError("X has a column with no measured value")
    if not M.any(axis=1).all():
        raise ValueError("X has a row with no measured value; drop it first")


def _person_copula_null(X: np.ndarray, members: list, rng: np.random.Generator) -> np.ndarray:
    """`copula_null` with groups: copula copy of the person means plus borrowed deviations."""
    n, d = X.shape
    M = np.isfinite(X)
    mu = np.full((len(members), d), np.nan)
    dev = np.zeros_like(X)
    for g, m in enumerate(members):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")              # a person with no value in a column
            mu[g] = np.nanmean(X[m], axis=0)             # is NaN there
        dev[m] = np.where(M[m], X[m] - mu[g], 0.0)
    mu = copula_null(mu, rng)
    sizes = np.array([len(m) for m in members])
    out = np.zeros_like(X)
    for size in np.unique(sizes):
        idx = np.flatnonzero(sizes == size)
        for g, donor in zip(idx, idx[rng.integers(len(idx), size=len(idx))]):
            out[members[g]] = mu[g] + dev[members[donor]]
    for j in range(d):                                   # onto the data's own values, gaps as in X
        rows = np.flatnonzero(M[:, j])
        col = np.full(n, np.nan)
        col[rows[np.argsort(out[rows, j])]] = np.sort(X[rows, j])
        out[:, j] = col
    return out


def resampled_archetypes(X: np.ndarray, k: int, n_boot: int = 300, seed: int = 0,
                         hull_only: bool = True, delta: float = 0.0, progress: bool = True,
                         groups=None) -> dict:
    """Archetypes of `n_boot` bootstrap resamples of the rows, each in its own PCs.

    Every resample gets its own PCA; the first k - 1 PCs are kept and each PC's sign is
    set to agree with the PCA of all of X (sign of the loading dot product). `cos` is the
    absolute dot product, 1 when the resample's axis is the full table's axis.

    With `hull_only` the fit sees only the convex-hull vertices of the projected rows, and
    all resamples are fitted in one batch by `_hull_pcha`. The fit minimises the residual
    over the points it is given, so its archetypes are near but not equal to those of a
    fit on all rows. With `hull_only=False`, or delta > 0, each resample goes through
    `solver.fit_once` (one random start), which is much slower.

    `groups` (one label per row, e.g. a participant id) resamples whole groups: as many
    groups as there are, with replacement, each with all its rows, so a person's visits
    stay together (`_util.resample_index`, as `select.bootstrap_archetypes`). Without it
    every row is drawn on its own.

    X may hold NaN. Each resample's PCA is pairwise-complete and a row with gaps gets its
    expected scores given the features it has (`prepare.pca`), so the hull and the fit run
    on complete scores. Those rows sit nearer the centre than complete ones would.

    Returns Z (n_boot, k, k - 1), cos (n_boot, k - 1), n_hull (n_boot).
    """
    from scipy.spatial import ConvexHull, QhullError

    X = np.asarray(X, dtype=float)
    k, dim = int(k), int(k) - 1
    if k not in (3, 4):
        raise ValueError("localization is defined for k = 3 or 4, got k = %d" % k)
    _check_table(X, dim)
    ref = pca(X).components[:dim]
    rng = np.random.default_rng(int(seed))
    n = len(X)
    members = group_members(groups, n)
    Z = np.empty((int(n_boot), k, dim))
    cos = np.empty((int(n_boot), dim))
    n_hull = np.empty(int(n_boot), dtype=int)
    batch, hulls = [], []
    for b in bar(range(int(n_boot)), desc="resamples", progress=progress):
        res = pca(X[resample_index(rng, n, members)])
        dots = (res.components[:dim] * ref).sum(axis=1)
        cos[b] = np.abs(dots)
        P = res.scores[:, :dim] * np.where(dots < 0, -1.0, 1.0)
        pts = P
        if hull_only:
            try:
                hull = ConvexHull(P)
                pts = P[hull.vertices]      # k vertices at least; with exactly k they are the fit
                if delta == 0:
                    batch.append(b)
                    hulls.append((pts, P[hull.simplices], hull.equations))
            except (QhullError, ValueError):
                pass
        n_hull[b] = len(pts)
        if not batch or batch[-1] != b:
            Z[b] = fit_once(pts, k, int(seed) + 1 + b, None, with_weights=False, delta=delta)[0]
    if batch:
        Z[batch] = _hull_pcha(hulls, k)[0]
    return dict(Z=Z, cos=cos, n_hull=n_hull)


# --------------------------------------------------------------------------
# Batched fit on hull vertices
# --------------------------------------------------------------------------

def _projectors(V):
    """Affine maps giving, for every non-empty subset of a simplex's vertices, the weights
    of the nearest point of that subset's affine hull. V (..., s, d) -> L (..., n_sub, s, d),
    l0 (..., n_sub, s): weights = L @ p + l0, zero on vertices outside the subset."""
    s, d = V.shape[-2:]
    subsets = [c for r in range(1, s + 1) for c in itertools.combinations(range(s), r)]
    L = np.zeros(V.shape[:-2] + (len(subsets), s, d))
    l0 = np.zeros(V.shape[:-2] + (len(subsets), s))
    for n, sub in enumerate(subsets):
        i0, rest = sub[0], list(sub[1:])
        if not rest:
            l0[..., n, i0] = 1.0
            continue
        v0 = V[..., i0, :]
        E = V[..., rest, :] - v0[..., None, :]
        G = E @ np.swapaxes(E, -1, -2)
        ridge = 1e-12 * (np.trace(G, axis1=-2, axis2=-1)[..., None, None] + 1e-300)
        P = np.linalg.inv(G + ridge * np.eye(len(rest))) @ E          # (..., r, d)
        Pv0 = (P @ v0[..., None])[..., 0]
        L[..., n, rest, :] = P
        l0[..., n, rest] = -Pv0
        L[..., n, i0, :] = -P.sum(axis=-2)
        l0[..., n, i0] = 1.0 + Pv0.sum(axis=-1)
    return L, l0


def _nearest(lam, V, p):
    """Among candidate weights lam (..., n, s) on vertices V (..., s, d), the feasible one
    whose point is nearest to p (..., d). Returns weights (..., s) and points (..., d)."""
    pts = lam @ V
    dist = ((pts - p[..., None, :]) ** 2).sum(-1)
    dist = np.where((lam >= -1e-9).all(-1), dist, np.inf)
    best = dist.argmin(-1)
    return (np.take_along_axis(lam, best[..., None, None], -2)[..., 0, :],
            np.take_along_axis(pts, best[..., None, None], -2)[..., 0, :])


def _hull_pcha(hulls, k, max_iter=200, tol=1e-6):
    """Archetypes of many small point sets at once, each set the vertices of a convex hull.

    `hulls` is a list of (points (m, d), facets (F, d, d), equations (F, d + 1)) with
    d = k - 1; sets are padded to a common size. Same objective as `solver.fit_once` with
    delta = 0 (archetypes inside the hull, points as mixtures of archetypes), minimised by
    exact alternating updates instead of gradient steps: each point's weights are its
    projection onto the archetype simplex, and each archetype in turn moves to the nearest
    point of the hull to its unconstrained optimum. Both are closed forms over the faces
    of a simplex, so one numpy call serves every set. Starts from a farthest-point
    traversal (no random start); a set leaves the batch once its residual falls by less
    than `tol` of itself in one pass. Returns Z (n_sets, k, d) and rss (n_sets).
    """
    nb, d = len(hulls), hulls[0][0].shape[1]
    m = max(len(h[0]) for h in hulls); F = max(len(h[1]) for h in hulls)
    X = np.empty((nb, m, d)); W = np.zeros((nb, m, 1))
    Vf = np.empty((nb, F, d, d)); Eq = np.empty((nb, F, d + 1))
    for b, (p, f, e) in enumerate(hulls):
        X[b] = p[0]; X[b, :len(p)] = p; W[b, :len(p)] = 1.0
        Vf[b] = f[0]; Vf[b, :len(f)] = f
        Eq[b] = e[0]; Eq[b, :len(e)] = e
    Lf, l0f = _projectors(Vf)                             # (nb, F, n_sub, d, d)
    Vff = np.repeat(Vf[:, :, None], Lf.shape[2], axis=2).reshape(nb, -1, d, d)
    Lf = Lf.reshape(nb, -1, d, d); l0f = l0f.reshape(nb, -1, d)
    tol_in = 1e-9 * np.abs(X).max()

    def onto_hull(t, idx):
        """Nearest point of each hull idx[i] to t[i]; t itself when it is inside."""
        out = t.copy()
        inside = ((Eq[idx, :, :d] * t[:, None, :]).sum(-1) + Eq[idx, :, d] <= tol_in).all(1)
        if inside.all():
            return out
        o = idx[~inside]; to = t[~inside]
        lam = (Lf[o] @ to[:, None, :, None])[..., 0] + l0f[o]
        pts = (lam[:, :, None, :] @ Vff[o])[:, :, 0, :]
        dist = ((pts - to[:, None, :]) ** 2).sum(-1)
        dist = np.where((lam >= -1e-9).all(-1), dist, np.inf)
        out[~inside] = np.take_along_axis(pts, dist.argmin(1)[:, None, None], 1)[:, 0]
        return out

    rows = np.arange(nb)
    centre = (X * W).sum(1) / W.sum(1)
    dmin = ((X - centre[:, None]) ** 2).sum(2)
    Z = np.empty((nb, k, d))
    for j in range(k):
        nxt = dmin.argmax(1)
        Z[:, j] = X[rows, nxt]
        dj = ((X - Z[:, j][:, None]) ** 2).sum(2)
        dmin = dj if j == 0 else np.minimum(dmin, dj)
    rss = np.full(nb, np.inf)
    act = np.arange(nb)
    for it in range(max_iter):
        Xa, Wa, Za = X[act], W[act], Z[act]
        LZ, l0Z = _projectors(Za)
        lam = np.einsum("bnkd,bmd->bmnk", LZ, Xa) + l0Z[:, None]
        A, fitted = _nearest(lam, Za[:, None], Xa)
        A = np.clip(A, 0, None) * Wa
        new = (((Xa - fitted) ** 2) * Wa).sum((1, 2))
        going = np.isinf(rss[act]) | ((rss[act] - new) > tol * rss[act])
        rss[act] = new
        if not going.any():
            break
        act, Xa, A, Za = act[going], Xa[going], A[going], Za[going]
        for j in range(k):
            a = A[:, :, j:j + 1]
            s = (a ** 2).sum(1)
            R = Xa - A @ Za + a * Za[:, j][:, None]
            t = (a * R).sum(1) / np.maximum(s, 1e-300)
            Za[:, j] = np.where(s > 1e-12, onto_hull(t, act), Za[:, j])
        Z[act] = Za
    return Z, rss


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------

def _sphere_bins(n: int = N_SPHERE_BINS) -> np.ndarray:
    """n near-uniform unit vectors (Fibonacci lattice)."""
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    phi = np.pi * (1 + 5 ** 0.5) * i
    r = np.sqrt(1 - z ** 2)
    return np.column_stack([r * np.cos(phi), r * np.sin(phi), z])


def _directions(Z: np.ndarray) -> np.ndarray:
    V = np.asarray(Z, dtype=float).reshape(-1, np.shape(Z)[-1])
    norm = np.linalg.norm(V, axis=1)
    return V[norm > 0] / norm[norm > 0, None]


def angular_concentration(Z: np.ndarray) -> float:
    """1 - entropy / log(bins) of the archetype directions from the centre.

    Z is (..., 2) or (..., 3): every archetype of every resample is one direction, with no
    matching between resamples and no labels. 0 for directions spread evenly over the
    bins, 1 for all in one bin. The value depends on the number of directions (few
    directions leave bins empty), so compare only stacks of the same size.
    """
    U = _directions(Z)
    if U.shape[1] == 2:
        theta = np.arctan2(U[:, 1], U[:, 0])
        bins = np.floor((theta + np.pi) / (2 * np.pi) * N_ANGLE_BINS).astype(int) % N_ANGLE_BINS
        n_bins = N_ANGLE_BINS
    elif U.shape[1] == 3:
        bins = (U @ _sphere_bins().T).argmax(axis=1)
        n_bins = N_SPHERE_BINS
    else:
        raise ValueError("directions must be 2-D or 3-D")
    p = np.bincount(bins, minlength=n_bins) / len(bins)
    p = p[p > 0]
    return float(1 + (p * np.log(p)).sum() / np.log(n_bins))


def threefold(Z: np.ndarray) -> float:
    """|mean exp(3 i theta)| of the archetype directions in 2-D."""
    U = _directions(Z)
    if U.shape[1] != 2:
        raise ValueError("the 3-fold statistic is for k = 3 (2-D)")
    return float(np.abs(np.exp(3j * np.arctan2(U[:, 1], U[:, 0])).mean()))


def _dataset_task(Xz, k, n_boot, seed, index, hull_only, delta, groups=None):
    """Both statistics of one dataset: the data (index 0) or copula draw number `index`."""
    s = int(seed) + 7919 * int(index)
    X = Xz if index == 0 else copula_null(Xz, np.random.default_rng(s), groups)
    res = resampled_archetypes(X, k, n_boot, s + 1, hull_only, delta, progress=False, groups=groups)
    stats = dict(entropy=angular_concentration(res["Z"]),
                 threefold=threefold(res["Z"]) if int(k) == 3 else np.nan)
    return stats, float(np.median(res["cos"], axis=0).min()), float(np.median(res["n_hull"])), \
        res["Z"] if index == 0 else None


def localization_test(Xz: np.ndarray, k: int, n_boot: int = 300, n_null: int = 200,
                      statistic: str = "entropy", seed: int = 0, n_jobs: int = N_JOBS,
                      hull_only: bool = True, delta: float = 0.0, progress: bool = True,
                      groups=None) -> dict:
    """Do the archetypes land in the same directions more than a copula null's do?

    `Xz` is the prepared table (adjusted, z-scored; NaN allowed, see `resampled_archetypes`
    and `copula_null`). The data and each of `n_null` Gaussian-copula copies go through
    `resampled_archetypes` and the statistics unchanged; each copy's PCs are aligned to that
    copy's own full PCA. p = (copies with a statistic >= the data's + 1) / (n_null + 1),
    floor 1 / (n_null + 1).

    With `groups` (one label per row, e.g. a participant id) every resample draws whole
    groups and each copy is built with the same labels, so a person's rows stay together
    in the copy too (`copula_null` with groups).

    `statistic` is chosen before the run: "entropy" (`angular_concentration`) or, for
    k = 3, "threefold". Both are returned; `p_other` is the p of the one not chosen and
    is not corrected for having looked at two.

    Returns statistic, p, resolution, observed {name: value}, null {name: array},
    p_other {name: p}, cos (lowest median |cos| over the kept PCs: `data`, and the median
    over copies `null`), n_hull (median points per fit, data), Z (the data's archetypes,
    n_boot x k x (k - 1), for plotting).
    """
    from joblib import delayed

    if statistic not in STATISTICS:
        raise ValueError("statistic must be one of %s" % (STATISTICS,))
    if statistic == "threefold" and int(k) != 3:
        raise ValueError("the 3-fold statistic is for k = 3")
    Xz = np.ascontiguousarray(Xz, dtype=float)
    _check_table(Xz, int(k) - 1)
    if groups is not None:
        groups = np.asarray(groups)
    res = run_parallel((delayed(_dataset_task)(Xz, k, n_boot, seed, i, hull_only, delta, groups)
                        for i in range(int(n_null) + 1)), int(n_null) + 1, n_jobs,
                       "localization (data + nulls)", progress)
    obs, cos_obs, n_hull, Z = res[0]
    names = [s for s in STATISTICS if np.isfinite(obs[s])]
    null = {s: np.array([r[0][s] for r in res[1:]]) for s in names}
    p = {s: float((np.sum(null[s] >= obs[s]) + 1) / (int(n_null) + 1)) for s in names}
    return dict(statistic=statistic, p=p[statistic], resolution=1 / (int(n_null) + 1),
                observed={s: obs[s] for s in names}, null=null,
                p_other={s: p[s] for s in names if s != statistic},
                cos=dict(data=cos_obs, null=float(np.median([r[1] for r in res[1:]]))),
                n_hull=n_hull, n_boot=int(n_boot), n_null=int(n_null), hull_only=bool(hull_only),
                Z=Z)
