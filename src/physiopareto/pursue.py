"""A linear projection pushed towards a polytope: PCA with a triangularity term in its loss.

    pursue          the projection for one lam, with the archetype fit inside it
    pursuit_path    the same over a grid of lam: variance kept against share outside the polytope
    pursue_space    only (Xfit, basis); what `test.t_ratio_test` reruns on every shuffled copy

X (n x d) is complete; it is centred here, and should be z-scored as for any fit. W (d x m,
orthonormal columns, m = k - 1) minimises

    L(W, A, B) = [1 - tr(W'SW) / tr(S)]  +  lam * tr[(W'SW)^-1 W'M'M W] / m,
    S = X'X,   M = X - A B X.

The first term is the share of variance the projection loses; alone (lam = 0) it gives PCA.
The second is the share of the variance of the projected rows that lies outside the polytope
whose corners are the archetypes B X W (A and B have rows on the simplex, as in `solver`),
measured after the plane's coordinates are whitened. It is 0 exactly when the hull of the
projected rows has k corners, so with k = 3 raising lam tilts the plane towards one in which
the cohort is a triangle. Whitening is what keeps the term honest: without it (residual over
the plane's total variance) the lowest value belongs to a plane in which the cloud is a
thin line, which fits inside any triangle; that was tried first and is what the search
then found. Whitened, a thin cloud is as round as any other and earns nothing.

The fit alternates two steps, neither of which can raise L: the archetype fit in the current
plane, continued from the previous A and B (`solver._pcha`), and gradient steps on W with A
and B fixed, which only needs d x d matrices. L is not convex in W, so the search starts
from the PCA plane and from random planes and keeps the lowest L. It runs inside the top
`n_pcs` principal components (default: those that hold 90% of the variance), which limits
how much polytope can be assembled from noise directions: the whitening gives a PC of pure
noise the same standing as any other. The PCs above the shuffled-data scree
(`prepare.scree_null`) are too strict a default: that rule drops a real low-variance PC
whenever two PCs dominate, and a polytope hidden behind them is the case this is for.

What a result licenses. The plane is chosen to look like a polytope, so it will, also in a
cloud with no corners: the t-ratio and its p-value in a pursued plane mean nothing unless
every shuffled copy goes through the same pursuit (`t_ratio_test(..., space_cfg=
dict(pursuit=...))`). The plane is a function of the fitted features only, so the enrichment
of a variable that was not among them (`read.enrichment`) is still a valid test of "this
variable depends on position in the plane". It is not evidence that the cloud is a polytope
or that the corners are optimal tasks. Enrichment of a fitted feature, or of a variable the
fitted features predict (`r2_from_fitted`), is circular.

Corners mix many rows. With archetypes free to sit on single rows, the polytope term only
sees the few rows outside the polytope, and the search is rewarded for a plane in which
three outlying rows frame a round cloud (seen on a real table: every corner was one row,
and shuffled data pursued the same way scored the same). So every archetype here is a mix
of at least `min_rows` rows (`solver.fit_once(min_rows=)`), which puts a corner where there
are rows, and the term then measures how well a polytope fits the bulk of the cloud. It is
no longer 0 for a perfect polytope: its corners are pulled in by the averaging.

No NaN: `pursue` raises on a table with gaps.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from physiopareto._util import N_JOBS, bar, run_parallel
from physiopareto.prepare import n_components_for, pca
from physiopareto.solver import Fit, _pcha, fit_archetypes

MIN_ROWS_SHARE = 0.01 # default rows per corner, as a share of the rows (at least 10 rows)
N_PCS_VARIANCE = 0.9 # default search space: the leading PCs that hold this share of the variance
MAX_ROWS = 3000      # the plane is searched on at most this many rows (a uniform subsample)
_FIT_ITERS = 3       # archetype-fit iterations per round, continued from the previous round
_FIRST_ITERS = 40    # iterations of the first fit in a starting plane; later rounds finish it
_WINDOW = 5          # stop when L fell by less than rel_tol (relative) over this many rounds
_W_STEPS = 1         # gradient steps on the plane per round; more overshoot and stall the search


@dataclass
class Pursuit:
    basis: np.ndarray          # m x d, orthonormal rows; Z_feature = fit.Z @ basis
    Xfit: np.ndarray           # n x m, every row of X in the pursued plane
    fit: Fit                   # archetype fit in the whitened plane; Z in Xfit's coordinates
    lam: float
    n_pcs: int                 # the search ran inside this many leading PCs
    min_rows: int              # every corner mixes at least this many rows
    var_kept: float            # share of X's variance in the plane
    var_kept_pca: float        # the same for the top-m PCA plane (the most any plane can keep)
    outside: float             # share of the whitened plane's variance outside the polytope
    outside_pca: float         # the same for the top-m PCA plane
    angle_to_pca: float        # largest principal angle to the PCA plane, degrees
    history: list = field(default_factory=list)   # L after each round of the winning start

    @property
    def Z(self) -> np.ndarray:
        return self.fit.Z

    @property
    def A(self) -> np.ndarray:
        return self.fit.A


def principal_angle(B1: np.ndarray, B2: np.ndarray) -> float:
    """Largest principal angle (degrees) between the row spaces of two orthonormal bases."""
    s = np.linalg.svd(B1 @ B2.T, compute_uv=False)
    return float(np.degrees(np.arccos(np.clip(s.min(), -1.0, 1.0))))


def _orth(W: np.ndarray) -> np.ndarray:
    Q, _ = np.linalg.qr(W)
    return Q


def _whiten(Y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(Yw, T) with Yw = Y @ T of identity covariance (second moment; Y is centred)."""
    Lc = np.linalg.cholesky(Y.T @ Y / len(Y))
    T = np.linalg.inv(Lc).T
    return Y @ T, T


def _fit_step(Y: np.ndarray, k: int, rng, start, min_rows: int):
    """Archetype fit in the whitened plane: from a fresh start, or continued from (A, B)."""
    _, A, B = _pcha(_whiten(Y)[0], k, rng, max_iter=_FIT_ITERS if start else _FIRST_ITERS,
                    start=start, return_B=True, min_rows=min_rows)
    return A, B


def _w_terms(W, S, C):
    SW, CW = S @ W, C @ W
    P = np.linalg.inv(W.T @ SW)
    return SW, CW, P, W.T @ CW


def _w_loss(W, S, C, tr_s, lam):
    SW, _, P, Cw = _w_terms(W, S, C)
    return 1.0 - float(np.sum(W * SW)) / tr_s + lam * float(np.sum(P * Cw)) / W.shape[1]


def _w_step(W, S, C, tr_s, lam, step):
    """Gradient steps on W over orthonormal frames, A and B (hence C = M'M) fixed.

    Riemannian gradient with a QR retraction; the step halves until L drops and grows after
    a success, so no step raises L. Returns (W, step).
    """
    f = _w_loss(W, S, C, tr_s, lam)
    m = W.shape[1]
    for _ in range(_W_STEPS):
        SW, CW, P, Cw = _w_terms(W, S, C)
        G = -2.0 * SW / tr_s + (2.0 * lam / m) * (CW @ P - SW @ P @ Cw @ P)
        WtG = W.T @ G
        G = G - W @ ((WtG + WtG.T) / 2.0)
        if float(np.sum(G * G)) < 1e-24:
            break
        for _ in range(30):
            Wn = _orth(W - step * G)
            fn = _w_loss(Wn, S, C, tr_s, lam)
            if fn < f:
                W, f, step = Wn, fn, step * 2.0
                break
            step *= 0.5
        else:
            break
    return W, step


def _pursue_from(X, W, k, lam, tr_s, rng, max_iter, rel_tol, min_rows):
    """Alternate the two steps from one starting plane. Returns (L, W, history)."""
    S = X.T @ X
    A, B = _fit_step(X @ W, k, rng, None, min_rows)
    step, hist = 1.0, []
    for _ in range(max_iter):
        M = X - A @ (B @ X)
        W, step = _w_step(W, S, M.T @ M, tr_s, lam, step)
        A, B = _fit_step(X @ W, k, rng, (A, B), min_rows)
        M = X - A @ (B @ X)
        hist.append(_w_loss(W, S, M.T @ M, tr_s, lam))
        if len(hist) > _WINDOW and hist[-1 - _WINDOW] - hist[-1] <= rel_tol * abs(hist[-1]):
            break
    return hist[-1], W, hist


def _check(X) -> np.ndarray:
    X = np.ascontiguousarray(X, dtype=float)
    if not np.isfinite(X).all():
        raise ValueError("pursue needs a complete table; X holds NaN")
    return X - X.mean(axis=0)


def _resolve_n_pcs(X: np.ndarray, m: int, n_pcs: int | None) -> int:
    d = X.shape[1]
    if n_pcs is None:
        n_pcs = n_components_for(pca(X).explained, N_PCS_VARIANCE)
    return int(min(d, max(int(n_pcs), m + 1)))


def resolve_min_rows(n: int, min_rows: int | None) -> int:
    """Rows every corner must mix: as given, else 1% of the rows and at least 10."""
    if min_rows is None:
        min_rows = max(10, round(MIN_ROWS_SHARE * n))
    return int(min(max(int(min_rows), 1), n))


def _search(X, k, lam, n_pcs, n_starts, seed, max_iter, rel_tol, min_rows, extra_starts=(),
            progress=False, n_jobs=1):
    """The plane with the lowest L. Returns (basis m x d, history, components of the PCA, n_pcs).

    Every start has its own random stream, so the result does not depend on `n_jobs`.
    """
    from joblib import delayed

    m = k - 1
    if X.shape[1] < m + 1:
        raise ValueError("pursue needs at least k features")
    rng = np.random.default_rng(seed)
    comps = pca(X).components
    q = _resolve_n_pcs(X, m, n_pcs)
    Xs = X if len(X) <= MAX_ROWS else X[np.sort(rng.choice(len(X), MAX_ROWS, replace=False))]
    tr_s = float((Xs ** 2).sum())            # all d features: variance lost counts every PC
    Xq = Xs @ comps[:q].T
    starts = [np.eye(q)[:, :m]]
    starts += [_orth(comps[:q] @ np.asarray(b).T) for b in extra_starts]
    starts += [_orth(rng.normal(size=(q, m))) for _ in range(max(int(n_starts) - 1, 0))]
    mr = max(1, round(min_rows * len(Xs) / len(X)))
    # the same n_jobs as the fits after it: joblib restarts its workers when the number changes
    runs = run_parallel((delayed(_pursue_from)(Xq, W0, k, float(lam), tr_s, r, max_iter, rel_tol, mr)
                         for W0, r in zip(starts, rng.spawn(len(starts)))),
                        len(starts), n_jobs,
                        "pursuit lam=%g" % lam, progress)
    best = min(runs, key=lambda r: r[0])
    return best[1].T @ comps[:q], best[2], comps, q


def pursue_space(X: np.ndarray, k: int = 3, lam: float = 16.0, n_pcs: int | None = None,
                 n_starts: int = 5, seed: int = 0, max_iter: int = 400,
                 rel_tol: float = 1e-5, min_rows: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(Xfit, basis) of the pursued plane, without the diagnostics of `pursue`.

    One process: the permutation test calls it inside its own workers.
    """
    Xc = _check(X)
    basis = _search(Xc, int(k), lam, n_pcs, n_starts, seed, max_iter, rel_tol,
                    resolve_min_rows(len(Xc), min_rows))[0]
    return np.ascontiguousarray(Xc @ basis.T), basis


def _whitened_fit(Y, k, n_restarts, seed, min_rows, n_jobs=1) -> Fit:
    """`fit_archetypes` in the whitened plane, corners mapped back to the coordinates of Y.

    `varexpl` and `rss` stay in whitened units: 1 - varexpl is the share outside of the loss.
    """
    Yw, T = _whiten(Y)
    fit = fit_archetypes(np.ascontiguousarray(Yw), k, n_restarts=n_restarts, seed=seed, n_jobs=n_jobs,
                         progress=False, min_rows=min_rows)
    return replace(fit, Z=fit.Z @ np.linalg.inv(T))


def _describe(Xc, basis, hist, comps, q, k, lam, n_restarts, seed, min_rows, pca_fit=None,
              n_jobs=1) -> Pursuit:
    m = k - 1
    tss = float((Xc ** 2).sum())
    Xfit = np.ascontiguousarray(Xc @ basis.T)
    fit = _whitened_fit(Xfit, k, n_restarts, seed, min_rows, n_jobs)
    Xp = Xc @ comps[:m].T
    if pca_fit is None:
        pca_fit = _whitened_fit(Xp, k, n_restarts, seed, min_rows, n_jobs)
    return Pursuit(basis=basis, Xfit=Xfit, fit=fit, lam=float(lam), n_pcs=q, min_rows=min_rows,
                   var_kept=float((Xfit ** 2).sum()) / tss, var_kept_pca=float((Xp ** 2).sum()) / tss,
                   outside=1.0 - fit.varexpl, outside_pca=1.0 - pca_fit.varexpl,
                   angle_to_pca=principal_angle(basis, comps[:m]), history=list(hist))


def pursue(X: np.ndarray, k: int = 3, lam: float = 16.0, n_pcs: int | None = None,
           n_starts: int = 5, seed: int = 0, max_iter: int = 400, rel_tol: float = 1e-5,
           n_restarts: int = 5, min_rows: int | None = None, progress: bool = True,
           n_jobs: int = N_JOBS) -> Pursuit:
    """The (k-1)-dimensional projection of X that trades variance for a k-corner polytope.

    `lam` weighs the polytope term: 0 returns the PCA plane, larger values give up variance
    for a plane with less of the cloud outside the polytope. Choose it from `pursuit_path`.
    The share outside is a small number (with the default `min_rows` about 0.06 for a 2-D
    Gaussian cloud with k = 3, against about 0.003 for a noisy triangle), so lam has to be
    around 10 before it can outweigh a difference in variance kept.
    Above MAX_ROWS rows the plane is searched on a uniform subsample; the fit returned in
    `.fit` is `fit_archetypes` on every row in the whitened plane with its corners mapped
    back to `Xfit`, so `read` and `plot` take it as they take any fit, with `.basis` in the
    place of `fit_space`'s basis. Its `varexpl` is in whitened units (1 - `outside`).
    `min_rows` (default 1% of the rows, at least 10): every corner is a mix of at least that
    many rows, in the search and in the returned fit, so a plane is not chosen because three
    outlying rows frame a round cloud. With min_rows = 1 that is what the search finds.
    The starts and the restarts run in `n_jobs` processes; the result is the same for any number.
    Read the module docstring for what the result does and does not show.
    """
    Xc = _check(X)
    mr = resolve_min_rows(len(Xc), min_rows)
    basis, hist, comps, q = _search(Xc, int(k), lam, n_pcs, n_starts, seed, max_iter, rel_tol, mr,
                                    progress=progress, n_jobs=n_jobs)
    return _describe(Xc, basis, hist, comps, q, int(k), lam, n_restarts, seed, mr, n_jobs=n_jobs)


def pursuit_path(X: np.ndarray, k: int = 3, lams=(0, 4, 16, 64),
                 n_pcs: int | None = None, n_starts: int = 5, seed: int = 0, max_iter: int = 400,
                 rel_tol: float = 1e-5, n_restarts: int = 5, min_rows: int | None = None,
                 progress: bool = True, n_jobs: int = N_JOBS) -> tuple[pd.DataFrame, dict]:
    """`pursue` over a grid of lam. Returns (table, {lam: Pursuit}).

    One row per lam: variance kept, share outside the polytope, t-ratio and the angle to the
    PCA plane. Each lam also starts from the previous lam's plane. There is no automatic
    choice of lam: the table shows what each step in triangularity costs in variance.
    The t-ratio column describes the plane; it is not a test (module docstring).
    """
    from physiopareto.test import t_ratio

    Xc = _check(X)
    k = int(k)
    q = _resolve_n_pcs(Xc, k - 1, n_pcs)
    mr = resolve_min_rows(len(Xc), min_rows)
    pca_fit = _whitened_fit(Xc @ pca(Xc).components[:k - 1].T, k, n_restarts, seed, mr, n_jobs)
    rows, fits, prev = [], {}, ()
    for lam in bar(list(lams), desc="pursuit path", progress=progress):
        basis, hist, comps, q = _search(Xc, k, lam, q, n_starts, seed, max_iter, rel_tol, mr,
                                        extra_starts=prev, n_jobs=n_jobs)
        p = _describe(Xc, basis, hist, comps, q, k, lam, n_restarts, seed, mr, pca_fit, n_jobs)
        fits[float(lam)] = p
        prev = (basis,)
        rows.append(dict(lam=float(lam), var_kept=p.var_kept, outside=p.outside,
                         t_ratio=t_ratio(p.Xfit, p.fit.Z), angle_to_pca=p.angle_to_pca,
                         L=1.0 - p.var_kept + float(lam) * p.outside))
    return pd.DataFrame(rows), fits
