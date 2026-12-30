"""Archetypal analysis by projected gradients (PCHA; Mørup & Hansen 2012), in numpy.

X (n x d) is approximated by A @ Z with Z = diag(alpha) @ B @ X. A row of A says how one row
of X mixes the archetypes, a row of B says how one archetype mixes rows of X, and both live
on the simplex (non-negative, summing to 1), so the archetypes are corners of a polytope
drawn from the data. alpha is 1 unless `delta` > 0: then each archetype may be stretched
towards or away from the data mean by a factor in [1 - delta, 1 + delta], so a corner can
sit beyond the outermost rows.

The fit alternates three blocks - A given Z, B given A, alpha given A and B - each a few
projected-gradient steps. Every step projects onto the simplex exactly and then takes the
best point on the segment to the projection, which is a closed form because the loss is
quadratic in each block, so no step can raise the loss. The start is AA++ (Mair & Sjölund
2024) rather than PCHA's furthest-sum, so that restarts differ (see `_init_plus_plus`).

Missing values. X may hold NaN. The loss is then summed over the measured entries only, so
a row with some features missing still pulls on the fit through the ones it has. A is
updated on the measured entries exactly. B needs complete rows to mix, so each outer
iteration fills a missing entry with the fit's current value for it (A @ Z), which leaves
that entry's residual at zero - the same completion an EM step would make.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from physiopareto._util import N_JOBS, run_parallel

FULL_FIT_MAX_ROWS = 3000   # at or below this, fit on every row
CORESET_SIZE = 1500        # rows in the coreset above that

_A_STEPS = 10        # A steps per outer iteration
_B_STEPS = 10        # B steps per outer iteration
_MIN_ITER = 20       # outer iterations before the convergence test may stop the fit
_WINDOW = 10         # the test compares the loss now with the loss this many iterations ago


def coreset_size_for(n: int) -> int | None:
    """Rows to fit the archetypes on: None (every row) up to FULL_FIT_MAX_ROWS, else a coreset."""
    return None if n <= FULL_FIT_MAX_ROWS else CORESET_SIZE


# --------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------

def _project_simplex(V: np.ndarray) -> np.ndarray:
    """Euclidean projection of every row of V onto the probability simplex (sort-based)."""
    U = -np.sort(-V, axis=1)
    css = np.cumsum(U, axis=1) - 1.0
    ind = np.arange(1, V.shape[1] + 1)
    rho = (U - css / ind > 0).sum(axis=1)       # the condition holds on a prefix
    theta = css[np.arange(len(V)), rho - 1] / rho
    return np.maximum(V - theta[:, None], 0.0)


def _project_capped_simplex(V: np.ndarray, cap: float) -> np.ndarray:
    """Euclidean projection of every row of V onto the simplex with entries at most `cap`.

    The projection is clip(v - theta, 0, cap) with theta set per row so the entries sum to 1.
    The sum falls monotonically and piecewise linearly in theta, so Newton steps reach the
    root exactly in a few passes; a step that leaves the bracket is replaced by a bisection.
    """
    P = np.empty_like(V)
    for i, v in enumerate(V):
        lo, hi = v.min() - cap, v.max()
        theta = (lo + hi) / 2.0
        for _ in range(100):
            u = v - theta
            p = np.minimum(np.maximum(u, 0.0), cap)
            g = p.sum() - 1.0
            if abs(g) < 1e-13:
                break
            if g > 0:
                lo = theta
            else:
                hi = theta
            n_free = np.count_nonzero((u > 0) & (u < cap))      # minus the slope of the sum
            new = theta + g / n_free if n_free else lo
            if not lo < new < hi:
                new = (lo + hi) / 2.0
            if new == theta:
                break
            theta = new
        P[i] = p / p.sum()
    return P


def _init_plus_plus(X: np.ndarray, k: int, rng: np.random.Generator,
                    w: np.ndarray | None = None) -> list[int]:
    """AA++ start (Mair & Sjölund 2024): k rows drawn one at a time, each with probability
    proportional to its squared distance from the polytope of the rows already drawn.

    Used instead of PCHA's furthest-sum start because furthest-sum is close to
    deterministic: after its replacement passes, every seed lands on the same k rows, so
    restarts cannot leave a poor local optimum (seen at k = 5 with noise 0.4 in
    checks/check_solver.py). AA++ still favours outer rows but varies between seeds.
    Rows carry their coreset weight `w` in the draw.
    """
    n = len(X)
    w = np.ones(n) if w is None else w
    picked = [int(rng.integers(n))]
    for j in range(1, k):
        Z = X[picked]
        if j == 1:
            r = ((X - Z[0]) ** 2).sum(axis=1)
        else:
            A = _update_A(np.full((n, j), 1.0 / j), X, Z, 200, tol=1e-6)
            r = ((X - A @ Z) ** 2).sum(axis=1)
        p = w * r
        if p.sum() <= 0:            # every row already on the polytope
            p = np.ones(n)
        picked.append(int(rng.choice(n, p=p / p.sum())))
    return picked


def _update_A(A: np.ndarray, X: np.ndarray, Z: np.ndarray, n_steps: int,
              tol: float = 0.0) -> np.ndarray:
    """Projected-gradient steps on the rows of A for fixed archetypes Z.

    Each row is a separate small problem sharing the Hessian 2 Z Z^T, so all rows step
    together with the step 1/L and each row then takes its own exact line search. X and Z
    are shifted by the archetype mean first: the loss does not change (rows of A sum to 1)
    but the Hessian loses the large eigenvalue along the all-ones direction, which the
    simplex never moves in, so the step is as long as the geometry allows.
    Stops early when no weight moved more than `tol`.
    """
    c = Z.mean(axis=0)
    Zc = Z - c
    M = Zc @ Zc.T
    XZt = (X - c) @ Zc.T
    lmax = float(np.linalg.eigvalsh(M)[-1])
    if lmax <= 0:
        return A
    step = 1.0 / (2.0 * lmax)
    for _ in range(n_steps):
        G = 2.0 * (A @ M - XZt)
        D = _project_simplex(A - step * G) - A
        gd = (G * D).sum(axis=1)
        q = ((D @ M) * D).sum(axis=1)
        t = np.clip(-gd / (2.0 * np.where(q > 0, q, 1.0)), 0.0, 1.0)
        t[q <= 0] = 0.0
        A = A + t[:, None] * D
        if tol and float(np.abs(t[:, None] * D).max()) < tol:
            break
    # the segment step keeps rows on the simplex up to rounding; clean that up
    A = np.maximum(A, 0.0)
    return A / A.sum(axis=1, keepdims=True)


def _update_A_masked(A: np.ndarray, X0: np.ndarray, M: np.ndarray, Z: np.ndarray, n_steps: int,
                     tol: float = 0.0) -> np.ndarray:
    """`_update_A` when some entries are missing: each row is fitted on its measured features.

    X0 holds the data with 0 at the missing entries and M is 1 where an entry was measured.
    Every row now has its own Hessian, 2 Z diag(m_i) Z^T, which is never larger than the
    full one, so the shared step 1/L stays safe and each row's line search is still exact.
    """
    c = Z.mean(axis=0)
    Zc = Z - c
    Xc = (X0 - c) * M
    lmax = float(np.linalg.eigvalsh(Zc @ Zc.T)[-1])
    if lmax <= 0:
        return A
    step = 1.0 / (2.0 * lmax)
    for _ in range(n_steps):
        G = 2.0 * (((A @ Zc) * M - Xc) @ Zc.T)
        D = _project_simplex(A - step * G) - A
        DZ = (D @ Zc) * M
        gd = (G * D).sum(axis=1)
        q = (DZ ** 2).sum(axis=1)
        t = np.clip(-gd / (2.0 * np.where(q > 0, q, 1.0)), 0.0, 1.0)
        t[q <= 0] = 0.0
        A = A + t[:, None] * D
        if tol and float(np.abs(t[:, None] * D).max()) < tol:
            break
    A = np.maximum(A, 0.0)
    return A / A.sum(axis=1, keepdims=True)


def _update_B(B: np.ndarray, BX: np.ndarray, X: np.ndarray, P: np.ndarray, R: np.ndarray,
              lmax_xx: float, n_steps: int, gain: float,
              cap: float | None = None) -> tuple[np.ndarray, np.ndarray, float]:
    """Projected-gradient steps on the rows of B, the archetypes' mixing weights.

    The loss is const - 2 tr(Y^T R) + tr(Y^T P Y) in Y = B X (P = alpha A^T W A alpha,
    R = alpha A^T W X), so gradients, line searches and the loss only need k x d products.
    The worst-case step 1/L is far too short here (it is set by the stiffest direction of
    an n-dimensional problem), so the step is 1/L times `gain`, which grows while the full
    step is taken and shrinks when the line search cuts it; the line search keeps every
    step downhill whatever the gain. The gain carries over between outer iterations.
    With `cap` no row may carry more than that weight in an archetype, so every archetype
    mixes at least 1 / cap rows.
    """
    lmax_p = float(np.linalg.eigvalsh(P)[-1])
    if lmax_p <= 0 or lmax_xx <= 0:
        return B, BX, gain
    for _ in range(n_steps):
        step = gain / (2.0 * lmax_p * lmax_xx)
        GY = 2.0 * (P @ BX - R)                    # gradient in Y
        V = B - step * (GY @ X.T)
        D = (_project_simplex(V) if cap is None else _project_capped_simplex(V, cap)) - B
        DX = D @ X
        gd = float((GY * DX).sum())
        q = float(((P @ DX) * DX).sum())
        if q <= 0 or gd >= 0:
            break
        t = min(1.0, -gd / (2.0 * q))
        gain = gain * 1.5 if t >= 1.0 else (gain * 0.5 if t < 0.5 else gain)
        gain = max(gain, 1.0)
        B = B + t * D
        BX = BX + t * DX
    B = np.maximum(B, 0.0)
    B /= B.sum(axis=1, keepdims=True)
    return B, B @ X, gain


def _update_alpha(alpha: np.ndarray, BX: np.ndarray, AtA: np.ndarray, AtX: np.ndarray,
                  delta: float, n_sweeps: int = 20) -> np.ndarray:
    """Archetype scale factors in [1 - delta, 1 + delta]: a k-variable box QP, by coordinate descent."""
    H = AtA * (BX @ BX.T)
    r = (BX * AtX).sum(axis=1)
    lo, hi = 1.0 - delta, 1.0 + delta
    alpha = alpha.copy()
    for _ in range(n_sweeps):
        for j in range(len(alpha)):
            if H[j, j] <= 0:
                continue
            g = r[j] - H[j] @ alpha + H[j, j] * alpha[j]
            alpha[j] = min(hi, max(lo, g / H[j, j]))
    return alpha


def _pcha(X: np.ndarray, k: int, rng: np.random.Generator, w: np.ndarray | None = None,
          delta: float = 0.0, max_iter: int = 500, rel_tol: float = 1e-4,
          mask: np.ndarray | None = None, start: tuple | None = None, return_B: bool = False,
          min_rows: int = 1):
    """Fit on X (already centred and scaled), rows weighted by w. Returns (Z, A).

    With `mask` (1 = measured) X holds 0 at the missing entries, which is the column mean.
    `start` = (A, B) continues from an earlier fit instead of drawing a new start, so the
    loss can only go down from that fit's; `return_B` returns (Z, A, B). Both are for
    `pursue`, which refits while the coordinates of X change, and need complete data.
    `min_rows` > 1 makes every archetype a mix of at least that many rows (no row weighs
    more than 1 / min_rows in it), so a corner cannot sit on one outlying row; complete,
    unweighted data only.
    """
    n = len(X)
    w = np.ones(n) if w is None else w
    min_rows = int(min(max(int(min_rows), 1), n))
    cap = 1.0 / min_rows if min_rows > 1 else None
    if mask is not None:
        if cap is not None:
            raise ValueError("min_rows > 1 needs a complete table")
        return _pcha_masked(X, mask, k, rng, w, delta, max_iter, rel_tol)
    if start is None:
        idx = _init_plus_plus(X, k, rng, w)
        B = np.zeros((k, n))
        if cap is None:
            B[np.arange(k), idx] = 1.0
        else:           # each start is the mean of the min_rows rows nearest the drawn row
            for j, i in enumerate(idx):
                near = np.argpartition(((X - X[i]) ** 2).sum(axis=1), min_rows - 1)[:min_rows]
                B[j, near] = cap
        A = np.full((n, k), 1.0 / k)
    else:
        A, B = start[0].copy(), start[1].copy()
    BX = B @ X
    alpha = np.ones(k)
    Z = BX.copy()
    sst = float((w * (X ** 2).sum(axis=1)).sum())
    lmax_xx = float(np.linalg.eigvalsh(X.T @ X)[-1])
    hist = []
    gain = 1.0
    for it in range(max_iter):
        A = _update_A(A, X, Z, _A_STEPS)
        WA = w[:, None] * A
        AtA = A.T @ WA
        AtX = WA.T @ X
        P = alpha[:, None] * AtA * alpha[None, :]
        R = alpha[:, None] * AtX
        B, BX, gain = _update_B(B, BX, X, P, R, lmax_xx, _B_STEPS, gain, cap)
        if delta > 0:
            alpha = _update_alpha(alpha, BX, AtA, AtX, delta)
        Z = alpha[:, None] * BX
        rss = sst - 2.0 * float((Z * AtX).sum()) + float(((AtA @ Z) * Z).sum())
        hist.append(rss)
        if it >= max(_MIN_ITER, _WINDOW):
            old = hist[-1 - _WINDOW]
            if (old - rss) <= rel_tol * max(abs(rss), 1e-12 * sst):
                break
    return (Z, A, B) if return_B else (Z, A)


def _pcha_masked(X0: np.ndarray, M: np.ndarray, k: int, rng: np.random.Generator, w: np.ndarray,
                 delta: float, max_iter: int, rel_tol: float):
    """`_pcha` with missing entries: the loss counts measured entries only. Returns (Z, A)."""
    n = len(X0)
    idx = _init_plus_plus(X0, k, rng, w)             # started on the mean-filled rows
    B = np.zeros((k, n))
    B[np.arange(k), idx] = 1.0
    alpha = np.ones(k)
    BX = X0[idx].copy()
    Z = BX.copy()
    A = np.full((n, k), 1.0 / k)
    sst = float((w[:, None] * M * X0 ** 2).sum())
    hist = []
    gain = 1.0
    best = (np.inf, Z, A)
    for it in range(max_iter):
        A = _update_A_masked(A, X0, M, Z, _A_STEPS)
        # Fill the missing entries with the fit's value, so that B has complete rows to mix.
        # (Filling the rows an archetype is built from with that archetype's own value was
        # tried and moved the corners further from the complete-table fit.)
        fill = A @ Z
        Xh = np.where(M > 0, X0, fill)
        BX = B @ Xh
        lmax_xx = float(np.linalg.eigvalsh(Xh.T @ Xh)[-1])
        WA = w[:, None] * A
        AtA = A.T @ WA
        AtX = WA.T @ Xh
        P = alpha[:, None] * AtA * alpha[None, :]
        R = alpha[:, None] * AtX
        B, BX, gain = _update_B(B, BX, Xh, P, R, lmax_xx, _B_STEPS, gain)
        if delta > 0:
            alpha = _update_alpha(alpha, BX, AtA, AtX, delta)
        Z = alpha[:, None] * BX
        rss = float((w[:, None] * M * (X0 - A @ Z) ** 2).sum())
        hist.append(rss)
        # refilling the missing entries can raise the loss by a hair near convergence, so
        # the fit returned is the best one seen, not the last
        if rss < best[0]:
            best = (rss, Z.copy(), A.copy())
        if it >= max(_MIN_ITER, _WINDOW):
            old = hist[-1 - _WINDOW]
            if (old - rss) <= rel_tol * max(abs(rss), 1e-12 * sst):
                break
    return best[1], best[2]


def _coreset(X: np.ndarray, size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Importance-sampled coreset for archetypal analysis (Mair & Brefeld 2019).

    Rows are drawn with replacement with probability proportional to their squared
    distance from the mean - the rows that decide where the corners go - and weighted by
    1 / (size * probability) so the weighted loss is an unbiased estimate of the full one.
    A row drawn twice is kept once with the summed weight. Returns (row indices, weights).
    """
    d2 = ((X - X.mean(axis=0)) ** 2).sum(axis=1)
    p = d2 / d2.sum() if d2.sum() > 0 else np.full(len(X), 1.0 / len(X))
    draw = rng.choice(len(X), size=int(size), replace=True, p=p)
    idx, counts = np.unique(draw, return_counts=True)
    return idx, counts / (size * p[idx])


# --------------------------------------------------------------------------
# Public functions
# --------------------------------------------------------------------------

def weights_on(X: np.ndarray, Z: np.ndarray, max_steps: int = 5000, tol: float = 1e-10) -> np.ndarray:
    """Weights of every row of X on fixed archetypes Z: rows non-negative, summing to 1.

    The A-update of the fit run to convergence: each row's closest point in the polytope
    spanned by Z, written as a mixture of the corners. Used to place all rows after a
    coreset fit and to project new rows onto a reported fit.
    """
    X = np.asarray(X, dtype=float)
    Z = np.asarray(Z, dtype=float)
    A = np.full((len(X), len(Z)), 1.0 / len(Z))
    M = np.isfinite(X)
    if not M.all():      # a row with missing features is placed by the ones it has
        return _update_A_masked(A, np.where(M, X, 0.0), M.astype(float), Z, max_steps, tol=tol)
    return _update_A(A, X, Z, max_steps, tol=tol)


def completed(X: np.ndarray, A: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """X with every missing entry replaced by the fit's value for it, (A @ Z)[i, j].

    For drawing rows on the polytope and for distances to archetypes. A filled entry lies
    inside the polytope by construction, so it carries no information about the shape.
    """
    X = np.asarray(X, dtype=float)
    return np.where(np.isfinite(X), X, A @ Z)


def fit_once(X, k, seed, coreset_size=None, max_iter=500, rel_tol=1e-4, with_weights=True,
             delta=0.0, min_rows=1):
    """One fit from one random start. Module-level so worker processes can import it.

    Returns (Z, A, rss): archetypes (k x d) in the coordinates of X, weights (n x k, or None
    when `with_weights` is False) and the residual sum of squares over all rows of X.
    With `coreset_size` below the number of rows, the archetypes are fitted on a weighted
    coreset (all rows are seen when it is drawn) and the weights of all rows are then
    computed on those fixed archetypes.

    `delta` > 0 relaxes the convex-hull constraint: each archetype may be scaled about the
    data mean by a factor in [1 - delta, 1 + delta], so the corners can sit beyond the data.

    `min_rows` > 1 makes every archetype a mix of at least that many rows, so no corner
    sits on a single outlying row. The fit then runs on every row (no coreset) and needs a
    complete table.

    X may hold NaN: the fit and the returned rss then count the measured entries only.
    """
    X = np.ascontiguousarray(X, dtype=float)
    rng = np.random.default_rng(int(seed))
    if int(min_rows) > 1:
        coreset_size = None
        if not np.isfinite(X).all():
            raise ValueError("min_rows > 1 needs a complete table")
    if not np.isfinite(X).all():
        return _fit_once_missing(X, k, rng, coreset_size, max_iter, rel_tol, with_weights, delta)
    # centre and scale internally: the steps do not care, but alpha stretches about the
    # origin, which must be the data mean. Z is mapped back to X's coordinates below.
    mu = X.mean(axis=0)
    Xs = X - mu
    scale = float(np.sqrt((Xs ** 2).mean())) or 1.0
    Xs /= scale
    if coreset_size and int(coreset_size) < len(X):
        idx, w = _coreset(Xs, int(coreset_size), rng)
        Zs, _ = _pcha(Xs[idx], int(k), rng, w=w, delta=float(delta), max_iter=int(max_iter),
                      rel_tol=float(rel_tol))
        A = weights_on(Xs, Zs)
    else:
        Zs, A = _pcha(Xs, int(k), rng, delta=float(delta), max_iter=int(max_iter),
                      rel_tol=float(rel_tol), min_rows=int(min_rows))
        # finish A on the final archetypes (the loop's last A-update saw the previous Z)
        A = _update_A(A, Xs, Zs, 1000, tol=1e-10)
    Z = Zs * scale + mu
    rss = float(((X - A @ Z) ** 2).sum())
    return (Z, A if with_weights else None, rss)


def _fit_once_missing(X, k, rng, coreset_size, max_iter, rel_tol, with_weights, delta):
    """`fit_once` for X with NaN."""
    M = np.isfinite(X)
    if not M.any(axis=0).all():
        raise ValueError("a feature has no measured value")
    Mf = M.astype(float)
    mu = np.nanmean(X, axis=0)
    X0 = np.where(M, X - mu, 0.0)
    scale = float(np.sqrt((X0 ** 2).sum() / M.sum())) or 1.0
    X0 /= scale
    kw = dict(delta=float(delta), max_iter=int(max_iter), rel_tol=float(rel_tol))
    if coreset_size and int(coreset_size) < len(X):
        idx, w = _coreset(X0, int(coreset_size), rng)
        Zs, _ = _pcha(X0[idx], int(k), rng, w=w, mask=Mf[idx], **kw)
        A = _update_A_masked(np.full((len(X), int(k)), 1.0 / int(k)), X0, Mf, Zs, 5000, tol=1e-10)
    else:
        Zs, A = _pcha(X0, int(k), rng, mask=Mf, **kw)
        A = _update_A_masked(A, X0, Mf, Zs, 1000, tol=1e-10)
    Z = Zs * scale + mu
    rss = float(np.nansum((X - A @ Z) ** 2))
    return (Z, A if with_weights else None, rss)


@dataclass
class Fit:
    k: int
    Z: np.ndarray            # archetypes in the fit space
    A: np.ndarray            # weights, rows x k
    varexpl: float
    rss: float
    mode: str                # "all rows" or "coreset of N"
    restarts_varexpl: list
    delta: float = 0.0       # hull relaxation the fit used (0 = standard archetypal analysis)
    observed: float = 1.0    # share of the entries of X that were measured
    method: str = "pcha"     # "pcha" or "sisal"
    volume: float | None = None   # simplex volume on the first k - 1 PCs (method="sisal" only)


def fit_archetypes(X: np.ndarray, k: int, n_restarts: int | None = None, seed: int = 42,
                   exact: bool = False, n_jobs: int = N_JOBS, delta: float = 0.0,
                   progress: bool = True, method: str = "pcha", min_rows: int = 1) -> Fit:
    """The reported fit: best of `n_restarts`, on a coreset unless `exact` or n is small.

    `method="pcha"` (default, 5 restarts, lowest residual) puts the corners inside the data.
    `method="sisal"` (20 restarts, lowest SISAL objective) fits the smallest simplex that
    holds the data, on the first k - 1 principal components and on all rows; its corners can
    sit outside the data, and under measurement noise they do (`_sisal`). It takes no NaN and
    no `delta`. Either way A holds each row's weights on the corners (non-negative, summing
    to 1) and `varexpl` is computed from them.

    `min_rows` > 1 (PCHA only): every archetype mixes at least that many rows (see `fit_once`).
    """
    from joblib import delayed

    X = np.ascontiguousarray(X, dtype=float)
    if method == "sisal":
        if int(min_rows) > 1:
            raise ValueError("min_rows > 1 needs method='pcha'")
        return _fit_sisal(X, int(k), 20 if n_restarts is None else int(n_restarts), seed, n_jobs,
                          float(delta), progress)
    if method != "pcha":
        raise ValueError("method must be 'pcha' or 'sisal', not %r" % (method,))
    n_restarts = 5 if n_restarts is None else int(n_restarts)
    cs = None if exact or int(min_rows) > 1 else coreset_size_for(len(X))
    fits = run_parallel((delayed(fit_once)(X, k, seed + r, cs, delta=delta, min_rows=min_rows) for r in range(n_restarts)),
                        n_restarts, n_jobs, "fit k=%d" % k, progress)
    measured = np.isfinite(X)
    if measured.all():
        tss = float(((X - X.mean(0)) ** 2).sum())
    else:       # variance explained is then over the measured entries
        tss = float(np.nansum((X - np.nanmean(X, axis=0)) ** 2))
    Z, A, rss = min(fits, key=lambda f: f[2])
    # stable vertex order: sort by the first coordinate so reruns keep their labels
    order = np.lexsort(Z.T[::-1])
    return Fit(k=int(k), Z=Z[order], A=A[:, order], varexpl=1 - rss / tss, rss=rss,
               mode="all rows" if cs is None else f"coreset of {cs}",
               restarts_varexpl=[round(1 - f[2] / tss, 5) for f in fits], delta=float(delta),
               observed=float(measured.mean()))


def _fit_sisal(X, k, n_restarts, seed, n_jobs, delta, progress) -> Fit:
    """`fit_archetypes` for method="sisal": the run with the lowest SISAL objective."""
    from joblib import delayed

    from physiopareto._sisal import sisal_once

    if delta:
        raise ValueError("delta applies to method='pcha' only")
    runs = run_parallel((delayed(sisal_once)(X, k, seed + r) for r in range(n_restarts)),
                        n_restarts, n_jobs, "sisal k=%d" % k, progress)
    Z, volume, _, _ = min(runs, key=lambda r: r[2])
    order = np.lexsort(Z.T[::-1])
    Z = Z[order]
    A = weights_on(X, Z)
    tss = float(((X - X.mean(0)) ** 2).sum())
    rss = float(((X - A @ Z) ** 2).sum())
    return Fit(k=k, Z=Z, A=A, varexpl=1 - rss / tss, rss=rss, mode="all rows",
               restarts_varexpl=[], method="sisal", volume=float(volume))
