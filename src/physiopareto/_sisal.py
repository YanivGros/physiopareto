"""Minimum-volume simplex fit (SISAL; Bioucas-Dias 2009), in numpy.

The second solver, reached through `solver.fit_archetypes(..., method="sisal")`. PCHA builds
its corners from the data, so they lie inside the cloud; SISAL looks for the smallest simplex
that holds the cloud, so its corners lie on or outside it. Written from the papers and checked
against ComDePri ParTI-py's output (`checks/check_parti.py`); no code is taken from either.

The problem. A simplex with k corners spans k - 1 dimensions, so the rows are first projected
on their first k - 1 principal components and each score is divided by its SD (the data are
"sphered", which changes the conditioning of the search and not its optimum). In homogeneous
coordinates y = (scores, 1), a simplex with corner matrix M (k x k, last row ones) gives a row
the weights a = Q y with Q = M^-1; they sum to 1 by construction and are all non-negative
exactly when the row is inside. The volume is proportional to 1 / |det Q|. SISAL minimises

    -log|det Q| + tau * sum over rows and corners of max(-a, 0)

over Q with column sums (0, ..., 0, 1): the smallest simplex, with a row outside it charged
`tau` per unit of negative weight instead of forbidden. That soft charge is what lets a few
outliers stay outside. It is summed over rows, so with many rows nearly all of them end up
inside, and under measurement noise the simplex wraps the noisy cloud: the corners then sit
beyond the true ones.

The search. -log|det Q| is replaced by its tangent at the current Q plus a small quadratic
term, and that problem is solved with a few steps of variable splitting (Z = Q Y; the Z-step
is a closed-form shrinkage). The step is then shortened until the true objective does not
rise. The start is VCA (Nascimento & Bioucas-Dias 2005): k rows that are extreme along
successive random directions, each orthogonal to the rows already chosen, blown up about
their centroid until every row is inside.
"""

from __future__ import annotations

import math

import numpy as np

TAU = 1.0            # charge per unit of negative weight (the value both reference packages use)
MAX_ITER = 80        # tangent steps (the reference packages' count)
_SPLIT_STEPS = 20    # variable-splitting steps per tangent step (with 4, runs stopped at different objectives)
_PROX = 1e-6         # weight of the quadratic term that keeps a step near the current Q
_REL_TOL = 1e-9      # stop when the objective falls by less than this fraction ...
_PATIENCE = 5        # ... on this many steps in a row


def _vca(Y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Indices of k columns of Y (k x n, homogeneous) that are extreme in turn."""
    k = Y.shape[0]
    E = np.zeros((k, k))
    E[-1, 0] = 1.0
    idx = np.zeros(k, dtype=int)
    for i in range(k):
        w = rng.normal(size=k)
        f = w - E @ (np.linalg.pinv(E) @ w)      # the part of w orthogonal to the chosen columns
        f /= np.linalg.norm(f)
        idx[i] = int(np.argmax(np.abs(f @ Y)))
        E[:, i] = Y[:, idx[i]]
    return idx


def _start(Y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Start simplex (k x k, last row ones): the VCA corners blown up to hold every column of Y."""
    k = Y.shape[0]
    for _ in range(20):
        M = Y[:, _vca(Y, rng)]
        if np.linalg.cond(M) < 1e10:
            break
    else:
        raise ValueError("SISAL could not find k rows in general position to start from")
    a_min = float(np.linalg.solve(M, Y).min())
    # scaling the corners by s about their centroid maps a weight a to (a - 1/k) / s + 1/k
    s = max(1.0, 1.0 - k * a_min) * 1.001
    centre = M.mean(axis=1, keepdims=True)
    return centre + s * (M - centre)


def _objective(Q: np.ndarray, Y: np.ndarray, tau: float, sign0: float) -> float:
    sign, logdet = np.linalg.slogdet(Q)
    if sign != sign0:           # the simplex turned inside out or collapsed
        return np.inf
    return float(-logdet + tau * np.maximum(-(Q @ Y), 0.0).sum())


def _minimise(Y: np.ndarray, M0: np.ndarray, tau: float, max_iter: int) -> tuple[np.ndarray, float, int]:
    """SISAL on sphered homogeneous data Y (k x n, Y Y' = n I). Returns (M, objective, steps)."""
    k, n = Y.shape
    mu = 1000.0 * k / n                 # weight of the splitting penalty
    c = _PROX + mu * n                  # Q-step divisor: _PROX * I + mu * Y Y'
    target = np.zeros(k)
    target[-1] = 1.0                    # column sums of Q
    Q = np.linalg.inv(M0)
    sign0 = np.linalg.slogdet(Q)[0]
    f = _objective(Q, Y, tau, sign0)
    Z = Q @ Y
    D = np.zeros_like(Z)
    t = tau / mu
    flat = stalled = 0
    steps = 0
    for steps in range(1, int(max_iter) + 1):
        G = -np.linalg.inv(Q).T         # gradient of -log|det Q|
        Qn = Q
        for _ in range(_SPLIT_STEPS):
            R = _PROX * Q - G + mu * (Z + D) @ Y.T
            nu = (R.sum(axis=0) - c * target) / k
            Qn = (R - nu[None, :]) / c
            V = Qn @ Y - D
            Z = np.where(V >= 0, V, np.where(V < -t, V + t, 0.0))
            D = Z - V
        step, s, fn = Qn - Q, 1.0, _objective(Qn, Y, tau, sign0)
        while fn > f and s > 1e-8:      # shorten the step until the true objective does not rise
            s /= 2
            fn = _objective(Q + s * step, Y, tau, sign0)
        if fn > f:                      # no descent along this step: restart the splitting from Q
            Z = Q @ Y
            D = np.zeros_like(Z)
            stalled += 1
            if stalled > 3:
                break
            continue
        stalled = 0
        Q = Q + s * step
        flat = flat + 1 if f - fn <= _REL_TOL * abs(f) else 0
        f = fn
        if flat >= _PATIENCE:
            break
    return np.linalg.inv(Q), f, steps


def sisal_once(X, k, seed, tau: float = TAU, max_iter: int = MAX_ITER):
    """One SISAL fit from one random start. Module-level so worker processes can import it.

    X (n x d, no NaN) is projected on its first k - 1 principal components for the fit.
    Returns (Z, volume, objective, steps): corners (k x d) in the coordinates of X, lying in
    that (k - 1)-dimensional plane; the simplex volume there, in the units of X; the final
    value of the SISAL objective; and the number of tangent steps taken.
    """
    X = np.ascontiguousarray(X, dtype=float)
    k = int(k)
    n, d = X.shape
    if not np.isfinite(X).all():
        raise ValueError("SISAL needs complete rows; with missing values use method='pcha', "
                         "or fit on prepare.fit_space(X, 'pca', k - 1) scores")
    if k < 2 or k - 1 > min(d, n - 1):
        raise ValueError("SISAL with k = %d corners needs at least %d features and %d rows" % (k, k - 1, k))
    rng = np.random.default_rng(int(seed))
    mean = X.mean(axis=0)
    _, sing, Vt = np.linalg.svd(X - mean, full_matrices=False)
    sd = sing[:k - 1] / math.sqrt(n)
    if sd.min() <= 1e-12 * max(sd.max(), 1e-300):
        raise ValueError("SISAL with k = %d corners needs data that span %d dimensions" % (k, k - 1))
    basis = Vt[:k - 1]                                  # (k - 1) x d
    Y = np.vstack([((X - mean) @ basis.T / sd).T, np.ones(n)])
    M, f, steps = _minimise(Y, _start(Y, rng), float(tau), int(max_iter))
    scores = M[:-1].T / M[-1][:, None] * sd             # corners in PC units, k x (k - 1)
    volume = abs(float(np.linalg.det(scores[1:] - scores[0]))) / math.factorial(k - 1)
    return scores @ basis + mean, volume, f, steps
