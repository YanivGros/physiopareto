"""Choosing the number of archetypes k.

    k_scan                  variance explained, information criterion and bootstrap
                            vertex variance for a range of k, in one parallel batch
    suggest_k               what each diagnostic says on its own, and whether they agree
    elbow_k                 k from the elbow of cumulative PCA variance (ParTI's rule)
    bootstrap_archetypes    where the archetypes land when the rows (or the participants)
                            are resampled
    archetype_errors        mean and covariance of each archetype over the resamples
    error_ellipse           outline of an n-SD ellipse, for plots
    warm_pool               start the worker processes before the first scan
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from physiopareto._util import N_JOBS, align, group_members, resample_index, run_parallel
from physiopareto.prepare import _cov, pca
from physiopareto.solver import coreset_size_for, fit_once

SCAN_MAX_ROWS = 20000         # the k scan never needs more rows than this


def _ic(X: np.ndarray, Xhat: np.ndarray, k: int) -> float:
    """Information criterion of Suleman (2017, eq. 12) - the one ParTIpy reports.

    X may hold NaN. The residual is then averaged over the measured entries, the covariance
    of X is pairwise-complete, and d in the penalty is the mean number of measured features
    per row, so the complete-table value is recovered when nothing is missing.
    """
    n, d = X.shape
    M = np.isfinite(X)
    if M.all():
        cov = np.cov(X, rowvar=False, bias=True).reshape(d, d)
        n_meas, rss = n * d, float(((X - Xhat) ** 2).sum())
    else:
        cov = _cov(X - np.nanmean(X, axis=0), 0)
        n_meas, rss = int(M.sum()), float(np.nansum((X - Xhat) ** 2))
    cov_hat = np.cov(Xhat, rowvar=False, bias=True).reshape(d, d)
    trace = float(np.trace(cov_hat @ np.linalg.pinv(cov)))
    k_mu, k_beta = n * (k - 1), k * (n - 1)
    return float(np.log(rss / n_meas) + 2 * (k_mu + k_beta + 1) / ((n_meas / n) * trace))


def _scan_task(X, k, seed, coreset_size, bootstrap, delta=0.0, members=None):
    """One unit of the k scan: a restart on the data, or a fit on a bootstrap resample
    (of rows, or of whole groups when `members` is given)."""
    if bootstrap:
        rng = np.random.default_rng(seed)
        Xb = X[resample_index(rng, len(X), members)]
        Z, _, _ = fit_once(Xb, k, seed, coreset_size, max_iter=300, rel_tol=1e-3,
                           with_weights=False, delta=delta)
        return ("boot", k, Z, None, None)
    Z, A, rss = fit_once(X, k, seed, coreset_size, delta=delta)
    return ("fit", k, Z, rss, _ic(X, A @ Z, k))


def _warm(i):
    rng = np.random.default_rng(i)
    fit_once(rng.normal(size=(200, 4)), 3, i)
    return os.getpid()


def warm_pool(n_jobs: int = N_JOBS) -> int:
    """Start the worker processes and load the solver in each.

    Called once in the background when the app starts, so the first k scan does
    not pay the interpreter start-up in the workers.
    """
    from joblib import Parallel, delayed

    pids = Parallel(n_jobs=n_jobs)(delayed(_warm)(i) for i in range(2 * n_jobs))
    return len(set(pids))


def k_scan(X: np.ndarray, ks=range(2, 8), n_restarts: int = 3, n_bootstrap: int = 20,
           seed: int = 42, n_jobs: int = N_JOBS, delta: float = 0.0, groups=None,
           progress: bool = True) -> pd.DataFrame:
    """Variance explained, IC and bootstrap vertex variance for each k, in one batch.

    Returns one row per k: n_archetypes, varexpl, IC, RSS, boot_var. Read them
    together - variance explained only informs through its elbow, the IC wants a
    minimum, and bootstrap variance is the one that catches overfitting (a k
    whose vertices move between resamples is not a property of the data).

    X may hold NaN: every fit, the variance explained and the IC then count the
    measured entries only. Variance explained is higher than on a complete table
    at every k; its elbow still reads the same way.

    `groups` (one label per row, e.g. a participant id) makes the bootstrap draw whole groups,
    so the repeated visits of one person are resampled together; see `bootstrap_archetypes`.
    """
    from joblib import delayed

    ks = [int(k) for k in ks]
    n_used = len(X)
    group_members(groups, len(X))                                # checks the length
    if len(X) > SCAN_MAX_ROWS:
        rng = np.random.default_rng(seed)
        keep = np.sort(rng.choice(len(X), SCAN_MAX_ROWS, replace=False))
        X = np.ascontiguousarray(X[keep])
        groups = None if groups is None else np.asarray(groups)[keep]
        n_used = len(X)
    members = group_members(groups, len(X))
    cs = coreset_size_for(len(X))
    tasks = []
    for k in ks:
        for r in range(n_restarts):
            tasks.append((k, seed + 1000 * k + r, False))
        for b in range(n_bootstrap):
            tasks.append((k, seed + 1000 * k + 100 + b, True))
    results = run_parallel((delayed(_scan_task)(X, k, s, cs, boot, delta, members if boot else None)
                            for k, s, boot in tasks),
                           len(tasks), n_jobs, "k scan", progress)

    tss = float(np.nansum((X - np.nanmean(X, axis=0)) ** 2))   # over measured entries when X has NaN
    rows = []
    for k in ks:
        fits = [r for r in results if r[0] == "fit" and r[1] == k]
        best = min(fits, key=lambda r: r[3])
        boots = [align(best[2], r[2]) for r in results if r[0] == "boot" and r[1] == k]
        boot_var = float(np.stack(boots).var(axis=0).mean()) if len(boots) > 1 else np.nan
        rows.append(dict(n_archetypes=k, varexpl=1 - best[3] / tss, IC=best[4], RSS=best[3],
                         boot_var=boot_var))
    out = pd.DataFrame(rows)
    out.attrs.update(n_used=n_used, coreset=cs, n_restarts=n_restarts, n_bootstrap=n_bootstrap,
                     n_groups=None if members is None else len(members), pca_elbow=elbow_k(X))
    return out


def elbow_curve(X: np.ndarray, max_dim: int = 20) -> np.ndarray:
    """Cumulative fraction of variance in the first 1..max_dim principal components of X."""
    ev = pca(np.asarray(X, dtype=float)).explained
    return np.cumsum(ev)[:max_dim]


def elbow_k(X: np.ndarray, max_dim: int = 20) -> int:
    """k from the elbow of cumulative PCA variance: the rule ParTI uses (Hart et al. 2015).

    The curve is the cumulative variance of PCs 1..min(max_dim, d). The elbow is the
    number of PCs m whose point lies furthest from the chord joining the first and last
    points; k = m + 1, since k corners span an (k - 1)-dimensional simplex. Distance to
    the chord, not height above it, but on a concave curve the two pick the same point.
    With fewer than three PCs every point lies on the chord, and m = 1, so k = 2.

    X may hold NaN: the PCA is then on the pairwise-complete covariance (`prepare.pca`).
    """
    v = elbow_curve(X, max_dim)
    if len(v) < 3:          # both points lie on the chord
        return 2
    i = np.arange(len(v), dtype=float)
    dx, dy = i[-1], v[-1] - v[0]
    # perpendicular distance of (i, v_i) from the line through (0, v_0) and (n-1, v_{n-1})
    dist = np.abs(dy * i - dx * (v - v[0])) / np.hypot(dx, dy)
    return int(np.argmax(dist)) + 2


def suggest_k(scan: pd.DataFrame) -> dict:
    """What each diagnostic says on its own, and whether they agree.

    Three votes on the archetype scan: the elbow of variance explained, the IC minimum and
    bootstrap stability. `pca_elbow` is ParTI's rule (`elbow_k`, stored by `k_scan`; None for
    a scan made by hand); it is reported, not counted, so `suggested` is unchanged by it.
    """
    ks = scan["n_archetypes"].to_numpy()
    ve = scan["varexpl"].to_numpy()
    out = {}
    if len(ks) >= 3:
        # elbow: the point furthest above the chord from the first to the last k
        x = (ks - ks[0]) / (ks[-1] - ks[0])
        span = ve[-1] - ve[0]
        y = (ve - ve[0]) / span if span > 0 else np.zeros_like(ve)
        out["varexpl_elbow"] = int(ks[np.argmax(y - x)])
    else:
        out["varexpl_elbow"] = int(ks[0])
    out["ic_minimum"] = int(ks[np.nanargmin(scan["IC"].to_numpy())])
    bv = scan["boot_var"].to_numpy()
    if np.isfinite(bv).any():
        # the largest k that is still stable: within 2x of the most stable k >= 3
        cand = scan[scan["n_archetypes"] >= min(3, ks.max())]
        floor = np.nanmin(cand["boot_var"].to_numpy())
        stable = cand[cand["boot_var"] <= 2.0 * floor + 1e-12]["n_archetypes"]
        # no jump anywhere in the scanned range = the vertices are equally (un)stable at
        # every k, which is what a cloud without corners looks like: the criterion abstains
        out["bootstrap_stable"] = None if (int(stable.max()) == int(ks.max()) and len(cand) > 1) \
            else int(stable.max())
    else:
        out["bootstrap_stable"] = None
    votes = sorted(v for v in out.values() if v is not None)
    out["agree"] = len(votes) == 3 and len(set(votes)) == 1
    # three votes: the middle one; two: the smaller, since nothing vouches for the larger
    out["suggested"] = int(votes[1] if len(votes) == 3 else votes[0])
    # ParTI's elbow of PCA variance, reported beside the votes but not one of them
    out["pca_elbow"] = scan.attrs.get("pca_elbow")
    return out


def _boot_task(X, k, seed, coreset_size, delta, method, n_restarts, members=None):
    """Archetypes of one bootstrap resample of rows, or of whole groups when `members` is
    given (k x d); NaN if every SISAL start fails."""
    rng = np.random.default_rng(seed)
    Xb = X[resample_index(rng, len(X), members)]
    if method == "sisal":
        from physiopareto._sisal import sisal_once
        runs = []
        for r in range(int(n_restarts)):
            try:
                runs.append(sisal_once(Xb, k, seed + 7919 * r))
            except (ValueError, np.linalg.LinAlgError):     # a degenerate resample
                pass
        return min(runs, key=lambda r: r[2])[0] if runs else np.full((k, X.shape[1]), np.nan)
    return min((fit_once(Xb, k, seed + 7919 * r, coreset_size, max_iter=300, rel_tol=1e-3,
                         with_weights=False, delta=delta) for r in range(int(n_restarts))),
               key=lambda f: f[2])[0]


def bootstrap_archetypes(X: np.ndarray, Z: np.ndarray, n_boot: int = 100, seed: int = 0,
                         n_jobs: int = N_JOBS, delta: float = 0.0, groups=None,
                         method: str = "pcha", n_restarts: int | None = None,
                         progress: bool = True) -> np.ndarray:
    """Where the archetypes land when the rows are resampled: (n_boot, k, d), matched to Z.

    Each resample draws len(X) rows with replacement and refits with `method` ("pcha", best
    of `n_restarts` = 1 by RSS; "sisal", best of 20 by the SISAL objective, complete rows
    only); the fitted corners are then paired with the rows of Z by Hungarian assignment,
    since a refit returns them in any order. The spread of one corner across resamples is
    its sampling error (`archetype_errors`). A SISAL resample whose every start fails is all
    NaN. ParTI-py runs 1000 resamples; 100 (the default) puts the SD of a corner within
    about 7% (1 / sqrt(2 n_boot)), which is enough for an error ellipse.

    `groups` (one label per row, e.g. a participant id) draws whole groups instead: as many
    groups as there are, with replacement, each with all its rows. Use it when a person
    contributes several rows (visits). Resampling rows singly then treats a person's visits
    as independent draws and makes the spread too small (`checks/check_repeated.py`).
    """
    from joblib import delayed

    if method not in ("pcha", "sisal"):
        raise ValueError("method must be 'pcha' or 'sisal', not %r" % (method,))
    X = np.ascontiguousarray(X, dtype=float)
    if method == "sisal":
        if delta:
            raise ValueError("delta applies to PCHA only")
        if not np.isfinite(X).all():
            raise ValueError("SISAL needs complete rows; use method='pcha' with missing values")
    n_restarts = (20 if method == "sisal" else 1) if n_restarts is None else int(n_restarts)
    cs = coreset_size_for(len(X))
    members = group_members(groups, len(X))
    res = run_parallel((delayed(_boot_task)(X, len(Z), seed + 100 + b, cs, delta, method, n_restarts,
                                            members)
                        for b in range(int(n_boot))), int(n_boot), n_jobs, "bootstrap", progress)
    return np.stack([r if np.isnan(r).any() else align(Z, r) for r in res])


def archetype_errors(boot: np.ndarray) -> dict:
    """Mean and covariance of each archetype over bootstrap resamples (ParTI's error model).

    boot: (n_boot, k, d) from `bootstrap_archetypes`, already matched; failed (NaN)
    resamples are dropped. Returns mean (k, d), cov (k, d, d) (divided by n, as ParTI-py
    does), sd (k, d), and n_used. A 3-SD ellipse of archetype i on features (a, b) is
    `error_ellipse(mean[i, [a, b]], cov[i][np.ix_([a, b], [a, b])])`.
    """
    boot = np.asarray(boot, dtype=float)
    ok = np.isfinite(boot).all(axis=(1, 2))
    B = boot[ok]
    if len(B) < 2:
        raise ValueError("need at least 2 usable resamples, got %d" % len(B))
    mean = B.mean(axis=0)
    E = B - mean
    cov = np.einsum("bki,bkj->kij", E, E) / len(B)
    return dict(mean=mean, cov=cov, sd=np.sqrt(np.einsum("kii->ki", cov)), n_used=int(len(B)))


def error_ellipse(mean: np.ndarray, cov: np.ndarray, n_sd: float = 3.0, n_points: int = 100) -> np.ndarray:
    """(n_points, 2) outline of the n_sd ellipse of a 2-D mean and covariance, for plotting."""
    w, V = np.linalg.eigh(np.asarray(cov, dtype=float))
    t = np.linspace(0, 2 * np.pi, int(n_points))
    circle = np.stack([np.cos(t), np.sin(t)])
    return (V @ (n_sd * np.sqrt(np.clip(w, 0, None))[:, None] * circle)).T + np.asarray(mean, dtype=float)
