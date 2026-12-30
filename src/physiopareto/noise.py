"""How much of the polytope's size is measurement noise.

    noise_sd_from_repeats   per-feature noise SD from repeat measurements
    reliability             per-feature share of the variance that is not noise
    polytope_size           volume and radius of a set of archetypes
    noise_inflation         simulation-extrapolation (SIMEX) of the size and the corners
"""

from __future__ import annotations

from math import factorial

import numpy as np
import pandas as pd

from physiopareto._util import N_JOBS, align, group_members, run_parallel
from physiopareto.solver import fit_archetypes


def noise_sd_from_repeats(X: np.ndarray, groups) -> np.ndarray:
    """Pooled within-group SD of every column, from groups of repeat measurements.

    `groups` holds one label per row (a person's id, say). A column uses the groups with at
    least two measured values in it: the sum of squared deviations from each group's mean,
    over the sum of (values - 1), square-rooted. NaN is skipped; a column with no such group
    is NaN. True change within a person between measurements is counted as noise, so with
    visits far apart this is an upper bound on the measurement noise.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    members = group_members(groups, len(X))
    code = np.empty(len(X), dtype=int)
    for g, rows in enumerate(members):
        code[rows] = g
    G = len(members)
    out = np.full(X.shape[1], np.nan)
    for j in range(X.shape[1]):
        ok = np.isfinite(X[:, j])
        c, x = code[ok], X[ok, j]
        m = np.bincount(c, minlength=G)
        s = np.bincount(c, weights=x, minlength=G)
        ss = np.bincount(c, weights=x * x, minlength=G)
        rep = m >= 2
        dof = float((m[rep] - 1).sum())
        if dof > 0:
            within = float((ss[rep] - s[rep] ** 2 / m[rep]).sum())
            out[j] = np.sqrt(max(within, 0.0) / dof)
    return out


def reliability(X: np.ndarray, noise_sd: np.ndarray) -> np.ndarray:
    """Per column, 1 - noise variance / total variance (NaN ignored; sample variance, ddof 1).

    It is the share of a feature's variance across rows that is not measurement noise.
    Below 0 means the noise estimate exceeds the variance of the column.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        var = np.nanvar(X, axis=0, ddof=1)
        return 1.0 - np.asarray(noise_sd, dtype=float) ** 2 / var


def polytope_size(Z: np.ndarray) -> dict:
    """Size of the polytope of k archetypes (rows of Z) in any number of dimensions.

    `volume` is the (k - 1)-dimensional volume of the simplex on the archetypes:
    sqrt(det(E E^T)) / (k - 1)! with E the k - 1 edge vectors from the first archetype
    (the Gram determinant, so it needs no embedding in k - 1 dimensions). `radius` is the
    mean distance of the archetypes from their centroid and `radii` the distance of each.
    More than d + 1 archetypes in d dimensions are not a simplex: the volume is then 0.
    """
    Z = np.asarray(Z, dtype=float)
    k = len(Z)
    E = Z[1:] - Z[0]
    if k - 1 > Z.shape[1]:
        det = 0.0                # exactly, not the rounding error of a singular determinant
    else:
        det = float(np.linalg.det(E @ E.T)) if k > 1 else 1.0
    volume = float(np.sqrt(max(det, 0.0)) / factorial(k - 1))
    radii = np.linalg.norm(Z - Z.mean(axis=0), axis=1)
    return dict(volume=volume, radius=float(radii.mean()), radii=radii)


def _noisy_fit(X, k, lam, sd, seed, ref_Z, fit_kwargs):
    rng = np.random.default_rng(seed)
    Xn = X + np.sqrt(lam) * sd * rng.normal(size=X.shape)     # NaN stays NaN
    fit = fit_archetypes(Xn, k, n_jobs=1, progress=False, **fit_kwargs)
    return align(ref_Z, fit.Z)


def _extrapolate(lams: np.ndarray, Y: np.ndarray, order: int, at: float = -1.0) -> np.ndarray:
    """Polynomial fit of Y (levels x ...) in lam, read at `at`."""
    shape = Y.shape[1:]
    V = np.vander(lams, order + 1, increasing=True)
    coef = np.linalg.lstsq(V, Y.reshape(len(lams), -1), rcond=None)[0]
    return (np.vander(np.array([at]), order + 1, increasing=True) @ coef).reshape(shape)


def noise_inflation(X: np.ndarray, k: int, noise_sd, levels=(0.5, 1.0, 1.5, 2.0), n_sim: int = 20,
                    seed: int = 0, n_jobs: int = N_JOBS, progress: bool = True, order: int = 1,
                    **fit_kwargs) -> dict:
    """Size of the polytope with the measurement noise taken out, by simulation-extrapolation.

    SIMEX (Cook & Stefanski 1994). `X` is the matrix the archetypes are fitted on and
    `noise_sd` the SD of its measurement noise, one per column in the units of X. At each
    noise level lam, `n_sim` times: independent Gaussian noise of variance lam * noise_sd**2
    is added to the measured entries of X, k archetypes are refitted (`fit_kwargs` go to
    `solver.fit_archetypes`) and matched to the fit of X (`_util.align`). Per level the
    radius, each archetype's radius, log volume and every corner coordinate are averaged over
    the simulations. The fit of X itself is lam = 0; a polynomial of degree `order` in lam
    through the levels is read at lam = -1, the table with its own noise removed.

    The extrapolation is an approximation: the size is not exactly polynomial in lam, and
    how far off it lands is measured in `checks/check_noise.py`, not guaranteed. X is not
    re-standardised between levels, so the added noise is in the units the fit sees.
    The noise the extrapolation removes is the noise present in X: an SD that is too small
    or too large removes too little or too much. The line (`order=1`) is the default: it is
    the more stable and leaves some inflation in; the quadratic removes more, with about twice
    the spread, and can overshoot. The extrapolated size is the result to quote;
    `Z_noise_free` is no closer to the noise-free corners than the fit of X.

    Returns a dict: `table` (per level: lam, radius, radius_sd across simulations, volume
    from the mean log volume, log_volume, each archetype's radius), `observed` and
    `extrapolated` (`polytope_size`-like dicts: volume, radius, radii),
    `share_from_noise` (radius, volume: 1 - extrapolated / observed), `Z_noise_free`
    (extrapolated corners), `fit` (of X), `levels`, `order`, and `by_order`: the same
    extrapolation at degree 1, 2 and 3 (volume, radius, radii, Z) from the same simulations.
    When the fit of X has no volume (k > d + 1) every volume but the observed 0 is NaN; the
    radii are still extrapolated.
    """
    X = np.ascontiguousarray(X, dtype=float)
    sd = np.broadcast_to(np.asarray(noise_sd, dtype=float), (X.shape[1],)).copy()
    if not np.isfinite(sd).all() or (sd < 0).any():
        raise ValueError("noise_sd must be finite and non-negative for every column")
    levels = np.asarray(levels, dtype=float)
    if len(levels) + 1 <= order:
        raise ValueError("order %d needs at least %d levels" % (order, order))
    fit_kwargs.pop("progress", None)
    fit0 = fit_archetypes(X, k, n_jobs=n_jobs, progress=False, **fit_kwargs)

    from joblib import delayed

    ss = np.random.SeedSequence(seed)
    seeds = [int(s.generate_state(1)[0]) for s in ss.spawn(len(levels) * n_sim)]
    tasks = [delayed(_noisy_fit)(X, k, float(lam), sd, seeds[i * n_sim + s], fit0.Z, fit_kwargs)
             for i, lam in enumerate(levels) for s in range(n_sim)]
    Zs = np.stack(run_parallel(tasks, len(tasks), n_jobs, "noise levels", progress))
    Zs = Zs.reshape(len(levels), n_sim, *fit0.Z.shape)

    sizes = [[polytope_size(Z) for Z in row] for row in Zs]
    lams = np.r_[0.0, levels]
    size0 = polytope_size(fit0.Z)
    radius = np.r_[size0["radius"], [np.mean([s["radius"] for s in row]) for row in sizes]]
    radius_sd = np.r_[np.nan, [np.std([s["radius"] for s in row], ddof=1) if n_sim > 1 else np.nan
                               for row in sizes]]
    has_volume = size0["volume"] > 0
    logvol = np.r_[np.log(size0["volume"]),
                   [np.mean([np.log(max(s["volume"], 1e-300)) for s in row]) for row in sizes]] \
        if has_volume else np.full(len(lams), np.nan)
    radii = np.vstack([size0["radii"], [np.mean([s["radii"] for s in row], axis=0) for row in sizes]])
    Zbar = np.concatenate([fit0.Z[None], Zs.mean(axis=1)])

    table = pd.DataFrame(dict(lam=lams, radius=radius, radius_sd=radius_sd,
                              volume=np.exp(logvol), log_volume=logvol))
    for a in range(k):
        table["radius_A%d" % a] = radii[:, a]
    def read(o):
        ex_logvol = float(_extrapolate(lams, logvol, o)[()]) if has_volume else np.nan
        ex_radius = float(_extrapolate(lams, radius, o)[()])
        return dict(volume=float(np.exp(ex_logvol)), radius=ex_radius,
                    radii=_extrapolate(lams, radii, o), Z=_extrapolate(lams, Zbar, o))

    by_order = {o: read(o) for o in range(1, min(3, len(levels)) + 1)}
    main = by_order[order] if order in by_order else read(order)
    return dict(table=table, observed=size0,
                extrapolated=dict(volume=main["volume"], radius=main["radius"], radii=main["radii"]),
                share_from_noise=dict(radius=1.0 - main["radius"] / size0["radius"],
                                      volume=1.0 - main["volume"] / size0["volume"] if has_volume else np.nan),
                Z_noise_free=main["Z"], fit=fit0, levels=levels, order=int(order),
                by_order=by_order)
