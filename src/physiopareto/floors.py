"""Assay floors and ceilings: values reported at a detection limit, and what they do to the corners.

    detect_floors      per feature: how many rows are tied at its lowest / highest value
    at_floor           which rows sit at a stated floor or ceiling (original units)
    floor_summary      rows flagged per feature, and in any feature
    floor_sensitivity  refit with the flagged rows left out; how far each corner moves
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from physiopareto._util import align, bar
from physiopareto.select import archetype_errors, bootstrap_archetypes
from physiopareto.solver import fit_archetypes


def detect_floors(df: pd.DataFrame, features, min_share: float = 0.02) -> pd.DataFrame:
    """For each feature, how many measured rows sit exactly at its lowest and highest value.

    A column whose lowest (highest) value is shared by at least `min_share` of the measured
    rows, and by more than one row, is marked `floor_suspected` (`ceiling_suspected`): values
    below a detection limit are reported at the limit, which piles rows on one value. This
    is a suggestion from the data alone; a continuous variable rounded coarsely, or a count,
    ties at its extremes without any limit, so confirm each one before using it in `at_floor`.

    Returns one row per feature: `min`, `n_at_min`, `share_at_min`, `max`, `n_at_max`,
    `share_at_max`, `floor_suspected`, `ceiling_suspected`. Shares are of the measured rows.
    """
    rows = []
    for f in features:
        v = pd.to_numeric(df[f], errors="coerce").to_numpy(dtype=float)
        v = v[np.isfinite(v)]
        if len(v) == 0:
            rows.append(dict(feature=f, min=np.nan, n_at_min=0, share_at_min=np.nan, max=np.nan,
                             n_at_max=0, share_at_max=np.nan, floor_suspected=False,
                             ceiling_suspected=False))
            continue
        lo, hi = float(v.min()), float(v.max())
        n_lo, n_hi = int((v == lo).sum()), int((v == hi).sum())
        rows.append(dict(feature=f, min=lo, n_at_min=n_lo, share_at_min=n_lo / len(v), max=hi,
                         n_at_max=n_hi, share_at_max=n_hi / len(v),
                         floor_suspected=bool(n_lo > 1 and n_lo / len(v) >= min_share),
                         ceiling_suspected=bool(n_hi > 1 and n_hi / len(v) >= min_share)))
    return pd.DataFrame(rows).set_index("feature")


def at_floor(df: pd.DataFrame, floors: dict | None = None, ceilings: dict | None = None,
             tol: float = 0.0) -> pd.DataFrame:
    """Boolean table of the rows that sit at a floor or ceiling, on the index of `df`.

    `floors` and `ceilings` map a feature to its limit in the table's original units (before
    any transform or covariate adjustment). A value is flagged when it is <= floor + tol or
    >= ceiling - tol. NaN is never flagged. A feature with both limits is flagged at either.
    One column per feature named in `floors` or `ceilings`.
    """
    floors, ceilings = dict(floors or {}), dict(ceilings or {})
    out = {}
    for f in list(floors) + [c for c in ceilings if c not in floors]:
        v = pd.to_numeric(df[f], errors="coerce").to_numpy(dtype=float)
        flag = np.zeros(len(v), dtype=bool)
        with np.errstate(invalid="ignore"):
            if f in floors:
                flag |= v <= floors[f] + tol
            if f in ceilings:
                flag |= v >= ceilings[f] - tol
        out[f] = flag & np.isfinite(v)
    return pd.DataFrame(out, index=df.index)


def floor_summary(flags: pd.DataFrame) -> pd.DataFrame:
    """Rows flagged per feature (`n_flagged`, `share`), and a last row `any` for rows flagged in any."""
    n = len(flags)
    counts = flags.sum(axis=0).astype(int)
    out = pd.DataFrame(dict(n_flagged=counts, share=counts / max(n, 1)))
    any_n = int(flags.any(axis=1).sum()) if flags.shape[1] else 0
    out.loc["any"] = [any_n, any_n / max(n, 1)]
    out["n_flagged"] = out["n_flagged"].astype(int)
    return out


def _exclusions(flags, rows, n) -> dict:
    """{label: boolean mask over the n rows of X} for each flagged feature and for all together."""
    if isinstance(flags, pd.DataFrame):
        F = flags.to_numpy(dtype=bool)
        names = [str(c) for c in flags.columns]
        if rows is not None:
            F = F[np.asarray(rows, dtype=int)]
    else:
        F = np.asarray(flags, dtype=bool)
        if rows is not None:
            F = F[np.asarray(rows, dtype=int)]
        F = F[:, None] if F.ndim == 1 else F
        names = ["flagged"] if F.shape[1] == 1 else ["flag_%d" % (j + 1) for j in range(F.shape[1])]
    if len(F) != n:
        raise ValueError("flags has %d rows for a matrix of %d rows; pass `rows` (positions of the "
                         "matrix's rows in the flagged table, e.g. Prepared.rows)" % (len(F), n))
    out = {nm: F[:, j] for j, nm in enumerate(names) if F[:, j].any()}
    if len(out) > 1:
        out["any"] = F.any(axis=1)
    return out


def floor_sensitivity(X: np.ndarray, flags, k: int, n_boot: int = 0, seed: int = 42, groups=None,
                      progress: bool = True, rows=None, names=None, **fit_kwargs) -> dict:
    """Refit the archetypes with the rows at a floor left out, and measure how far each corner moves.

    `X` is the matrix the archetypes are fitted on (e.g. `Prepared.X`; NaN allowed). `flags`
    marks the rows to leave out, one column per flagged feature, either the DataFrame from
    `at_floor` or a boolean array. It must have one row per row of `X`; when it was built on
    the whole input table instead, pass `rows`, the positions of X's rows in that table
    (`Prepared.rows`), and it is subset to them. A 1-D array is one exclusion named "flagged".

    The full fit uses every row. Then one refit per flagged feature (the rows flagged on that
    feature) and, with several features, one for the rows flagged on any of them (`any`). Each
    refit is matched to the full fit's corners (`_util.align`). Every fit gets the same `seed`
    and `fit_kwargs` (passed to `fit_archetypes`: n_restarts, exact, method, delta, n_jobs).
    The refit is on the scaling of the full fit: rows are dropped from X, and X is not
    re-standardised, so the shifts are in the units of X. A feature with no flagged row has no
    refit.

    With `n_boot > 0`, `select.bootstrap_archetypes` is run on all rows (`groups` as there:
    one label per row of X, for repeated visits) and the corner's bootstrap SD, the root of the
    trace of its covariance, is the unit for `shift_over_boot_sd`. A shift of a few SDs is more
    than resampling moves the corner; a refit also differs from the full fit by restart noise
    and by having fewer rows, which the bootstrap SD only partly covers.

    A large shift says the corner is framed by the rows at the floor. The refit is not a
    correction: leaving those rows out cuts the cloud at the limit, and on simulated censoring
    the refitted corner is further from the true one than the full fit's
    (`checks/check_floors.py --full`).

    Returns a dict: `table` (one row per exclusion x archetype: `exclusion`, `archetype`,
    `n_excluded`, `share_excluded`, `shift` (Euclidean, units of X), `shift_<name>` per column
    of X (signed, refit minus full; `names`, default x1...), and `boot_sd`, `shift_over_boot_sd`
    with `n_boot`), `Z` (the full fit's corners), `Z_refit` ({exclusion: aligned corners}),
    `fits` ({"all": Fit, exclusion: Fit}; a refit's rows of `Z` are in the fit's own order,
    use `Z_refit`), `masks` ({exclusion: rows left out}), and, with `n_boot`, `boot`, `boot_sd`.
    """
    X = np.ascontiguousarray(X, dtype=float)
    n, d = X.shape
    masks = _exclusions(flags, rows, n)
    names = list(names) if names is not None else ["x%d" % (j + 1) for j in range(d)]
    if len(names) != d:
        raise ValueError("names has %d entries for %d columns" % (len(names), d))
    for lab, m in masks.items():
        if n - m.sum() < max(3 * k, 10):
            raise ValueError("leaving out the rows flagged on %r leaves %d rows" % (lab, n - m.sum()))
    kw = dict(fit_kwargs)
    kw.pop("progress", None)
    kw.setdefault("seed", seed)
    full = fit_archetypes(X, k, progress=False, **kw)
    fits, Z_refit = {"all": full}, {}
    for lab, m in bar(list(masks.items()), desc="refits", progress=progress):
        fits[lab] = fit_archetypes(X[~m], k, progress=False, **kw)
        Z_refit[lab] = align(full.Z, fits[lab].Z)

    out = dict(Z=full.Z, Z_refit=Z_refit, fits=fits, masks=masks)
    if n_boot > 0:
        bkw = {a: kw[a] for a in ("n_jobs", "delta", "method") if a in kw}
        boot = bootstrap_archetypes(X, full.Z, n_boot=int(n_boot), seed=seed, groups=groups,
                                    progress=progress, **bkw)
        boot_sd = np.sqrt(np.einsum("kii->k", archetype_errors(boot)["cov"]))
        out.update(boot=boot, boot_sd=boot_sd)
    recs = []
    for lab, Zr in Z_refit.items():
        D = Zr - full.Z
        for a in range(k):
            r = dict(exclusion=lab, archetype=a, n_excluded=int(masks[lab].sum()),
                     share_excluded=float(masks[lab].mean()),
                     shift=float(np.sqrt((D[a] ** 2).sum())))
            r.update({"shift_" + nm: float(D[a, j]) for j, nm in enumerate(names)})
            if n_boot > 0:
                r["boot_sd"] = float(boot_sd[a])
                r["shift_over_boot_sd"] = r["shift"] / boot_sd[a]
            recs.append(r)
    out["table"] = pd.DataFrame(recs)
    return out
