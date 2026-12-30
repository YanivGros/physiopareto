"""Placing new rows on archetypes that are already fitted.

    simplex_weights     mixture weights of rows on fixed archetypes (NNLS)
    outside_distance    distance from each row to its place in the polytope
    project             a new table through the reference's pipeline, then weights
    range_check         columns whose new values sit outside the reference (unit mismatch)
    projection_summary  per-group weights and distance, tests against the reference
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from physiopareto._util import bh
from physiopareto.prepare import Prepared, _forward, _kept_model, design_from_spec, pca, pca_scores


def simplex_weights(X: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """Mixture weights (non-negative, summing to 1) of every row on fixed archetypes.

    Each row is the point of the polytope closest to it: its own position when it
    lies inside, the nearest face when it lies outside. Solved row by row as
    non-negative least squares with a heavily weighted sum-to-one equation
    (Cutler & Breiman 1994) - the archetypes themselves are not touched.
    A row with NaN is placed by the features it has.
    """
    from scipy.optimize import nnls

    X, Z = np.asarray(X, dtype=float), np.asarray(Z, dtype=float)
    k = len(Z)
    M = np.isfinite(X)
    big = 200.0 * max(1.0, float(np.abs(Z).max()), float(np.abs(X[M]).max()) if M.any() else 1.0)
    G = np.vstack([Z.T, np.full((1, k), big)])
    A = np.empty((len(X), k))
    for i in range(len(X)):
        if M[i].all():
            A[i] = nnls(G, np.r_[X[i], big])[0]
        else:
            A[i] = nnls(np.vstack([Z[:, M[i]].T, np.full((1, k), big)]), np.r_[X[i, M[i]], big])[0]
    total = A.sum(axis=1, keepdims=True)
    return A / np.where(total > 0, total, 1.0)


def outside_distance(Xfit: np.ndarray, A: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """Distance from every row to its place in the polytope: 0 inside, positive outside.

    A row with NaN is measured on the features it has, and the squared distance is scaled
    by (features / features measured) so that it is on the scale of a complete row.
    It still comes out smaller than a complete row's (median 0.47 against 0.72 with 30% of
    entries missing, checks/check_missing.py): fewer features are easier to match.
    """
    M = np.isfinite(Xfit)
    if M.all():
        return np.sqrt(((Xfit - A @ Z) ** 2).sum(axis=1))
    d2 = np.where(M, (Xfit - A @ Z) ** 2, 0.0).sum(axis=1)
    return np.sqrt(d2 * Xfit.shape[1] / np.maximum(M.sum(axis=1), 1))


def project(df_new: pd.DataFrame, prep: Prepared, Z: np.ndarray, components: np.ndarray | None = None,
            max_missing: float = 0.0) -> dict:
    """Place the rows of another table on a map fitted on `prep`, refitting nothing.

    The new rows go through the reference's own pipeline: the same transforms,
    the reference's covariate model (its coefficients, not a new regression),
    the reference's centre and scale, and - in PCA space - the reference's
    loadings. Their weights are then solved on the fixed archetypes `Z`.
    A row is left out when it lacks a feature or a covariate, has a covariate
    level the reference never saw, or a negative value under a log / sqrt.

    Outlier handling is not applied to the new rows: an extreme row is placed
    where it falls and shows up as a large `outside` distance.

    `max_missing` is the largest share of a row's features that may be missing for
    the row to be placed (0 = complete rows only, as `prepare`). A row with gaps
    is placed by the features it has: in feature space its weights and `outside`
    distance count its measured entries, and `Xz` / `Xfit` keep NaN there; in PCA
    space it gets its expected scores given those features (`prepare.pca_scores`,
    with the reference's loadings and variances). The reference may itself have
    been prepared with `max_missing`.
    """
    features = list(prep.features)
    covariates = list(prep.info.get("covariates", []))
    missing = [c for c in features + covariates if c not in df_new.columns]
    if missing:
        raise KeyError("columns missing from the table to project: " + ", ".join(missing))
    V = np.array(df_new[features].apply(pd.to_numeric, errors="coerce"), dtype=float)   # an owned copy
    have = np.isfinite(V)
    has_values = have.all(axis=1) if max_missing <= 0 else \
        (1.0 - have.mean(axis=1) <= max_missing) & have.any(axis=1)
    usable = has_values.copy()
    for j, f in enumerate(features):
        t = prep.scaling.at[f, "transform"]
        if t in ("log1p", "sqrt"):
            usable &= ~(V[:, j] < 0)
            V[:, j] = _forward(np.where(V[:, j] < 0, np.nan, V[:, j]), t)
    n_negative = int((has_values & ~usable).sum())
    n_covariate = 0
    if covariates:
        D, ok = design_from_spec(df_new, prep.adjust["spec"])
        n_covariate = int((usable & ~ok).sum())
        usable &= ok
        V = V - np.where(ok[:, None], D, 0.0) @ prep.adjust["beta"] + prep.adjust["mean"]
    rows = np.flatnonzero(usable)
    Xz = (V[rows] - prep.scaling["center"].to_numpy()) / prep.scaling["scale"].to_numpy()
    if components is None:
        Xfit = Xz
    elif np.isfinite(Xz).all():
        Xfit = (Xz - np.nanmean(prep.X, axis=0)) @ components.T
    else:       # the reference PCA again, for the variance of each kept component
        ref = pca(prep.X)
        keep = np.abs(components @ ref.components.T).argmax(axis=1)
        Xfit = pca_scores(Xz - np.nanmean(prep.X, axis=0), components, *_kept_model(ref.variances, keep))
    A = simplex_weights(Xfit, Z) if len(rows) else np.empty((0, len(Z)))
    return dict(rows=rows, Xz=Xz, Xfit=Xfit, A=A, outside=outside_distance(Xfit, A, Z),
                n_input=len(df_new), n_missing=int((~has_values).sum()), n_negative=n_negative,
                n_covariate=n_covariate)


def range_check(df_new: pd.DataFrame, df_ref: pd.DataFrame, columns) -> list[str]:
    """Columns whose median in the new table lies outside everything the reference holds - a unit mismatch."""
    out = []
    for c in columns:
        if c in df_new.columns and c in df_ref.columns and pd.api.types.is_numeric_dtype(df_ref[c]):
            new = pd.to_numeric(df_new[c], errors="coerce").dropna()
            ref = df_ref[c].dropna()
            if len(new) and len(ref) and not ref.min() <= new.median() <= ref.max():
                out.append("%s (median %.4g, reference %.4g to %.4g)" % (c, new.median(), ref.min(), ref.max()))
    return out


def projection_summary(A_ref: np.ndarray, out_ref: np.ndarray, A_new: np.ndarray, out_new: np.ndarray,
                       groups: np.ndarray, names, ref_label: str = "reference") -> tuple[pd.DataFrame, pd.DataFrame]:
    """(per-group summary, tests) of projected rows against the reference and against each other.

    Summary: rows, mean weight on every archetype, median distance outside the
    polytope and the share of rows further outside than 97.5% of the reference's
    own rows (2.5% expected if the group looks like the reference).

    Tests, per archetype: each group's weights against the reference
    (Mann-Whitney), and - with two or more groups - the groups against each
    other (Kruskal-Wallis). p-values are adjusted together (Benjamini-Hochberg).
    """
    from scipy import stats as sps

    names = list(names)
    edge = float(np.quantile(out_ref, 0.975)) if len(out_ref) else np.nan
    groups = np.asarray(groups).astype(str)
    levels = sorted(pd.unique(groups))

    def line(label, A, out):
        row = dict(group=label, rows=len(A))
        row.update({n: float(A[:, i].mean()) if len(A) else np.nan for i, n in enumerate(names)})
        row["median outside"] = float(np.median(out)) if len(out) else np.nan
        row["% beyond reference"] = float(100 * (out > edge).mean()) if len(out) else np.nan
        return row

    summary = [line(ref_label, A_ref, out_ref)] + [line(g, A_new[groups == g], out_new[groups == g]) for g in levels]
    tests = []
    for i, n in enumerate(names):
        for g in levels:
            w = A_new[groups == g, i]
            if len(w) >= 5 and len(A_ref) >= 5:
                tests.append(dict(archetype=n, comparison="%s vs %s" % (g, ref_label),
                                  difference=float(w.mean() - A_ref[:, i].mean()),
                                  p=float(sps.mannwhitneyu(w, A_ref[:, i], alternative="two-sided").pvalue)))
        parts = [A_new[groups == g, i] for g in levels if (groups == g).sum() >= 5]
        if len(parts) >= 2 and np.ptp(np.concatenate(parts)) > 0:
            means = [p.mean() for p in parts]
            tests.append(dict(archetype=n, comparison="between projected groups",
                              difference=float(max(means) - min(means)), p=float(sps.kruskal(*parts).pvalue)))
    tests = pd.DataFrame(tests, columns=["archetype", "comparison", "difference", "p"])
    if len(tests):
        tests["p_adj"] = bh(tests["p"].to_numpy(dtype=float))
    return pd.DataFrame(summary), tests
