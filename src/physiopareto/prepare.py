"""Preparing a table for archetypal analysis.

    profile_columns     dtype, missingness, skew and a proposed transform per column
    fast_corr, high_correlation_pairs, prune_correlated
                        near-duplicate features
    prepare             row filter -> transform -> covariate adjustment ->
                        outlier handling -> z-score
    pca, pca_scores, fit_space
                        PCA of the standardised matrix; the matrix a fit runs in
    scree_null          scree of column-shuffled data (parallel analysis)
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from physiopareto._util import bar

# --------------------------------------------------------------------------
# Column profile
# --------------------------------------------------------------------------

_ID_HINT = re.compile(r"(^|_)(id|dob|date)($|_)", re.IGNORECASE)


def profile_columns(df: pd.DataFrame) -> pd.DataFrame:
    """One row per column: kind, missingness, moments, skew and a transform proposal.

    `kind` is continuous / binary / categorical / id. Only continuous columns
    are proposed as Pareto features; binary and categorical ones are natural
    held-out (enrichment) variables. `suggest_log` follows the usual rule:
    non-negative, right skew above 1, and a range wider than half a decade -
    the last condition is what stops an already-logged column being logged twice.
    """
    num = df.select_dtypes(include="number")
    n = len(df)
    nunique = df.nunique(dropna=True)
    missing = df.isna().mean()
    desc = pd.DataFrame(index=df.columns)
    desc["dtype"] = [str(t) for t in df.dtypes]
    desc["missing_pct"] = (100 * missing).round(2)
    desc["n_unique"] = nunique.astype(int)

    kind = []
    for c in df.columns:
        u = int(nunique[c])
        if c in num.columns:
            if u <= 1:
                kind.append("constant")
            elif u == 2:
                kind.append("binary")
            elif u <= 8:
                kind.append("categorical")
            else:
                kind.append("continuous")
        else:
            if _ID_HINT.search(c) or u > max(30, 0.2 * n):
                kind.append("id")
            elif u <= 1:
                kind.append("constant")
            else:
                kind.append("categorical")
    desc["kind"] = kind

    if num.shape[1]:
        vals = num.to_numpy(dtype=float, na_value=np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mean = np.nanmean(vals, axis=0)
            sd = np.nanstd(vals, axis=0)
            mn = np.nanmin(vals, axis=0)
            mx = np.nanmax(vals, axis=0)
            med = np.nanmedian(vals, axis=0)
            z = (vals - mean) / np.where(sd > 0, sd, np.nan)
            skew = np.nanmean(z ** 3, axis=0)
            kurt = np.nanmean(z ** 4, axis=0) - 3.0
            mad = 1.4826 * np.nanmedian(np.abs(vals - med), axis=0)
            rz = np.abs(vals - med) / np.where(mad > 0, mad, np.nan)
            out_pct = 100 * np.nanmean(rz > 4, axis=0)
        stats = pd.DataFrame(dict(mean=mean, sd=sd, min=mn, median=med, max=mx, skew=skew,
                                  excess_kurtosis=kurt, outlier_pct=out_pct), index=num.columns)
        desc = desc.join(stats)
        positive = (desc["min"] > 0)
        decades = np.log10(desc["max"].where(positive) / desc["min"].where(positive))
        desc["suggest_log"] = ((desc["kind"] == "continuous") & (desc["min"] >= 0)
                               & (desc["skew"] > 1.0) & ~(decades < 0.5))
    else:
        for c in ("mean", "sd", "min", "median", "max", "skew", "excess_kurtosis", "outlier_pct"):
            desc[c] = np.nan
        desc["suggest_log"] = False
    desc.index.name = "column"
    return desc


def fast_corr(df: pd.DataFrame, cols) -> np.ndarray:
    """Pearson correlation matrix. BLAS when the columns are complete (about 100x
    faster than DataFrame.corr at 66,000 x 200), pairwise-complete otherwise."""
    V = df[list(cols)].to_numpy(dtype=float, na_value=np.nan)
    if np.isnan(V).any():
        return df[list(cols)].corr().to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.atleast_2d(np.corrcoef(V, rowvar=False))


def high_correlation_pairs(df: pd.DataFrame, cols, threshold: float = 0.9) -> pd.DataFrame:
    """Feature pairs with |r| above the threshold - near-duplicates distort the fit."""
    cols = list(cols)
    if len(cols) < 2:
        return pd.DataFrame(columns=["a", "b", "r"])
    r = fast_corr(df, cols)
    iu = np.triu_indices(len(cols), k=1)
    mask = np.abs(r[iu]) >= threshold
    out = pd.DataFrame(dict(a=np.array(cols)[iu[0][mask]], b=np.array(cols)[iu[1][mask]],
                            r=r[iu][mask]))
    return out.reindex(out["r"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def prune_correlated(df: pd.DataFrame, cols, threshold: float = 0.9) -> list[str]:
    """Greedy near-duplicate filter: keep a column unless it is |r| >= threshold with one already kept."""
    cols = list(cols)
    if len(cols) < 2:
        return cols
    r = np.abs(np.nan_to_num(fast_corr(df, cols)))
    keep: list[int] = []
    for i in range(len(cols)):
        if all(r[i, j] < threshold for j in keep):
            keep.append(i)
    return [cols[i] for i in keep]


# --------------------------------------------------------------------------
# Preparation: rows -> transform -> covariates -> outliers -> z-score
# --------------------------------------------------------------------------

@dataclass
class Prepared:
    X: np.ndarray                 # standardised matrix the fit sees (rows kept x features)
    features: list[str]
    rows: np.ndarray              # positional index into the frame passed to prepare()
    scaling: pd.DataFrame         # center / scale / transform per feature
    values: pd.DataFrame          # transformed (+ adjusted) values before z-scoring, kept rows
    outlier_rows: np.ndarray      # positional index of rows flagged as outliers
    outlier_score: np.ndarray     # score per candidate row (before removal)
    candidate_rows: np.ndarray    # rows that had complete features (before outlier removal)
    candidate_values: pd.DataFrame = None   # transformed (+ adjusted) values of every candidate row
    flagged: np.ndarray = None    # boolean per candidate row
    info: dict = field(default_factory=dict)
    adjust: dict = None           # covariate model (design spec, coefficients, mean) for project()


TRANSFORMS = ("none", "log1p", "sqrt")
OUTLIER_METHODS = ("none", "robust_z", "mahalanobis")
OUTLIER_ACTIONS = ("remove", "winsorize")


def _check_infinite(sub: pd.DataFrame, V: np.ndarray, features, covariates) -> None:
    """Raise when a candidate row holds an infinite feature (V) or numeric covariate."""
    bad = [f for j, f in enumerate(features) if np.isinf(V[:, j]).any()]
    bad += [c for c in covariates if pd.api.types.is_numeric_dtype(sub[c])
            and np.isinf(sub[c].to_numpy(dtype=float, na_value=np.nan)).any()]
    if bad:
        raise ValueError("infinite values in %s: replace them with NaN or drop the rows"
                         % ", ".join(map(repr, bad)))


def _forward(x: np.ndarray, transform: str) -> np.ndarray:
    if transform == "log1p":
        return np.log1p(x)
    if transform == "sqrt":
        return np.sqrt(x)
    return x


def inverse_transform(x: np.ndarray, transform: str) -> np.ndarray:
    if transform == "log1p":
        return np.expm1(x)
    if transform == "sqrt":
        return np.square(x)
    return x


def _design_matrix(df: pd.DataFrame, covariates) -> np.ndarray:
    parts = [np.ones((len(df), 1))]
    for c in covariates:
        col = df[c]
        if pd.api.types.is_numeric_dtype(col) and col.nunique() > 8:
            v = col.to_numpy(dtype=float)
            parts.append(((v - np.nanmean(v)) / (np.nanstd(v) or 1.0))[:, None])
        else:
            dummies = pd.get_dummies(col.astype("string"), drop_first=True, dtype=float)
            if dummies.shape[1]:
                parts.append(dummies.to_numpy())
    return np.hstack(parts)


def design_spec(df: pd.DataFrame, covariates) -> list[dict]:
    """What `_design_matrix` did to each covariate, so the same columns can be built for new rows."""
    spec = []
    for c in covariates:
        col = df[c]
        if pd.api.types.is_numeric_dtype(col) and col.nunique() > 8:
            v = col.to_numpy(dtype=float)
            spec.append(dict(name=c, kind="numeric", mean=float(np.nanmean(v)), sd=float(np.nanstd(v) or 1.0)))
        else:
            levels = [str(x) for x in pd.get_dummies(col.astype("string"), dtype=float).columns]
            spec.append(dict(name=c, kind="categorical", levels=levels))
    return spec


def _level_strings(col: pd.Series, levels) -> pd.Series:
    """Values as the strings the reference used; 1 and 1.0 are the same code."""
    s = col.astype("string")
    if pd.api.types.is_numeric_dtype(col) and not s.dropna().isin(levels).all():
        v = pd.to_numeric(col, errors="coerce")
        whole = v.dropna().mod(1).eq(0).all()
        alt = (v.astype("Int64") if whole else v.astype(float)).astype("string")
        if alt.dropna().isin(levels).sum() > s.dropna().isin(levels).sum():
            return alt
        alt = v.astype(float).astype("string")
        if alt.dropna().isin(levels).sum() > s.dropna().isin(levels).sum():
            return alt
    return s


def design_from_spec(df: pd.DataFrame, spec) -> tuple[np.ndarray, np.ndarray]:
    """(design matrix, usable rows) for new rows, built exactly as the reference's was."""
    parts, ok = [np.ones((len(df), 1))], np.ones(len(df), dtype=bool)
    for item in spec:
        col = df[item["name"]]
        if item["kind"] == "numeric":
            v = pd.to_numeric(col, errors="coerce").to_numpy(dtype=float)
            ok &= np.isfinite(v)
            parts.append(((v - item["mean"]) / item["sd"])[:, None])
        else:
            s = _level_strings(col, item["levels"])
            ok &= s.isin(item["levels"]).fillna(False).to_numpy(dtype=bool)
            if len(item["levels"]) > 1:
                parts.append(np.column_stack([(s == lev).fillna(False).to_numpy(dtype=float)
                                              for lev in item["levels"][1:]]))
    return np.hstack(parts), ok


def prepare(df: pd.DataFrame, features, transforms: dict | None = None, covariates=(),
            outlier_method: str = "none", outlier_threshold: float = 5.0,
            outlier_action: str = "remove", max_missing: float = 0.0) -> Prepared:
    """Build the standardised matrix the archetype fit runs on.

    transforms       {feature: "log1p" | "sqrt" | "none"}; a feature not named is
                     left as is.
    covariates       columns regressed out of every feature (ordinary least
                     squares; categorical covariates become dummies). The
                     residual is re-centred on the feature mean so adjusted
                     values keep readable units.
    outlier_method   "none" | "robust_z" (any feature beyond `threshold` robust
                     SDs from its median, MAD-scaled) | "mahalanobis" (squared
                     distance beyond the chi-square quantile at `threshold`,
                     given as a tail probability such as 0.001, two passes).
    outlier_action   "remove" drops the rows; "winsorize" (robust_z only) clips
                     each feature at the threshold and keeps every row.

    max_missing      the largest share of a row's features that may be missing
                     for the row to be kept. 0 (the default) keeps complete rows
                     only. Above 0, X holds NaN where a kept row lacks a feature
                     and the archetype fit counts the measured entries only;
                     every step here then works feature by feature on the rows
                     that have the feature. Covariates must always be present.
                     Mahalanobis outliers need complete rows.

    Archetypes sit at the extremes of the cloud, so a handful of bad values can
    place a vertex by themselves - which is why this step exists and why the
    number of rows it touches is always reported.

    An option or transform name not listed above raises, and so does an infinite value.
    """
    features = list(features)
    transforms = {f: "none" if t is None else t for f, t in dict(transforms or {}).items()}
    for f, t in transforms.items():
        if t not in TRANSFORMS:
            raise ValueError("transform of %r must be one of %s, not %r" % (f, TRANSFORMS, t))
    if outlier_method not in OUTLIER_METHODS:
        raise ValueError("outlier_method must be one of %s, not %r" % (OUTLIER_METHODS, outlier_method))
    if outlier_action not in OUTLIER_ACTIONS:
        raise ValueError("outlier_action must be one of %s, not %r" % (OUTLIER_ACTIONS, outlier_action))
    covariates = [c for c in covariates if c not in features]
    need = features + covariates
    complete = df[need].notna().all(axis=1).to_numpy()
    if max_missing > 0:
        if outlier_method == "mahalanobis":
            raise ValueError("mahalanobis outliers need complete rows: use robust_z or max_missing=0")
        have = df[features].notna().to_numpy()
        usable = (1.0 - have.mean(axis=1) <= max_missing) & have.any(axis=1)
        if covariates:
            usable &= df[covariates].notna().all(axis=1).to_numpy()
        if usable.sum() > complete.sum():
            return _prepare_missing(df, features, transforms, covariates, outlier_method,
                                    outlier_threshold, outlier_action, usable, complete)
    cand = np.flatnonzero(complete)
    sub = df.iloc[cand]
    V = np.array(sub[features], dtype=float)   # an owned copy: pandas may hand back a read-only view
    _check_infinite(sub, V, features, covariates)
    for j, f in enumerate(features):
        t = transforms.get(f, "none")
        if t in ("log1p", "sqrt") and np.nanmin(V[:, j]) < 0:
            raise ValueError("cannot apply %s to %r: it has negative values" % (t, f))
        V[:, j] = _forward(V[:, j], t)

    info = dict(n_input=len(df), n_incomplete=int(len(df) - len(cand)),
                covariates=list(covariates))
    adjust = None
    if covariates:
        D = _design_matrix(sub, covariates)
        beta, *_ = np.linalg.lstsq(D, V, rcond=None)
        fitted = D @ beta
        adjust = dict(spec=design_spec(sub, covariates), beta=beta, mean=V.mean(0))
        tss = ((V - V.mean(0)) ** 2).sum(0)
        info["covariate_r2"] = dict(zip(features, np.round(
            1 - ((V - fitted) ** 2).sum(0) / np.where(tss > 0, tss, 1), 4).tolist()))
        V = V - fitted + V.mean(0)

    V_all = V.copy()
    med = np.median(V, axis=0)
    mad = 1.4826 * np.median(np.abs(V - med), axis=0)
    mad = np.where(mad > 0, mad, np.std(V, axis=0))
    mad = np.where(mad > 0, mad, 1.0)
    score = np.zeros(len(V))
    flagged = np.zeros(len(V), dtype=bool)
    if outlier_method == "robust_z":
        rz = np.abs(V - med) / mad
        score = rz.max(axis=1)
        flagged = score > outlier_threshold
        if outlier_action == "winsorize":
            V = np.clip(V, med - outlier_threshold * mad, med + outlier_threshold * mad)
            info["n_winsorized_values"] = int((rz > outlier_threshold).sum())
    elif outlier_method == "mahalanobis":
        from scipy.stats import chi2

        cut = chi2.isf(float(outlier_threshold), df=V.shape[1])
        keep = np.ones(len(V), dtype=bool)
        for _ in range(2):  # second pass re-estimates the covariance without the first flags
            mu = V[keep].mean(0)
            cov = np.cov(V[keep], rowvar=False).reshape(V.shape[1], V.shape[1])
            inv = np.linalg.pinv(cov)
            diff = V - mu
            score = ((diff @ inv) * diff).sum(axis=1)
            keep = score <= cut
        flagged = ~keep
        outlier_action = "remove"

    remove = flagged if outlier_action == "remove" else np.zeros(len(V), dtype=bool)
    Vk = V[~remove]
    center = Vk.mean(axis=0)
    scale = Vk.std(axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    X = (Vk - center) / scale
    scaling = pd.DataFrame(dict(center=center, scale=scale,
                                transform=[transforms.get(f, "none") for f in features]),
                           index=features)
    info.update(n_candidates=len(cand), n_flagged=int(flagged.sum()),
                n_removed=int(remove.sum()), n_fit=len(X),
                outlier_method=outlier_method, outlier_action=outlier_action)
    return Prepared(X=np.ascontiguousarray(X), features=features, rows=cand[~remove],
                    scaling=scaling, values=pd.DataFrame(Vk, columns=features),
                    outlier_rows=cand[flagged], outlier_score=score,
                    candidate_rows=cand, info=info,
                    candidate_values=pd.DataFrame(V_all, columns=features), flagged=flagged,
                    adjust=adjust)


def _prepare_missing(df, features, transforms, covariates, outlier_method, outlier_threshold,
                     outlier_action, usable, complete) -> Prepared:
    """`prepare` when rows with some features missing are kept: the same steps, feature by feature."""
    cand = np.flatnonzero(usable)
    sub = df.iloc[cand]
    V = np.array(sub[features].apply(pd.to_numeric, errors="coerce"), dtype=float)
    _check_infinite(sub, V, features, covariates)
    for j, f in enumerate(features):
        t = transforms.get(f, "none")
        if t in ("log1p", "sqrt") and np.nanmin(V[:, j]) < 0:
            raise ValueError("cannot apply %s to %r: it has negative values" % (t, f))
        V[:, j] = _forward(V[:, j], t)
    have = np.isfinite(V)
    info = dict(n_input=len(df), n_incomplete=int(len(df) - complete.sum()),
                n_unusable=int(len(df) - len(cand)), n_rows_with_missing=int((~have.all(axis=1)).sum()),
                missing_share=float(1.0 - have.mean()),
                missing_by_feature=dict(zip(features, np.round(1.0 - have.mean(axis=0), 4).tolist())),
                covariates=list(covariates))
    adjust = None
    if covariates:
        D = _design_matrix(sub, covariates)
        beta = np.empty((D.shape[1], len(features)))
        mean = np.nanmean(V, axis=0)
        r2 = {}
        for j, f in enumerate(features):                 # each feature on the rows that have it
            ok = have[:, j]
            beta[:, j], *_ = np.linalg.lstsq(D[ok], V[ok, j], rcond=None)
            tss = ((V[ok, j] - mean[j]) ** 2).sum()
            r2[f] = round(float(1 - ((V[ok, j] - D[ok] @ beta[:, j]) ** 2).sum() / (tss if tss > 0 else 1)), 4)
        adjust = dict(spec=design_spec(sub, covariates), beta=beta, mean=mean)
        info["covariate_r2"] = r2
        V = V - D @ beta + mean

    V_all = V.copy()
    med = np.nanmedian(V, axis=0)
    mad = 1.4826 * np.nanmedian(np.abs(V - med), axis=0)
    mad = np.where(mad > 0, mad, np.nanstd(V, axis=0))
    mad = np.where(mad > 0, mad, 1.0)
    score = np.zeros(len(V))
    flagged = np.zeros(len(V), dtype=bool)
    if outlier_method == "robust_z":
        rz = np.abs(V - med) / mad
        score = np.nanmax(rz, axis=1)
        flagged = score > outlier_threshold
        if outlier_action == "winsorize":
            V = np.clip(V, med - outlier_threshold * mad, med + outlier_threshold * mad)
            info["n_winsorized_values"] = int((rz > outlier_threshold).sum())
    remove = flagged if outlier_action == "remove" else np.zeros(len(V), dtype=bool)
    Vk = V[~remove]
    center = np.nanmean(Vk, axis=0)
    scale = np.nanstd(Vk, axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    X = (Vk - center) / scale
    scaling = pd.DataFrame(dict(center=center, scale=scale,
                                transform=[transforms.get(f, "none") for f in features]),
                           index=features)
    info.update(n_candidates=len(cand), n_flagged=int(flagged.sum()),
                n_removed=int(remove.sum()), n_fit=len(X),
                outlier_method=outlier_method, outlier_action=outlier_action)
    return Prepared(X=np.ascontiguousarray(X), features=features, rows=cand[~remove],
                    scaling=scaling, values=pd.DataFrame(Vk, columns=features),
                    outlier_rows=cand[flagged], outlier_score=score,
                    candidate_rows=cand, info=info,
                    candidate_values=pd.DataFrame(V_all, columns=features), flagged=flagged,
                    adjust=adjust)


# --------------------------------------------------------------------------
# PCA
# --------------------------------------------------------------------------

@dataclass
class PCAResult:
    scores: np.ndarray        # n x d
    components: np.ndarray    # d x d, rows are PCs (unit loadings)
    explained: np.ndarray     # variance ratio per PC
    r_with_mean: float        # correlation of PC1 with the row mean of z-scores
    pc1_same_sign: float      # share of PC1 loadings with the majority sign
    variances: np.ndarray = None   # variance per PC (eigenvalues of the covariance)


def _cov(Xc: np.ndarray, ddof: int = 1) -> np.ndarray:
    """Covariance of centred columns. With NaN, each pair of columns over the rows that have both."""
    M = np.isfinite(Xc)
    if M.all():
        return (Xc.T @ Xc) / max(len(Xc) - ddof, 1)
    X0, Mf = np.where(M, Xc, 0.0), M.astype(float)
    return (X0.T @ X0) / np.maximum(Mf.T @ Mf - ddof, 1)


def pca_scores(Xc: np.ndarray, components: np.ndarray, variances: np.ndarray | None = None,
               noise: float = 0.0) -> np.ndarray:
    """Scores of centred rows on `components` (rows are PCs).

    A complete row is projected. A row with missing features gets the expected value of
    its scores given the features it has, under the PCA's own model: scores with variance
    `variances` (one per component) plus independent noise of variance `noise` on every
    feature (the mean variance of the components left out). In closed form
    s = L C_m (C_m' L C_m + noise I)^-1 x_m, with C_m the loadings of the measured features
    and L = diag(variances). A row with little to go on is pulled towards the centre, so a
    gap never turns a row into an extreme point. Plain least squares on the measured
    entries does: with 30% of entries missing it moved an archetype by tens of z units
    (checks/check_missing.py prints both).
    """
    M = np.isfinite(Xc)
    if M.all():
        return Xc @ components.T
    lam = np.ones(len(components)) if variances is None else np.asarray(variances, dtype=float)
    noise = max(float(noise), 1e-8 * float(lam.sum()) or 1e-8)
    LC = lam[:, None] * components
    S = np.empty((len(Xc), len(components)))
    patterns, which = np.unique(M, axis=0, return_inverse=True)
    which = np.ravel(which)
    for p, m in enumerate(patterns):          # one solve per pattern of missing features
        rows = np.flatnonzero(which == p)
        if m.all():
            S[rows] = Xc[rows] @ components.T
        else:
            Cm = components[:, m]
            G = Cm.T @ LC[:, m] + noise * np.eye(int(m.sum()))
            S[rows] = np.linalg.solve(G, Xc[np.ix_(rows, m)].T).T @ LC[:, m].T
    return S


def _kept_model(variances: np.ndarray, keep) -> tuple[np.ndarray, float]:
    """(variance of each kept component, mean variance of the ones left out)."""
    rest = np.delete(variances, list(keep))
    return variances[list(keep)], float(rest.mean()) if len(rest) else 0.0


def pca(X: np.ndarray) -> PCAResult:
    """PCA of the (already centred) standardised matrix, by its covariance or by SVD.

    X may hold NaN: the covariance is then pairwise-complete (each pair of features over
    the rows that have both) and negative eigenvalues, which such a matrix can have, are
    set to 0. `scores` of a row with gaps are its expected scores given the features it
    has (`pca_scores`, all components, no noise term); `fit_space` rescores such rows on
    the components it keeps.
    """
    has_nan = not np.isfinite(X).all()
    Xc = X - np.nanmean(X, axis=0)
    if Xc.shape[0] >= Xc.shape[1] or has_nan:
        evals, evecs = np.linalg.eigh(_cov(Xc))
        order = np.argsort(evals)[::-1]
        evals, comps = np.clip(evals[order], 0, None), evecs[:, order].T
    else:
        _, s, comps = np.linalg.svd(Xc, full_matrices=False)
        evals = s ** 2 / max(len(Xc) - 1, 1)
    # deterministic sign: the largest-magnitude loading of each PC is positive
    signs = np.sign(comps[np.arange(len(comps)), np.abs(comps).argmax(axis=1)])
    comps = comps * np.where(signs == 0, 1, signs)[:, None]
    scores = pca_scores(Xc, comps, evals)
    explained = evals / evals.sum() if evals.sum() > 0 else evals
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = float(np.corrcoef(scores[:, 0], np.nanmean(X, axis=1))[0, 1]) if X.shape[1] > 1 else 1.0
    same = float(max((comps[0] > 0).mean(), (comps[0] < 0).mean()))
    return PCAResult(scores=scores, components=comps, explained=explained,
                     r_with_mean=r, pc1_same_sign=same, variances=evals)


def scree_null(X: np.ndarray, n_perm: int = 20, seed: int = 0, max_rows: int = 20000,
               progress: bool = True) -> dict:
    """Scree of column-shuffled data: what PCA returns when the variables are unrelated.

    Each permutation shuffles every column independently, which keeps each
    variable's distribution and destroys all correlation between variables
    (Horn's parallel analysis). A component is worth keeping only when it
    explains more than the 95th percentile of the shuffled data at its rank.
    Returns the data's share of variance per PC (`real`), mean / q95 of the shuffled
    shares, and the number of PCs above q95 (counted from PC1 until the first that fails). With NaN in X both screes come
    from the pairwise-complete covariance.
    """
    rng = np.random.default_rng(seed)
    if len(X) > max_rows:   # the null's sampling noise is already tiny at this size
        X = X[np.sort(rng.choice(len(X), max_rows, replace=False))]
    sd = np.nanstd(X, axis=0)
    Xc = (X - np.nanmean(X, axis=0)) / np.where(sd > 0, sd, 1.0)
    n, d = Xc.shape
    real = np.clip(np.linalg.eigvalsh(_cov(Xc, 0))[::-1], 0, None)
    real = real / real.sum()
    null = np.empty((n_perm, d))
    for i in bar(range(n_perm), desc="scree null", progress=progress):
        Xp = rng.permuted(Xc, axis=0)       # with NaN, the gaps move with the values
        ev = np.clip(np.linalg.eigvalsh(_cov(Xp, 0))[::-1], 0, None)
        null[i] = ev / ev.sum()
    q95 = np.quantile(null, 0.95, axis=0)
    above = real > q95
    n_signal = int(d if above.all() else np.argmin(above))
    return dict(real=real, mean=null.mean(axis=0), q95=q95, n_signal=n_signal, n_perm=n_perm, n_rows=n)


def n_components_for(explained: np.ndarray, target: float = 0.9) -> int:
    return int(min(len(explained), np.searchsorted(np.cumsum(explained), target) + 1))


def fit_space(X: np.ndarray, space: str = "features", n_components: int | None = None,
              drop_pcs=()) -> tuple[np.ndarray, np.ndarray | None]:
    """The matrix the archetype fit runs in, plus the basis mapping it back to features.

    Returns (Xfit, basis). basis is None in feature space; in PCA space it is
    the (n_kept x n_features) loading matrix, so `Z_feature = Z_fit @ basis`.

    X may hold NaN. In feature space it is passed on as it is (the solver counts
    measured entries). In PCA space every row gets a complete set of scores: a
    row with gaps gets its expected scores given the features it has (`pca_scores`).
    """
    if space != "pca":
        return X, None
    res = pca(X)
    n_pcs = len(res.components)          # fewer than the features when there are fewer rows
    keep = [i for i in range(min(int(n_components or n_pcs), n_pcs)) if i not in set(drop_pcs)]
    if np.isfinite(X).all():
        return np.ascontiguousarray(res.scores[:, keep]), res.components[keep]
    # rows with gaps: expected scores on the kept components, so Xfit has no NaN
    scores = pca_scores(X - np.nanmean(X, axis=0), res.components[keep],
                        *_kept_model(res.variances, keep))
    return np.ascontiguousarray(scores), res.components[keep]

