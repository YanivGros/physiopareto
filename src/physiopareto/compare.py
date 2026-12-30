"""Comparing groups of rows on a fitted polytope.

    compare_groups      do the levels of a label (cases / controls, sites, sexes) sit nearer
                        different archetypes? A permutation test on the archetype weights:
                        one omnibus p, and one p per archetype and level
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from physiopareto._util import bar, bh


def _units(A: np.ndarray, labels: pd.Series, groups) -> tuple[np.ndarray, np.ndarray, int]:
    """Weights and label codes per exchangeable unit, and whether units are participants.

    With `groups`, a participant's weights are the mean over their rows, and the label must be
    the same on all of a participant's rows.
    """
    if groups is None:
        return A, labels.to_numpy(), 0
    g = pd.Series(np.asarray(groups), index=labels.index)
    per = labels.groupby(g, sort=False).nunique(dropna=True)
    if (per > 1).any():
        raise ValueError("the label changes within %d participants; compare_groups needs one label "
                         "per participant" % int((per > 1).sum()))
    codes, uniq = pd.factorize(g)
    G = len(uniq)
    Au = np.column_stack([np.bincount(codes, weights=A[:, j], minlength=G) for j in range(A.shape[1])])
    Au /= np.bincount(codes, minlength=G)[:, None]
    lu = labels.groupby(codes, sort=True).first().to_numpy()
    return Au, lu, int((np.bincount(codes) > 1).any())


def _stats(Au: np.ndarray, onehot: np.ndarray, n_lev: np.ndarray) -> tuple[float, np.ndarray]:
    """Pseudo-F of the weight vectors between levels, and level-minus-rest mean weight (L x k)."""
    N = len(Au)
    tot = Au.sum(axis=0)
    sums = onehot.T @ Au                                   # L x k
    means = sums / n_lev[:, None]
    rest = (tot - sums) / (N - n_lev)[:, None]
    grand = tot / N
    ssb = float((n_lev[:, None] * (means - grand) ** 2).sum())
    ssw = float(((Au - onehot @ means) ** 2).sum())
    L = len(n_lev)
    F = (ssb / (L - 1)) / (ssw / (N - L)) if ssw > 0 else np.inf
    return F, means - rest


def compare_groups(A: np.ndarray, labels, groups=None, n_perm: int = 999, seed: int = 0,
                   min_units: int = 5, progress: bool = True) -> dict:
    """Do the levels of `labels` sit in different places on the polytope? Permutation test on weights.

    `A` holds each row's weights on the k archetypes (a fit's `A`, or `solver.weights_on`).
    `labels` holds one level per row (strings, integers, booleans); rows with a missing label are
    left out, and a level with fewer than `min_units` units is left out too.

    Two statistics, both from the same shuffles of the labels across units:
    - omnibus: the pseudo-F of the weight vectors (between-level over within-level sum of
      squares, as in PERMANOVA with Euclidean distances on the weights). One p for "the levels
      differ somewhere on the polytope".
    - per archetype and level: the level's mean weight on the archetype minus the mean weight of
      the other units, two-sided, Benjamini-Hochberg adjusted across the table. With two levels
      only the second is reported (the first is its mirror).

    p = (b + 1) / (n_perm + 1). `groups` (a participant id per row): when a participant has
    several rows, units are participants (their weights averaged over their rows) and the
    shuffle moves participants; the label must not change within a participant.

    The weights come from a fit that saw every row, so the test is valid when the label was not
    among the fitted features; when it was, the difference is built in. A difference can come
    from a covariate that differs between the levels (age, sex, site): adjust for it in
    `prepare` or compare within its strata.

    Returns dict(omnibus=dict(statistic, p, n_units, levels, clustered),
                 table=DataFrame[archetype, level, n_units, mean_weight, rest_weight, diff, p, p_bh],
                 means=DataFrame levels x archetypes of mean weights).
    """
    A = np.asarray(A, dtype=float)
    n, k = A.shape
    lab = pd.Series(np.asarray(labels, dtype=object))
    if len(lab) != n:
        raise ValueError("labels has %d entries for %d rows" % (len(lab), n))
    keep = lab.notna().to_numpy()
    grp = None if groups is None else np.asarray(groups)[keep]
    Au, lu, clustered = _units(A[keep], lab[keep].astype(str).reset_index(drop=True), grp)
    levels, counts = np.unique(lu, return_counts=True)
    ok = levels[counts >= int(min_units)]
    if len(ok) < 2:
        raise ValueError("need at least two levels with %d units or more; have %s"
                         % (min_units, dict(zip(levels.tolist(), counts.tolist()))))
    sel = np.isin(lu, ok)
    Au, lu = Au[sel], lu[sel]
    codes = np.searchsorted(ok, lu)
    L = len(ok)
    onehot = np.eye(L)[codes]
    n_lev = onehot.sum(axis=0)

    F_obs, d_obs = _stats(Au, onehot, n_lev)
    rng = np.random.default_rng(seed)
    b_F = 0
    b_d = np.zeros_like(d_obs)
    for _ in bar(range(int(n_perm)), desc="group comparison", progress=progress):
        oh = onehot[rng.permutation(len(Au))]
        F, d = _stats(Au, oh, n_lev)
        b_F += F >= F_obs - 1e-12
        b_d += np.abs(d) >= np.abs(d_obs) - 1e-12
    p_F = (b_F + 1) / (int(n_perm) + 1)
    p_d = (b_d + 1) / (int(n_perm) + 1)

    means = pd.DataFrame(onehot.T @ Au / n_lev[:, None], index=pd.Index(ok, name="level"),
                         columns=["A%d" % j for j in range(k)])
    rows = []
    for li in range(L) if L > 2 else [1]:
        for j in range(k):
            rows.append(dict(archetype="A%d" % j, level=ok[li], n_units=int(n_lev[li]),
                             mean_weight=float(means.iloc[li, j]),
                             rest_weight=float(means.iloc[li, j] - d_obs[li, j]),
                             diff=float(d_obs[li, j]), p=float(p_d[li, j])))
    table = pd.DataFrame(rows)
    table["p_bh"] = bh(table["p"].to_numpy())
    table = table.sort_values(["p", "archetype"]).reset_index(drop=True)
    omnibus = dict(statistic=float(F_obs), p=float(p_F), n_units=int(len(Au)),
                   levels=dict(zip(ok.tolist(), n_lev.astype(int).tolist())), clustered=bool(clustered))
    return dict(omnibus=omnibus, table=table, means=means)
