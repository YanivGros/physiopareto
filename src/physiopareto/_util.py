"""Small helpers shared by several modules."""

from __future__ import annotations

import os
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np

# set PHYSIOPARETO_JOBS to use fewer cores
N_JOBS = int(os.environ.get("PHYSIOPARETO_JOBS", "0")) or max(1, (os.cpu_count() or 2) - 1)


def bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values; NaN stays NaN and is left out of the family."""
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return out
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * len(pv) / (np.arange(len(pv)) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty_like(pv)
    adj[order] = np.clip(ranked, 0, 1)
    out[ok] = adj
    return out


def align(ref: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """Reorder the rows of Z to match ref (Hungarian assignment on squared distance)."""
    from scipy.optimize import linear_sum_assignment

    cost = ((ref[:, None, :] - Z[None, :, :]) ** 2).sum(axis=2)
    _, col = linear_sum_assignment(cost)
    return Z[col]


def bar(iterable, total: int | None = None, desc: str | None = None, progress: bool = True):
    """`iterable` wrapped in a tqdm progress bar on stderr, or unchanged when `progress` is False."""
    if not progress:
        return iterable
    from tqdm import tqdm

    it = tqdm(iterable, total=total, desc=desc, dynamic_ncols=True)
    report = _LISTENER.get()
    return it if report is None else _reported(it, report)


# called as report(desc, done, total) by every bar in this context; set by `listen`
_LISTENER: ContextVar = ContextVar("progress_listener", default=None)


@contextmanager
def listen(report):
    """Send the progress of every bar shown inside the block to `report(desc, done, total)` as well
    (total is None when unknown). The GUI draws it on the page; the terminal bar stays."""
    token = _LISTENER.set(report)
    try:
        yield
    finally:
        _LISTENER.reset(token)


def _reported(it, report):
    report(it.desc, 0, it.total)
    for i, x in enumerate(it):
        yield x
        report(it.desc, i + 1, it.total)


def run_parallel(tasks, total: int, n_jobs: int, desc: str | None = None,
                 progress: bool = True) -> list:
    """joblib `Parallel` over `delayed` tasks, results in task order, with a progress bar.

    The results are streamed (`return_as="generator"`) so the bar moves as tasks finish.
    """
    from joblib import Parallel

    gen = Parallel(n_jobs=n_jobs, return_as="generator")(tasks)
    return list(bar(gen, total=total, desc=desc, progress=progress))


def group_members(groups, n: int) -> list | None:
    """Row indices of each group (e.g. each participant), or None when `groups` is None.

    `groups` holds one label per row of the matrix (any hashable type, NaN not allowed).
    """
    if groups is None:
        return None
    import pandas as pd

    g = pd.Series(np.asarray(groups))
    if len(g) != n:
        raise ValueError("groups has %d labels for %d rows" % (len(g), n))
    if g.isna().any():
        raise ValueError("groups holds missing labels")
    codes, _ = pd.factorize(g)
    order = np.argsort(codes, kind="stable")
    return np.split(order, np.flatnonzero(np.diff(codes[order])) + 1)


def resample_index(rng: np.random.Generator, n: int, members: list | None = None) -> np.ndarray:
    """Row indices of one bootstrap resample.

    With `members` None, n rows drawn with replacement. Otherwise whole groups are drawn
    with replacement, as many as there are groups, and every row of a drawn group comes
    along, so a person's visits stay together and the resample has about n rows.
    """
    if members is None:
        return rng.integers(n, size=n)
    return np.concatenate([members[i] for i in rng.integers(len(members), size=len(members))])


def block_permutation(rng: np.random.Generator, members: list) -> np.ndarray:
    """A row permutation that moves whole groups: `X[perm]` gives each group the rows of
    another group with the same number of rows, in their order (visit 1 to visit 1).

    Groups are permuted within strata of equal size, so a person with three visits only
    trades places with other people who have three. A group alone in its stratum keeps its
    rows. Draw one per column for a column shuffle that keeps each person's visits together.
    """
    n = sum(len(m) for m in members)
    perm = np.empty(n, dtype=int)
    sizes = np.array([len(m) for m in members])
    for s in np.unique(sizes):
        idx = np.flatnonzero(sizes == s)
        src = idx[rng.permutation(len(idx))]
        for dst_g, src_g in zip(idx, src):
            perm[members[dst_g]] = members[src_g]
    return perm


def group_subsample(rng: np.random.Generator, members: list, m: int) -> np.ndarray:
    """Sorted row indices of whole groups, drawn in random order until at least m rows."""
    order = rng.permutation(len(members))
    sizes = np.array([len(members[g]) for g in order])
    n_take = int(np.searchsorted(np.cumsum(sizes), m) + 1)
    return np.sort(np.concatenate([members[g] for g in order[:n_take]]))
