"""Test data: a cohort with a known archetype structure.

    simulate_cohort     rows = people, traits on a k-archetype simplex plus covariates
    simulate_visits     rows = person-visits: each person has a place on the simplex and
                        several visits scattered around it
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def simulate_cohort(n: int = 11000, d: int = 8, k: int = 4, noise: float = 0.15,
                    seed: int = 0, alpha=0.8, rows_seed: int | None = None) -> pd.DataFrame:
    """A cohort with a known k-archetype simplex, for calibrating the tests and timing the app.

    `seed` sets the archetypes. A second cohort on the same simplex keeps `seed` and passes
    `rows_seed` (other people, other noise) and, for another mix of the archetypes, `alpha`
    (the Dirichlet concentration: one number, or one per archetype).
    """
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(k, d)) * 2
    if rows_seed is not None:
        rng = np.random.default_rng(rows_seed)
    A = rng.dirichlet(np.broadcast_to(np.asarray(alpha, dtype=float), (k,)), size=n)
    X = A @ Z + noise * rng.normal(size=(n, d))
    # a few gross recording errors, so the outlier step has something to find
    bad = rng.choice(n, size=max(3, n // 400), replace=False)
    X[bad, rng.integers(d, size=len(bad))] += rng.choice([-1, 1], size=len(bad)) * 12
    df = pd.DataFrame(X, columns=["trait_%d" % (i + 1) for i in range(d)])
    df["skewed_trait"] = np.exp(rng.normal(size=n) + A[:, 0])
    df["session_id"] = rng.choice(["ses-00A", "ses-01A", "ses-02A"], size=n)
    df["age"] = 110 + 60 * A[:, 0] + rng.normal(scale=12, size=n)
    df["sex"] = rng.choice(["F", "M"], size=n)
    df["dx"] = (rng.random(n) < 0.05 + 0.35 * A[:, 1]).astype(int)
    df.insert(0, "participant_id", ["SIM_%05d" % i for i in range(n)])
    return df


def simulate_visits(n_people: int = 400, visits: int = 5, d: int = 6, k: int = 3,
                    within_sd: float = 0.15, seed: int = 0, corners_seed: int | None = None
                    ) -> tuple[pd.DataFrame, np.ndarray]:
    """Repeated visits on a known k-archetype simplex: (table, true corners k x d).

    Each person gets weights on the corners; each of their `visits` rows is the person's point
    plus Gaussian scatter of SD `within_sd` on every trait. The people are the independent
    units; a visit adds rows but little new information when `within_sd` is small.
    `corners_seed` fixes the corners on their own seed, so that cohorts drawn with different
    `seed` share them (new people, same simplex).
    """
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(k, d)) * 2
    if corners_seed is not None:
        Z = np.random.default_rng(corners_seed).normal(size=(k, d)) * 2
    A = rng.dirichlet(np.ones(k) * 0.8, size=n_people)
    person = np.repeat(np.arange(n_people), visits)
    X = (A @ Z)[person] + within_sd * rng.normal(size=(len(person), d))
    df = pd.DataFrame(X, columns=["trait_%d" % (i + 1) for i in range(d)])
    df.insert(0, "visit", np.tile(np.arange(visits), n_people))
    df.insert(0, "participant_id", ["SIM_%05d" % i for i in person])
    return df, Z
