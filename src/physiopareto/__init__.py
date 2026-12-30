"""Archetypal analysis and Pareto task inference for physiological data tables.

    prepare    transforms, covariate adjustment, outliers, z-score, PCA
    solver     the archetype fit
    select     how many archetypes: variance explained, IC, bootstrap stability
    test       is the polytope real: t-ratio permutation test
    pursue     a projection pushed towards a polytope (PCA with a triangularity term)
    localize   are the archetype positions localized: resamples against a copula null
    plot       figures of a fit (matplotlib)
    read       archetypes in original units, enrichment of held-out variables
    project    rows of another table on fixed archetypes
    floors     rows at an assay's detection limit, and what they do to the corners
    noise      how much of the polytope's size is measurement noise
    compare    do groups of rows (cases / controls, sites) sit nearer different archetypes
    simulate   cohorts with a known simplex
"""

# `prepare.prepare`, `project.project` and `pursue.pursue` are reached through their modules, so that the
# names `physiopareto.prepare`, `physiopareto.project` and `physiopareto.pursue` stay the modules.
from physiopareto import (
    compare,
    floors,
    localize,
    noise,
    plot,
    prepare,
    project,
    pursue,
    read,
    select,
    simulate,
    solver,
    test,
)
from physiopareto.compare import compare_groups
from physiopareto.floors import at_floor, detect_floors, floor_sensitivity, floor_summary
from physiopareto.localize import copula_null, localization_test
from physiopareto.noise import noise_inflation, noise_sd_from_repeats, polytope_size, reliability
from physiopareto.prepare import Prepared, fit_space, pca, scree_null
from physiopareto.project import simplex_weights
from physiopareto.pursue import Pursuit, pursuit_path
from physiopareto.read import (
    archetype_intervals,
    archetype_tables,
    distances,
    bin_enrichment,
    curve_enrichment,
    enrichment,
    kernel_enrichment,
    kernel_weights,
)
from physiopareto.select import archetype_errors, bootstrap_archetypes, error_ellipse, k_scan, suggest_k
from physiopareto.simulate import simulate_cohort, simulate_visits
from physiopareto.solver import Fit, completed, fit_archetypes, weights_on
from physiopareto.test import farthest_point_sample, summarize_significance, t_ratio, t_ratio_test

__all__ = [
    "Fit",
    "Prepared",
    "Pursuit",
    "archetype_errors",
    "archetype_intervals",
    "archetype_tables",
    "at_floor",
    "bin_enrichment",
    "bootstrap_archetypes",
    "compare",
    "compare_groups",
    "completed",
    "copula_null",
    "curve_enrichment",
    "detect_floors",
    "distances",
    "enrichment",
    "error_ellipse",
    "farthest_point_sample",
    "fit_archetypes",
    "fit_space",
    "floor_sensitivity",
    "floor_summary",
    "floors",
    "k_scan",
    "kernel_enrichment",
    "kernel_weights",
    "localization_test",
    "localize",
    "noise",
    "noise_inflation",
    "noise_sd_from_repeats",
    "pca",
    "plot",
    "polytope_size",
    "prepare",
    "project",
    "pursue",
    "pursuit_path",
    "read",
    "reliability",
    "scree_null",
    "select",
    "simplex_weights",
    "simulate",
    "simulate_cohort",
    "simulate_visits",
    "solver",
    "suggest_k",
    "summarize_significance",
    "t_ratio",
    "t_ratio_test",
    "test",
    "weights_on",
]
