"""A whole run as one config dict and a table of steps. No streamlit here.

The GUI and the script it exports both call this module, so they cannot drift apart:

    cfg = pipeline.default_config()          # JSON-serialisable, one section per step
    res = pipeline.run_all(cfg, ["prep", "space", "scan", "fit", "boot"])
    res["fit"].Z

A step is `fn(cfg, res, progress) -> value`, with the steps it needs (`needs`) and the part
of the config it reads (`key`). `step_hash(name, cfg)` changes when that part, or that of any
step upstream, changes: the GUI stores it beside each result and calls a result stale when it
no longer matches.

Cheap things derived from results are plain functions, not steps: `groups_of`, `meta_of`,
`tables`, `space_cfg`.
"""

import copy
import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

import physiopareto as pp
from physiopareto.pursue import Pursuit

# ---------------------------------------------------------------------------------------------
# config

_DEFAULTS = dict(
    # where the table comes from: "file" (path), "demo" (simulate_cohort) or "demo_visits"
    table=dict(source="demo", path=None,
               demo=dict(n=1000, d=6, k=3, noise=0.15, seed=1, missing=0.0, n_people=200, visits=5)),
    prepare=dict(features=[], transforms={}, covariates=[], outlier_method="robust_z",
                 outlier_threshold=5.0, outlier_action="remove", max_missing=0.0,
                 # principal components of the prepared table taken out of it, numbered from 1
                 drop_pcs=[]),
    # held_out: columns for enrichment; group: the participant id column for repeated visits
    roles=dict(held_out=[], group=None),
    scree=dict(n_perm=20, seed=0),
    # kind: "features" | "pca" | "pursuit"
    space=dict(kind="features", n_components=None,
               # from_path: take the plane of `lam` from the pursuit path instead of searching again
               pursuit=dict(lam=16.0, n_pcs=None, n_starts=5, seed=0, lams=[0, 4, 16, 64], from_path=False)),
    scan=dict(ks=[2, 3, 4, 5, 6], n_restarts=3, n_bootstrap=10, seed=42),
    fit=dict(k=3, method="pcha", delta=0.0, n_restarts=None, seed=42),
    boot=dict(n_boot=50, seed=0),
    test=dict(n_subsample=1000, n_iter=200, n_draws=3, seed=0, null="features",
              statistic="t_ratio", n_restarts=1),
    localize=dict(n_boot=100, n_null=99, statistic="entropy", seed=0),
    # methods: any of "spearman" (read.enrichment), "bin" (bin_enrichment), "curve" (curve_enrichment)
    enrich=dict(methods=["spearman"], n_bins=10, bin_size=0.1, fdr=0.1, n_perm=1000, seed=0),
    # label: a column that splits the rows into groups (compare.compare_groups on the weights)
    compare=dict(label=None, n_perm=999, min_units=5, seed=0),
    # floors / ceilings: {feature: limit in original units}
    floors=dict(floors={}, ceilings={}, min_share=0.02, tol=0.0, n_boot=20, seed=42),
    # source: "repeats" (within-participant SD, needs roles.group) or "manual" (sd: {feature: SD
    # of the measurement noise in SDs of the prepared column})
    noise=dict(source="repeats", sd={}, levels=[0.5, 1.0, 1.5, 2.0], n_sim=10, order=1, seed=0),
    # a second table placed on the fixed archetypes
    project=dict(source="demo", path=None, label="new cohort", max_missing=0.0,
                 demo=dict(rows_seed=2, alpha=[3.0, 0.8, 0.8], n=400)),
    # what the figures show; never changes a result
    # row_color: a feature or another column that colours the rows in the fit's figures
    view=dict(pcs=[0, 1], row_color=None, distance_variables=[], distance_bins=10,
              profile_variables=[], curve_variable=None, alpha=0.05,
              # the Visualise page: x, y and colour name a feature, "PC<i>" or a held-out column;
              # style "points" | "hexagons" | "mean"; error "sd" | "sem"; units "units" | "standardised"
              scatter_x=None, scatter_y=None, scatter_style="points", scatter_color=None, scatter_bins=10,
              scatter_error="sd", hist=None, hist_bins=40, vis_units="units"),
)


_FREE_DICTS = ("transforms", "floors", "ceilings", "sd")   # user-keyed dicts: replaced, not merged


def default_config() -> dict:
    return copy.deepcopy(_DEFAULTS)


def merge_config(cfg: dict | None) -> dict:
    """`cfg` on top of the defaults, section by section (a config saved by an older version loads)."""
    out = default_config()
    for sec, val in copy.deepcopy(cfg or {}).items():
        if isinstance(val, dict) and isinstance(out.get(sec), dict):
            for key, v in val.items():       # one level deeper, so a new default inside e.g. `demo` survives
                if isinstance(v, dict) and isinstance(out[sec].get(key), dict) and key not in _FREE_DICTS:
                    out[sec][key].update(v)
                else:
                    out[sec][key] = v
        else:
            out[sec] = val
    old = out["view"].pop("simplex_color", None)        # the name of row_color until 2026-12-27
    out["view"]["row_color"] = out["view"]["row_color"] or old
    return out


# ---------------------------------------------------------------------------------------------
# small derived things


@dataclass
class Space:
    """The matrix the archetypes are fitted in. `basis` takes fit coordinates back to features."""
    kind: str
    Xfit: np.ndarray
    basis: np.ndarray | None = None
    pursuit: Pursuit | None = None

    def to_features(self, Z: np.ndarray) -> np.ndarray:
        """Corners (k x m, or resamples x k x m) in standardised feature coordinates."""
        return Z if self.basis is None else Z @ self.basis


def read_table(path) -> pd.DataFrame:
    p = Path(path).expanduser()
    suffix = p.suffix.lower()
    if suffix in (".parquet", ".pq"):
        return pd.read_parquet(p)
    if suffix in (".tsv", ".txt"):
        return pd.read_csv(p, sep="\t")
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(p)
    return pd.read_csv(p)


def suggest_roles(profile: pd.DataFrame, n_rows: int | None = None) -> dict:
    """A first assignment from `prepare.profile_columns`: continuous columns as features,
    log1p where it is proposed, binary / categorical ones held out. With `n_rows`, an id column
    whose values repeat (at least 30 distinct, fewer than the rows) is the group: repeated visits."""
    kind = profile["kind"]
    features = [c for c in profile.index if kind[c] == "continuous"]
    ids = [c for c in profile.index if kind[c] == "id" and n_rows is not None
           and 30 <= int(profile.at[c, "n_unique"]) < n_rows]
    return dict(
        features=features,
        transforms={c: "log1p" for c in features if bool(profile.at[c, "suggest_log"])},
        held_out=[c for c in profile.index if kind[c] in ("binary", "categorical")],
        group=ids[0] if ids else None,
    )


def start_config(cfg: dict | None = None, table=None, features=None, log=None, held_out=None,
                 covariates=None, group=None, k=None) -> tuple[dict, pd.DataFrame]:
    """The config the app opens with, from the command line, and the table's column profile.

    `cfg` (a saved config, or None) with the named table and roles on top. Roles that neither
    gives come from `suggest_roles`; a column named in one role leaves its proposed one. Raises
    ValueError on a column the table does not have, or one named in two roles.
    """
    cfg = merge_config(cfg)
    if table is not None:
        cfg["table"].update(source="file", path=str(Path(table).expanduser().resolve()))
    res = run_all(cfg, ["profile"], progress=False)
    profile = res["profile"]
    p, r = cfg["prepare"], cfg["roles"]
    proposal = suggest_roles(profile, len(res["table"]))
    if not p["features"]:
        p.update(features=proposal["features"], transforms=proposal["transforms"])
        r.update(held_out=proposal["held_out"], group=proposal["group"])
    given = dict(features=features, held_out=held_out, covariates=covariates, group=[group] if group else None)
    named = [c for cols in given.values() for c in cols or []]
    twice = sorted({c for c in named if named.count(c) > 1})
    if twice:
        raise ValueError("named more than once: %s" % ", ".join(twice))
    p["features"] = features if features is not None else [c for c in p["features"] if c not in named]
    p["covariates"] = covariates if covariates is not None else [c for c in p["covariates"] if c not in named]
    r["held_out"] = held_out if held_out is not None else [c for c in r["held_out"] if c not in named]
    r["group"] = group or (None if r["group"] in named else r["group"])
    if log is not None:
        extra = [c for c in log if c not in p["features"]]
        if extra:
            raise ValueError("--log names columns that are not features: %s" % ", ".join(extra))
        p["transforms"] = {c: "log1p" for c in log}
    else:
        known = {**proposal["transforms"], **p["transforms"]} if features is not None else p["transforms"]
        p["transforms"] = {c: t for c, t in known.items() if c in p["features"]}
    missing = [c for c in p["features"] + p["covariates"] + r["held_out"] + [r["group"]]
               if c is not None and c not in profile.index]
    if missing:
        raise ValueError("no such column: %s. The table has: %s"
                         % (", ".join(missing), ", ".join(map(str, profile.index))))
    if k is not None:
        if k < 2:
            raise ValueError("--k must be at least 2")
        cfg["fit"]["k"] = k
    return cfg, profile


def describe(cfg: dict, profile: pd.DataFrame) -> str:
    """The columns with their role in `cfg`, as text. Column summaries only, no rows."""
    p, r = cfg["prepare"], cfg["roles"]
    role = {**{c: "held-out" for c in r["held_out"]}, **{c: "covariate" for c in p["covariates"]},
            **{c: "feature" for c in p["features"]}, r["group"]: "group"}
    out = profile[["kind", "missing_pct", "n_unique", "mean", "sd", "skew"]].copy()
    out.insert(0, "role", [role.get(c, "ignore") for c in profile.index])
    out.insert(1, "transform", [p["transforms"].get(c, "none") for c in profile.index])
    return out.to_string(float_format="%.3g")


def has_gaps(res: dict) -> bool:
    return bool(np.isnan(res["prep"].X).any())


def groups_of(cfg: dict, res: dict) -> np.ndarray | None:
    """One participant label per prepared row, or None when no group column is set."""
    col = cfg["roles"].get("group")
    if not col:
        return None
    return res["table"][col].to_numpy()[res["prep"].rows]


def meta_of(cfg: dict, res: dict, columns=None) -> pd.DataFrame:
    """The held-out columns on the prepared rows."""
    cols = list(columns if columns is not None else cfg["roles"]["held_out"])
    return res["table"].iloc[res["prep"].rows][cols].reset_index(drop=True)


def feature_values(prep, j: int) -> tuple[str, np.ndarray]:
    """(label, values) of prepared feature j in its units, on the transformed scale."""
    f = prep.features[j]
    t = prep.scaling.at[f, "transform"]
    name = f if t in (None, "none") else "%s(%s)" % (t, f)
    return name, prep.X[:, j] * prep.scaling.at[f, "scale"] + prep.scaling.at[f, "center"]


def vis_columns(cfg: dict, res: dict) -> dict:
    """What the Visualise page can plot, {name: (axis label, values on the prepared rows)}.

    The features of the prepared table (in their units, on the transformed scale, or standardised
    with view.vis_units; components removed in the preparation are out of both), its principal
    components, and the numeric held-out columns.
    """
    prep = res["prep"]
    out = {}
    standardised = cfg["view"]["vis_units"] == "standardised"
    for j, f in enumerate(prep.features):
        name, values = feature_values(prep, j)
        out[f] = ("%s (SD)" % name, prep.X[:, j]) if standardised else (name, values)
    pc = pp.pca(prep.X)
    for i in range(min(n_dims(prep), 10)):
        out["PC%d" % (i + 1)] = ("PC%d (%.0f%% of variance)" % (i + 1, 100 * pc.explained[i]), pc.scores[:, i])
    meta = meta_of(cfg, res)
    for c in meta.columns:
        if c not in out and pd.api.types.is_numeric_dtype(meta[c]):
            out[c] = (c, meta[c].to_numpy(dtype=float))
    return out


def cohort_of(res: dict) -> pd.DataFrame:
    """The features in original units on the prepared rows."""
    prep = res["prep"]
    return res["table"].iloc[prep.rows][prep.features]


def _capped(cfg: dict, n):
    """A number of components, no more than the table has left after `prepare.drop_pcs`."""
    left = len(cfg["prepare"]["features"]) - len(set(cfg["prepare"]["drop_pcs"]))
    return None if n is None else min(int(n), left)


def from_path(cfg: dict) -> bool:
    """Whether the pursued plane is the one the pursuit path found at this lam."""
    s = cfg["space"]
    p = s["pursuit"]
    return s["kind"] == "pursuit" and bool(p["from_path"]) and float(p["lam"]) in map(float, p["lams"])


def space_cfg(cfg: dict) -> dict | None:
    """The `space_cfg` argument of `t_ratio_test` for the chosen space."""
    s = cfg["space"]
    if s["kind"] == "pca":
        return dict(n_components=_capped(cfg, s["n_components"]), drop_pcs=())
    if s["kind"] == "pursuit":
        p = s["pursuit"]
        return dict(pursuit=dict(k=cfg["fit"]["k"], lam=p["lam"], n_pcs=_capped(cfg, p["n_pcs"]),
                                 n_starts=p["n_starts"], seed=p["seed"]))
    return None


def tables(res: dict) -> dict:
    """Archetypes as tables: `z` (SD), `units` (original units) and, with a bootstrap in `res`,
    `lo` / `hi` (95% of the refits, SD, arrays k x features) and `ulo` / `uhi` (units)."""
    fit, sp, prep = res["fit"], res["space"], res["prep"]
    z, units = pp.archetype_tables(fit, sp.basis, prep.scaling)
    out = dict(z=z, units=units)
    boot = res.get("boot")
    if boot is not None:
        out["lo"], out["hi"] = np.nanpercentile(sp.to_features(boot), [2.5, 97.5], axis=0)
        out["ulo"], out["uhi"] = pp.archetype_intervals(boot, sp.basis, prep.scaling)
    return out


def preparation_counts(res: dict) -> pd.DataFrame:
    """Rows left after each preparation step."""
    info = res["prep"].info
    rows = [("in the table", info.get("n_input")),
            ("with the features (and covariates) measured", info.get("n_candidates")),
            ("flagged as outliers", info.get("n_flagged")),
            ("removed", info.get("n_removed")),
            ("in the fit", info.get("n_fit"))]
    return pd.DataFrame([(a, b) for a, b in rows if b is not None], columns=["rows", "n"])


# ---------------------------------------------------------------------------------------------
# steps


def _table(cfg, res, progress):
    t = cfg["table"]
    d = t["demo"]
    if t["source"] == "file":
        return read_table(t["path"])
    if t["source"] == "demo_visits":
        df, _ = pp.simulate_visits(n_people=d["n_people"], visits=d["visits"], d=d["d"], k=d["k"],
                                   seed=d["seed"])
    else:
        df = pp.simulate_cohort(n=d["n"], d=d["d"], k=d["k"], noise=d["noise"], seed=d["seed"])
    if d.get("missing", 0) > 0:      # blank a share of the trait entries, never a whole row
        traits = [c for c in df.columns if c.startswith("trait_")]
        gone = np.random.default_rng(d["seed"]).random((len(df), len(traits))) < d["missing"]
        gone[gone.all(axis=1), 0] = False
        df[traits] = df[traits].mask(gone)
    return df


def _profile(cfg, res, progress):
    return pp.prepare.profile_columns(res["table"])


def _prep(cfg, res, progress):
    p = cfg["prepare"]
    if len(p["features"]) < 2:
        raise ValueError("choose at least two features")
    prep = pp.prepare.prepare(res["table"], p["features"], transforms=p["transforms"],
                              covariates=p["covariates"], outlier_method=p["outlier_method"],
                              outlier_threshold=p["outlier_threshold"],
                              outlier_action=p["outlier_action"], max_missing=p["max_missing"])
    return remove_pcs(prep, p["drop_pcs"]) if p["drop_pcs"] else prep


def remove_pcs(prep, drop):
    """The prepared table with principal components taken out (`drop` numbered from 1).

    Every row loses its scores on those components, so X keeps its features and their units
    but has no variance along the removed directions; all later steps see only this table.
    A row with gaps loses its expected scores given the features it has (`prepare.pca_scores`).
    `info` gains removed_pcs, removed_components (rows, in features), removed_explained and
    kept_components (the other components, a basis of what is left).
    """
    X = prep.X
    d = X.shape[1]
    idx = sorted({int(i) - 1 for i in drop})
    if idx[0] < 0 or idx[-1] >= d:
        raise ValueError("components to remove are numbered 1 to %d" % d)
    if d - len(idx) < 2:
        raise ValueError("removing %d of %d components leaves fewer than two dimensions" % (len(idx), d))
    pc = pp.pca(X)
    C = pc.components[idx]
    S = pp.prepare.pca_scores(X - np.nanmean(X, axis=0), C, *pp.prepare._kept_model(pc.variances, idx))
    info = dict(prep.info, removed_pcs=[i + 1 for i in idx], removed_components=C,
                removed_explained=np.asarray(pc.explained)[idx],
                kept_components=np.delete(pc.components, idx, axis=0))
    return replace(prep, X=X - S @ C, info=info)


def n_dims(prep) -> int:
    """Dimensions the prepared table varies in: its features less the removed components."""
    return prep.X.shape[1] - len(prep.info.get("removed_pcs", ()))


def _glance(cfg, res, progress):
    """A first look: the feature columns, transformed and z-scored, complete rows, nothing removed."""
    p = cfg["prepare"]
    if len(p["features"]) < 2:
        raise ValueError("choose at least two features")
    g = pp.prepare.prepare(res["table"], p["features"], transforms=p["transforms"], outlier_method="none")
    return dict(X=g.X, features=g.features, rows=g.rows, pca=pp.pca(g.X))


def _scree(cfg, res, progress):
    s = cfg["scree"]
    X = res["prep"].X
    return dict(null=pp.scree_null(X, n_perm=s["n_perm"], seed=s["seed"], progress=progress),
                pca=pp.pca(X))


def _space(cfg, res, progress):
    s = cfg["space"]
    X = res["prep"].X
    if s["kind"] == "pursuit":
        p = s["pursuit"]
        if from_path(cfg):
            pur = res["pursuit_path"]["fits"][float(p["lam"])]
            return Space("pursuit", pur.Xfit, pur.basis, pur)
        pur = pp.pursue.pursue(X, k=cfg["fit"]["k"], lam=p["lam"], n_pcs=_capped(cfg, p["n_pcs"]),
                               n_starts=p["n_starts"], seed=p["seed"], progress=progress)
        return Space("pursuit", pur.Xfit, pur.basis, pur)
    n = s["n_components"]
    if s["kind"] == "pca":           # a removed component has no variance: it is never a fit dimension
        n = min(int(n or X.shape[1]), n_dims(res["prep"]))
    Xfit, basis = pp.fit_space(X, s["kind"], n)
    return Space(s["kind"], Xfit, basis)


def _pursuit_path(cfg, res, progress):
    p = cfg["space"]["pursuit"]
    table, fits = pp.pursuit_path(res["prep"].X, k=cfg["fit"]["k"], lams=tuple(p["lams"]),
                                  n_pcs=_capped(cfg, p["n_pcs"]), n_starts=p["n_starts"], seed=p["seed"],
                                  progress=progress)
    return dict(table=table, fits=fits)


def _scan(cfg, res, progress):
    c = cfg["scan"]
    scan = pp.k_scan(res["space"].Xfit, ks=c["ks"], n_restarts=c["n_restarts"],
                     n_bootstrap=c["n_bootstrap"], seed=c["seed"], groups=groups_of(cfg, res),
                     progress=progress)
    return dict(scan=scan, pick=pp.suggest_k(scan))


def _fit(cfg, res, progress):
    f = cfg["fit"]
    sp = res["space"]
    if sp.kind == "pursuit":         # the pursuit's own fit: corners mix at least min_rows rows
        return sp.pursuit.fit
    return pp.fit_archetypes(sp.Xfit, f["k"], n_restarts=f["n_restarts"], seed=f["seed"],
                             delta=f["delta"], method=f["method"], progress=progress)


def _boot(cfg, res, progress):
    b, f = cfg["boot"], cfg["fit"]
    sp = res["space"]
    method = "pcha" if sp.kind == "pursuit" else f["method"]
    return pp.bootstrap_archetypes(sp.Xfit, res["fit"].Z, n_boot=b["n_boot"], seed=b["seed"],
                                   delta=f["delta"], groups=groups_of(cfg, res), method=method,
                                   progress=progress)


def _test(cfg, res, progress):
    t, f = cfg["test"], cfg["fit"]
    pursued = cfg["space"]["kind"] == "pursuit"
    table, nulls = pp.t_ratio_test(
        res["prep"].X, f["k"], space_cfg=space_cfg(cfg), n_subsample=t["n_subsample"],
        n_iter=t["n_iter"], n_draws=t["n_draws"], seed=t["seed"], delta=f["delta"],
        n_restarts=t["n_restarts"], groups=groups_of(cfg, res),
        method="pcha" if pursued else f["method"], null="features" if pursued else t["null"],
        statistic=t["statistic"], progress=progress)
    which = "varexpl" if t["statistic"] == "varexpl" else "t_ratio"
    return dict(table=table, nulls=nulls, summary=pp.summarize_significance(table, which))


def _localize(cfg, res, progress):
    c, f = cfg["localize"], cfg["fit"]
    return pp.localization_test(res["prep"].X, f["k"], n_boot=c["n_boot"], n_null=c["n_null"],
                                statistic=c["statistic"], seed=c["seed"], delta=f["delta"],
                                groups=groups_of(cfg, res), progress=progress)


def _enrich(cfg, res, progress):
    e = cfg["enrich"]
    fit, sp, prep = res["fit"], res["space"], res["prep"]
    meta = meta_of(cfg, res)
    if meta.shape[1] == 0:
        raise ValueError("choose at least one held-out variable")
    groups = groups_of(cfg, res)
    D = pp.distances(sp.Xfit, fit.Z, fit.A)
    out = dict(D=D, variables=list(meta.columns))
    if "spearman" in e["methods"]:
        out["stats"], out["prof"] = pp.enrichment(D, meta, X=prep.X, n_bins=e["n_bins"],
                                                  seed=e["seed"], groups=groups)
    if "bin" in e["methods"]:
        out["bin"] = pp.bin_enrichment(D, meta, bin_size=e["bin_size"], fdr=e["fdr"])
    if "curve" in e["methods"]:
        out["curve"], out["curves"] = pp.curve_enrichment(D, meta, groups=groups, n_perm=e["n_perm"],
                                                          fdr=e["fdr"], seed=e["seed"],
                                                          progress=progress)
    return out


def labels_of(cfg: dict, res: dict) -> pd.Series:
    """The group-comparison label on the prepared rows."""
    col = cfg["compare"]["label"]
    if not col:
        raise ValueError("choose a column that splits the rows into groups")
    if col in cfg["prepare"]["features"]:
        raise ValueError("%s is a fitted feature: its difference between groups is built in" % col)
    return res["table"][col].iloc[res["prep"].rows].reset_index(drop=True)


def _compare(cfg, res, progress):
    c = cfg["compare"]
    return pp.compare_groups(res["fit"].A, labels_of(cfg, res), groups=groups_of(cfg, res),
                             n_perm=c["n_perm"], seed=c["seed"], min_units=c["min_units"],
                             progress=progress)


def _floors_detect(cfg, res, progress):
    return pp.detect_floors(res["table"], cfg["prepare"]["features"], min_share=cfg["floors"]["min_share"])


def _floors(cfg, res, progress):
    c, f = cfg["floors"], cfg["fit"]
    prep, sp = res["prep"], res["space"]
    if not c["floors"] and not c["ceilings"]:
        raise ValueError("name at least one floor or ceiling")
    flags = pp.at_floor(res["table"], c["floors"], c["ceilings"], tol=c["tol"])
    kw = {} if sp.kind == "pursuit" else dict(method=f["method"], delta=f["delta"])
    names = prep.features if sp.basis is None else ["dim_%d" % (i + 1) for i in range(sp.Xfit.shape[1])]
    out = pp.floor_sensitivity(sp.Xfit, flags, f["k"], n_boot=c["n_boot"], seed=c["seed"],
                               groups=groups_of(cfg, res), rows=prep.rows, names=names,
                               progress=progress, **kw)
    out["summary"] = pp.floor_summary(flags.iloc[prep.rows])
    return out


def noise_sd(cfg: dict, res: dict) -> np.ndarray:
    """Measurement-noise SD per feature, in the units of the prepared matrix."""
    c = cfg["noise"]
    prep = res["prep"]
    if c["source"] == "manual":
        return np.array([float(c["sd"].get(f, 0.0)) for f in prep.features])
    groups = groups_of(cfg, res)
    if groups is None:
        raise ValueError("noise from repeats needs a group column (the participant id)")
    return pp.noise_sd_from_repeats(prep.X, groups)


def _noise(cfg, res, progress):
    c, f = cfg["noise"], cfg["fit"]
    X = res["prep"].X            # always feature space: the noise SD is per feature
    sd = noise_sd(cfg, res)
    out = pp.noise_inflation(X, f["k"], sd, levels=tuple(c["levels"]), n_sim=c["n_sim"],
                             seed=c["seed"], order=c["order"], progress=progress)
    out["noise_sd"] = sd
    out["reliability"] = pp.reliability(X, sd)
    return out


def _project(cfg, res, progress):
    c = cfg["project"]
    fit, sp, prep = res["fit"], res["space"], res["prep"]
    if c["source"] == "file":
        new = read_table(c["path"])
    else:                            # another draw from the demo's simplex, with another mix
        d = cfg["table"]["demo"]
        alpha = (list(c["demo"]["alpha"]) + [0.8] * d["k"])[:d["k"]]
        new = pp.simulate_cohort(n=c["demo"]["n"], d=d["d"], k=d["k"], noise=d["noise"], seed=d["seed"],
                                 rows_seed=c["demo"]["rows_seed"], alpha=alpha)
    comps, Z, Xref = sp.basis, fit.Z, sp.Xfit
    if comps is None and "kept_components" in prep.info:
        # feature space with components removed: the new rows are placed by the other components,
        # which takes the removed ones out of them too (a rotation of what is left, so no refit)
        comps = prep.info["kept_components"]
        Z, Xref = fit.Z @ comps.T, pp.completed(sp.Xfit, fit.A, fit.Z) @ comps.T
    placed = pp.project.project(new, prep, Z, components=comps, max_missing=c["max_missing"])
    A_ref = pp.simplex_weights(Xref, Z)
    out_ref = pp.project.outside_distance(Xref, A_ref, Z)
    grp = np.full(len(placed["rows"]), c["label"])
    names = ["A%d" % j for j in range(fit.k)]
    summary, tests = pp.project.projection_summary(A_ref, out_ref, placed["A"], placed["outside"], grp, names)
    return dict(placed=placed, A_ref=A_ref, out_ref=out_ref, groups=grp, summary=summary, tests=tests)


@dataclass(frozen=True)
class Step:
    fn: Callable
    needs: tuple | Callable     # step names, or cfg -> step names
    key: Callable               # cfg -> the JSON-serialisable part of the config this step reads
    slow: bool | Callable = False    # run on a button in the GUI; or cfg -> bool
    label: str = ""


def _fit_key(c):
    return c["fit"] if c["space"]["kind"] != "pursuit" else {"k": c["fit"]["k"]}


def _space_key(c):
    s = c["space"]
    if s["kind"] != "pursuit":
        return [s["kind"], s["n_components"]]
    key = ["pursuit", c["fit"]["k"], {a: s["pursuit"][a] for a in ("lam", "n_pcs", "n_starts", "seed")}]
    return key + ["from path"] if from_path(c) else key


STEPS: dict[str, Step] = {
    "table": Step(_table, (), lambda c: c["table"], label="table"),
    "profile": Step(_profile, ("table",), lambda c: None, label="column profile"),
    "glance": Step(_glance, ("table",), lambda c: [c["prepare"]["features"], c["prepare"]["transforms"]],
                   label="quick PCA"),
    "prep": Step(_prep, ("table",), lambda c: c["prepare"], label="preparation"),
    "scree": Step(_scree, ("prep",), lambda c: c["scree"], label="scree"),
    "space": Step(_space, lambda c: ("prep", "pursuit_path") if from_path(c) else ("prep",), _space_key,
                  slow=lambda c: c["space"]["kind"] == "pursuit" and not from_path(c), label="fit space"),
    "pursuit_path": Step(_pursuit_path, ("prep",),
                         lambda c: [c["fit"]["k"], {a: c["space"]["pursuit"][a] for a in ("lams", "n_pcs", "n_starts", "seed")}],
                         slow=True, label="pursuit path"),
    "scan": Step(_scan, ("space",), lambda c: [c["scan"], c["roles"]["group"]], slow=True, label="k scan"),
    "fit": Step(_fit, ("space",), _fit_key, label="archetype fit"),
    "boot": Step(_boot, ("fit",), lambda c: [c["boot"], c["roles"]["group"]], slow=True, label="bootstrap"),
    "test": Step(_test, ("prep",), lambda c: [c["test"], space_cfg(c), c["fit"], c["roles"]["group"]],
                 slow=True, label="t-ratio test"),
    "localize": Step(_localize, ("prep",),
                     lambda c: [c["localize"], c["fit"]["k"], c["fit"]["delta"], c["roles"]["group"]],
                     slow=True, label="localization test"),
    "enrich": Step(_enrich, ("fit",), lambda c: [c["enrich"], c["roles"]], slow=True, label="enrichment"),
    "compare": Step(_compare, ("fit",), lambda c: [c["compare"], c["roles"]["group"]], slow=True,
                    label="group comparison"),
    "floors_detect": Step(_floors_detect, ("table",), lambda c: [c["prepare"]["features"], c["floors"]["min_share"]],
                          label="floor detection"),
    "floors": Step(_floors, ("space",), lambda c: [c["floors"], c["fit"], c["roles"]["group"]],
                   slow=True, label="floor sensitivity"),
    "noise": Step(_noise, ("prep",), lambda c: [c["noise"], c["fit"]["k"], c["roles"]["group"]],
                  slow=True, label="measurement noise"),
    "project": Step(_project, ("fit",), lambda c: [c["project"], c["table"]["demo"]], slow=True,
                    label="projection"),
}


def needs(name: str, cfg: dict) -> tuple:
    """The steps `name` reads directly, with this config."""
    n = STEPS[name].needs
    return n(cfg) if callable(n) else n


def is_slow(name: str, cfg: dict) -> bool:
    """Whether the GUI runs this step only on a button, with this config."""
    s = STEPS[name].slow
    return s(cfg) if callable(s) else s


def upstream(name: str, cfg: dict) -> list[str]:
    """`name` and every step it needs, in running order."""
    out: list[str] = []

    def visit(n):
        for m in needs(n, cfg):
            visit(m)
        if n not in out:
            out.append(n)

    visit(name)
    return out


def step_hash(name: str, cfg: dict) -> str:
    """Changes when the config this step, or any step upstream of it, reads has changed."""
    parts = [[n, STEPS[n].key(cfg)] for n in upstream(name, cfg)]
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def run_step(name: str, cfg: dict, res: dict, progress: bool = True):
    """Run one step on the results in `res` (its upstream steps must be there) and store it."""
    missing = [n for n in needs(name, cfg) if n not in res]
    if missing:
        raise KeyError("step %r needs %s first" % (name, ", ".join(missing)))
    res[name] = STEPS[name].fn(cfg, res, progress)
    return res[name]


def run_all(cfg: dict, steps, progress: bool = True, res: dict | None = None) -> dict:
    """Run `steps` and everything upstream of them, in order. Returns {step: result}."""
    cfg = merge_config(cfg)
    res = {} if res is None else res
    order: list[str] = []
    for s in steps:
        order += [n for n in upstream(s, cfg) if n not in order]
    for n in order:
        if n not in res:
            run_step(n, cfg, res, progress)
    return res
