"""Sanity of physiopareto.read: distances, simplex layout, archetypes in units, enrichment,
kernel enrichment, ParTI's first-bin enrichment, curve enrichment (smooth curves against
distance rank with a slope test), clustered p-values and the ramp / step label.

Solver-free: the archetypes are rows of the data matrix picked by hand, so their values in
units are known exactly.
Run from the repo root: uv run python checks/check_read.py
With --full (minutes) it also prints the curve test's rejection rate on pure-noise variables,
with and without repeated visits, and its power against bin_enrichment and enrichment.
"""

import sys
import time
import types

import numpy as np
import pandas as pd

from physiopareto import read as R
from physiopareto.prepare import fit_space, prepare
from physiopareto.simulate import simulate_cohort, simulate_visits
from physiopareto.solver import fit_archetypes, weights_on

FULL = "--full" in sys.argv

df = simulate_cohort(n=2000)
feats = [f"trait_{i}" for i in range(1, 9)] + ["skewed_trait"]
prep = prepare(df, feats, transforms={"skewed_trait": "log1p"})
X = prep.X

idx = [int(np.argmax(X[:, 0])), int(np.argmin(X[:, 0])), int(np.argmax(X[:, 1])), int(np.argmin(X[:, 1]))]
Z = X[idx]
fit = types.SimpleNamespace(Z=Z, k=4)

meta = df.iloc[prep.rows][["age", "sex", "dx", "session_id"]].reset_index(drop=True)
meta.loc[[3, 40, 41, 700, 1500], "age"] = np.nan
n = len(meta)
rng = np.random.default_rng(5)
ids = np.repeat(np.arange(n), rng.integers(1, 5, size=n))[:n]
rng.shuffle(ids)

# 1. distances, simplex_layout, archetypes in units, profiles --------------------
D = R.distances(X, Z)
d = float(np.abs(D - np.linalg.norm(X[:, None] - Z[None], axis=2)).max())
print(f"distances vs Euclidean: max |diff| = {d:.3g}")
assert d < 1e-6     # computed through |x|^2 - 2xz + |z|^2

A = np.random.default_rng(1).dirichlet(np.ones(4), size=500)
for k in (3, 4):
    Ak = A[:, :k] / A[:, :k].sum(1, keepdims=True)
    pos, corners = R.simplex_layout(Ak)
    pc = R.simplex_layout(np.eye(k))[0]
    print(f"simplex_layout k={k}: positions {pos.shape}, corners map to themselves "
          f"({np.abs(pc - corners).max():.2g})")
    assert pos.shape == (500, 2) and np.abs(pc - corners).max() < 1e-12

truth = df.iloc[prep.rows[idx]][feats].to_numpy()
_, units = R.archetype_tables(fit, None, prep.scaling)
d = float(np.abs(units.to_numpy() - truth).max())
Xp, basis = fit_space(X, "pca", len(feats))
_, units_p = R.archetype_tables(types.SimpleNamespace(Z=Xp[idx], k=4), basis, prep.scaling)
dp = float(np.abs(units_p.to_numpy() - truth).max())
print(f"archetype_tables: units vs the rows' raw values, feature space {d:.2g}, full PCA basis {dp:.2g}")
assert d < 1e-9 and dp < 1e-9
z, _ = R.archetype_tables(fit, None, prep.scaling)
assert np.allclose(R.z_to_units(z, prep.scaling).to_numpy(), truth)
print(f"archetype_profiles: A0 = {R.archetype_profiles(z)['A0']!r}")

# 2. enrichment ----------------------------------------------------------------
def first_bin_max_matches(label, stats, prof):
    """first_bin_max is True exactly where bin 0 of the returned profile is its highest bin."""
    key = ["archetype", "variable", "level"]
    top = prof.groupby(key)["value"].max().rename("top")
    first = prof[prof["bin"] == 0].set_index(key)["value"].rename("first")
    want = stats.join(pd.concat([top, first], axis=1), on=key)
    assert stats["first_bin_max"].dtype == bool
    assert np.array_equal(stats["first_bin_max"].to_numpy(), (want["first"] == want["top"]).to_numpy()), label
    sig = stats[(stats["p_bh"] < 0.05) & ~stats["is_control"]]
    print(f"enrichment {label}: {len(stats)} tests, {len(sig)} with p_bh < 0.05, "
          f"first_bin_max on {int(stats['first_bin_max'].sum())}")


for label, kw in (("no groups", {}), ("with groups", {"groups": ids})):
    s, p = R.enrichment(D, meta, X=X, seed=0, **kw)
    assert s["is_control"].any() and s["p_bh"].between(0, 1).all()
    first_bin_max_matches(label, s, p)
s, p = R.enrichment(D, meta, X=None, n_bins=5, seed=3, add_control=False)
assert not s["is_control"].any() and p["bin"].max() == 4
first_bin_max_matches("X=None, 5 bins, no control", s, p)

# 2b. bin_enrichment (ParTI's first bin against the rest) ---------------------------
from scipy import stats as sps

rng = np.random.default_rng(5)
mb = pd.DataFrame({
    "near_A0": -D[:, 0] + 0.5 * rng.normal(size=len(D)),          # rises towards archetype 0
    "noise": rng.normal(size=len(D)),
    "close_A1": np.where(D[:, 1] < np.quantile(D[:, 1], 0.15), "yes", "no"),
    "constant": np.ones(len(D)),
})
mb.loc[rng.choice(len(D), 100, replace=False), "near_A0"] = np.nan    # gaps: dropped per variable
be = R.bin_enrichment(D, mb)
print(f"bin_enrichment: {len(be)} tests, {int(be['significant'].sum())} significant at FDR 0.1")
r = be[(be["variable"] == "near_A0") & (be["archetype"] == "A0")].iloc[0]
v = mb["near_A0"].to_numpy(); ok = np.isfinite(v); m = int(round(ok.sum() * 0.1))
o = np.argsort(D[ok, 0])
assert r["n"] == ok.sum() and r["n_bin"] == m
assert np.isclose(r["p"], sps.mannwhitneyu(v[ok][o[:m]], v[ok][o[m:]]).pvalue)
assert r["significant"] and r["mean_diff"] > 0 and r["rho"] < 0 and r["rho_significant"]
c = be[(be["variable"] == "close_A1") & (be["level"] == "yes") & (be["archetype"] == "A1")].iloc[0]
hit = (mb["close_A1"] == "yes").to_numpy(); in_bin = int(hit[np.argsort(D[:, 1])[:c["n_bin"]]].sum())
assert np.isclose(c["p"], sps.hypergeom(len(D), hit.sum(), c["n_bin"]).sf(in_bin - 1))
assert c["significant"] and c["share_bin"] == 1.0 and c["rank_biserial"] < 0
assert set(be.loc[be["variable"] == "close_A1", "level"]) == {"yes"}     # two levels: the higher one
three = pd.DataFrame({"g": rng.choice(["a", "b", "c"], size=len(D))})
assert set(R.bin_enrichment(D, three)["level"]) == {"a", "b", "c"}       # more: every level (one-hot)
# pure noise: no raw p below 0.01 (BH runs over the whole continuous family, so the strong
# near_A0 rows can carry a noise p of ~0.06 under FDR 0.1: p_bh is read within its family)
assert (be.loc[be["variable"] == "noise", "p"] > 0.01).all()
assert (be.loc[be["variable"] == "constant", "p"] == 1).all()
for fam in ("continuous", "discrete"):                                       # BH within each family
    f = be[be["family"] == fam]
    assert np.allclose(f["p_bh"], R.bh(f["p"].to_numpy()))
assert len(R.bin_enrichment(D, mb[["noise"]], bin_size=0.05).query("archetype == 'A0'")) == 1

# 3. kernel weights and kernel enrichment -----------------------------------------
W, ls = R.kernel_weights(X, Z)
W2, ls2 = R.kernel_weights(X, Z, length_scale=2.5)
print(f"kernel_weights: automatic length scale {ls:.4f}; W {W.shape}")
assert ls2 == 2.5 and np.isfinite(W).all() and (W >= 0).all()
for glabel, kw in (("no groups", {}), ("with groups", {"groups": ids})):
    ke = R.kernel_enrichment(W, meta, n_perm=100, seed=0, progress=False, **kw)
    print(f"kernel_enrichment {glabel}: {len(ke)} rows")
    assert len(ke) > 0

# 3b. curve_enrichment: smooth curves against distance rank, slope test ------------------
def rank_quantile(Dj):
    return np.argsort(np.argsort(Dj, kind="stable"), kind="stable") / (len(Dj) - 1)


def direct_smoother(u, y, grid, h, w0=None):
    """Local-linear Gaussian fit by weighted least squares at every grid point: (value, slope)."""
    w0 = np.ones(len(u)) if w0 is None else w0
    out = np.empty((len(grid), 2))
    for i, g in enumerate(grid):
        sw = np.sqrt(w0 * np.exp(-0.5 * ((u - g) / h) ** 2))
        beta, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(u)), u - g]) * sw[:, None], y * sw, rcond=None)
        out[i] = beta
    return out[:, 0], out[:, 1]


# a fitted cohort of its own (one PCHA start, a second or two); the hand-picked corners above
# are not a simplex fit, so the weights on them are not clean
dfa = simulate_cohort(n=1000, seed=0)
Xa = prepare(dfa, feats, transforms={"skewed_trait": "log1p"}).X
fa = fit_archetypes(Xa, 4, n_restarts=1, n_jobs=1, progress=False)
Da, Aw = R.distances(Xa, fa.Z, fa.A), fa.A
n = len(Xa)
U = np.column_stack([rank_quantile(Da[:, j]) for j in range(4)])
sdw = Aw.std(axis=0)
rng = np.random.default_rng(21)
grid = np.linspace(0, 1, 41)
mc = pd.DataFrame({
    **{f"w{j}": Aw[:, j] + sdw[j] * rng.normal(size=n) for j in range(4)},
    "bump_A0": np.exp(-0.5 * ((U[:, 0] - 0.4) / 0.12) ** 2) + 0.3 * rng.normal(size=n),
    **{f"noise{i}": rng.normal(size=n) for i in range(3)},
    "type": np.where(rng.random(n) < np.where(U[:, 1] < 0.15, 0.7, 0.15), "b",
                     rng.choice(["a", "c"], size=n)),
})
ce, curves = R.curve_enrichment(Da, mc, n_perm=500, seed=0, progress=False)
shown = ce[ce["variable"].isin(["w0", "w1", "bump_A0", "noise0", "type"])]
print("curve_enrichment: %d rows; near_slope, effect, monotone_share, p, enriched / depleted" % len(ce))
for _, r in shown.iterrows():
    print(f"  {r['variable']:8s} {str(r['level'] if r['level'] is not None else ''):2s} {r['archetype']}: "
          f"{r['near_slope']:7.3f} {r['effect']:6.2f} {r['monotone_share']:5.2f} {r['p']:.4f} "
          f"{'E' if r['enriched'] else ' '}{'D' if r['depleted'] else ' '}")


def row(var, arch, level=None):
    sel = (ce["variable"] == var) & (ce["archetype"] == arch)
    sel &= (ce["level"] == level) if level is not None else ce["level"].isna()
    assert sel.sum() == 1, (var, arch, level)
    return ce[sel].iloc[0]


# (a) weight plus noise: enriched at its own archetype only
for j in range(4):
    own = row(f"w{j}", f"A{j}")
    assert own["enriched"] and own["near_slope"] < 0 and own["extreme_at_archetype"], j
    assert not any(row(f"w{j}", f"A{i}")["enriched"] for i in range(4) if i != j), j
# (b) a bump at mid distance: a significant near slope (rising), but not enriched
b = row("bump_A0", "A0")
assert b["significant"] and b["near_slope"] > 0 and not b["enriched"] and b["monotone_share"] < 0.6
# (c) pure noise: nothing significant in a family of noise (BH over a family that is mostly real
# signal is liberal, so the noise is judged on its own and, beside the signals, by its raw p)
assert (ce.loc[ce["variable"].str.startswith("noise"), "p"] > 0.01).all()
nz, _ = R.curve_enrichment(Da, pd.DataFrame({f"z{i}": rng.normal(size=n) for i in range(20)}),
                           n_perm=500, progress=False)
print(f"(c) 20 noise variables x 4 archetypes: smallest p {nz['p'].min():.4f}, "
      f"smallest p_bh {nz['p_bh'].min():.3f}, {int((nz['p'] < 0.05).sum())} of {len(nz)} below 0.05")
assert not nz["significant"].any()
# (d) a level concentrated near archetype 1 is enriched there for that level only
t = row("type", "A1", "b")
assert t["enriched"] and t["near_slope"] < 0 and t["effect"] > 0.2
assert not any(row("type", f"A{i}", "b")["enriched"] for i in (0, 2, 3))
assert not any(row("type", "A1", lv)["enriched"] for lv in ("a", "c"))
assert set(ce.loc[ce["family"] == "discrete", "level"]) == {"b", "a", "c"}
for fam, f in ce.groupby("family"):                                        # BH within family, as bin_enrichment
    assert np.allclose(f["p_bh"], R.bh(f["p"].to_numpy()))
assert ((ce["p"] > 0) & (ce["p"] <= 1)).all() and not ce["binned"].any()
print("curve_enrichment (a)-(d): own-archetype weights, mid bump, noise and a level as expected")

# (e) the linear functional gives the direct smoother's answer, on the data and on a permuted copy
h, near_u, y = 0.3, 0.3, mc["w0"].to_numpy()          # the defaults
val, slope = direct_smoother(U[:, 0], y, grid, h)
r0 = row("w0", "A0")
d_near = float(slope[grid <= near_u + 1e-12].mean())
print(f"(e) near_slope table {r0['near_slope']:.10f}, direct smoother {d_near:.10f}; "
      f"value_near {r0['value_near']:.10f} vs {val[0]:.10f}")
assert abs(r0["near_slope"] - d_near) < 1e-8 and abs(r0["value_near"] - val[0]) < 1e-8
assert abs(r0["value_far"] - val[-1]) < 1e-8
assert np.abs(curves["value"][("w0", None, "A0")] - val).max() < 1e-8
assert np.abs(curves["slope"][("w0", None, "A0")] - slope).max() < 1e-8
Lv, Ls, binned = R._curve_operator(U[:, 0], grid, h)
c0 = Ls[grid <= near_u + 1e-12].mean(axis=0)
gap = 0.0
for _ in range(5):
    yp = np.random.default_rng(_).permutation(y)
    gap = max(gap, abs(c0 @ yp - direct_smoother(U[:, 0], yp, grid, h)[1][grid <= near_u + 1e-12].mean()))
print(f"(e) functional on permuted copies vs smoother run on them: max |diff| = {gap:.2g}")
assert gap < 1e-8 and not binned
# the binned path (more than `exact_max` rows) is the same fit on 200 bin means, weighted by their counts
Lvb, Lsb, binned = R._curve_operator(U[:, 0], grid, h, exact_max=500)
b = (np.argsort(np.argsort(U[:, 0])) * 200) // n
cnt = np.bincount(b).astype(float)
vb, sb = direct_smoother(np.bincount(b, weights=U[:, 0]) / cnt, np.bincount(b, weights=y) / cnt, grid, h, cnt)
gb = max(np.abs(Lvb @ y - vb).max(), np.abs(Lsb @ y - sb).max())
print(f"(e) binned operators vs the smoother on 200 bin means: max |diff| = {gb:.2g}; "
      f"binned vs exact curve: max |diff| = {np.abs(Lvb @ y - val).max():.3g}")
assert binned and gb < 1e-8 and np.abs(Lvb @ y - val).max() < 0.1 * np.ptp(val)

n = len(D)
# (f) groups: whole participants are shuffled; missing values drop rows per variable
cg, _ = R.curve_enrichment(D, meta, groups=ids, n_perm=100, progress=False)
cn, _ = R.curve_enrichment(D, meta, n_perm=100, progress=False)
print(f"(f) groups: {len(cg)} rows (without groups {len(cn)}); n for age {int(cg.loc[cg['variable'] == 'age', 'n'].iloc[0])}")
assert len(cg) == len(cn) == 4 * 6 and cg["p"].between(0, 1).all()
assert (cg.loc[cg["variable"] == "age", "n"] == n - 5).all()
assert set(cg.loc[cg["variable"] == "session_id", "level"]) == {"ses-00A", "ses-01A", "ses-02A"}
# the variables and levels are those bin_enrichment tests
mbc = mb.drop(columns="constant")
cm, _ = R.curve_enrichment(D, mbc, n_perm=100, progress=False)
bm = R.bin_enrichment(D, mbc)
assert set(zip(cm["variable"], cm["level"].fillna(""))) == set(zip(bm["variable"], bm["level"].fillna("")))
assert "constant" not in set(R.curve_enrichment(D, mb, n_perm=100, progress=False)[0]["variable"])

if FULL:
    t0 = time.time()
    nperm = 1000

    def rate(p):
        p = np.asarray(p)
        return f"{(p < 0.05).mean():.3f} ({len(p)} tests, se {np.sqrt(.05 * .95 / len(p)):.3f})"

    # 1. rejection rate on pure noise, one row per person
    dfc = simulate_cohort(n=2000, seed=7)
    pc = prepare(dfc, feats, transforms={"skewed_trait": "log1p"})
    Xc = pc.X
    ic = [int(np.argmax(Xc[:, 0])), int(np.argmin(Xc[:, 0])), int(np.argmax(Xc[:, 1])), int(np.argmin(Xc[:, 1]))]
    Dc = R.distances(Xc, Xc[ic])
    nc = len(Xc)
    rng = np.random.default_rng(100)
    noise = pd.DataFrame({
        **{f"normal{i}": rng.normal(size=nc) for i in range(150)},
        **{f"lognormal{i}": np.exp(rng.normal(size=nc)) for i in range(50)},
        **{f"binary{i}": (rng.random(nc) < 0.3).astype(int) for i in range(100)}})
    tab, _ = R.curve_enrichment(Dc, noise, n_perm=nperm, progress=False)
    rc = {fam: tab.loc[tab["variable"].str.startswith(pre), "p"] for fam, pre in
          (("normal", "normal"), ("lognormal", "lognormal"), ("binary", "binary"))}
    for fam, p in rc.items():
        print(f"noise, one row per person, {fam}: raw p < 0.05 in {rate(p)}")
    allp = tab["p"]
    print(f"noise, all: {rate(allp)}; significant at FDR 0.1: {int(tab['significant'].sum())}; "
          f"{time.time() - t0:.0f} s")
    assert 0.03 < (allp < 0.05).mean() < 0.07

    # 2. repeated visits, a value constant within person
    for within in (0.15, 0.5):
        dfv, _ = simulate_visits(n_people=300, visits=4, within_sd=within, seed=3)
        Xv = dfv[[c for c in dfv.columns if c.startswith("trait_")]].to_numpy()
        Xv = (Xv - Xv.mean(0)) / Xv.std(0)
        iv = [int(np.argmax(Xv[:, 0])), int(np.argmin(Xv[:, 0])), int(np.argmax(Xv[:, 1]))]
        Dv = R.distances(Xv, Xv[iv])
        pid = dfv["participant_id"].to_numpy()
        pers = pd.factorize(pid)[0]
        rng = np.random.default_rng(200)
        nv = pd.DataFrame({f"person{i}": rng.normal(size=300)[pers] for i in range(200)})
        t1, _ = R.curve_enrichment(Dv, nv, n_perm=nperm, progress=False)
        t2, _ = R.curve_enrichment(Dv, nv, groups=pid, n_perm=nperm, progress=False)
        r1, r2 = (t1["p"] < 0.05).mean(), (t2["p"] < 0.05).mean()
        print(f"visits (300 people x 4, within SD {within}), value constant within person: "
              f"raw p < 0.05 without groups {rate(t1['p'])}, with groups {rate(t2['p'])}; "
              f"{time.time() - t0:.0f} s")
        assert r1 > r2 + 0.05 and 0.03 < r2 < 0.075

    # 3. power against bin_enrichment and enrichment: weight on archetype 0 plus noise
    dfp = simulate_cohort(n=600, seed=11)
    pp = prepare(dfp, feats, transforms={"skewed_trait": "log1p"})
    Xp_ = pp.X
    ip = [int(np.argmax(Xp_[:, 0])), int(np.argmin(Xp_[:, 0])), int(np.argmax(Xp_[:, 1])), int(np.argmin(Xp_[:, 1]))]
    Dp = R.distances(Xp_, Xp_[ip])
    wp = weights_on(Xp_, Xp_[ip])[:, 0]
    rng = np.random.default_rng(300)
    print("power at archetype 0, 100 variables = weight on A0 + noise of the given SD (in SDs of the weight), n = %d" % len(Xp_))
    print("  noise SD | curve p<.05  enriched@FDR.1 | bin p<.05  signif@FDR.1 | enrichment rho p<.05  p_bh<.1")
    power = []
    pws = {mult: pd.DataFrame({f"v{i}": wp + mult * wp.std() * rng.normal(size=len(wp)) for i in range(100)})
           for mult in (3, 6, 12)}
    for mult in (3, 6, 12):
        pw = pws[mult]
        c, _ = R.curve_enrichment(Dp, pw, n_perm=nperm, progress=False)
        c = c[c["archetype"] == "A0"]
        bn = R.bin_enrichment(Dp, pw)
        bn = bn[bn["archetype"] == "A0"]
        en, _ = R.enrichment(Dp, pw, add_control=False)
        en = en[en["archetype"] == "A0"]
        cp, cc = ((c["p"] < 0.05) & (c["near_slope"] < 0)).mean(), c["enriched"].mean()
        bp, bs = ((bn["p"] < 0.05) & (bn["mean_diff"] > 0)).mean(), (bn["significant"] & (bn["mean_diff"] > 0)).mean()
        ep, eb = ((en["p"] < 0.05) & (en["spearman_rho"] < 0)).mean(), ((en["p_bh"] < 0.1) & (en["spearman_rho"] < 0)).mean()
        power.append(cp)
        print(f"  {mult:8d} | {cp:11.2f} {cc:14.2f} | {bp:9.2f} {bs:12.2f} | {ep:20.2f} {eb:7.2f}")
    assert power[0] > 0.3 and power[0] > power[1] > power[2] - 0.02      # printed 0.77, 0.25, 0.11
    # 4. bandwidth x near: pure-noise rejection (1200 tests, cohort of part 1) next to power at A0
    print("bandwidth x near: raw p < 0.05 on pure noise, and power (p < .05 with near_slope < 0) at A0")
    print("  bandwidth  near | noise rate | power noise SD 3 | power noise SD 6")
    for bw, nr in ((0.2, 0.2), (0.3, 0.2), (0.3, 0.3), (0.3, 0.5)):
        nt, _ = R.curve_enrichment(Dc, noise, bandwidth=bw, near=nr, n_perm=nperm, progress=False)
        pw_rates = []
        for mult in (3, 6):
            c, _ = R.curve_enrichment(Dp, pws[mult], bandwidth=bw, near=nr, n_perm=nperm, progress=False)
            c = c[c["archetype"] == "A0"]
            pw_rates.append(((c["p"] < 0.05) & (c["near_slope"] < 0)).mean())
        print(f"  {bw:9.1f} {nr:5.1f} | {(nt['p'] < 0.05).mean():10.3f} | {pw_rates[0]:16.2f} | {pw_rates[1]:16.2f}")
    print(f"--full took {time.time() - t0:.0f} s")

# 4. clustered p-values and the ramp / step label ---------------------------------
rng = np.random.default_rng(11)
G = 60
g = np.repeat(np.arange(G), rng.integers(1, 5, size=G))
u = rng.normal(size=G)[g]
x = rng.normal(size=len(g)) + u
y = 0.3 * x + u + rng.normal(size=len(g))
p1, p2 = R._cluster_slope_p(x, y, g), R._participant_p(x, y, g)
print(f"_cluster_slope_p {p1:.4g}, _participant_p {p2:.4g} (G={G}, n={len(g)})")
assert 0 < p1 < 1 and 0 < p2 < 1
for fn in (R._cluster_slope_p, R._participant_p):
    assert np.isnan(fn(x[:5], y[:5], np.array([0, 0, 1, 1, 1])))
print("too few participants -> NaN in both")

cases = {
    "ramp across all bins": np.linspace(10, 1, 10),
    "step at the corner": np.array([10, 2, 1.8, 1.6, 1.4, 1.2, 1.0, 0.8, 0.6, 0.4]),
    "flat": np.full(10, 3.0),
    "mixed": np.array([5, 4, 5, 3, 4, 2, 3, 2, 3, 1.0]),
}
for want, m in cases.items():
    assert R._ramp_or_step(m) == want, (want, R._ramp_or_step(m))
print("_ramp_or_step: all four labels as expected")

print("ok")
