"""manual-gigafitter: what function does the net after the fit learn for phi? -> learn_phi.json, plots/learn_phi.pdf
Needs learn_phi_cache.npz (learn_phi_cache.py, cluster: bash run.sh learn_phi_cache.py) and optionally learn_phi_gn.npz (learn_phi_gn.py); then numpy / scipy / sklearn only:
  bash run.sh learn_phi.py        (OMP_NUM_THREADS=8 for the gradient boosting)
Correction = net estimate - base-fit estimate [mrad]. NN3: runs 3_phi_16x16 seeds 1-3 against the plain fit (e_plain); deck Step 5: 10 seeds, net output against the deck's own
weighted fit (e_w). 12,126 test_disp tracks. Out-of-sample = rule / table / model fitted on a random half A, scored on the other half B; N_SPLIT random halvings.
R^2 = 1 - sum (y - p)^2 / sum (y - mean_B y)^2; "clipped" = y and p both clipped to the P1-P99 range of y over all tracks.
Simple rule (closed formula, inputs from the fit only): phi correction = a c + (-rho_phid sigma_phi / sigma_d) x 0.1 x S(d0, k sigma_d, edge)
  c = FastFit signed curvature [1/GeV], d0 [um], sigma_d [um]; S = posterior-mean shift of d0 [um] when the true d0 is flat in +-edge (truncated Gaussian)."""
import json
from pathlib import Path

import matplotlib
import numpy as np
from scipy.stats import norm, spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import evaluate as EV  # noqa: E402

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7})
HERE = Path(__file__).resolve().parent
N_SPLIT, NB1, NB2 = 8, 20, 10
Z = np.load(HERE / "learn_phi_cache.npz")
ok = Z["ok"]
g = lambda k: Z[k][..., ok]
X = Z["X"][ok]
ep, ew, pt, d0f, c = g("e_plain"), g("e_w"), g("pt"), g("d0_fit"), X[:, 0]
nn3s, dks = g("nn3"), g("deck")  # [3, N], [10, N] corrections of the net alone
n3, dc = nn3s.mean(0), dks.mean(0)
N = len(ep)
sdc, spc, rho = np.exp(X[:, 7]), np.exp(X[:, 6]), X[:, 63]  # sigma_d [cm], sigma_phi [rad], rho(phi, d) of the plain fit
sd = sdc * 1e4
fac = -rho * spc / sdc * 0.1  # mrad of phi per um of d0 correction along the fit error ellipse
y = dict(nn3=n3, deck=dc)
base = dict(nn3=ep, deck=ew)
s68 = EV.s68
# column names of the 70 NN3 inputs (gf.track_feats with chi2, gf.prep stat)
names = ["c", "eta", "phi_rel", "d0", "z0", "ls_kappa", "ls_phi", "ls_d", "ls_z0", "ls_tanl"] + [f"res{i}" for i in range(12)] + [f"mk{h}" for h in range(6)] + [f"r{h}" for h in range(6)] \
    + [f"z{h}" for h in range(6)] + [f"barrel{h}" for h in range(6)] + [f"lsA{h}" for h in range(6)] + [f"lsB{h}" for h in range(6)] + ["nhits"] \
    + [f"rho_{a}_{b}" for a, b in [("kappa", "phi"), ("kappa", "d"), ("kappa", "z0"), ("kappa", "tanl"), ("phi", "d"), ("phi", "z0"), ("phi", "tanl"), ("d", "z0"), ("d", "tanl"), ("z0", "tanl")]] + ["log_chi2_ndf"]
assert len(names) == 70
cand = {n: X[:, i] for i, n in enumerate(names)} | dict(abs_c=np.abs(c), pt_fit=g("pt_fit"), abs_d0=np.abs(d0f))
cand = {k: v for k, v in cand.items() if np.std(v) > 0}
LO = {t: np.percentile(y[t], [1, 99]) for t in y}  # (P1, P99) clipping range per net
rng = np.random.default_rng(11)
SPL = [(lambda p: (p[: N // 2], p[N // 2:]))(rng.permutation(N)) for _ in range(N_SPLIT)]  # split 0 = the canonical held-out half B
A0, B0 = SPL[0]


def r2(yy, p):
    return float(1 - np.sum((yy - p) ** 2) / np.sum((yy - yy.mean()) ** 2))


def r2c(t, yy, p):
    return r2(np.clip(yy, *LO[t]), np.clip(p, *LO[t]))


def edges(x, n):
    return np.unique(np.quantile(x, np.linspace(0, 1, n + 1)[1:-1]))


def tab1(x, yy, A, B, n=NB1, f=np.median):
    e = edges(x[A], n)
    ia = np.searchsorted(e, x[A])
    med = np.array([f(yy[A][ia == k]) if (ia == k).any() else f(yy[A]) for k in range(len(e) + 1)])
    return med[np.searchsorted(e, x[B])]


def tab2(x1, x2, yy, A, B, n=NB2, f=np.median):
    e1, e2 = edges(x1[A], n), edges(x2[A], n)
    k = lambda i: np.searchsorted(e1, x1[i]) * (len(e2) + 1) + np.searchsorted(e2, x2[i])
    ka, gl = k(A), f(yy[A])
    med = {q: f(yy[A][ka == q]) for q in np.unique(ka) if (ka == q).sum() >= 5}
    return np.array([med.get(q, gl) for q in k(B)])


def lin(F, yy, A, B, clip=10):
    mu = np.median(F[A], 0)
    sc = 1.4826 * np.median(np.abs(F[A] - mu), 0) + 1e-12
    Zf = np.c_[np.clip((F - mu) / sc, -clip, clip), np.ones(len(F))]
    return Zf[B] @ np.linalg.lstsq(Zf[A], yy[A], rcond=None)[0]


def edge_shift(d0, sig, a):
    """posterior-mean shift of d0 [um] for a Gaussian measurement (sigma sig) of a true d0 that is flat in +-a; far outside: pull to the edge"""
    al, be = (-a - d0) / sig, (a - d0) / sig
    den = norm.cdf(be) - norm.cdf(al)
    return np.where(den > 1e-12, sig * (norm.pdf(al) - norm.pdf(be)) / np.maximum(den, 1e-300), np.clip(d0, -a, a) - d0)


def rule_fit(A):
    """a: OLS slope of -e_plain on c over tracks with |d0| < 1500 um of A; (k, edge): grid minimising s68 of e_plain + rule on A"""
    inn = A[np.abs(d0f[A]) < 1500]
    a = -np.sum(c[inn] * ep[inn]) / np.sum(c[inn] ** 2)
    best = None
    for k in (0.25, 0.3, 0.4, 0.5, 0.7, 1.0, 1.4):
        for ae in (1800, 1850, 1900, 1950, 2000, 2050, 2100):
            s = s68(ep[A] + a * c[A] + fac[A] * edge_shift(d0f[A], k * sd[A], ae))
            if best is None or s < best[0]:
                best = (s, k, ae)
    return dict(a=float(a), k=best[1], edge=best[2])


def rule_apply(P, parts=("c", "edge")):
    out = np.zeros(N)
    if "c" in parts:
        out += P["a"] * c
    if "edge" in parts:
        out += fac * edge_shift(d0f, P["k"] * sd, P["edge"])
    return out


def pearson_spearman(a, b, m):
    return dict(pearson=float(np.corrcoef(a[m], b[m])[0, 1]), spearman=float(spearmanr(a[m], b[m])[0]))


out = {}
core = np.abs(ep) <= 3 * s68(ep)
out["n_tracks"] = int(N)
out["core_definition"] = dict(rule="|e_plain| <= 3 x s68(e_plain)", s68_plain_mrad=s68(ep), n_core=int(core.sum()))

# ---------------- distribution of the corrections, seeds
dist = {}
for t in y:
    a = y[t] - y[t].mean()
    srt = np.sort(a ** 2)[::-1]
    dist[t] = dict(std_mrad=float(y[t].std()), half_width_central_68_mrad=s68(y[t]), p1_p50_p99_mrad=np.percentile(y[t], [1, 50, 99]).tolist(),
                   variance_share_top_1pct_of_tracks=float(srt[: N // 100].sum() / srt.sum()), n_top_1pct=int(N // 100),
                   frac_abs_gt_1mrad=float(np.mean(np.abs(y[t]) > 1)), std_mrad_without_top_1pct=float(np.sort(np.abs(a))[: N - N // 100].std()))
out["correction_distribution"] = dist
top1 = {t: np.abs(y[t] - y[t].mean()) >= np.sort(np.abs(y[t] - y[t].mean()))[-N // 100] for t in y}
sets = {"all": np.ones(N, bool), "core": core, "without_top1pct_of_either": ~(top1["nn3"] | top1["deck"])}
seeds = {}
for sn, m in sets.items():
    nn_pairs = [pearson_spearman(nn3s[i], nn3s[j], m) for i in range(3) for j in range(i + 1, 3)]
    dk_pairs = [pearson_spearman(dks[i], dks[j], m) for i in range(10) for j in range(i + 1, 10)]
    f = lambda L, k: [q[k] for q in L]
    seeds[sn] = dict(n=int(m.sum()),
                     nn3_pairs=nn_pairs,
                     deck_pairs=dict(pearson_mean=float(np.mean(f(dk_pairs, "pearson"))), pearson_min=float(np.min(f(dk_pairs, "pearson"))), pearson_max=float(np.max(f(dk_pairs, "pearson"))),
                                     spearman_mean=float(np.mean(f(dk_pairs, "spearman"))), spearman_min=float(np.min(f(dk_pairs, "spearman"))), n_pairs=len(dk_pairs)),
                     nn3_mean_vs_deck_mean=pearson_spearman(n3, dc, m),
                     deck_odd_vs_even_seed_means=pearson_spearman(dks[::2].mean(0), dks[1::2].mean(0), m))
out["seeds"] = seeds
out["seed_spread_mrad"] = dict(nn3_mean_std_over_seeds=float(nn3s.std(0).mean()), deck_mean_std_over_seeds=float(dks.std(0).mean()))

# ---------------- physics: the correction is a shift along the (d0, phi) fit error ellipse (H1) and where it comes from
d0c = {"nn3": g("nn3_d0").mean(0), "deck": g("deck_d0").mean(0)}  # d0 corrections [um] of the d0 nets (same tracks)
H1 = {t: fac * d0c[t] for t in y}
hyp = {}
for t in y:
    sl = float(np.sum(H1[t][A0] * y[t][A0]) / np.sum(H1[t][A0] ** 2))
    hyp[f"H1_{t}"] = dict(what="phi correction = -rho_phid (sigma_phi / sigma_d) x d0 correction of the same net family", slope_free_fit_on_A0=sl, r2_slope1_all_tracks=r2(y[t], H1[t]),
                          r2_slope1_all_tracks_clipped=r2c(t, y[t], H1[t]), r2_slope1_halfB0=r2(y[t][B0], H1[t][B0]), r2_slope1_core=r2(y[t][core], H1[t][core]),
                          r2_slope1_without_top1pct=r2(y[t][~top1[t]], H1[t][~top1[t]]), pearson_all=float(np.corrcoef(H1[t], y[t])[0, 1]), spearman_all=float(spearmanr(H1[t], y[t])[0]),
                          r2_free_slope_halfB0=r2(y[t][B0], sl * H1[t][B0]),
                          raw_pearson_phi_corr_vs_d0_corr=float(np.corrcoef(d0c[t], y[t])[0, 1]), d0_corr_std_um=float(d0c[t].std()), d0_corr_half_width_central_68_um=s68(d0c[t]))
inn_ = np.abs(d0f) < 1800
for t in y:
    hyp[f"H1_{t}"].update(r2_slope1_interior_abs_d0_lt_1800=r2(y[t][inn_], H1[t][inn_]), pearson_interior=float(np.corrcoef(H1[t][inn_], y[t][inn_])[0, 1]),
                          d0_corr_slope_on_c_interior_um_per_invGeV=float(np.polyfit(c[inn_], d0c[t][inn_], 1)[0]))
hyp["H1_cross_nn3_phi_vs_deck_d0"] = dict(r2_slope1=r2(n3, H1["deck"]), pearson=float(np.corrcoef(n3, H1["deck"])[0, 1]))
out["H1_ellipse_shift"] = hyp

# H4: more Gauss-Newton steps in the plain fit
try:
    G = np.load(HERE / "learn_phi_gn.npz")
    out["H4_more_gauss_newton_steps"] = dict(note="plain fit with N Gauss-Newton steps (N = 2 is the plain fit): s68 of the phi error [mrad] and of the d0 error [um], all 12,126 tracks",
                                             **{str(n): dict(s68_phi_mrad=s68(G[f"e_phi_{n}"][ok]), s68_d0_um=s68(G[f"e_d0_{n}"][ok])) for n in (2, 3, 4, 6, 10)})
except FileNotFoundError:
    out["H4_more_gauss_newton_steps"] = None

# regions: where the correction lives and what each piece buys (all tracks; NN3 / deck are not fitted here, rule parameters from A0 applied to everything)
P0 = rule_fit(A0)
R_all = rule_apply(P0)
reg = {"|d0_fit| < 1500 um": np.abs(d0f) < 1500, "1500-1800": (np.abs(d0f) >= 1500) & (np.abs(d0f) < 1800), "1800-2000": (np.abs(d0f) >= 1800) & (np.abs(d0f) < 2000),
       "2000-2200": (np.abs(d0f) >= 2000) & (np.abs(d0f) < 2200), ">= 2200": np.abs(d0f) >= 2200}
out["regions_in_fitted_d0"] = {k: dict(n=int(m.sum()), s68_plain=s68(ep[m]), s68_nn3=s68((ep + n3)[m]), s68_W=s68(ew[m]), s68_deck=s68((ew + dc)[m]), s68_rule_params_from_A0=s68((ep + R_all)[m]),
                                       variance_share_nn3_corr=float(np.sum((n3[m] - n3.mean()) ** 2) / np.sum((n3 - n3.mean()) ** 2)),
                                       variance_share_deck_corr=float(np.sum((dc[m] - dc.mean()) ** 2) / np.sum((dc - dc.mean()) ** 2))) for k, m in reg.items()}
inn = np.abs(d0f) < 1800
sl = lambda yy: float(np.polyfit(c[inn], yy[inn], 1)[0])
out["curvature_bias_interior"] = dict(note="slope of the error / correction on the FastFit signed curvature c [1/GeV] over tracks with |d0_fit| < 1800 um, [mrad per (1/GeV)]", n=int(inn.sum()),
                                      slope_e_plain=sl(ep), slope_e_W=sl(ew), slope_nn3_corr=sl(n3), slope_deck_corr=sl(dc),
                                      r2_nn3_corr_linear_in_c_interior=r2(n3[inn], np.polyval(np.polyfit(c[inn], n3[inn], 1), c[inn])), r2_deck_corr_linear_in_c_interior=r2(dc[inn], np.polyval(np.polyfit(c[inn], dc[inn], 1), c[inn])))
E = np.abs(d0f) >= 1800
fo = np.sign(d0f)
out["edge_behaviour"] = dict(note="median correction x sign(d0_fit) [mrad] in |d0_fit| bins [um]; the true d0 is flat in +-2000 um (max |d0_true| 2017 um)",
                             bins=[dict(lo=lo, hi=hi, n=int(((np.abs(d0f) >= lo) & (np.abs(d0f) < hi)).sum()), nn3=float(np.median((fo * n3)[(np.abs(d0f) >= lo) & (np.abs(d0f) < hi)])),
                                        deck=float(np.median((fo * dc)[(np.abs(d0f) >= lo) & (np.abs(d0f) < hi)])), rule=float(np.median((fo * R_all)[(np.abs(d0f) >= lo) & (np.abs(d0f) < hi)])))
                                   for lo, hi in [(0, 1000), (1000, 1500), (1500, 1800), (1800, 2000), (2000, 2200), (2200, 2600), (2600, 3500), (3500, 1e9)]])
lg = np.abs(X[:, 10:22:2]).max(1)
out["large_hit_residual_tracks"] = {f"max |transverse residual of the 6 hits| in {lo}-{hi} um": dict(n=int(m.sum()), std_nn3_corr_mrad=float(n3[m].std()), std_e_plain_mrad=float(ep[m].std()), corr_e_plain_vs_nn3_corr=float(np.corrcoef(ep[m], n3[m])[0, 1]))
                                    for lo, hi in [(0, 50), (50, 100), (100, 300), (300, 1e9)] for m in [inn & (lg >= lo) & (lg < hi)]}

# ---------------- out-of-sample explained variance over splits
def split_stat(fn, targets=("nn3", "deck")):
    """fn(t, A, B) -> prediction on B; returns per target R^2 raw / clipped over all splits and on split 0"""
    res = {}
    for t in targets:
        raw, clp = [], []
        for A, B in SPL:
            p = fn(t, A, B)
            raw.append(r2(y[t][B], p))
            clp.append(r2c(t, y[t][B], p))
        res[t] = dict(raw_mean=float(np.mean(raw)), raw_min=float(np.min(raw)), raw_max=float(np.max(raw)), clipped_mean=float(np.mean(clp)), clipped_min=float(np.min(clp)), clipped_max=float(np.max(clp)),
                      raw_split0=raw[0], clipped_split0=clp[0])
    return res


expl = {}
rules = {}
for A, B in SPL:
    rules[id(A)] = rule_fit(A)
RP = lambda A: rules[id(A)]
expl["rule_a_c (a fitted on A)"] = split_stat(lambda t, A, B: RP(A)["a"] * c[B])
expl["rule_edge (k, edge fitted on A)"] = split_stat(lambda t, A, B: rule_apply(RP(A), ("edge",))[B])
expl["rule_a_c + edge (closed formula, 3 numbers fitted on A)"] = split_stat(lambda t, A, B: rule_apply(RP(A))[B])
for t in y:
    expl[f"H1 slope 1 ({t} phi vs its own d0 net)"] = split_stat(lambda tt, A, B, t=t: H1[t][B], (t,))
mt = {}
for var in cand:
    mt[var] = {t: np.mean([r2c(t, y[t][B], tab1(cand[var], y[t], A, B, f=np.mean)) for A, B in SPL[:3]]) for t in y}
topv = sorted(mt, key=lambda v: -(mt[v]["nn3"] + mt[v]["deck"]))[:8]
out["table_1d_mean_clipped_r2_top8_over_3_splits"] = {v: mt[v] for v in topv}
for var in ("d0", "c", "res2"):
    expl[f"1D table 20 quantile bins, median, on {var}"] = split_stat(lambda t, A, B, var=var: tab1(cand[var], y[t], A, B))
    expl[f"1D table 20 quantile bins, mean, on {var}"] = split_stat(lambda t, A, B, var=var: tab1(cand[var], y[t], A, B, f=np.mean))
for v1, v2 in (("d0", "c"), ("d0", "res2"), ("c", "res2"), ("d0", "ls_d")):
    expl[f"2D table 10x10 quantile bins, mean, on ({v1}, {v2})"] = split_stat(lambda t, A, B, v1=v1, v2=v2: tab2(cand[v1], cand[v2], y[t], A, B, f=np.mean))
    expl[f"2D table 10x10 quantile bins, median, on ({v1}, {v2})"] = split_stat(lambda t, A, B, v1=v1, v2=v2: tab2(cand[v1], cand[v2], y[t], A, B))
expl["2D table 20x20 quantile bins, mean, on (d0, c)"] = split_stat(lambda t, A, B: tab2(cand["d0"], cand["c"], y[t], A, B, n=20, f=np.mean))
Xl = np.c_[X, np.abs(c)]
expl["linear on all 70 inputs + |c| (robust-scaled, clipped at 10 MAD), fitted on raw y"] = split_stat(lambda t, A, B: lin(Xl, y[t], A, B))
expl["linear on all 70 inputs + |c|, fitted on y clipped at P1-P99"] = split_stat(lambda t, A, B: lin(Xl, np.clip(y[t], *LO[t]), A, B))
from sklearn.ensemble import HistGradientBoostingRegressor as HGB  # noqa: E402

gb = lambda F, yy, A, B, it=300: HGB(max_iter=it, learning_rate=0.08, max_leaf_nodes=31).fit(F[A], yy[A]).predict(F[B])
expl["gradient boosting on all 70 inputs + |c|, fitted on y clipped at P1-P99"] = split_stat(lambda t, A, B: gb(Xl, np.clip(y[t], *LO[t]), A, B))
# forward selection of small input subsets for a gradient-boosting surrogate (on A0 with an inner split, clipped target)
inner = np.random.default_rng(3).permutation(A0)
Ai, Bi = inner[: len(inner) // 2], inner[len(inner) // 2:]
sub = {}
for t in y:
    yc, chosen, trace = np.clip(y[t], *LO[t]), [], []
    for _ in range(4):
        sc = {k: r2(yc[Bi], gb(np.c_[tuple(cand[q] for q in chosen + [k])], yc, Ai, Bi, 100)) for k in cand if k not in chosen}
        k = max(sc, key=sc.get)
        chosen.append(k)
        trace.append(dict(add=k, clipped_r2_inner=sc[k]))
    sub[t] = chosen
    out.setdefault("forward_selection_gbdt_inner_split_of_A0", {})[t] = trace
for t in y:
    for kk in (1, 2, 3, 4):
        F = np.c_[tuple(cand[q] for q in sub[t][:kk])]
        expl[f"gradient boosting on {kk} selected inputs {sub[t][:kk]} (selected for {t})"] = split_stat(lambda tt, A, B, F=F, t=t: gb(F, np.clip(y[t], *LO[t]), A, B, 200), (t,))
out["explained_out_of_sample"] = expl
out["table_note"] = "split 0 numbers are clean (selection / rule fit on A0 only); the other splits share tracks with A0 for the selected subsets"

# ---------------- what it buys: s68 on the held-out half B0 (all and per true-pT group) with paired bootstrap of the difference to the base fit
grp = {"all": np.ones(N, bool)} | {EV.BINS[i]: (pt >= EV.PT[i]) & (pt < EV.PT[i + 1]) for i in range(len(EV.BINS))}
mB = np.zeros(N, bool)
mB[B0] = True
meth = {"plain fit (e_plain)": ep, "NN3 seed mean": ep + n3, "W fit (e_w)": ew, "deck seed mean": ew + dc, "simple rule on plain fit": ep + R_all}
basef = {"NN3 seed mean": "plain fit (e_plain)", "deck seed mean": "W fit (e_w)", "simple rule on plain fit": "plain fit (e_plain)", "W fit (e_w)": "plain fit (e_plain)"}
brng = np.random.default_rng(5)
tab = {}
for gname, gm in grp.items():
    m = gm & mB
    row = dict(n_tracks_B0=int(m.sum()))
    for k, e in meth.items():
        row[k] = dict(s68_mrad=s68(e[m]))
        if k in basef:
            d, lo, hi = EV.boot(e[m], meth[basef[k]][m], brng)
            row[k].update(base=basef[k], diff_to_base_mrad=float(d), diff_ci95_lo=float(lo), diff_ci95_hi=float(hi), verdict="better" if hi < 0 else ("worse" if lo > 0 else "tie"))
    tab[gname] = row
allm = {gname: {k: s68(e[gm]) for k, e in meth.items() if k != "simple rule on plain fit"} | dict(n=int(gm.sum())) for gname, gm in grp.items()}
out["s68_heldout_half_B0_mrad"] = tab
out["s68_all_12126_tracks_mrad"] = allm
out["rule_parameters_A0"] = P0 | dict(units="a [mrad per 1/GeV]; k dimensionless (sigma_eff = k sigma_d); edge [um]")
out["simple_rule_formula"] = ("phi_corr [mrad] = a*c + (-rho_phid*sigma_phi[rad]/sigma_d[cm]) * 0.1 * S; S [um] = s*(pdf(al)-pdf(be))/(cdf(be)-cdf(al)), s = k*sigma_d[um], al = (-edge-d0)/s, be = (edge-d0)/s, "
                              "pulled to +-edge when the denominator < 1e-12; c = FastFit signed curvature [1/GeV]; d0 = fitted d0 [um]; rho_phid, sigma_phi, sigma_d from the plain fit covariance")

# ---------------- robustness over random half splits (gain = s68(base) - s68(base + correction), > 0 = better), all tracks and per pT group
rob = {}
def gains(corr_fn, basearr):
    rows = {gn_: [] for gn_ in grp}
    for A, B in SPL:
        cv = corr_fn(A, B)
        m = np.zeros(N, bool)
        m[B] = True
        cfull = np.zeros(N)
        cfull[B] = cv
        for gn_, gm in grp.items():
            rows[gn_].append(s68(basearr[gm & m]) - s68((basearr + cfull)[gm & m]))
    return {gn_: dict(gain_mean_mrad=float(np.mean(v)), gain_min_mrad=float(np.min(v)), gain_max_mrad=float(np.max(v)), n_splits=len(v), significant_every_split=bool(np.all(np.array(v) > 0)),
                      gain_mean_pct_of_base=float(100 * np.mean(v) / s68(basearr[grp[gn_]]))) for gn_, v in rows.items()}
rob["rule a*c"] = gains(lambda A, B: RP(A)["a"] * c[B], ep)
rob["rule edge"] = gains(lambda A, B: rule_apply(RP(A), ("edge",))[B], ep)
rob["rule a*c + edge (best simple rule)"] = gains(lambda A, B: rule_apply(RP(A))[B], ep)
rob["1D table on d0, 20 quantile bins, median (to NN3)"] = gains(lambda A, B: tab1(cand["d0"], n3, A, B), ep)
rob["2D table (d0, c) 10x10, mean (to NN3)"] = gains(lambda A, B: tab2(cand["d0"], cand["c"], n3, A, B, f=np.mean), ep)
rob["2D table (d0, c) 10x10, median (to NN3)"] = gains(lambda A, B: tab2(cand["d0"], cand["c"], n3, A, B), ep)
rob["surrogate: gradient boosting on 4 selected inputs, fitted to NN3 correction (clipped P1-P99), applied to e_plain"] = gains(lambda A, B: gb(np.c_[tuple(cand[q] for q in sub["nn3"])], np.clip(n3, *LO["nn3"]), A, B, 200), ep)
rob["surrogate: gradient boosting on all 70 inputs + |c|, fitted to NN3 correction (clipped), applied to e_plain"] = gains(lambda A, B: gb(Xl, np.clip(n3, *LO["nn3"]), A, B), ep)
rob["surrogate: gradient boosting on 4 selected inputs, fitted to deck correction (clipped), applied to e_W"] = gains(lambda A, B: gb(np.c_[tuple(cand[q] for q in sub["deck"])], np.clip(dc, *LO["deck"]), A, B, 200), ew)
rob["reference NN3 seed mean (not fitted here), same halves"] = gains(lambda A, B: n3[B], ep)
rob["reference deck seed mean (not fitted here), same halves, base W fit"] = gains(lambda A, B: dc[B], ew)
out["robustness_random_half_splits"] = rob
out["rule_parameters_per_split"] = [RP(A) for A, _ in SPL]
out["selected_gbdt_inputs"] = sub

# ---------------- headline
cb, H1n, H1d, rg = out["curvature_bias_interior"], hyp["H1_nn3"], hyp["H1_deck"], out["regions_in_fitted_d0"]
sd_, sn_ = out["seeds"], out["correction_distribution"]
tail = rg[">= 2200"]
hn = lambda k, t: expl[k][t]
RULE = "rule_a_c + edge (closed formula, 3 numbers fitted on A)"
GB4 = "gradient boosting on 4 selected inputs " + str(sub["nn3"]) + " (selected for nn3)"
rb = rob["rule a*c + edge (best simple rule)"]
out["headline"] = dict(
    function=(f"NN3 and deck both learn a shift of the fitted (d0, phi) along the fit error ellipse, phi correction = -rho_phid (sigma_phi / sigma_d) x d0 correction (NN3: R^2 {H1n['r2_slope1_all_tracks']:.3f} with slope 1 over all 12,126 tracks, "
              f"{H1n['r2_slope1_interior_abs_d0_lt_1800']:.2f} for |d0_fit| < 1800 um; deck: Pearson {H1d['pearson_all']:.2f}, free slope {H1d['slope_free_fit_on_A0']:.2f}, R^2 at slope 1 {H1d['r2_slope1_all_tracks']:.2f}), "
              f"and the shift has two parts: (1) a charge-signed curvature term, about {cb['slope_nn3_corr']:.1f} (NN3) / {cb['slope_deck_corr']:.1f} (deck) mrad per (1/GeV) x c for |d0_fit| < 1800 um, which undoes the plain fit's phi bias of {cb['slope_e_plain']:.2f} mrad per (1/GeV) x c, "
              f"and (2) a pull of tracks with |d0_fit| above about 1900 um back toward the +-2000 um limit of the true d0 (97 % of the raw variance of the correction lies on the {tail['n']} tracks with |d0_fit| >= 2200 um). "
              f"NN3 and deck are the same function in the bulk and at the edge (Spearman {sd_['all']['nn3_mean_vs_deck_mean']['spearman']:.2f} between the seed means over all tracks, Pearson {sd_['core']['nn3_mean_vs_deck_mean']['pearson']:.2f} on core tracks) but differ in size in the far tail "
              f"(|d0_fit| >= 2200 um, s68 of phi: plain {tail['s68_plain']:.1f}, NN3 {tail['s68_nn3']:.1f}, deck {tail['s68_deck']:.1f} mrad)."),
    s68=dict(heldout_half_B0_mrad=tab, all_12126_tracks_mrad=allm, note="B0 = 6,063 tracks (random half, rule fitted on the other half); diffs are s68(method) - s68(base), paired bootstrap 95 % interval; base of the rule and NN3 is the plain fit, of the deck the W fit. Simple rule: " + out["simple_rule_formula"]),
    robustness=dict(n_splits=N_SPLIT, gain_definition="s68(base) - s68(base + correction) on the held-out half [mrad], > 0 = better; significant only if > 0 on every split", results=rob,
                    verdict=f"best simple rule gains {rb['all']['gain_mean_mrad']:.3f} mrad ({rb['all']['gain_mean_pct_of_base']:.1f} % of s68), min {rb['all']['gain_min_mrad']:.3f}, max {rb['all']['gain_max_mrad']:.3f} over all tracks, significant on every split; "
                            f"significant in true pT 0-30 and 30-65 GeV only, not at >= 135 GeV (mean {rb['>=135']['gain_mean_mrad']:.4f} mrad: it worsens it)"),
    seeds=dict(pearson_and_spearman=out["seeds"], top_1pct_variance_share=dict(nn3=sn_["nn3"]["variance_share_top_1pct_of_tracks"], deck=sn_["deck"]["variance_share_top_1pct_of_tracks"], n_tracks=sn_["nn3"]["n_top_1pct"],
                                                                              comment="the top 1 % of tracks (121) carry this share of the variance of the seed-mean correction, so all-track Pearson values mostly measure those tracks; Spearman and the core / without-top-1 % rows do not"),
               seed_spread=out["seed_spread_mrad"]),
    explained={k: hn(k, t) for k, t in (("rule_a_c + edge (closed formula, 3 numbers fitted on A)", "nn3"), ("rule_a_c + edge (closed formula, 3 numbers fitted on A)", "deck"), ("H1 slope 1 (nn3 phi vs its own d0 net)", "nn3"),
                                        ("H1 slope 1 (deck phi vs its own d0 net)", "deck"), ("gradient boosting on all 70 inputs + |c|, fitted on y clipped at P1-P99", "nn3"), ("gradient boosting on all 70 inputs + |c|, fitted on y clipped at P1-P99", "deck"),
                                        ("linear on all 70 inputs + |c|, fitted on y clipped at P1-P99", "nn3"), ("linear on all 70 inputs + |c|, fitted on y clipped at P1-P99", "deck"))} | dict(
        note="all values out of sample over 8 random half splits (mean, min, max; split0 = canonical half); raw = R^2 on the unclipped correction, clipped = both clipped at P1-P99 of the correction; the full list (tables, subsets) is in explained_out_of_sample",
        models="closed formula: a c + ellipse shift of the truncated-prior d0 posterior (inputs c, d0_fit, sigma_d, sigma_phi, rho_phid); H1: the d0 net's correction; gradient boosting / linear: the 70 NN3 inputs + |c|, target clipped"),
    unexplained=[f"the size of the correction on the {tail['n']} tracks with |d0_fit| >= 2200 um (97 % of the raw variance): no surrogate reproduces it (raw R^2 of gradient boosting on all 70 inputs: {expl['gradient boosting on all 70 inputs + |c|, fitted on y clipped at P1-P99']['nn3']['raw_mean']:.2f} NN3, "
                 f"{expl['gradient boosting on all 70 inputs + |c|, fitted on y clipped at P1-P99']['deck']['raw_mean']:.2f} deck, trained on the clipped target), the closed formula overshoots there (raw R^2 {expl[RULE]['nn3']['raw_mean']:.1f}) and the deck corrects these tracks better than NN3 and than the formula",
                 f"inside |d0_fit| < 1800 um the correction depends on the hit residuals (res0, res2, res4, res6) beyond the curvature term: a 4-input boosting surrogate {sub['nn3']} reaches clipped R^2 {expl[GB4]['nn3']['clipped_mean']:.2f}, the closed formula {expl[RULE]['nn3']['clipped_mean']:.2f}; no closed form for this part",
                 "why the plain fit's phi error carries a bias proportional to the signed curvature (the nets only undo it)",
                 "whether the deck phi net follows its d0 net with slope 0.70 because of its tail behaviour or its training (not tested)",
                 f"the simple rule does not help at true pT >= 135 GeV (mean gain {rb['>=135']['gain_mean_mrad']:.4f} mrad): the fitted c is noisy there"])

# ---------------- figure
UN = dict(c="FastFit signed curvature $c$ [1/GeV]", d0="fitted $d_0$ [$\\mu$m]", res2="hit 2 transverse residual [$\\mu$m]")
fig = plt.figure(figsize=(6.4, 5.4), constrained_layout=True)
gs = fig.add_gridspec(2, 3)
col = {"nn3": "#7570b3", "deck": "#d95f02"}
lab = {"nn3": "NN3 (3 seeds)", "deck": "deck Step 5 (10 seeds)"}
xs = {"c": c, "d0": d0f, "res2": X[:, 12]}
for j, var in enumerate(("d0", "c", "res2")):
    ax = fig.add_subplot(gs[0, j])
    x = xs[var]
    e = edges(x, NB1)
    ix = np.searchsorted(e, x)
    xm = np.array([np.median(x[ix == k]) for k in range(len(e) + 1)])
    for t in y:
        q = np.array([np.percentile(y[t][ix == k], [16, 50, 84]) for k in range(len(e) + 1)])
        ax.plot(xm, q[:, 1], "-o", ms=2, color=col[t], label=lab[t])
        ax.fill_between(xm, q[:, 0], q[:, 2], color=col[t], alpha=0.18, lw=0)
    ax.plot(xm, [np.median(R_all[ix == k]) for k in range(len(e) + 1)], "k--", lw=0.8, label="closed formula")
    ax.axhline(0, color="gray", lw=0.5)
    ax.set_xlabel(UN[var])
    if j == 0:
        ax.set_ylabel(r"$\phi$ correction [mrad], median and 16-84 %")
        ax.legend(loc="upper left")
    ax.set_title("20 quantile bins")
ax = fig.add_subplot(gs[1, 0])
ed = np.array([1000, 1400, 1700, 1850, 1950, 2050, 2200, 2500, 3000, 4000])
ia = np.digitize(np.abs(d0f), ed)
xm = np.array([np.median(np.abs(d0f)[ia == k]) for k in range(1, len(ed)) if (ia == k).sum() > 10])
kk = [k for k in range(1, len(ed)) if (ia == k).sum() > 10]
for t, v in (("nn3", n3), ("deck", dc), ("rule", R_all)):
    ax.plot(xm, [np.median((fo * v)[ia == k]) for k in kk], "-o" if t != "rule" else "--", ms=2, color=col.get(t, "k"), lw=1 if t != "rule" else 0.8, label={"nn3": "NN3", "deck": "deck", "rule": "closed formula"}[t])
ax.axvline(2000, color="gray", lw=0.5)
ax.axhline(0, color="gray", lw=0.5)
ax.set_xlabel(r"$|d_0|$ fitted [$\mu$m]")
ax.set_ylabel(r"median $\phi$ correction $\times\,{\rm sign}(d_0)$ [mrad]")
ax.legend(loc="upper left")
ax.set_title("true $d_0$ flat in $\\pm$2000 $\\mu$m (line)")
for j, t in enumerate(("nn3", "deck")):
    ax = fig.add_subplot(gs[1, 1 + j])
    lim = np.percentile(np.abs(np.r_[y[t], H1[t]]), 99.5)
    ax.hexbin(H1[t], y[t], gridsize=40, extent=(-lim, lim, -lim, lim), bins="log", mincnt=1, cmap="viridis")
    ax.plot([-lim, lim], [-lim, lim], color="r", lw=0.6)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel(r"$-\rho_{\phi d}\,\sigma_\phi/\sigma_d \cdot \Delta d_0$ [mrad]")
    ax.set_ylabel(r"$\phi$ correction [mrad]")
    ax.set_title(("NN3" if t == "nn3" else "deck") + ": slope-1 $R^2$ " + f"{hyp['H1_' + t]['r2_slope1_all_tracks']:.2f}, r {hyp['H1_' + t]['pearson_all']:.2f}", fontsize=7)
(HERE / "plots").mkdir(exist_ok=True)
fig.savefig(HERE / "plots" / "learn_phi.pdf")
Path(HERE / "learn_phi.json").write_text(json.dumps(out, indent=1, default=float))
print(json.dumps({k: out[k] for k in ("seeds", "H1_ellipse_shift", "H4_more_gauss_newton_steps", "curvature_bias_interior", "s68_heldout_half_B0_mrad", "robustness_random_half_splits")}, indent=1, default=float)[:20000])
print(json.dumps({k: {t: round(v[t]["clipped_mean"], 3) for t in v} for k, v in expl.items()}, indent=1))
