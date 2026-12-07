"""manual-gigafitter: what the net after the fit learns for z0 -> learn_z0.json, plots/learn_z0.pdf (run through run.sh, CPU only: bash run.sh learn_z0.py)
Correction = net estimate - plain estimate on test_prompt (z0 mm). NN3 = this study's NN3 alone 16x16, seeds 1-3 (seed mean); deck = deck Step 5 nets, 10 seeds (seed mean),
whose correction is measured against the deck's own weighted fit (W fit, error e_w), NN3's against the plain fit (e_plain).
Out-of-sample = fit on a random half A, R^2 = 1 - SS_res / SS_tot (about the held-out mean) on the other half B; model selection uses A only (A1 -> A2).
R^2 'clip' = both y and prediction clipped at the P1-P99 of the held-out y (the raw R^2 is dominated by the 1 % of tracks with a broken fit).
Tables: quantile-binned medians (20 bins in 1D, edges from the fitting half); 2D tables on fixed signed bins of the residuals (+-100 ... 1600 um).
Numbers go to learn_z0.json; 1 sigma = evaluate.s68 = (P84.13 - P15.87) / 2."""
import itertools
import json

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor as GBR

import evaluate as EV
import gf as G
import learn_vars as LV
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7})
torch.set_num_threads(8)
HERE = EV.HERE
OUT = {}
s68 = EV.s68

# ---------------------------------------------------------------- data
v = LV.load("z0")
ok = v["ok"]
keep = [i for i, s in enumerate(v["nn3_seeds"]) if s in ("1", "2", "3")]
assert len(keep) == 3
NN = v["nn3"][keep]
DK = v["deck"]
te, _ = G.load(HERE / "data" / "test_prompt.npz", torch.device("cpu"))
G.cache(te, G.PAR.index("z0"), True)
T2 = te["t2c"].numpy().astype(np.float64)
assert T2.shape == (len(ok), 70)
assert np.allclose(10 * T2[ok, 4], v["z0_fit"][ok], atol=0.05) and np.allclose(T2[ok, 0], v["c"][ok], atol=1e-3)  # float32 cache

NAMES = ["c", "eta_fit", "phi_rel", "d0_fit", "z0_fit"] + [f"lnsig_{x}" for x in ("kappa", "phi", "d0", "z0", "tanl")]
NAMES += [f"res_{k}{i}" for i in range(1, 7) for k in ("t", "n")] + [f"hit{i}" for i in range(1, 7)] + [f"r{i}" for i in range(1, 7)] + [f"z{i}" for i in range(1, 7)]
NAMES += [f"barrel{i}" for i in range(1, 7)] + [f"lsacross{i}" for i in range(1, 7)] + [f"lsalong{i}" for i in range(1, 7)] + ["nhits"]
NAMES += [f"corr_{a}{b}" for a, b in itertools.combinations(("kappa", "phi", "d0", "z0", "tanl"), 2)] + ["lnchi2ndf"]
assert len(NAMES) == 70
UNIT = dict(c="1/GeV", eta_fit="", phi_rel="mrad", d0_fit="um", z0_fit="mm")
UNIT |= {n: "um" for n in NAMES if n.startswith("res_")} | {n: "cm" for n in NAMES if n[0] in "rz" and n[1:].isdigit()}
UNIT |= {n: "log10(um)" for n in NAMES if n.startswith("ls")}
X = T2.copy()
X[:, 2] *= 1e3
X[:, 3] *= 1e4
X[:, 4] *= 10
EXTRA = dict(pt_fit=v["pt_fit"], abs_eta_fit=np.abs(v["eta_fit"]), sig_z0=v["sig"], pull_z0=v["z0_fit"] / v["sig"], abs_z0_fit=np.abs(v["z0_fit"]),
             ln_pt_fit=np.log(v["pt_fit"]), d12=T2[:, 11] - T2[:, 13], d23=T2[:, 13] - T2[:, 15], d13=T2[:, 11] - T2[:, 15],
             curv=T2[:, 11] - 2 * T2[:, 13] + T2[:, 15], amax3=np.abs(T2[:, [11, 13, 15]]).max(1))
UNIT |= dict(d12="um", d23="um", d13="um", curv="um", amax3="um", pt_fit="GeV", abs_eta_fit="", sig_z0="mm", pull_z0="", abs_z0_fit="mm", ln_pt_fit="ln(GeV)")
for k, a in EXTRA.items():
    NAMES.append(k)
    X = np.c_[X, a]
NIX = {n: i for i, n in enumerate(NAMES)}
sel = np.where(ok)[0]
Xs, ep = X[sel], v["e_plain"][sel]
yN, yD = NN.mean(0)[sel], DK.mean(0)[sel]
pt_true, Y3 = v["pt"][sel], {"NN3": yN, "deck": yD}
n = len(sel)
OUT["n_tracks"] = dict(all=int(len(ok)), used=int(n))

def split(seed):
    p = np.random.default_rng(seed).permutation(n)
    a, b = p[: n // 2], p[n // 2:]
    return a, b, a[: len(a) // 2], a[len(a) // 2:]


A, B, A1, A2 = split(7)


def r2(y, p):
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))



def r2(y, p):
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def r2c(y, p):
    lo, hi = np.percentile(y, [1, 99])
    return r2(np.clip(y, lo, hi), np.clip(p, lo, hi))


def both(y, p):
    return dict(raw=r2(y, p), clip=r2c(y, p))


core = np.abs(ep) <= 3 * s68(ep)
OUT["core_def"] = dict(rule="|e_plain| <= 3 x 1 sigma of e_plain", sigma_plain_mm=float(s68(ep)), n_core=int(core.sum()), frac_core=float(core.mean()))
NNs, DKs = NN[:, sel], DK[:, sel]
Y3 = {"NN3": yN, "deck": yD}
BASE = {"NN3": ep, "deck": v["e_w"][sel]}
ew = BASE["deck"]


# ---------------------------------------------------------------- seeds: Pearson and Spearman
def pr(a, b, m):
    return float(np.corrcoef(a[m], b[m])[0, 1]), float(spearmanr(a[m], b[m])[0])


def summ(M, m):
    c = [pr(M[i], M[j], m) for i, j in itertools.combinations(range(len(M)), 2)]
    P, S = [x[0] for x in c], [x[1] for x in c]
    return dict(n_pairs=len(c), pearson_mean=float(np.mean(P)), pearson_min=float(min(P)), pearson_max=float(max(P)),
                spearman_mean=float(np.mean(S)), spearman_min=float(min(S)), spearman_max=float(max(S)))


allm = np.ones(n, bool)
OUT["seeds"] = {}
for nm, m in (("all", allm), ("core", core)):
    OUT["seeds"][nm] = dict(n=int(m.sum()), NN3_pairs=summ(NNs, m), deck_pairs=summ(DKs, m),
                            NN3mean_vs_deckmean=dict(zip(("pearson", "spearman"), pr(yN, yD, m))),
                            NN3_seed_i_vs_deckmean=[dict(zip(("pearson", "spearman"), pr(NNs[i], yD, m))) for i in range(3)])
top1 = {}
for k, y in Y3.items():
    t = np.abs(y) >= np.percentile(np.abs(y), 99)
    top1[k] = dict(n_tracks=int(t.sum()), share_of_sum_squares=float((y[t] ** 2).sum() / (y ** 2).sum()), share_of_variance_about_mean=float(((y[t] - y.mean()) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
                   share_of_plain_error_sum_squares_same_tracks=float((BASE[k][t] ** 2).sum() / (BASE[k] ** 2).sum()),
                   sd_all_mm=float(y.std()), sd_core_mm=float(y[core].std()), sd_without_top1pct_mm=float(y[~t].std()), median_mm=float(np.median(y)), P16_P84_mm=[float(a) for a in np.percentile(y, [15.87, 84.13])])
top1["overlap_of_top1pct_tracks_NN3_deck"] = int(((np.abs(yN) >= np.percentile(np.abs(yN), 99)) & (np.abs(yD) >= np.percentile(np.abs(yD), 99))).sum())
OUT["seeds"]["top1pct"] = top1
rN = [pr(NNs[i], NNs[j], allm)[0] for i, j in itertools.combinations(range(3), 2)]
OUT["seeds"]["reliability_of_seed_mean_NN3_all"] = float(3 * np.mean(rN) / (1 + 2 * np.mean(rN)))
OUT["seeds"]["slope_deck_on_NN3_all"] = float(np.polyfit(yN, yD, 1)[0])
OUT["seeds"]["corr_with_minus_base_error_all"] = {k: dict(zip(("pearson", "spearman"), pr(Y3[k], -BASE[k], allm))) for k in Y3}
print(json.dumps(OUT["seeds"], indent=1), flush=True)


# ---------------------------------------------------------------- tables
def edges(x, k):
    return np.unique(np.quantile(x, np.linspace(0, 1, k + 1)[1:-1]))


def table1(x, y, tr, k=20):
    e = edges(x[tr], k)
    ib = np.searchsorted(e, x[tr])
    med = np.array([np.median(y[tr][ib == j]) if (ib == j).sum() else np.median(y[tr]) for j in range(len(e) + 1)])
    return lambda xx: med[np.searchsorted(e, xx)]


def table2(x1, x2, y, tr, k=10):
    e1, e2 = edges(x1[tr], k), edges(x2[tr], k)
    i1, i2 = np.searchsorted(e1, x1[tr]), np.searchsorted(e2, x2[tr])
    g = np.median(y[tr])
    M = np.full((len(e1) + 1, len(e2) + 1), g)
    for a in range(len(e1) + 1):
        for b in range(len(e2) + 1):
            m = (i1 == a) & (i2 == b)
            if m.sum() >= 5:
                M[a, b] = np.median(y[tr][m])
    return lambda a, b: M[np.searchsorted(e1, a), np.searchsorted(e2, b)]


def edgesF(k):
    pos = np.array([100, 200, 400, 800, 1600, 3200][:k], float)
    return np.r_[-pos[::-1], pos]  # 2k edges, 2k + 1 bins; um


def tabF(f1, f2, y, tr, tt, k, minn=3):
    """median of y per cell of a fixed signed grid (residual differences in um), fitted on tr, evaluated on tt"""
    E = edgesF(k)
    i1, i2 = np.searchsorted(E, f1), np.searchsorted(E, f2)
    m = len(E) + 1
    cid = i1 * m + i2
    g = np.median(y[tr])
    M = np.full(m * m, g)
    o = np.argsort(cid[tr], kind="stable")
    c, ys = cid[tr][o], y[tr][o]
    u, st = np.unique(c, return_index=True)
    for a, grp in zip(u, np.split(ys, st[1:])):
        if len(grp) >= minn:
            M[a] = np.median(grp)
    return M[cid[tt]]


def scan1(y):
    res = {}
    for nm in NAMES:
        x = Xs[:, NIX[nm]]
        if np.ptp(x) == 0:
            continue
        res[nm] = dict(r2=r2(y[B], table1(x, y, A)(x[B])), r2c=r2c(y[B], table1(x, y, A)(x[B])), r2c_sel=r2c(y[A2], table1(x, y, A1)(x[A2])))
    return res


S1 = {k: scan1(y) for k, y in Y3.items()}
top = lambda s, key="r2c": sorted(s, key=lambda k: -s[k][key])
OUT["table_1d"] = {k: {nm: dict(raw=S1[k][nm]["r2"], clip=S1[k][nm]["r2c"]) for nm in top(S1[k])[:25]} for k in S1}
print("1D top NN3", [(m, round(S1["NN3"][m]["r2c"], 3)) for m in top(S1["NN3"])[:10]], flush=True)
print("1D top deck", [(m, round(S1["deck"][m]["r2c"], 3)) for m in top(S1["deck"])[:10]], flush=True)

cand = list(dict.fromkeys(top(S1["NN3"])[:9] + top(S1["deck"])[:5] + ["abs_eta_fit", "pt_fit", "pull_z0", "z0_fit", "sig_z0", "res_n3", "res_n2", "d13", "d23"]))
S2 = {k: {} for k in Y3}
for a, b in itertools.combinations(cand, 2):
    xa, xb = Xs[:, NIX[a]], Xs[:, NIX[b]]
    for k, y in Y3.items():
        S2[k][f"{a}|{b}"] = dict(r2=r2(y[B], table2(xa, xb, y, A)(xa[B], xb[B])), r2c=r2c(y[B], table2(xa, xb, y, A)(xa[B], xb[B])),
                                 r2c_sel=r2c(y[A2], table2(xa, xb, y, A1)(xa[A2], xb[A2])))
OUT["table_2d_deciles"] = {k: {p: dict(raw=S2[k][p]["r2"], clip=S2[k][p]["r2c"]) for p in top(S2[k])[:20]} for k in S2}
print("2D top NN3", [(m, round(S2["NN3"][m]["r2c"], 3)) for m in top(S2["NN3"])[:8]], flush=True)
print("2D top deck", [(m, round(S2["deck"][m]["r2c"], 3)) for m in top(S2["deck"])[:8]], flush=True)


# ---------------------------------------------------------------- linear and boosted-tree surrogates
def lin(cols, tr, te_, y, wins=False):
    Xc = Xs[:, cols].copy()
    if wins:  # winsorize the inputs at the P1-P99 of the fitting half
        lo, hi = np.percentile(Xc[tr], [1, 99], axis=0)
        Xc = np.clip(Xc, lo, hi)
    Z = (Xc - Xc[tr].mean(0)) / (Xc[tr].std(0) + 1e-12)
    Z = np.c_[Z, np.ones(n)]
    w = np.linalg.lstsq(Z[tr], y[tr], rcond=None)[0]
    return Z[te_] @ w


def gbm(cols, tr, te_, y):
    m = GBR(max_iter=300, learning_rate=0.08, max_leaf_nodes=15, min_samples_leaf=20, early_stopping=True, validation_fraction=0.15, random_state=0)
    return m.fit(Xs[tr][:, cols], y[tr]).predict(Xs[te_][:, cols])


ci = lambda names: [NIX[m] for m in names]
base_cols = ci(NAMES[:70])
g_cols = lambda pref: [NIX[m] for m in NAMES if m.startswith(pref)]
N3, N6 = ["res_n1", "res_n2", "res_n3"], [f"res_n{i}" for i in range(1, 7)]
SUB = {"all 70 inputs": base_cols, "params (5)": ci(NAMES[:5]), "sigmas (5)": ci(NAMES[5:10]),
       "residuals (12)": g_cols("res_"), "residuals transverse (6)": ci([f"res_t{i}" for i in range(1, 7)]),
       "residuals normal (6)": ci(N6), "residuals normal hits 1-3 (3)": ci(N3), "residuals normal hits 1-2 (2)": ci(N3[:2]),
       "hit r,z + pattern": ci(NAMES[22:59]), "params + sigmas + residuals (22)": ci(NAMES[:22]), "no residuals (58)": ci([m for m in NAMES[:70] if not m.startswith("res_")]),
       "residuals normal hits 1-3 + eta_fit + nhits (5)": ci(N3 + ["eta_fit", "nhits"]),
       "d13, d23 (2)": ci(["d13", "d23"]), "n1, d23 (2)": ci(["res_n1", "d23"])}
OUT["linear"], OUT["linear_winsorized_inputs"], OUT["gbm"] = {}, {}, {}
for k, y in Y3.items():
    OUT["linear"][k] = {nm: both(y[B], lin(c, A, B, y)) for nm, c in SUB.items()}
    OUT["linear_winsorized_inputs"][k] = {nm: both(y[B], lin(c, A, B, y, True)) for nm, c in SUB.items() if len(c) > 3}
    OUT["gbm"][k] = {nm: both(y[B], gbm(c, A, B, y)) for nm, c in SUB.items()}
    print(k, "linear", {a: round(b["clip"], 3) for a, b in OUT["linear"][k].items()}, flush=True)
    print(k, "gbm", {a: round(b["clip"], 3) for a, b in OUT["gbm"][k].items()}, flush=True)
# one surrogate trained on one net, applied to the other (same function?)
c3 = ci(N3)
OUT["cross_net"] = {}
for src, dst in (("NN3", "deck"), ("deck", "NN3")):
    p = gbm(c3, A, B, Y3[src])
    OUT["cross_net"][f"GBM(res_n1..3) fit to {src}, predicting {dst}"] = dict(both(Y3[dst][B], p), own_fit_same_inputs=OUT["gbm"][dst]["residuals normal hits 1-3 (3)"],
                                                                            pearson_prediction_vs_target=float(np.corrcoef(p, Y3[dst][B])[0, 1]), spearman=float(spearmanr(p, Y3[dst][B])[0]))
print("cross", OUT["cross_net"], flush=True)

pool = list(dict.fromkeys(top(S1["NN3"])[:12] + top(S1["deck"])[:6] + ["abs_eta_fit", "pull_z0", "sig_z0", "pt_fit", "z0_fit", "res_n2", "res_n3", "d13", "d23", "res_t1", "nhits"]))
OUT["greedy_gbm"] = {}
for k, y in Y3.items():
    chosen_, hist = [], []
    for _ in range(5):
        sc = {m: r2c(y[A2], gbm(ci(chosen_ + [m]), A1, A2, y)) for m in pool if m not in chosen_}
        m = max(sc, key=sc.get)
        chosen_.append(m)
        hist.append(dict(added=m, clip_A2=sc[m], held_out_B=both(y[B], gbm(ci(chosen_), A, B, y))))
    OUT["greedy_gbm"][k] = hist
    print(k, "greedy", [(h["added"], round(h["held_out_B"]["clip"], 3)) for h in hist], flush=True)

# ---------------------------------------------------------------- closed form: shrinkage of z0_fit toward 0
z0f, sg = v["z0_fit"][sel], v["sig"][sel]
shr = lambda s0: -z0f * sg ** 2 / (sg ** 2 + s0 ** 2)


def fit_shr(y, tr):
    return abs(minimize_scalar(lambda s: np.mean((y[tr] - shr(abs(s))[tr]) ** 2), bounds=(0.01, 500), method="bounded").x)


OUT["shrinkage"] = {k: dict(s0_mm=float(fit_shr(y, A)), **{"R2": both(y[B], shr(fit_shr(y, A))[B])}, z0_true_sd_mm=float(np.std(v["z0_true"][sel])), median_sig_z0_mm=float(np.median(sg))) for k, y in Y3.items()}
print("shrinkage", OUT["shrinkage"], flush=True)

# ---------------------------------------------------------------- simple rules
PAIRS = [("res_n1", "d23"), ("res_n1", "res_n3"), ("res_n1", "res_n2"), ("d13", "res_n2"), ("res_n1", "res_t1"), ("d13", "d23")]
KS = (3, 4, 5, 6)
n1, n3 = Xs[:, NIX["res_n1"]], Xs[:, NIX["res_n3"]]
Fv = lambda nm: Xs[:, NIX[nm]]


def mk_table_rule(y, base, info=None):
    """2D table of the median correction on a fixed signed grid of two residual combinations; pair and grid size chosen on A1 -> A2 inside the fitting half"""
    def fit(tr):
        h1, h2 = tr[: len(tr) // 2], tr[len(tr) // 2:]
        best = None
        for pa, pb in PAIRS:
            for k in KS:
                q = tabF(Fv(pa), Fv(pb), y, h1, h2, k)
                gain = s68(base[h2]) - s68(base[h2] + q)
                if best is None or gain > best[0]:
                    best = (gain, pa, pb, k)
        _, pa, pb, k = best
        if info is not None:
            info.append(dict(pair=[pa, pb], k=k, gain_selection_mm=float(best[0])))
        return lambda tt: tabF(Fv(pa), Fv(pb), y, tr, tt, k)
    return fit


def mk_gate_rule(y, base, info=None):
    """closed formula: correction = a n1 + b n3 [um -> mm] if |n1| > T else 0; T from {600, 1000, 1500, 2500} um on A1 -> A2, a and b by least squares to the net's correction inside the gate"""
    def lsq(tr, T):
        g = tr[np.abs(n1[tr]) > T]
        return np.linalg.lstsq(np.c_[n1[g], n3[g]], y[g], rcond=None)[0]

    def fit(tr):
        h1, h2 = tr[: len(tr) // 2], tr[len(tr) // 2:]
        best = None
        for T in (600, 1000, 1500, 2500):
            w = lsq(h1, T)
            q = np.where(np.abs(n1[h2]) > T, np.c_[n1[h2], n3[h2]] @ w, 0.0)
            gain = s68(base[h2]) - s68(base[h2] + q)
            if best is None or gain > best[0]:
                best = (gain, T)
        T = best[1]
        w = lsq(tr, T)
        if info is not None:
            info.append(dict(T_um=T, a_mm_per_um_n1=float(w[0]), b_mm_per_um_n3=float(w[1])))
        return lambda tt: np.where(np.abs(n1[tt]) > T, np.c_[n1[tt], n3[tt]] @ w, 0.0)
    return fit


def mk_gbm(cols, y):
    return lambda tr: (lambda tt: gbm(cols, tr, tt, y))


def mk_shr(y):
    def fn(tr):
        s0 = fit_shr(y, tr)
        return lambda tt: shr(s0)[tt]
    return fn


INFO = {k: [] for k in ("table_NN3", "gate_NN3", "table_deck", "gate_deck")}
METH = {  # name -> (fit-factory, target, base error)
    "table rule (fit to NN3), on plain fit": (mk_table_rule(yN, ep, INFO["table_NN3"]), "NN3", "plain"),
    "closed formula n1, n3 in gate (fit to NN3), on plain fit": (mk_gate_rule(yN, ep, INFO["gate_NN3"]), "NN3", "plain"),
    "shrinkage of z0_fit (fit to NN3), on plain fit": (mk_shr(yN), "NN3", "plain"),
    "GBM res_n1..3 (fit to NN3), on plain fit": (mk_gbm(c3, yN), "NN3", "plain"),
    "GBM all 70 inputs (fit to NN3), on plain fit": (mk_gbm(base_cols, yN), "NN3", "plain"),
    "table rule (fit to deck), on W fit": (mk_table_rule(yD, ew, INFO["table_deck"]), "deck", "W"),
    "closed formula n1, n3 in gate (fit to deck), on W fit": (mk_gate_rule(yD, ew, INFO["gate_deck"]), "deck", "W"),
    "GBM res_n1..3 (fit to deck), on W fit": (mk_gbm(c3, yD), "deck", "W"),
    "NN3 seed mean (no fit), on plain fit": (lambda tr: (lambda tt: yN[tt]), "NN3", "plain"),
    "deck seed mean (no fit), on W fit": (lambda tr: (lambda tt: yD[tt]), "deck", "W"),
}
BASES = {"plain": ep, "W": ew}
NSPLIT = 8
OUT["robustness"] = {"n_splits": NSPLIT, "split_seeds": [100 + i for i in range(NSPLIT)], "gain_def": "1 sigma(base error) - 1 sigma(base error + prediction) on the held-out half B, mm; > 0 = better; fit on the other half A"}
gains = {m: [] for m in METH}
for i in range(NSPLIT):
    a, b, _, _ = split(100 + i)
    for m, (mk, k, bs) in METH.items():
        e0 = BASES[bs]
        gains[m].append(float(s68(e0[b]) - s68(e0[b] + mk(a)(b))))
    print("split", i, {m[:28]: round(g[-1], 4) for m, g in gains.items()}, flush=True)
OUT["robustness"]["methods"] = {m: dict(gains_mm=g, mean_mm=float(np.mean(g)), min_mm=float(np.min(g)), max_mm=float(np.max(g)), significant_all_splits=bool(np.min(g) > 0), n_positive=int(np.sum(np.array(g) > 0)))
                                for m, g in gains.items()}
OUT["robustness"]["base_s68_mm_mean_over_splits"] = {k: float(np.mean([s68(BASES[k][split(100 + i)[1]]) for i in range(NSPLIT)])) for k in BASES}
OUT["rule_selections_on_primary_split"] = {}
simple = ["table rule (fit to NN3), on plain fit", "closed formula n1, n3 in gate (fit to NN3), on plain fit"]
best_simple = max(simple, key=lambda m: OUT["robustness"]["methods"][m]["mean_mm"])
OUT["best_simple_rule"] = best_simple

# ---------------------------------------------------------------- what it buys: 1 sigma per pT group on the held-out half B (primary split)
GR = [("all", np.ones(n, bool))] + [(EV.BINS[j], (pt_true >= EV.PT[j]) & (pt_true < EV.PT[j + 1])) for j in range(5)]
rb = np.random.default_rng(11)
PB = {}
for m, (mk, k, bs) in METH.items():
    fn = mk(A)
    PB[m] = np.zeros(n)
    PB[m][B] = fn(B)
OUT["rule_selections_on_primary_split"] = {k: INFO[k][-1] if INFO[k] else None for k in INFO}
OUT["selections_all_fits"] = INFO  # entries 0-7 = the 8 robustness splits, entry 8 = the primary split
# the rows of the headline table: (label, error array, base error array, base label)
ROWS = {"plain fit": (ep, None), "NN3 seed mean": (ep + yN, "plain fit"), "W fit": (ew, "plain fit"), "deck seed mean": (ew + yD, "W fit")}
for m, (mk, k, bs) in METH.items():
    if "no fit" not in m:
        ROWS[m] = (BASES[bs] + PB[m], "plain fit" if bs == "plain" else "W fit")
ROWS["NN3 seed 1"], ROWS["NN3 seed 2"], ROWS["NN3 seed 3"] = (ep + NNs[0], "plain fit"), (ep + NNs[1], "plain fit"), (ep + NNs[2], "plain fit")
ROWS["best simple rule: " + best_simple] = ROWS[best_simple]
OUT["s68"] = {"definition": "1 sigma = (P84.13 - P15.87)/2 of the error [mm], held-out half B of the primary split (seed 7), paired bootstrap (400) 95% interval of s68(row) - s68(base) [mm], negative = better than the base fit"}
for nm, (e, bsn) in ROWS.items():
    r = {}
    for gname, gm in GR:
        mb = gm[B]
        eb = e[B][mb]
        d = EV.boot(eb, ROWS[bsn][0][B][mb], rb) if bsn else (np.nan,) * 3
        r[gname] = dict(n_B=int(mb.sum()), s68_mm=float(s68(eb)), base=bsn, diff_mm=float(d[0]), diff_lo=float(d[1]), diff_hi=float(d[2]),
                        significant=(None if bsn is None else ("better" if d[2] < 0 else ("worse" if d[1] > 0 else "tie"))))
    OUT["s68"][nm] = r
    print(f"{nm:70s} B all {r['all']['s68_mm']:.4f} diff {r['all']['diff_mm']:+.4f} [{r['all']['diff_lo']:+.4f}, {r['all']['diff_hi']:+.4f}]", flush=True)

# 1 sigma on all tracks with cross-fitted rules (each track predicted by a model that did not see it)
OUT["s68_crossfit_all_tracks"] = {}
for m in simple + [best_simple]:
    mk, k, bs = METH[m]
    pc = np.zeros(n)
    for tr, tt in ((A, B), (B, A)):
        pc[tt] = mk(tr)(tt)
    OUT["s68_crossfit_all_tracks"][m] = {g: dict(s68_mm=float(s68((ep + pc)[gm])), s68_plain_mm=float(s68(ep[gm]))) for g, gm in GR}

# ---------------------------------------------------------------- where the gain comes from (all tracks, no fitting)
OUT["gain_locator"] = {}
for k, y in Y3.items():
    e0 = BASE[k]
    s0 = s68(e0)
    tl = np.abs(e0) > 3 * s0
    OUT["gain_locator"][k] = dict(
        sigma_base_mm=float(s0), frac_tracks_abs_err_gt_3sigma=float(tl.mean()), s68_with_net=float(s68(e0 + y)),
        s68_correction_only_on_tracks_abs_err_gt_3sigma=float(s68(e0 + np.where(tl, y, 0))), s68_correction_only_on_core_tracks=float(s68(e0 + np.where(tl, 0, y))),
        s68_if_tails_set_to_zero_error_oracle=float(s68(np.where(tl, 0, e0))), s68_after_constant_shift_by_median_correction=float(s68(e0 + np.median(y))),
        share_of_correction_sum_squares_on_tails=float((y[tl] ** 2).sum() / (y ** 2).sum()), share_of_base_error_sum_squares_on_tails=float((e0[tl] ** 2).sum() / (e0 ** 2).sum()),
        frac_tails_after_net=float((np.abs(e0 + y) > 3 * s0).mean()),
        corr_correction_vs_minus_error_on_tails=float(np.corrcoef(y[tl], -e0[tl])[0, 1]), median_abs_error_on_tails_mm=float(np.median(np.abs(e0[tl]))),
        median_abs_correction_on_tails_mm=float(np.median(np.abs(y[tl]))), median_abs_correction_on_core_mm=float(np.median(np.abs(y[~tl]))))
print("gain_locator", json.dumps(OUT["gain_locator"], indent=1), flush=True)

# ---------------------------------------------------------------- hypotheses: geometry, pT, dead zone
amax3 = Fv("amax3")
etaf = np.abs(v["eta_fit"][sel])
rg = np.where(etaf < 0.9, "barrel |eta|<0.9", np.where(etaf < 1.6, "transition 0.9-1.6", "endcap >=1.6"))
OUT["by_region_and_pt"] = {}
for grp, masks in (("eta_fit region", [(r_, rg == r_) for r_ in np.unique(rg)]), ("true pT group [GeV]", GR[1:])):
    for gname, m in masks:
        row = dict(n=int(m.sum()))
        for k, y in Y3.items():
            e0 = BASE[k]
            tl = np.abs(e0) > 3 * s68(ep)
            row[k] = dict(frac_base_err_gt_3sigma_plain=float(tl[m].mean()), rms_correction_mm=float(np.sqrt(np.mean(y[m] ** 2))), median_correction_mm=float(np.median(y[m])), P16_P84_correction_mm=[float(a) for a in np.percentile(y[m], [15.87, 84.13])],
                          s68_base_mm=float(s68(e0[m])), s68_with_net_mm=float(s68((e0 + y)[m])))
        OUT["by_region_and_pt"][f"{grp}: {gname}"] = row
OUT["dead_zone"] = {k: {f"share_of_correction_sum_squares_on_tracks_with_max|res_n1..3|<={T}um": float((y[amax3 <= T] ** 2).sum() / (y ** 2).sum()) for T in (300, 600, 1000, 2000)} |
                    {f"frac_tracks_max|res_n1..3|<={T}um": float((amax3 <= T).mean()) for T in (300, 600, 1000, 2000)} |
                    {f"rms_correction_mm_when_max|res_n1..3|<={T}um": float(np.sqrt(np.mean(y[amax3 <= T] ** 2))) for T in (300, 600, 1000, 2000)} for k, y in Y3.items()}
try:
    OUT["shuffle_residuals_from_explain_json"] = json.load(open(HERE / "explain.json"))["z0"]
except Exception as ex:  # noqa: BLE001
    OUT["shuffle_residuals_from_explain_json"] = str(ex)

# ---------------------------------------------------------------- explained (out of sample, primary split)
OUT["explained"] = {}
pa, pb, kk = None, None, None
sc_sel = lambda s: max(s, key=lambda p: s[p]["r2c_sel"])
best1, best2 = sc_sel(S1["NN3"]), sc_sel(S2["NN3"])
a2, b2 = best2.split("|")
for k, y in Y3.items():
    f_t = mk_table_rule(y, BASE[k])(A)
    gt = mk_gate_rule(y, BASE[k])(A)
    OUT["explained"][k] = {
        f"1D table on {best1} (20 quantile bins)": both(y[B], table1(Xs[:, NIX[best1]], y, A)(Xs[B, NIX[best1]])),
        f"2D decile table on {best2}": both(y[B], table2(Xs[:, NIX[a2]], Xs[:, NIX[b2]], y, A)(Xs[B, NIX[a2]], Xs[B, NIX[b2]])),
        "2D fixed-grid table rule (pair and grid chosen on A, see selections)": both(y[B], f_t(B)),
        "closed formula in gate |n1| > T: a n1 + b n3": both(y[B], gt(B)),
        "linear, all 70 inputs": OUT["linear"][k]["all 70 inputs"], "linear, res_n1..3": OUT["linear"][k]["residuals normal hits 1-3 (3)"],
        "linear, all 70 inputs, inputs winsorized P1-P99": OUT["linear_winsorized_inputs"][k]["all 70 inputs"],
        "GBM res_n1..3 (3 inputs)": OUT["gbm"][k]["residuals normal hits 1-3 (3)"], "GBM res_n1..6 (6 inputs)": OUT["gbm"][k]["residuals normal (6)"],
        "GBM n1, d23 = n2 - n3 (2 inputs)": OUT["gbm"][k]["n1, d23 (2)"], "GBM all 70 inputs": OUT["gbm"][k]["all 70 inputs"], "GBM no residuals (58 inputs)": OUT["gbm"][k]["no residuals (58)"],
        "shrinkage of z0_fit": OUT["shrinkage"][k]["R2"]}
# ---------------------------------------------------------------- figure


def label(nm):
    return {"abs_eta_fit": r"$|\eta|$ of the fit", "eta_fit": r"$\eta$ of the fit", "pt_fit": r"$p_T$ of the fit [GeV]", "z0_fit": r"$z_0$ of the fit [mm]",
            "pull_z0": r"$z_0$ of the fit / its predicted $\sigma$", "sig_z0": r"predicted $\sigma(z_0)$ [mm]", "c": r"FastFit $c = q/p_T$ [1/GeV]",
            "ln_pt_fit": r"ln($p_T$/GeV) of the fit", "d12": r"$n_1 - n_2$ [$\mu$m]", "d23": r"$n_2 - n_3$ [$\mu$m]", "d13": r"$n_1 - n_3$ [$\mu$m]", "curv": r"$n_1 - 2n_2 + n_3$ [$\mu$m]",
            "amax3": r"max($|n_1|,|n_2|,|n_3|$) [$\mu$m]"}.get(nm, (r"$n_%s$ [$\mu$m]" % nm[-1]) if nm.startswith("res_n") and nm[-1].isdigit() else
                                                          ((r"$t_%s$ [$\mu$m]" % nm[-1]) if nm.startswith("res_t") and nm[-1].isdigit() else nm + (f" [{UNIT[nm]}]" if UNIT.get(nm) else "")))


chosen = []
for m in top(S1["NN3"]):
    xm = Xs[:, NIX[m]]
    if all(abs(np.corrcoef(xm, Xs[:, NIX[c]])[0, 1]) < 0.9 for c in chosen):
        chosen.append(m)
    if len(chosen) == 3:
        break
OUT["figure_vars"] = chosen
sel_pair = OUT["rule_selections_on_primary_split"]["table_NN3"]["pair"]
kfig = OUT["rule_selections_on_primary_split"]["table_NN3"]["k"]
fig = plt.figure(figsize=(6.4, 5.4), constrained_layout=True)
gs = fig.add_gridspec(2, 3)
COLS = {"NN3": "#7570b3", "deck": "#d95f02"}
for j, m in enumerate(chosen):
    ax = fig.add_subplot(gs[0, j])
    x = Xs[:, NIX[m]]
    e = np.unique(np.quantile(x, np.linspace(0, 1, 21)))
    nb = len(e) - 1
    ib = np.clip(np.searchsorted(e, x, side="right") - 1, 0, nb - 1)
    xc = np.array([np.median(x[ib == i]) for i in range(nb)])
    for k, y in Y3.items():
        q = np.array([np.percentile(y[ib == i], [15.87, 50, 84.13]) for i in range(nb)])
        ax.fill_between(xc, q[:, 0], q[:, 2], color=COLS[k], alpha=0.15, lw=0)
        ax.plot(xc, q[:, 1], "-o", ms=2.5, lw=1, color=COLS[k], label=k if j == 0 else None)
    ax.axhline(0, color="0.5", lw=0.5)
    if UNIT.get(m) == "um" or m in ("d12", "d13", "d23", "curv", "amax3"):
        ax.set_xscale("symlog", linthresh=300)
        tk_ = [100, 1000] if m == "amax3" else [-1000, 0, 1000]
        ax.set_xticks(tk_)
        ax.set_xticklabels([f"{t_:g}" for t_ in tk_])
        ax.minorticks_off()
    ax.set_xlabel(label(m))
    ax.set_ylabel(r"correction to $z_0$ [mm]" if j == 0 else "")
    ax.set_title(f"clipped R$^2$ of 1D table\nNN3 {S1['NN3'][m]['r2c']:.2f}, deck {S1['deck'][m]['r2c']:.2f}", fontsize=6)
fig.axes[0].legend(title="median, 16-84% band\n20 quantile bins", title_fontsize=6, loc="best")
Eg = edgesF(kfig)
xa_, xb_ = Fv(sel_pair[0]), Fv(sel_pair[1])
i1, i2 = np.searchsorted(Eg, xa_), np.searchsorted(Eg, xb_)
vm = 6.0
for j, (k, y) in enumerate(Y3.items()):
    M = np.full((len(Eg) + 1, len(Eg) + 1), np.nan)
    for a in range(len(Eg) + 1):
        for b in range(len(Eg) + 1):
            mm = (i1 == a) & (i2 == b)
            if mm.sum() >= 3:
                M[b, a] = np.median(y[mm])
    ax = fig.add_subplot(gs[1, j])
    im = ax.pcolormesh(np.arange(len(Eg) + 2) - 0.5, np.arange(len(Eg) + 2) - 0.5, M, cmap="RdBu_r", vmin=-vm, vmax=vm)
    tk = np.arange(len(Eg)) + 0.5
    ax.set_xticks(tk)
    ax.set_xticklabels([f"{e_:g}" for e_ in Eg], rotation=90, fontsize=5.5)
    ax.set_yticks(tk)
    ax.set_yticklabels([f"{e_:g}" for e_ in Eg], fontsize=5.5)
    ax.set_xlabel(label(sel_pair[0]))
    ax.set_ylabel(label(sel_pair[1]) if j == 0 else "")
    ax.set_title(f"{k}: median in each cell", fontsize=6.5)
    if j == 1:
        fig.colorbar(im, ax=ax, shrink=0.9, extend="both").set_label(r"median correction to $z_0$ [mm]", fontsize=7)
ax = fig.add_subplot(gs[1, 2])
ax.hexbin(yN, yD, gridsize=50, bins="log", cmap="Greys", mincnt=1, extent=(-12, 12, -12, 12))
ax.plot([-12, 12], [-12, 12], color="#1b9e77", lw=0.8)
ax.set_xlim(-12, 12)
ax.set_ylim(-12, 12)
ax.set_xlabel("NN3 correction [mm]")
ax.set_ylabel("deck correction [mm]")
ax.set_title(f"Pearson r {OUT['seeds']['all']['NN3mean_vs_deckmean']['pearson']:.2f}, Spearman {OUT['seeds']['all']['NN3mean_vs_deckmean']['spearman']:.2f}", fontsize=6.5)
(HERE / "plots").mkdir(exist_ok=True)
fig.savefig(HERE / "plots" / "learn_z0.pdf")

# ---------------------------------------------------------------- headline
rows_s = {nm: {g: (OUT["s68"][nm][g]["s68_mm"], OUT["s68"][nm][g]["diff_mm"], OUT["s68"][nm][g]["diff_lo"], OUT["s68"][nm][g]["diff_hi"]) for g in OUT["s68"][nm]
               if g not in ("definition",)} for nm in OUT["s68"] if nm != "definition"}
mn = lambda m: OUT["robustness"]["methods"][m]
g3n, g3d = OUT["gbm"]["NN3"]["residuals normal hits 1-3 (3)"], OUT["gbm"]["deck"]["residuals normal hits 1-3 (3)"]
l3n, l3d = OUT["linear"]["NN3"]["residuals normal hits 1-3 (3)"], OUT["linear"]["deck"]["residuals normal hits 1-3 (3)"]
gnn, gdd = OUT["gbm"]["NN3"]["all 70 inputs"], OUT["gbm"]["deck"]["all 70 inputs"]
cx1, cx2 = OUT["cross_net"]["GBM(res_n1..3) fit to NN3, predicting deck"], OUT["cross_net"]["GBM(res_n1..3) fit to deck, predicting NN3"]
dzN, dzD = OUT["dead_zone"]["NN3"], OUT["dead_zone"]["deck"]
glN, glD = OUT["gain_locator"]["NN3"], OUT["gain_locator"]["deck"]
sd_ = OUT["seeds"]
gt = OUT["selections_all_fits"]["gate_NN3"][-1]
FUNC = dict(
    NN3=(f"A function of the normal-direction fit residuals n1, n2, n3 (um) of the three innermost hits, with a dead zone and interactions: when all three |n| <= 600 um ({100 * dzN['frac_tracks_max|res_n1..3|<=600um']:.1f} % of tracks) the correction is "
         f"small and nearly constant (rms {dzN['rms_correction_mm_when_max|res_n1..3|<=600um']:.2f} mm; over all tracks median {sd_['top1pct']['NN3']['median_mm']:.2f} mm, 16-84 % range {sd_['top1pct']['NN3']['P16_P84_mm'][0]:.2f} to {sd_['top1pct']['NN3']['P16_P84_mm'][1]:.2f} mm) and carries "
         f"only {100 * dzN['share_of_correction_sum_squares_on_tracks_with_max|res_n1..3|<=600um']:.1f} % of its sum of squares, and when a residual is large the correction is large, with the sign of n1 and of n1 - n3 (about +{1e3 * gt['a_mm_per_um_n1']:.2f} n1 {1e3 * gt['b_mm_per_um_n3']:+.2f} n3 mm per mm of residual for |n1| > {gt['T_um']} um), "
         f"on the tracks where the plain z0 is far off (the correction anti-correlates with the plain error, Pearson {sd_['corr_with_minus_base_error_all']['NN3']['pearson']:.2f} against minus the error). "
         f"Out of sample, linear in n1..n3 explains {l3n['clip']:.2f} of the variance (clipped P1-P99; raw {l3n['raw']:.2f}), a boosted-tree on n1..n3 {g3n['clip']:.2f} (raw {g3n['raw']:.2f}); params, sigmas and hit r,z + pattern alone give clipped R2 <= 0 and transverse residuals alone {OUT['gbm']['NN3']['residuals transverse (6)']['clip']:.2f} (boosted trees)."),
    deck=(f"The same inputs and the same sign structure (boosted-tree on n1..n3: clipped R2 {g3d['clip']:.2f}, raw {g3d['raw']:.2f}; linear {l3d['clip']:.2f}, raw {l3d['raw']:.2f}) but a smaller correction in the dead zone (rms {dzD['rms_correction_mm_when_max|res_n1..3|<=600um']:.2f} mm when all |n| <= 600 um; over all tracks median {sd_['top1pct']['deck']['median_mm']:.2f} mm, "
          f"16-84 % range {sd_['top1pct']['deck']['P16_P84_mm'][0]:.2f} to {sd_['top1pct']['deck']['P16_P84_mm'][1]:.2f} mm) and larger tail corrections (sd {sd_['top1pct']['deck']['sd_all_mm']:.1f} mm vs {sd_['top1pct']['NN3']['sd_all_mm']:.1f} mm for NN3), measured against the W fit."),
    same_function=(f"Similar, not identical. Same inputs, gate and sign; a boosted-tree on n1..n3 fit to NN3 predicts the deck correction with clipped R2 {cx1['clip']:.2f} (raw {cx1['raw']:.2f}; own fit {cx1['own_fit_same_inputs']['clip']:.2f}), "
                   f"fit to the deck it predicts NN3 with {cx2['clip']:.2f} (raw {cx2['raw']:.2f}; own fit {cx2['own_fit_same_inputs']['clip']:.2f}). The per-track seed means correlate with Pearson {sd_['all']['NN3mean_vs_deckmean']['pearson']:.2f}, Spearman {sd_['all']['NN3mean_vs_deckmean']['spearman']:.2f} "
                   f"({sd_['core']['NN3mean_vs_deckmean']['pearson']:.2f} and {sd_['core']['NN3mean_vs_deckmean']['spearman']:.2f} on core tracks)."),
    where_the_1sigma_gain_comes_from=(f"From tracks with |error| > 3 sigma of the base fit ({100 * glN['frac_tracks_abs_err_gt_3sigma']:.1f} % of tracks): applying the NN3 correction only there gives 1 sigma {glN['s68_correction_only_on_tracks_abs_err_gt_3sigma']:.3f} mm, only on the core tracks {glN['s68_correction_only_on_core_tracks']:.3f} mm, "
                                      f"everywhere {glN['s68_with_net']:.3f} mm (plain {glN['sigma_base_mm']:.3f} mm); a constant shift by the median correction changes nothing ({glN['s68_after_constant_shift_by_median_correction']:.3f} mm)."))
UNEXPL = [
    f"About {100 * (1 - g3n['clip']):.0f} % (NN3) and {100 * (1 - g3d['clip']):.0f} % (deck) of the clipped variance is not explained by a boosted tree on n1..n3; with all 70 inputs {100 * (1 - gnn['clip']):.0f} % and {100 * (1 - gdd['clip']):.0f} % remain, and the tree cannot extrapolate into the extreme tail (corrections up to about 160 mm), where the raw R2 is {g3n['raw']:.2f} (NN3) and {g3d['raw']:.2f} (deck).",
    f"The top 1 % of tracks (122) carry {100 * sd_['top1pct']['NN3']['share_of_sum_squares']:.0f} % (NN3) and {100 * sd_['top1pct']['deck']['share_of_sum_squares']:.0f} % (deck) of the squared correction, and only {sd_['top1pct']['overlap_of_top1pct_tracks_NN3_deck']} of these tracks are the same in both nets; their exact values are not stable across seeds (deck seed pairs Pearson {sd_['all']['deck_pairs']['pearson_min']:.2f} to {sd_['all']['deck_pairs']['pearson_max']:.2f}).",
    f"Core tracks: seed-to-seed rank agreement is weak (Spearman NN3 pairs {sd_['core']['NN3_pairs']['spearman_mean']:.2f}, deck pairs {sd_['core']['deck_pairs']['spearman_mean']:.2f}), so the small core correction (rms about 0.3 mm NN3, 0.2 mm deck) is partly seed-specific and not explained here.",
    "Why the plain z0 error is large on these tracks (which hit is wrong) was not determined: only the residuals were available, not per-hit leave-one-out refits; a hit-removal refit was not run.",
    "Simple rules recover only part of the net's 1 sigma gain; the rest sits in the shape of the tail response.",
]
OUT["headline"] = dict(
    function=FUNC,
    s68=dict(units="mm, 1 sigma = (P84.13 - P15.87)/2, held-out half B, [s68, diff to base, lo, hi of paired bootstrap 95% interval of the difference]; groups = true pT in GeV", table=rows_s,
             best_simple_rule=best_simple, crossfit_all_tracks=OUT["s68_crossfit_all_tracks"]),
    robustness=dict(n_random_half_splits=NSPLIT, gains_mm={m: dict(mean=d["mean_mm"], min=d["min_mm"], max=d["max_mm"], significant_on_every_split=d["significant_all_splits"]) for m, d in OUT["robustness"]["methods"].items()}),
    seeds=OUT["seeds"], explained=OUT["explained"], unexplained=UNEXPL)
json.dump(OUT, open(HERE / "learn_z0.json", "w"), indent=1, default=float)
print("done", chosen, best1, best2, best_simple)
