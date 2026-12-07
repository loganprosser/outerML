"""manual-gigafitter: what function does the net after the fit learn for d0?  (A) NN3 alone 16x16, seeds 1-3 (B) deck Step 5 nets, 10 seeds.
Correction = net estimate - base-fit estimate (d0, um), seed mean.  NN3 base = plain fit (e_plain); deck base = the deck's own weighted fit (e_w, learn_vars).
All R^2 are out of sample: tables / fits are made on a random half A of the test tracks and scored on the other half B, R^2 = 1 - sum (y - yhat)^2 / sum (y - mean y)^2.
"raw" = target as is; "clipped" = target clipped at its P1-P99 on half A (fit and score on the clipped target), because 1 % of the tracks carry most of the variance.
Gains: gain = 1 sigma(base) - 1 sigma(base + rule) [um] on half B, 1 sigma = EV.s68.  Robustness: NSPLIT random halves (fit on A, score on B).
Output learn_d0.json + plots/learn_d0.pdf.  Run:  bash run.sh learn_d0.py   (CPU only; the track arrays are cached in learn_d0_cache2.npz)"""
import itertools
import json
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

import evaluate as EV

HERE = Path(__file__).resolve().parent
SEEDS3 = {"1", "2", "3"}
NSPLIT, MAIN_SEED = 6, 11
CACHE = HERE / "learn_d0_cache2.npz"
rng = np.random.default_rng(MAIN_SEED)

# NN3 raw input columns (gf.track_feats with chi2): 0-4 params (c, asinh eta, phi_rel [rad], d0 [cm], z0 [cm]), 5-9 log sigma, 10-21 residuals (res{2i} transverse of hit i+1, res{2i+1} the other normal),
# 22-27 / 40-45 / 58 pattern, 28-39 hit r,z, 46-57 hit errors, 59-68 correlations, 69 log chi2/ndf
INAME = ["c", "asinh_eta", "phi_rel", "d0_cm", "z0_cm"] + [f"logsig{i}" for i in range(5)] + [f"res{i}" for i in range(12)] + [f"pat{i}" for i in range(6)] + \
    [f"hitrz{i}" for i in range(12)] + [f"pat{i}" for i in range(6, 12)] + [f"hiterr{i}" for i in range(12)] + ["pat12"] + [f"corr{i}" for i in range(10)] + ["logchi2"]
COL = {n: k for k, n in enumerate(INAME)}


def r2(y, yh):
    return float(1 - np.sum((y - yh) ** 2) / np.sum((y - y.mean()) ** 2))


def edges(x, n):
    return np.unique(np.quantile(x, np.linspace(0, 1, n + 1)[1:-1]))


def agg1(ia, ya, K, how):
    if how == "mean":
        return np.bincount(ia, ya, K) / np.maximum(np.bincount(ia, minlength=K), 1)
    return np.array([np.median(ya[ia == k]) if (ia == k).any() else 0.0 for k in range(K)])


def tab1(xa, ya, xb, n=20, how="median"):
    e = edges(xa, n)
    return agg1(np.searchsorted(e, xa), ya, len(e) + 1, how)[np.searchsorted(e, xb)]


def tab2(xa, ya, xb, n=10, how="mean"):
    """n x n quantile-bin table on 2 variables (edges from A); empty cells fall back to the 1D table of the first variable"""
    e0, e1 = edges(xa[0], n), edges(xa[1], n)
    K1 = len(e1) + 1
    ka = np.searchsorted(e0, xa[0]) * K1 + np.searchsorted(e1, xa[1])
    kb = np.searchsorted(e0, xb[0]) * K1 + np.searchsorted(e1, xb[1])
    K = (len(e0) + 1) * K1
    m = agg1(ka, ya, K, how)
    ok = np.bincount(ka, minlength=K) > 0
    return np.where(ok[kb], m[kb], tab1(xa[0], ya, xb[0], n, how))


def lin(Xa, ya, Xb):
    """least squares on columns clipped at their P1-P99 (half A) and standardised"""
    lo, hi = np.percentile(Xa, [1, 99], axis=0)
    Xa, Xb = np.clip(Xa, lo, hi), np.clip(Xb, lo, hi)
    mu, sd = Xa.mean(0), Xa.std(0) + 1e-12
    w = np.linalg.lstsq(np.c_[(Xa - mu) / sd, np.ones(len(Xa))], ya, rcond=None)[0]
    return np.c_[(Xb - mu) / sd, np.ones(len(Xb))] @ w


def gbm(Xa, ya, Xb, it=300, **kw):
    from sklearn.ensemble import HistGradientBoostingRegressor as H
    return H(max_iter=it, random_state=0, **kw).fit(Xa, ya).predict(Xb)


def binned(x, y, n=20):
    """quantile-binned median and 16-84% band of y vs x"""
    e = np.quantile(x, np.linspace(0, 1, n + 1))
    i = np.clip(np.searchsorted(e, x, side="right") - 1, 0, n - 1)
    return np.array([[np.median(x[i == k])] + list(np.percentile(y[i == k], [50, 15.87, 84.13])) for k in range(n)])


def bayes_corr(x, sg, w=2000.0, k=1.0):
    """posterior mean of d0 minus the fitted d0 x for a Gaussian likelihood (mean x, sigma k sg) and a flat prior on |d0| < w [um] (the true d0 of the displaced samples is flat in +-2 mm):
    truncated-normal mean, in log space.  Defaults w = 2000 um, k = 1 fit nothing."""
    from scipy.special import log_ndtr
    s = k * sg
    a, b = (-w - x) / s, (w - x) / s
    fl = a > 0
    a, b = np.where(fl, -b, a), np.where(fl, -a, b)
    lz = log_ndtr(b) + np.log1p(-np.exp(log_ndtr(a) - log_ndtr(b)))
    lp = lambda z: -z * z / 2 - 0.5 * np.log(2 * np.pi)
    m = s * (np.exp(lp(a) - lz) - np.exp(lp(b) - lz))
    return np.where(fl, -m, m)


def pair_corr(M, m):
    """pearson / spearman over all pairs of rows of M on mask m, plus pearson after clipping each row at P1-P99"""
    out = dict(pearson=[], spearman=[], pearson_clipped=[])
    C = np.stack([np.clip(r[m], *np.percentile(r[m], [1, 99])) for r in M])
    for i, j in itertools.combinations(range(len(M)), 2):
        a, b = M[i][m], M[j][m]
        out["pearson"].append(float(np.corrcoef(a, b)[0, 1]))
        out["spearman"].append(float(np.corrcoef(rankdata(a), rankdata(b))[0, 1]))
        out["pearson_clipped"].append(float(np.corrcoef(C[i], C[j])[0, 1]))
    return {k: dict(mean=float(np.mean(x)), min=float(np.min(x)), max=float(np.max(x)), n_pairs=len(x), values=x if len(x) <= 3 else None) for k, x in out.items()}


def cross_corr(a, b, m):
    a, b = a[m], b[m]
    ca, cb = np.clip(a, *np.percentile(a, [1, 99])), np.clip(b, *np.percentile(b, [1, 99]))
    return dict(pearson=float(np.corrcoef(a, b)[0, 1]), spearman=float(np.corrcoef(rankdata(a), rankdata(b))[0, 1]), pearson_clipped=float(np.corrcoef(ca, cb)[0, 1]))


def top1(y, m):
    """share of sum (y - mean)^2 carried by the 1 % of tracks with the largest (y - mean)^2, on mask m; and std, 16-84% half width"""
    d = (y[m] - y[m].mean()) ** 2
    k = max(1, int(round(0.01 * len(d))))
    return dict(share=float(np.sort(d)[-k:].sum() / d.sum()), n_top=k, std=float(np.sqrt(d.mean())), half_width_16_84=float(np.diff(np.percentile(y[m], [15.87, 84.13]))[0] / 2))


def build_cache():
    import torch

    import gf as G
    import learn_vars as LV
    v = LV.load("d0")
    keep = [i for i, s in enumerate(v["nn3_seeds"]) if s in SEEDS3]
    assert len(keep) == 3, v["nn3_seeds"]
    v["nn3"] = v["nn3"][keep]
    v["nn3_seeds"] = [v["nn3_seeds"][i] for i in keep]
    te, _ = G.load(HERE / "data" / f"{EV.SET['d0']}.npz", torch.device("cpu"))
    G.cache(te, G.PAR.index("d0"), True)
    X = te["t2c"].cpu().numpy().astype(np.float64)
    assert len(X) == len(v["e_plain"])
    ok = v["ok"]
    for a, b, f in [(X[:, 0], v["c"], 1), (X[:, 1], v["eta_fit"], 1), (X[:, 2], v["phi_rel"], 1e3), (X[:, 3], v["d0_fit"], 1e4), (X[:, 4], v["z0_fit"], 10)]:
        assert np.allclose(a[ok] * f, b[ok], rtol=1e-3, atol=1e-3 * np.std(b[ok])), "NN3 input columns differ from learn_vars"
    ok = ok & np.isfinite(X).all(1)
    d = {k: x for k, x in v.items() if isinstance(x, np.ndarray) and k != "ok"}
    d = {k: (x[..., ok] if x.shape[-1] == len(ok) else x) for k, x in d.items()}
    np.savez(CACHE, X=X[ok], n_dropped=int((~ok).sum()), nn3_seeds=np.array(v["nn3_seeds"]), **d)


def load_cache():
    if not CACHE.exists():
        build_cache()
    z = np.load(CACHE)
    v = {k: z[k] for k in z.files if k not in ("X", "n_dropped", "nn3_seeds")}
    return v, z["X"], int(z["n_dropped"]), [str(s) for s in z["nn3_seeds"]]


def analyse(v, X):
    N = len(v["e_plain"])
    y3, yd = v["nn3"].mean(0), v["deck"].mean(0)
    T = dict(nn3=y3, deck=yd)
    c, q, ptf, d0, sg = v["c"], v["q"], v["pt_fit"], v["d0_fit"], v["sig"]
    ep, ew, ptt, d0t = v["e_plain"], v["e_w"], v["pt"], v["d0_true"]
    d0w = d0t + ew  # the deck weighted fit's d0 estimate
    R = dict(n_tracks=int(N))
    base_err = dict(nn3=ep, deck=ew)
    d0est = dict(nn3=d0, deck=d0w)
    bc = dict(nn3=bayes_corr(d0, sg), deck=bayes_corr(d0w, sg))  # Bayes formula, nothing fitted
    V = {"c": c, "abs_c": np.abs(c), "pt_fit": ptf, "d0_fit": d0, "q_d0_fit": q * d0, "abs_d0_fit": np.abs(d0), "sig": sg, "d0_fit_over_sig": d0 / sg, "q_phi_rel": q * v["phi_rel"], "nhits": v["nhits"].astype(float)}
    for k, nm in enumerate(INAME):
        if nm not in ("c", "d0_cm") and not nm.startswith("pat"):
            V["in_" + nm] = X[:, k]
    V = {k: np.asarray(x, float) for k, x in V.items() if np.std(x) > 0}
    pct = [5, 15.87, 50, 84.13, 95]
    core_d0 = np.abs(d0) < 1500
    regs = {"all": np.ones(N, bool), "core |d0_fit| < 1500 um": core_d0, "edge 1500-2500 um": (np.abs(d0) >= 1500) & (np.abs(d0) < 2500), "tail |d0_fit| >= 2500 um": np.abs(d0) >= 2500}
    core_e = np.abs(ep) <= 3 * EV.s68(ep)  # core tracks of the seed study: |e_plain| <= 3 x 1 sigma of e_plain
    R["core_e_plain_def"] = dict(rule="|e_plain| <= 3 x s68(e_plain)", s68_um=EV.s68(ep), frac=float(core_e.mean()))
    # ---- distribution of the corrections
    R["distribution"] = {n: {rk: dict(n=int(m.sum()), pcts_um=np.percentile(t[m], pct).tolist(), **top1(t, m)) for rk, m in regs.items()} for n, t in T.items()}
    R["distribution_core_e_plain"] = {n: top1(t, core_e) for n, t in T.items()}
    R["distribution_deck_single_seeds_top1_share_all"] = [top1(s, np.ones(N, bool))["share"] for s in v["deck"]]
    R["distribution_nn3_single_seeds_top1_share_all"] = [top1(s, np.ones(N, bool))["share"] for s in v["nn3"]]
    # ---- seeds
    R["seeds"] = {}
    for mn, m in (("all", np.ones(N, bool)), ("core_e_plain", core_e)):
        R["seeds"][mn] = dict(nn3_pairs=pair_corr(v["nn3"], m), deck_pairs=pair_corr(v["deck"], m), nn3_mean_vs_deck_mean=cross_corr(y3, yd, m), n=int(m.sum()),
                              top1_share=dict(nn3_mean=top1(y3, m)["share"], deck_mean=top1(yd, m)["share"]))
    # ---- s68 per regime
    for rk, m in regs.items():
        R["distribution"]["nn3"][rk]["s68_um"] = dict(plain=EV.s68(ep[m]), nn3=EV.s68((ep + y3)[m]))
        R["distribution"]["deck"][rk]["s68_um"] = dict(w_fit=EV.s68(ew[m]), deck=EV.s68((ew + yd)[m]))
    # ---- median estimate vs fitted d0
    edg = [-np.inf, -4000, -2500, -2000, -1500, -500, 500, 1500, 2000, 2500, 4000, np.inf]
    est = []
    for lo, hi in zip(edg[:-1], edg[1:]):
        row = dict(lo=lo, hi=hi)
        for n in T:
            m = (d0est[n] >= lo) & (d0est[n] < hi)
            e = d0est[n][m] + T[n][m]
            row[n] = dict(n=int(m.sum()), med_fit=float(np.median(d0est[n][m])), est_pcts=np.percentile(e, [15.87, 50, 84.13]).tolist(), med_true=float(np.median(d0t[m])),
                          corr_slope_on_fit=float(np.polyfit(d0est[n][m], T[n][m], 1)[0]) if m.sum() > 5 else None)
        est.append(row)
    R["estimate_vs_fitted_d0"] = est
    # ---- splits
    def split(seed):
        p = np.random.default_rng(seed).permutation(N)
        return p[: N // 2], p[N // 2:]
    A, B = split(MAIN_SEED)
    R["half_sizes"] = [len(A), len(B)]
    ids = lambda ia, mask: ia[mask[ia]]

    def score(f, mask, t, ia=A, ib=B):
        """held-out R^2 of f(idx_fit, idx_apply, target) on mask, raw and clipped at P1-P99 of the fit half"""
        a, b = ids(ia, mask), ids(ib, mask)
        lo, hi = np.percentile(t[a], [1, 99])
        return dict(raw=r2(t[b], f(a, b, t[a])), clipped=r2(np.clip(t[b], lo, hi), f(a, b, np.clip(t[a], lo, hi))))
    mods = {}  # model name -> f(a, b, target) -> prediction on b
    cm = lambda names: [COL[n] for n in names]
    # 1D tables on every variable (20 bins median, 20 bins mean)
    R["tables_1d"] = {}
    for tn, t in T.items():
        for rk in ("all", "core |d0_fit| < 1500 um"):
            res = {}
            for k, x in V.items():
                res[k] = dict(median20=score(lambda a, b, y, x=x: tab1(x[a], y, x[b], 20, "median"), regs[rk], t),
                              mean20=score(lambda a, b, y, x=x: tab1(x[a], y, x[b], 20, "mean"), regs[rk], t))
            R["tables_1d"][f"{tn}|{rk}"] = dict(top10_by_median20_clipped=sorted(((k, r["median20"]["clipped"]) for k, r in res.items()), key=lambda z: -z[1])[:10],
                                                top10_by_median20_raw=sorted(((k, r["median20"]["raw"]) for k, r in res.items()), key=lambda z: -z[1])[:10], all=res)
    # finer bins / 2D tables on the best variables of each target, core
    R["tables_2d_core"] = {}
    core = regs["core |d0_fit| < 1500 um"]
    for tn, t in T.items():
        top = [k for k, _ in R["tables_1d"][f"{tn}|core |d0_fit| < 1500 um"]["top10_by_median20_clipped"][:6]]
        out = {k: dict(median20=R["tables_1d"][f"{tn}|core |d0_fit| < 1500 um"]["all"][k]["median20"],
                       median50=score(lambda a, b, y, k=k: tab1(V[k][a], y, V[k][b], 50, "median"), core, t),
                       mean50=score(lambda a, b, y, k=k: tab1(V[k][a], y, V[k][b], 50, "mean"), core, t)) for k in top[:3]}
        pairs = {}
        for a_, b_ in itertools.combinations(top, 2):
            pairs[f"{a_}|{b_}"] = {f"{h}{n}": score(lambda a, b, y, a_=a_, b_=b_, n=n, h=h: tab2((V[a_][a], V[b_][a]), y, (V[a_][b], V[b_][b]), n, h), core, t) for n in (10, 20) for h in ("mean", "median")}
        R["tables_2d_core"][tn] = dict(top_variables=top, finer_1d=out, pairs=pairs,
                                       best_pair_by_clipped=max(pairs, key=lambda k: max(p["clipped"] for p in pairs[k].values())))
    # linear + boosted trees (all tracks and core), clipped inputs for linear
    R["models"] = {}
    sub = {"all_70_inputs": list(range(70)), "5_fitted_params": [0, 1, 2, 3, 4], "12_residuals": list(range(10, 22)), "res0_res2_res4_c": cm(["res0", "res2", "res4", "c"]), "res2_res4": cm(["res2", "res4"]),
           "res0_res2_res4": cm(["res0", "res2", "res4"]), "c": cm(["c"]), "d0_fit": [3]}
    for tn, t in T.items():
        for rk in ("all", "core |d0_fit| < 1500 um"):
            m = regs[rk]
            o = {}
            for sn, cols in sub.items():
                o["linear_" + sn] = score(lambda a, b, y, cols=cols: lin(X[a][:, cols], y, X[b][:, cols]), m, t)
                o["gbm_" + sn] = score(lambda a, b, y, cols=cols: gbm(X[a][:, cols], y, X[b][:, cols]), m, t)
            o["bayes_formula_nothing_fitted"] = dict(raw=r2(t[ids(B, m)], bc[tn][ids(B, m)]), clipped=r2(np.clip(t[ids(B, m)], *np.percentile(t[ids(A, m)], [1, 99])), bc[tn][ids(B, m)]))
            R["models"][f"{tn}|{rk}"] = o
    for tn in T:  # the Bayes formula per regime (nothing fitted), on all tracks of B
        R["models"][f"{tn}|bayes_by_regime"] = {rk: dict(raw=r2(T[tn][ids(B, m)], bc[tn][ids(B, m)]), clipped=r2(np.clip(T[tn][ids(B, m)], *np.percentile(T[tn][ids(A, m)], [1, 99])), bc[tn][ids(B, m)])) for rk, m in regs.items()}
    # polynomial (degree 2, 3) least squares on (res0, res2, res4, c) and on (c) in the core: how nonlinear is the core function
    from sklearn.preprocessing import PolynomialFeatures

    def poly(Xa, ya, Xb, deg):
        lo, hi = np.percentile(Xa, [1, 99], axis=0)
        mu, sd = np.clip(Xa, lo, hi).mean(0), np.clip(Xa, lo, hi).std(0)
        P = PolynomialFeatures(deg)
        z = lambda x: P.fit_transform((np.clip(x, lo, hi) - mu) / sd)
        return z(Xb) @ np.linalg.lstsq(z(Xa), ya, rcond=None)[0]
    for tn, t in T.items():
        for sn in ("res0_res2_res4_c", "c", "res2_res4"):
            for deg in (1, 2, 3):
                R["models"][f"{tn}|core |d0_fit| < 1500 um"][f"poly{deg}_{sn}"] = score(lambda a, b, y, sn=sn, deg=deg: poly(X[a][:, sub[sn]], y, X[b][:, sub[sn]], deg), core, t)
    # median error of the base fits and of the corrected fits vs signed curvature c, core
    eb = np.quantile(c[core], np.linspace(0, 1, 9))
    R["bias_vs_c_core"] = [dict(c_lo=float(lo), c_hi=float(hi), n=int(m.sum()), median_um=dict(nn3_corr=float(np.median(y3[m])), deck_corr=float(np.median(yd[m])), e_plain=float(np.median(ep[m])), e_w=float(np.median(ew[m])),
                                                                                    e_plain_plus_nn3=float(np.median((ep + y3)[m])), e_w_plus_deck=float(np.median((ew + yd)[m]))),
                           s68_um=dict(plain=EV.s68(ep[m]), nn3=EV.s68((ep + y3)[m]), w_fit=EV.s68(ew[m]), deck=EV.s68((ew + yd)[m])))
                          for lo, hi in zip(eb[:-1], eb[1:]) for m in [core & (c >= lo) & (c <= hi)]]
    zc = core & (np.abs(c) < 0.1)
    R["bias_slope_c_core_abs_c_lt_0.1_um_per_GeVinv"] = {n: dict(zip(("slope", "intercept"), np.polyfit(c[zc], np.clip(t[zc], *np.percentile(t[zc], [1, 99])), 1).tolist())) for n, t in dict(nn3_corr=y3, deck_corr=yd, minus_e_plain=-ep, minus_e_w=-ew).items()}
    # greedy forward selection (core, clipped target), boosted trees
    cand = [k for k, n in enumerate(INAME) if not n.startswith("pat") and n not in ("d0_cm",) and n not in ("hitrz%d" % i for i in range(4, 12))]
    R["forward_selection_gbm_core"] = {}
    for tn, t in T.items():
        a, b = ids(A, core), ids(B, core)
        lo, hi = np.percentile(t[a], [1, 99])
        ta, tb = np.clip(t[a], lo, hi), np.clip(t[b], lo, hi)
        sel, fsel = [], []
        for _ in range(6):
            best = max((r2(tb, gbm(X[a][:, sel + [k]], ta, X[b][:, sel + [k]], 80, learning_rate=0.15, max_leaf_nodes=15)), k) for k in cand if k not in sel)
            sel.append(best[1])
            fsel.append(dict(columns=[INAME[k] for k in sel], r2_core_heldout_clipped=float(best[0])))
        R["forward_selection_gbm_core"][tn] = fsel
    # varying-coefficient linear model in the core: correction = sum_i a_i(|c|) res_i + b(|c|), per |c| bin; coefficients reported (fit on all core tracks, clipped target)
    rc = [COL["res0"], COL["res2"], COL["res4"]]
    ebins = [0, 0.02, 0.05, 0.1, 0.2, 10]
    coef = {}
    for tn, t in T.items():
        for lo_, hi_ in zip(ebins[:-1], ebins[1:]):
            m = core & (np.abs(c) >= lo_) & (np.abs(c) < hi_)
            y = np.clip(t[m], *np.percentile(t[m], [1, 99]))
            Z = np.c_[X[m][:, rc], np.ones(m.sum())]
            w = np.linalg.lstsq(Z, y, rcond=None)[0]
            rr = X[m][:, rc]
            coef.setdefault(tn, []).append(dict(abs_c_lo=lo_, abs_c_hi=hi_, n=int(m.sum()), um_per_um_res0_res2_res4=w[:3].tolist(), intercept_um=float(w[3]), r2_in_sample_clipped=r2(y, Z @ w),
                                                 median_abs_res_um=np.median(np.abs(rr), 0).tolist()))
    R["varying_coeff_linear_core"] = coef
    # ---- rules, robustness over splits
    ptg = [("all", np.ones(N, bool))] + [(EV.BINS[b], (ptt >= EV.PT[b]) & (ptt < EV.PT[b + 1])) for b in range(5)]
    kg = np.array([0.6, 0.8, 1.0, 1.2, 1.5, 2.0])
    wg = np.arange(1600, 2401, 100.0)
    ptcols = X[:, COL["c"]]
    resX = X[:, rc]

    cfeat = lambda kind: np.c_[tuple([c] * ("c" in kind) + [resX[:, i] for i in range(3)] * ("r" in kind) + [resX[:, i] * np.abs(c) for i in range(3)] * ("rc" in kind)) + (np.ones(N),)]

    def corrs(A_, B_):
        """all rules fitted on A_, correction arrays valid on B_ (full length; applied to the plain fit unless the name says w_fit / of_deck)"""
        out, coreA = {}, ids(A_, core)
        cl = lambda y: np.clip(y, *np.percentile(y[coreA], [1, 99]))
        out["bayes_formula"] = bc["nn3"]
        sa = lambda w, k, m: EV.s68((ep + bayes_corr(d0, sg, w, k))[m])
        w_, k_ = min(((sa(w, k, A_), w, k) for w in wg for k in kg))[1:]
        out["bayes_wk_fitted"] = bayes_corr(d0, sg, w_, k_)
        out["_wk"] = (w_, k_)
        ee = edges(ptf[A_], 6)
        ia, ib = np.searchsorted(ee, ptf[A_]), np.searchsorted(ee, ptf)
        kk = np.array([min(((EV.s68((ep[A_] + bayes_corr(d0[A_], sg[A_], 2000.0, k))[ia == j]), k) for k in kg))[1] for j in range(len(ee) + 1)])
        out["bayes_k_per_ptfit_bin"] = bayes_corr(d0, sg, 2000.0, kk[ib])
        out["_kpt"] = kk.tolist()
        # core terms fitted to the error that is left after the formula (truth-based, clipped at P1-P99), applied to tracks with |d0_fit| < 1500 um
        for bn, b0 in (("bayes", bc["nn3"]), ("bayes_wk", out["bayes_wk_fitted"])):
            resid = -(ep + b0)
            for kn, kind in (("linear_c", ["c"]), ("linear_c_res0_res2_res4", ["c", "r"]), ("linear_c_res0_res2_res4_and_x_abs_c", ["c", "r", "rc"]), ("linear_res0_res2_res4", ["r"])):
                if bn == "bayes_wk" and kn not in ("linear_c_res0_res2_res4",):
                    continue
                Z = cfeat(kind)
                w = np.linalg.lstsq(Z[coreA], cl(resid)[coreA], rcond=None)[0]
                r_ = b0.copy()
                r_[B_] += np.where(core[B_], Z[B_] @ w, 0)
                out[f"{bn}_plus_{kn}"] = r_
                out.setdefault("_coefs", {})[f"{bn}_plus_{kn}"] = w.tolist()
        r_ = bc["nn3"].copy()
        r_[B_] += np.where(core[B_], tab1(c[coreA], cl(-(ep + bc["nn3"]))[coreA], c[B_], 20, "mean"), 0)
        out["bayes_plus_table20_mean_c"] = r_
        for nm, tgt in (("truth", cl(-(ep + bc["nn3"]))), ("nn3", cl(y3 - bc["nn3"]))):
            r_ = bc["nn3"].copy()
            r_[B_] += np.where(core[B_], tab2((resX[:, 1][coreA], resX[:, 2][coreA]), tgt[coreA], (resX[:, 1][B_], resX[:, 2][B_]), 10, "mean"), 0)
            out[f"bayes_plus_table10x10_res2_res4_fit_to_{nm}"] = r_
        # surrogates of the net outputs: 70 inputs on all tracks (raw target); formula + boosted trees on small input sets in the core (target net - formula, clipped)
        for tn, b0 in (("nn3", bc["nn3"]), ("deck", bc["deck"])):
            t = T[tn]
            r_ = np.zeros(N)
            r_[B_] = gbm(X[A_], t[A_], X[B_])
            out[f"surrogate_gbm_all_70_inputs_all_tracks_of_{tn}"] = r_
            for sn in ("all_70_inputs", "res0_res2_res4_c", "res2_res4", "c"):
                r_ = b0.copy()
                r_[B_] += np.where(core[B_], gbm(X[coreA][:, sub[sn]], cl(t - b0)[coreA], X[B_][:, sub[sn]]), 0)
                out[f"surrogate_bayes_plus_gbm_{sn}_core_of_{tn}"] = r_
        out["bayes_formula_on_w_fit"] = bc["deck"]
        return out

    def gains(cr, B_):
        g = {}
        for nm, r_ in cr.items():
            if nm.startswith("_"):
                continue
            base = ew if nm.endswith("_of_deck") or nm.endswith("_on_w_fit") else ep
            g[nm] = {pn: float(EV.s68(base[B_][pm[B_]]) - EV.s68((base + r_)[B_][pm[B_]])) for pn, pm in ptg}
        g["nn3_net"] = {pn: float(EV.s68(ep[B_][pm[B_]]) - EV.s68((ep + y3)[B_][pm[B_]])) for pn, pm in ptg}
        g["deck_net"] = {pn: float(EV.s68(ew[B_][pm[B_]]) - EV.s68((ew + yd)[B_][pm[B_]])) for pn, pm in ptg}
        g["w_fit_vs_plain"] = {pn: float(EV.s68(ep[B_][pm[B_]]) - EV.s68(ew[B_][pm[B_]])) for pn, pm in ptg}
        return g
    per, per_coef = [], []
    main_cr = None
    for si in range(NSPLIT):
        A_, B_ = split(MAIN_SEED + si)
        cr = corrs(A_, B_)
        if si == 0:
            main_cr = cr
        per_coef.append(cr["_coefs"])
        per.append(dict(seed=MAIN_SEED + si, gain_um=gains(cr, B_), fitted=dict(wk=cr["_wk"], k_per_ptfit_bin=cr["_kpt"])))
    names = list(per[0]["gain_um"])
    R["robustness"] = {nm: {pn: dict(mean=float(np.mean([p["gain_um"][nm][pn] for p in per])), min=float(np.min([p["gain_um"][nm][pn] for p in per])), max=float(np.max([p["gain_um"][nm][pn] for p in per])),
                                     all_splits_positive=bool(all(p["gain_um"][nm][pn] > 0 for p in per)), per_split=[p["gain_um"][nm][pn] for p in per]) for pn in [g[0] for g in ptg]} for nm in names}
    R["rule_coefficients_main_split"] = {n: dict(zip(("c [um per GeV^-1]", "res0 [um/um]", "res2 [um/um]", "res4 [um/um]", "const [um]"), w)) for n, w in per_coef[0].items() if n.endswith("linear_c_res0_res2_res4")}
    R["rule_coefficients_main_split"]["note"] = ("corr = Bayes(d0_fit; sigma, w, k) + [|d0_fit| < 1500 um] x (c x a + res0 x b0 + res2 x b1 + res4 x b2 + const); res0, res2, res4 = transverse residuals of hits 1, 2, 3 [um]; "
                                                 "linear terms fitted by least squares to the error left after the formula, clipped at P1-P99, on half A of the main split; w = 2000 um, k = 1 unless the name has wk "
                                                 "(then w, k from robustness_fitted_parameters[0].wk)")
    R["robustness_fitted_parameters"] = [p["fitted"] | dict(seed=p["seed"]) for p in per]
    R["n_splits"] = NSPLIT
    # ---- headline s68 table on the main held-out half with paired bootstrap
    simple = [n for n in names if n.startswith("bayes_") and n != "bayes_formula_on_w_fit" and "fit_to_nn3" not in n]  # tables fitted to the NN3 output are surrogates
    best_rule = max(simple, key=lambda n: R["robustness"][n]["all"]["mean"])
    R["best_simple_rule"] = best_rule
    rb = np.random.default_rng(5)
    rows = {}
    rule_err = ep + main_cr[best_rule]
    meth = dict(plain=(ep, None), nn3=(ep + y3, "plain"), w_fit=(ew, "plain"), deck=(ew + yd, "w_fit"), simple_rule=(rule_err, "plain"))
    meth["bayes_formula_nothing_fitted"] = (ep + main_cr["bayes_formula"], "plain")
    meth["simple_rule_alt_bayes_plus_linear_c_res_nothing_else_fitted"] = (ep + main_cr["bayes_plus_linear_c_res0_res2_res4"], "plain")
    bases = dict(plain=ep, w_fit=ew)
    for pn, pm in ptg:
        m = np.zeros(N, bool)
        m[B] = True
        m &= pm
        row = dict(n_heldout=int(m.sum()))
        for k, (e, b) in meth.items():
            d = dict(s68_um=EV.s68(e[m]))
            if b:
                dd = EV.boot(e[m], bases[b][m], rb)
                d |= dict(base=b, diff_to_base_um=float(dd[0]), ci95_lo=float(dd[1]), ci95_hi=float(dd[2]))
            row[k] = d
        rows[pn] = row
    R["s68_heldout"] = rows
    R["simple_rule_description"] = best_rule
    R["_plot"] = dict(d0=d0, d0w=d0w, c=c, res2=X[:, COL["res2"]], res4=X[:, COL["res4"]], res0=X[:, COL["res0"]], y3=y3, yd=yd, bc=bc, core=core, ep=ep)
    return R


def headline(R):
    """summary object of the study; every number is read from R"""
    K = "core |d0_fit| < 1500 um"
    M = lambda t, r=K: R["models"][f"{t}|{r}"]
    rb, S, sd = R["robustness"], R["seeds"], R["distribution"]
    ex = lambda t, r, k: dict(model=k, target=f"{t} correction", region=r, raw=M(t, r)[k]["raw"], clipped=M(t, r)[k]["clipped"])
    f1 = lambda x: f"{x:.1f}"
    bias = R["bias_vs_c_core"]
    sl = R["bias_slope_c_core_abs_c_lt_0.1_um_per_GeVinv"]
    est_hi = R["estimate_vs_fitted_d0"][-1]
    vc = R["varying_coeff_linear_core"]
    best = R["best_simple_rule"]
    rr = lambda n, g: (rb[n][g]["mean"], rb[n][g]["min"], rb[n][g]["max"])
    H = {}
    H["function"] = dict(
        nn3=("Core (|d0_fit| < 1.5 mm, 71 % of tracks): a small correction (16-84 % range "
             f"{f1(sd['nn3'][K]['pcts_um'][1])} to {f1(sd['nn3'][K]['pcts_um'][3])} um) made of (i) a function of the curvature c that removes the plain fit's charge-odd d0 bias "
             f"(median error {f1(bias[0]['median_um']['e_plain'])} um at c < {bias[0]['c_hi']:.3f} GeV^-1, {f1(bias[-1]['median_um']['e_plain'])} um at c > {bias[-1]['c_lo']:.3f} GeV^-1; slope of the correction {sl['nn3_corr']['slope']:.0f} um per GeV^-1 x c for |c| < 0.1) "
             f"and (ii) a nonlinear function of the transverse residuals r1, r2, r3 of hits 1 to 3 whose slope grows with |c| (fit to the NN3 correction: {vc['nn3'][0]['um_per_um_res0_res2_res4'][0]:+.2f} r1 {vc['nn3'][0]['um_per_um_res0_res2_res4'][1]:+.2f} r2 um/um at |c| < 0.02, "
             f"{vc['nn3'][3]['um_per_um_res0_res2_res4'][0]:+.2f} r1 {vc['nn3'][3]['um_per_um_res0_res2_res4'][1]:+.2f} r2 {vc['nn3'][3]['um_per_um_res0_res2_res4'][2]:+.2f} r3 at 0.1 <= |c| < 0.2 GeV^-1). "
             "Edge and tail (|d0_fit| >= 1.5 mm): it pulls the estimate toward the flat +-2 mm prior of the displaced samples (Bayes posterior mean), formula R^2 "+f"{R['models']['nn3|bayes_by_regime']['edge 1500-2500 um']['raw']:.2f} raw at the edge, but not in the tail."),
        deck=("Same shrinkage toward the +-2 mm prior (more complete in the tail: median estimate "
              f"{est_hi['deck']['est_pcts'][1]:.0f} um at fitted d0 > 4 mm vs {est_hi['nn3']['est_pcts'][1]:.0f} um for NN3, true median {est_hi['deck']['med_true']:.0f} um) and the curvature bias function in the core "
              f"(slope {sl['deck_corr']['slope']:.0f} um per GeV^-1 x c), but NO dependence on the hit residuals (residual-only models R^2 clipped {M('deck')['linear_res0_res2_res4']['clipped']:.2f}, boosted trees {M('deck')['gbm_res0_res2_res4']['clipped']:.2f}; slopes <= {max(abs(x) for r in vc['deck'][:3] for x in r['um_per_um_res0_res2_res4']):.2f} um/um at |c| < 0.1)."),
        same_function=("Same on the shrinkage and on the curvature bias (seed-mean NN3 vs deck on core tracks: Spearman "
                       f"{S['core_e_plain']['nn3_mean_vs_deck_mean']['spearman']:.2f}, Pearson clipped at P1-P99 {S['core_e_plain']['nn3_mean_vs_deck_mean']['pearson_clipped']:.2f}); different on the residuals (NN3 only) and in the far tail. "
                       f"Net 1 sigma gain on the held-out halves, mean over {R['n_splits']} splits: NN3 {rr('nn3_net','all')[0]:.1f} um vs plain, deck {rr('deck_net','all')[0]:.1f} um vs W fit; boosted trees on the curvature alone plus the formula reproduce the deck gain ({rr('surrogate_bayes_plus_gbm_c_core_of_deck','all')[0]:.1f} um) but only {rr('surrogate_bayes_plus_gbm_c_core_of_nn3','all')[0]:.1f} um of NN3's."))
    H["s68"] = dict(unit="um", split="held-out half B of the main random split (seed 11), true-pT groups in GeV", note="diff_to_base_um = 1 sigma(method) - 1 sigma(base) with paired bootstrap 95 % interval (400 resamples); negative = better; "
                    "bases: NN3 and the simple rules vs plain fit, deck vs W fit, W fit vs plain fit", simple_rule_is=best + " (best mean all-track gain of the simple rules over the splits)", table=R["s68_heldout"])
    H["robustness"] = dict(unit="um, gain = 1 sigma(base) - 1 sigma(base + correction) on the held-out half; positive = better", n_splits=R["n_splits"],
                           rule="significant only if the gain is positive on every split (all_splits_positive)", gains=rb)
    H["seeds"] = dict(note="core = |e_plain| <= 3 x 1 sigma of e_plain (the tracks near the fit's centre); top1_share = share of the variance of the seed-mean correction carried by the 1 % of tracks with the largest squared deviation",
                      all_tracks=S["all"], core_tracks=S["core_e_plain"],
                      top1_percent_variance_share=dict(nn3_all=sd["nn3"]["all"]["share"], deck_all=sd["deck"]["all"]["share"], nn3_core_e_plain=R["distribution_core_e_plain"]["nn3"]["share"], deck_core_e_plain=R["distribution_core_e_plain"]["deck"]["share"],
                                                       nn3_core_d0fit=sd["nn3"][K]["share"], deck_core_d0fit=sd["deck"][K]["share"]),
                      statement=(f"The top 1 % of tracks carry {100 * sd['nn3']['all']['share']:.0f} % (NN3) and {100 * sd['deck']['all']['share']:.0f} % (deck) of the variance of the correction over all tracks, and on core tracks "
                                 f"{100 * R['distribution_core_e_plain']['nn3']['share']:.0f} % (NN3) and {100 * R['distribution_core_e_plain']['deck']['share']:.0f} % (deck): Pearson correlations and raw R^2 are set by those tracks, so Spearman and the P1-P99 clipped values are quoted next to them."))
    H["explained"] = dict(note="out of sample: fit on random half A, scored on half B; clipped = target clipped at P1-P99 of half A for fit and score; core region = |d0_fit| < 1500 um; inputs are NN3 raw inputs (70 columns, learn_d0.py INAME)",
                          values=[ex("nn3", K, "gbm_all_70_inputs"), ex("nn3", K, "gbm_res0_res2_res4_c"), ex("nn3", K, "poly3_res0_res2_res4_c"), ex("nn3", K, "linear_res0_res2_res4_c"), ex("nn3", K, "linear_res2_res4"), ex("nn3", K, "gbm_res2_res4"),
                                  ex("nn3", K, "linear_c"), ex("nn3", K, "gbm_res0_res2_res4"), ex("nn3", "all", "gbm_all_70_inputs"), ex("nn3", "all", "gbm_d0_fit"),
                                  ex("deck", K, "gbm_all_70_inputs"), ex("deck", K, "linear_c"), ex("deck", K, "gbm_res0_res2_res4"), ex("deck", K, "linear_res0_res2_res4"), ex("deck", "all", "gbm_all_70_inputs"), ex("deck", "all", "gbm_d0_fit")],
                          bayes_formula_nothing_fitted={t: R["models"][f"{t}|bayes_by_regime"] for t in ("nn3", "deck")},
                          bayes_formula_definition="posterior mean of d0 for a Gaussian likelihood (mean = fitted d0, sigma = the plain fit's predicted sigma of d0) and a flat prior on |d0| < 2000 um; nothing fitted; the deck formula uses the W fit's d0",
                          forward_selection_core_clipped=R["forward_selection_gbm_core"])
    H["unexplained"] = [
        f"Origin of the curvature-odd d0 bias of the plain fit (median error = {sl['minus_e_plain']['slope'] * -1:+.0f} um per GeV^-1 x c for |c| < 0.1; same for the W fit): measured only, no cause identified (candidates not tested: reco-hit systematics, helix linearisation).",
        f"Part of the NN3 core correction: boosted trees on all 70 inputs reach R^2 {M('nn3')['gbm_all_70_inputs']['raw']:.2f} raw / {M('nn3')['gbm_all_70_inputs']['clipped']:.2f} clipped, on (r1, r2, r3, c) {M('nn3')['gbm_res0_res2_res4_c']['raw']:.2f} / {M('nn3')['gbm_res0_res2_res4_c']['clipped']:.2f}; linear in the same 4 inputs {M('nn3')['linear_res0_res2_res4_c']['raw']:.2f} / {M('nn3')['linear_res0_res2_res4_c']['clipped']:.2f}, cubic {M('nn3')['poly3_res0_res2_res4_c']['raw']:.2f} / {M('nn3')['poly3_res0_res2_res4_c']['clipped']:.2f}. The remaining variance depends on further inputs (forward selection adds the log predicted sigma of z0 and phi_rel) and has no closed form here; the physical reason for the residual dependence (non-Gaussian hit errors, multiple scattering) was not tested.",
        f"No simple rule matches NN3 at true pT >= 65 GeV: NN3 gains {rr('nn3_net','65-100')[0]:.1f} / {rr('nn3_net','100-135')[0]:.1f} / {rr('nn3_net','>=135')[0]:.1f} um (65-100 / 100-135 / >=135 GeV, mean over splits, positive on every split), the best simple rule (negative = worse than the plain fit) {rr(best,'65-100')[0]:.1f} / {rr(best,'100-135')[0]:.1f} / {rr(best,'>=135')[0]:.1f} um.",
        f"NN3 in the tail (|d0_fit| >= 2.5 mm, {sd['nn3']['tail |d0_fit| >= 2500 um']['n']} tracks) is not the Bayes posterior (formula R^2 {R['models']['nn3|bayes_by_regime']['tail |d0_fit| >= 2500 um']['raw']:.1f} raw vs the NN3 correction); what sets its partial shrinkage was not found (boosted trees on d0_fit alone R^2 {M('nn3', 'all')['gbm_d0_fit']['raw']:.2f} raw over all tracks).",
        f"Deck core correction has a +{sd['deck'][K]['pcts_um'][2]:.1f} um median offset (NN3 {sd['nn3'][K]['pcts_um'][2]:+.1f} um) that leaves the corrected deck error with a positive median in most |c| bins; not explained.",
        "Extra Gauss-Newton steps do not change d0 (round 1 verifiers: steps 3, 4, 6 change d0 by < 0.2 um in the core and 1 sigma by 0.3 um; correlation with the NN3 core correction -0.06); not recomputed in round 2.",
        f"Only {len(R['nn3_seeds_used'])} NN3 seeds (1 to 3); deck seed pairs on core tracks have Pearson from {S['core_e_plain']['deck_pairs']['pearson']['min']:.2f} to {S['core_e_plain']['deck_pairs']['pearson']['max']:.2f} because of single-track outliers (Spearman {S['core_e_plain']['deck_pairs']['spearman']['min']:.2f} to {S['core_e_plain']['deck_pairs']['spearman']['max']:.2f}).",
        "The robustness splits re-fit every rule and surrogate on each half, but the choice of the variables (c, r1, r2, r3, the pair r2 x r4 for tables) was made on the main split."]
    return H


def plot(R, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7})
    P = R["_plot"]
    d0, d0w, c, y3, yd, core = (P[k] for k in ("d0", "d0w", "c", "y3", "yd", "core"))
    NN, DK = ("#7570b3", "NN3 16x16, 3 seeds"), ("#d95f02", "deck Step 5, 10 seeds")
    fig, ax = plt.subplots(2, 3, figsize=(6.4, 5.0), constrained_layout=True)

    def curves(a, xs, m, nb=20, bayes=None):
        """xs = (x for NN3, x for deck): NN3 is a function of the plain-fit d0, the deck of its own weighted-fit d0 when x is d0"""
        for (y, (col, nm)), x in zip([(y3, NN), (yd, DK)], xs):
            t = binned(x[m], y[m], nb)
            a.plot(t[:, 0], t[:, 1], "-o", ms=2.5, color=col, label=nm, lw=1)
            a.fill_between(t[:, 0], t[:, 2], t[:, 3], color=col, alpha=0.15, lw=0)
        if bayes is not None:
            tb = binned(xs[0][m], bayes[m], nb)
            a.plot(tb[:, 0], tb[:, 1], "k--", lw=1, label=r"flat prior $|d_0|<2$ mm")
        a.axhline(0, color="k", lw=0.4)
        a.set_ylabel(r"correction to $d_0$ [$\mu$m]")
    m = (d0 > np.percentile(d0, 1)) & (d0 < np.percentile(d0, 99))
    curves(ax[0, 0], (d0, d0w), m, 40, P["bc"]["nn3"])
    ax[0, 0].set_xlabel(r"fitted $d_0$ [$\mu$m]" + "\n" + "all tracks, P1-P99")
    ax[0, 0].legend(loc="upper right", fontsize=5.5, handlelength=1.2, borderpad=0.3)
    curves(ax[0, 1], (c,) * 2, core)
    ax[0, 1].set_xscale("symlog", linthresh=0.02)
    bb = binned(c[core], -P["ep"][core])
    ln, = ax[0, 1].plot(bb[:, 0], bb[:, 1], "k--", lw=1, label="minus median error\nof the plain fit")
    ax[0, 1].legend(handles=[ln], loc="upper right")
    ax[0, 1].set_xlabel(r"curvature $c$ [GeV$^{-1}$]" + "\n" + r"$|d_0^{\rm fit}|<1.5$ mm")
    w = R["rule_coefficients_main_split"]["bayes_plus_linear_c_res0_res2_res4"]
    b0, b1, b2 = w["res0 [um/um]"], w["res2 [um/um]"], w["res4 [um/um]"]
    L = b0 * P["res0"] + b1 * P["res2"] + b2 * P["res4"]
    curves(ax[0, 2], (L,) * 2, core)
    ax[0, 2].set_xlabel(rf"${b0:.2f}\,r_1{b1:+.2f}\,r_2{b2:+.2f}\,r_3$ [$\mu$m]" + "\n" + r"$|d_0^{\rm fit}|<1.5$ mm", fontsize=7)
    lo = core & (np.abs(c) > 0.05)
    curves(ax[1, 0], (P["res0"],) * 2, lo)
    ax[1, 0].set_xlabel(r"hit 1 residual $r_1$ [$\mu$m]" + "\n" + r"$|d_0^{\rm fit}|<1.5$ mm, $|c|>0.05$ GeV$^{-1}$", fontsize=7)
    curves(ax[1, 1], (P["res2"],) * 2, lo)
    ax[1, 1].set_xlabel(r"hit 2 residual $r_2$ [$\mu$m]" + "\n" + r"$|d_0^{\rm fit}|<1.5$ mm, $|c|>0.05$ GeV$^{-1}$", fontsize=7)
    for a_ in ax.flat[1:5]:
        a_.set_ylim(-400, 400)
    a = ax[1, 2]
    a.scatter(y3[core][::2], yd[core][::2], s=1, alpha=0.3, color="k", rasterized=True)
    lim = np.percentile(np.abs(np.r_[y3[core], yd[core]]), 99)
    a.plot([-lim, lim], [-lim, lim], "r-", lw=0.5)
    a.set_xlim(-lim, lim)
    a.set_ylim(-lim, lim)
    a.set_xlabel(r"NN3 correction [$\mu$m]" + "\n" + r"$|d_0^{\rm fit}|<1.5$ mm")
    a.set_ylabel(r"deck correction [$\mu$m]")
    fig.savefig(path)


def main():
    v, X, ndrop, seeds = load_cache()
    R = analyse(v, X)
    R["nn3_seeds_used"] = seeds
    R["n_dropped_not_ok"] = ndrop
    plot(R, HERE / "plots" / "learn_d0.pdf")
    R.pop("_plot")
    R["headline"] = headline(R)
    Path(HERE / "learn_d0.json").write_text(json.dumps(R, indent=1, default=float))
    print("done", R["n_tracks"], flush=True)


if __name__ == "__main__":
    main()
