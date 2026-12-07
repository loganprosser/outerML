"""manual-gigafitter: what function does the net after the fit learn for pT?  (A) NN3 alone 16x16, seeds 1-3; (B) deck Step 5 nets, 10 seeds.  -> learn_pt.json, plots/learn_pt.pdf
Run on the cluster, CPU only:  OMP_NUM_THREADS=8 bash run.sh learn_pt.py     (builds learn_pt_cache.npz on the first call;  --plot-only redraws the figure)
pT errors are relative, e = 100 * (pT_fit / pT_true - 1) [% of pT] (gf.errors).  Corrections (additive in e):
  NN3 : c3 = test_nn3, error e_plain + c3 (e_plain = plain fit: FastFit + 2 weighted Gauss-Newton steps); seed mean over seeds 1-3
  deck: cd = the deck net's own output, error e_w + cd (e_w = error of the deck's own weighted fit, reco-final w_fit.npz; learn_vars.load); seed mean over 10 seeds
s68 = 1 sigma resolution = (P84.13 - P15.87) / 2 of the error (evaluate.s68), true-pT groups of evaluate.PT.
Out-of-sample: every table / model is fitted on one random half of the tracks and predicts the other half (2-fold cross-fit, split k = random permutation with seed 100 + k),
  so every track gets a prediction from a model that did not see it.  R^2 = 1 - Var(y - p) / Var(y): 'clipped' = y clipped at its P1 / P99 (models fitted to the clipped y),
  'raw' = the same predictions against the unclipped y (dominated by < 1 % of the tracks).  Tracks with an unusable plain fit (29 of 12,126) get no rule / surrogate correction."""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

import evaluate as EV

HERE = Path(__file__).resolve().parent
N_SPLIT = 10
N_SEL = 5  # rule selection uses splits 0 .. N_SEL-1
NB_BOOT = 1000
K_FF = 0.003 * 3.811
CACHE = HERE / "learn_pt_cache2.npz"
NAMES = ([f"{n}" for n in ("c", "eta_fit", "phi_rel", "neg_d_cm", "z0_cm")] + [f"lsig_{n}" for n in ("kappa", "phi0", "d", "z0", "tanl")] + [f"res{i}" for i in range(12)]
         + [f"mk{i}" for i in range(6)] + [f"hit_r{i}" for i in range(6)] + [f"hit_z{i}" for i in range(6)] + [f"barrel{i}" for i in range(6)]
         + [f"ls_across{i}" for i in range(6)] + [f"ls_along{i}" for i in range(6)] + ["nhits"] + [f"cor{i}" for i in range(10)] + ["log_chi2"])
LAB = {"abs_eta_fit": r"fitted $|\eta|$", "sig_pt": r"plain-fit $\sigma(p_T)$ [% of $p_T$]", "d0q_mm": r"fitted $d_0 \times$ sign($c$) [mm]", "nhits": "number of hits",
       "pt_fit": r"fitted $p_T$ [GeV]"}


def build():
    import torch
    import gf as G
    import learn_vars as LV
    torch.set_num_threads(8)
    v = LV.load("pt")
    keep = [i for i, s in enumerate(v["nn3_seeds"]) if s in ("1", "2", "3")]
    te, _ = G.load(HERE / "data" / "test_disp.npz", torch.device("cpu"))
    G.cache(te, G.PAR.index("pt"), True)
    X = te["t2c"].numpy().astype(np.float64)
    ok = v["ok"] & te["ok"].numpy()
    radl = (te["radl"] * te["mk"]).sum(1).numpy()
    np.savez(CACHE, X=X, ok=ok, nn3=v["nn3"][keep], deck=v["deck"], e_plain=v["e_plain"], e_w=v["e_w"], sig=v["sig"], pt_fit=v["pt_fit"], pt=v["pt"], abseta=v["abseta"],
             d0_true=v["d0_true"], radl=radl, nn3_seeds=np.array(v["nn3_seeds"])[keep])


# ---------------------------------------------------------------- tables
def edges(x, nb):
    if not np.isscalar(nb):
        return np.asarray(nb, float)
    return np.unique(np.quantile(x, np.linspace(0, 1, nb + 1)[1:-1]))


def table_fit(xs, y, nbs, stat=np.median):
    """stat of y per cell of bins of xs (nb = number of quantile bins, or explicit inner edges) -> predictor (empty cell: global stat)"""
    eds = [edges(x, nb) for x, nb in zip(xs, nbs)]
    key = np.zeros(len(y), np.int64)
    for x, ed in zip(xs, eds):
        key = key * 100 + np.searchsorted(ed, x)
    g = stat(y)
    order = np.argsort(key, kind="stable")
    ks, ys = key[order], y[order]
    cut = np.flatnonzero(np.diff(ks)) + 1
    tab = {int(k[0]): float(stat(c)) for k, c in zip(np.split(ks, cut), np.split(ys, cut))}

    def pred(zs):
        kz = np.zeros(len(zs[0]), np.int64)
        for z, ed in zip(zs, eds):
            kz = kz * 100 + np.searchsorted(ed, z)
        return np.array([tab.get(int(k), g) for k in kz])
    return pred


def splits(n, k):
    ix = np.random.default_rng(100 + k).permutation(n)
    return ix[:n // 2], ix[n // 2:]


def cross(fitpred, n, k):
    """2-fold cross-fit; fitpred(train_idx, test_idx) -> prediction for test_idx"""
    a, b = splits(n, k)
    p = np.empty(n)
    p[b], p[a] = fitpred(a, b), fitpred(b, a)
    return p


def cross_table(xs, y, nbs, k, stat=np.median):
    return cross(lambda u, w: table_fit([x[u] for x in xs], y[u], nbs, stat)([x[w] for x in xs]), len(y), k)


def r2(y, p):
    return float(1 - np.var(y - p) / np.var(y))


def clip(a, lo=1, hi=99):
    l, h = np.percentile(a, [lo, hi])
    return np.clip(a, l, h)


def pearson(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def spearman(a, b):
    from scipy.stats import rankdata
    return pearson(rankdata(a), rankdata(b))


def s68g(e, ptv):
    out = {"all": EV.s68(e)}
    for b, lab in enumerate(EV.BINS):
        out[lab] = EV.s68(e[(ptv >= EV.PT[b]) & (ptv < EV.PT[b + 1])])
    return out


def boot_groups(ea, eb, ptv, seed=3):
    """paired bootstrap (NB_BOOT resamples of the same tracks) of s68(a) - s68(b): diff and 95 % interval, all tracks and per true-pT group"""
    rng = np.random.default_rng(seed)
    out = {}
    for lab, m in [("all", np.ones(len(ea), bool))] + [(l, (ptv >= EV.PT[b]) & (ptv < EV.PT[b + 1])) for b, l in enumerate(EV.BINS)]:
        a, b = ea[m], eb[m]
        ix = rng.integers(0, len(a), (NB_BOOT, len(a)))
        d = EV.s68w(a[ix]) - EV.s68w(b[ix])
        lo, hi = np.percentile(d, [2.5, 97.5])
        out[lab] = dict(diff=float(EV.s68(a) - EV.s68(b)), lo=float(lo), hi=float(hi))
    return out


def gbm_cross(M, y, k, **kw):
    from sklearn.ensemble import HistGradientBoostingRegressor as H
    return cross(lambda u, w: H(max_iter=150, max_leaf_nodes=15, random_state=0, **kw).fit(M[u], y[u]).predict(M[w]), len(y), k)


def main():
    if not CACHE.exists():
        build()
    d = np.load(CACHE)
    ok, X = d["ok"], np.nan_to_num(d["X"])
    nn3, deck, e0, ew = d["nn3"], d["deck"], d["e_plain"], d["e_w"]
    ptv = d["pt"]
    n = int(ok.sum())
    cn, ck = nn3.mean(0), deck.mean(0)
    out = dict(n_tracks=int(len(ok)), n_ok=n, nn3_seeds=["1", "2", "3"], n_deck_seeds=int(len(deck)), n_split=N_SPLIT)

    # ----- variables
    F = {nm: X[:, i] for i, nm in enumerate(NAMES)}
    F["d0_mm"], F["z0_mm"] = 10 * X[:, 3], 10 * X[:, 4]  # NN3 inputs 3, 4 = -d [cm], z0 [cm] -> fitted d0 [mm] (d0 = -d), z0 [mm]
    F["abs_c"], F["q"] = np.abs(X[:, 0]), np.sign(X[:, 0])
    F["pt_fit"], F["abs_eta_fit"], F["sig_pt"] = d["pt_fit"], np.abs(X[:, 1]), d["sig"]
    F["d0q_mm"], F["abs_d0_mm"] = F["d0_mm"] * F["q"], np.abs(F["d0_mm"])
    F["nhits"], F["log_pt_fit"], F["radl"] = X[:, 58], np.log(d["pt_fit"]), d["radl"]
    for k in ("neg_d_cm", "z0_cm"):
        F.pop(k)
    Fo = {k: v[ok] for k, v in F.items()}
    names = list(F)
    out["e_w_vs_e_plain"] = dict(s68_plain=EV.s68(e0), s68_w=EV.s68(ew), frac_tracks_differ_by_gt_1pct_of_s68=float(np.mean(np.abs(ew - e0) > 0.01 * EV.s68(e0))))

    # ----- 1. seeds
    core = np.abs(e0) <= 3 * EV.s68(e0)
    sel = {"all": ok, "core": ok & core}
    def pairs(M, f, m):
        return [f(M[i][m], M[j][m]) for i in range(len(M)) for j in range(i)]
    def stats(v):
        return dict(mean=float(np.mean(v)), min=float(np.min(v)), max=float(np.max(v)), n=len(v))
    seeds = dict(core_definition=f"|e_plain| <= 3 x s68(e_plain) = {3 * EV.s68(e0):.3f} % of pT", n_core=int((ok & core).sum()), n_all=n)
    for tag, m in sel.items():
        seeds[tag] = dict(
            nn3_pairs_pearson=stats(pairs(nn3, pearson, m)), nn3_pairs_spearman=stats(pairs(nn3, spearman, m)),
            deck_pairs_pearson=stats(pairs(deck, pearson, m)), deck_pairs_spearman=stats(pairs(deck, spearman, m)),
            nn3_mean_vs_deck_mean=dict(pearson=pearson(cn[m], ck[m]), spearman=spearman(cn[m], ck[m]), pearson_clipped_p1_p99=pearson(clip(cn[m]), clip(ck[m]))))
        seeds[tag]["nn3_pairs_pearson_clipped_p1_p99"] = stats(pairs(nn3, lambda a, b: pearson(clip(a), clip(b)), m))
        seeds[tag]["deck_pairs_pearson_clipped_p1_p99"] = stats(pairs(deck, lambda a, b: pearson(clip(a), clip(b)), m))
    top = {}
    for nm, c in (("nn3_mean", cn), ("deck_mean", ck), ("nn3_seed1", nn3[0]), ("deck_seed1", deck[0])):
        dev = (c[ok] - np.median(c[ok])) ** 2
        s = np.sort(dev)[::-1]
        top[nm] = dict(share_of_variance_from_top1pct_tracks=float(s[:max(1, n // 100)].sum() / dev.sum()), share_top0p1pct=float(s[:max(1, n // 1000)].sum() / dev.sum()),
                       std_all=float(np.std(c[ok])), std_core=float(np.std(c[ok & core])), median=float(np.median(c[ok])), p1=float(np.percentile(c[ok], 1)), p99=float(np.percentile(c[ok], 99)))
    seeds["variance_concentration"] = top
    # noise of a seed mean from the seed scatter (clipped P1-P99 as in R^2): share of Var(seed mean) that is seed noise
    for nm, M in (("nn3", nn3), ("deck", deck)):
        Mc = np.stack([clip(m[ok]) for m in M])
        seeds[f"{nm}_seedmean_noise_share_of_variance_clipped"] = float(Mc.var(0, ddof=1).mean() / len(M) / Mc.mean(0).var())
    out["seed_stats"] = seeds
    out["corr_percentiles"] = {nm: dict(zip(("p0.5", "p1", "p16", "p50", "p84", "p99", "p99.5"), np.percentile(c[ok], [0.5, 1, 15.87, 50, 84.13, 99, 99.5]).tolist()))
                               for nm, c in (("nn3_mean", cn), ("deck_mean", ck), ("e_plain", e0), ("e_w", ew))}
    out["corr_vs_error_pearson"] = dict(nn3_vs_e_plain=pearson(cn[ok], e0[ok]), nn3_vs_e_plain_core=pearson(cn[sel["core"]], e0[sel["core"]]),
                                        deck_vs_e_w=pearson(ck[ok], ew[ok]), deck_vs_e_w_core=pearson(ck[sel["core"]], ew[sel["core"]]),
                                        nn3_vs_e_plain_spearman=spearman(cn[ok], e0[ok]), deck_vs_e_w_spearman=spearman(ck[ok], ew[ok]))
    print("seeds", json.dumps(seeds, default=float)[:1500], flush=True)

    # ----- 2. out-of-sample variance explained
    Y = {"nn3": cn[ok], "deck": ck[ok]}
    Yc = {k: clip(v) for k, v in Y.items()}
    def rr(nm, p):
        return dict(clipped=r2(Yc[nm], p), raw=r2(Y[nm], p))
    def table_r2(nm, xs, nbs, stat=np.median):
        ps = [cross_table([Fo[x] if isinstance(x, str) else x for x in xs], Yc[nm], nbs, k, stat) for k in range(N_SPLIT)]
        r = [rr(nm, p) for p in ps]
        return dict(clipped=float(np.mean([a["clipped"] for a in r])), clipped_min=float(np.min([a["clipped"] for a in r])), clipped_max=float(np.max([a["clipped"] for a in r])),
                    raw=float(np.mean([a["raw"] for a in r])))
    expl = {}
    for nm in Y:
        r = {"tab1d_20bins": {v: table_r2(nm, [v], [20]) for v in names}}
        r["tab1d_top"] = dict(sorted(((k, v["clipped"]) for k, v in r["tab1d_20bins"].items()), key=lambda t: -t[1])[:12])
        cand = ["abs_eta_fit", "sig_pt", "nhits", "d0q_mm", "d0_mm", "pt_fit", "c", "phi_rel", "radl", "abs_d0_mm", "z0_mm"]
        r["tab2d_10x10"] = {f"{a}|{b}": table_r2(nm, [a, b], [10, 10])["clipped"] for a, b in combinations(cand, 2)}
        r["tab2d_top"] = dict(sorted(r["tab2d_10x10"].items(), key=lambda t: -t[1])[:10])
        r["tab_charge_only"] = table_r2(nm, ["q"], [2])
        r["tab_abseta_x_abs_c_10x10 (= |eta| x fitted pT)"] = table_r2(nm, ["abs_eta_fit", "abs_c"], [10, 10])
        r["tab_abseta_x_signed_c_10x10"] = table_r2(nm, ["abs_eta_fit", "c"], [10, 10])
        r["tab_abseta_x_charge_x_abs_c (2 x 12 eta bins of 0.2 x 8 |c| octiles)"] = table_r2(nm, [Fo["q"], np.minimum(Fo["abs_eta_fit"] // 0.2, 11), Fo["abs_c"]], [2, 12, 8])
        r["tab_abseta_20_x_nhits_exact"] = table_r2(nm, ["abs_eta_fit", "nhits"], [20, np.array([3.5, 4.5, 5.5])])
        r["tab_abseta_x_pt_fit_15x15"] = table_r2(nm, ["abs_eta_fit", "pt_fit"], [15, 15])
        r["tab_abseta_x_pt_fit_x_nhits"] = table_r2(nm, ["abs_eta_fit", "pt_fit", "nhits"], [10, 10, np.array([3.5, 4.5, 5.5])])
        # linear (ridge, standardised) on all 70 inputs, 10 splits
        Z = (X[ok] - X[ok].mean(0)) / (X[ok].std(0) + 1e-12)
        A = np.c_[Z, np.ones(len(Z))]
        def lin(u, w):
            R = 1e-3 * np.eye(A.shape[1]); R[-1, -1] = 0
            return A[w] @ np.linalg.solve(A[u].T @ A[u] + R * len(u), A[u].T @ Yc[nm][u])
        pl = [cross(lin, n, k) for k in range(N_SPLIT)]
        r["linear_all70_ridge"] = dict(clipped=float(np.mean([r2(Yc[nm], p) for p in pl])), clipped_min=float(np.min([r2(Yc[nm], p) for p in pl])),
                                       clipped_max=float(np.max([r2(Yc[nm], p) for p in pl])), raw=float(np.mean([r2(Y[nm], p) for p in pl])))
        # gradient boosting surrogates on small input subsets, 5 splits
        sets = {"abs_eta_fit": ["abs_eta_fit"], "sig_pt": ["sig_pt"], "abs_eta_fit+pt_fit": ["abs_eta_fit", "pt_fit"], "c+eta_fit": ["c", "eta_fit"],
                "c+eta_fit+sig_pt": ["c", "eta_fit", "sig_pt"], "c+eta_fit+d0_mm": ["c", "eta_fit", "d0_mm"], "c+eta_fit+sig_pt+d0_mm": ["c", "eta_fit", "sig_pt", "d0_mm"],
                "c+eta_fit+sig_pt+nhits": ["c", "eta_fit", "sig_pt", "nhits"], "5 fitted params (c, eta, phi_rel, d0, z0)": ["c", "eta_fit", "phi_rel", "d0_mm", "z0_mm"],
                "5 fitted params + 5 sigmas": ["c", "eta_fit", "phi_rel", "d0_mm", "z0_mm"] + [f"lsig_{x}" for x in ("kappa", "phi0", "d", "z0", "tanl")]}
        gb = {}
        for kk, cols in list(sets.items()) + [("all 70 NN3 inputs", None)]:
            M = X[ok] if cols is None else np.c_[tuple(Fo[c] for c in cols)]
            ps = [gbm_cross(M, Yc[nm], k) for k in range(5)]
            rs = [rr(nm, p) for p in ps]
            gb[kk] = dict(clipped=float(np.mean([a["clipped"] for a in rs])), clipped_min=float(np.min([a["clipped"] for a in rs])), clipped_max=float(np.max([a["clipped"] for a in rs])),
                          raw=float(np.mean([a["raw"] for a in rs])))
        r["gbm"] = gb
        # greedy forward selection of input variables for GBM (split 0, clipped R^2)
        pool = ["abs_eta_fit", "pt_fit", "sig_pt", "nhits", "d0q_mm", "d0_mm", "phi_rel", "z0_mm", "c", "log_chi2", "radl", "cor1", "lsig_kappa", "lsig_d", "abs_d0_mm"]
        chosen, hist = [], []
        for _ in range(4):
            best = max((c for c in pool if c not in chosen), key=lambda c: r2(Yc[nm], gbm_cross(np.c_[tuple(Fo[x] for x in chosen + [c])], Yc[nm], 0)))
            chosen.append(best)
            hist.append(dict(added=best, r2_clipped_split0=r2(Yc[nm], gbm_cross(np.c_[tuple(Fo[x] for x in chosen)], Yc[nm], 0))))
        r["gbm_forward_selection"] = hist
        expl[nm] = r
        print(nm, "1D top", {k: round(v, 3) for k, v in r["tab1d_top"].items()}, "\n  2D top", {k: round(v, 3) for k, v in r["tab2d_top"].items()},
              "\n  linear", r["linear_all70_ridge"], "\n  gbm", {k: round(v["clipped"], 3) for k, v in gb.items()}, "\n  fwd", hist, flush=True)
    # noise ceiling and cross-prediction of the two nets
    expl["cross_net"] = dict(r2_deck_mean_predicted_by_nn3_mean_clipped=r2(Yc["deck"], np.polyval(np.polyfit(Yc["nn3"], Yc["deck"], 1), Yc["nn3"])),
                             pearson_clipped_p1_p99=pearson(Yc["nn3"], Yc["deck"]))
    out["explained"] = expl

    # tail tracks: the 1 % of tracks with the largest |correction - median|
    tl = {}
    for nm, c, e in (("nn3_mean", cn, e0), ("deck_mean", ck, ew)):
        dv = np.abs(c - np.median(c[ok]))
        thr = np.percentile(dv[ok], 99)
        t1 = ok & (dv >= thr)
        tl[nm] = dict(n=int(t1.sum()), abs_corr_threshold=float(thr), median_nhits=float(np.median(F["nhits"][t1])), median_abs_eta_fit=float(np.median(F["abs_eta_fit"][t1])),
                      median_sig_pt=float(np.median(F["sig_pt"][t1])), median_abs_d0_mm=float(np.median(F["abs_d0_mm"][t1])), median_pt_fit=float(np.median(F["pt_fit"][t1])),
                      frac_with_abs_d0_gt_2mm=float(np.mean(F["abs_d0_mm"][t1] > 2)), median_error_before=float(np.median(e[t1])), median_abs_error_before=float(np.median(np.abs(e[t1]))),
                      median_abs_error_after=float(np.median(np.abs(e[t1] + c[t1]))), frac_abs_error_reduced=float(np.mean(np.abs(e[t1] + c[t1]) < np.abs(e[t1]))),
                      pearson_corr_vs_error_in_tail=pearson(c[t1], e[t1]), spearman_corr_vs_error_in_tail=spearman(c[t1], e[t1]), median_corr=float(np.median(c[t1])))
    t_n, t_k = ok & (np.abs(cn - np.median(cn[ok])) >= np.percentile(np.abs(cn - np.median(cn[ok]))[ok], 99)), ok & (np.abs(ck - np.median(ck[ok])) >= np.percentile(np.abs(ck - np.median(ck[ok]))[ok], 99))
    tl["overlap_of_top1pct_sets_nn3_deck"] = float((t_n & t_k).sum() / (t_n | t_k).sum())
    out["tail_tracks_top1pct"] = tl
    # does fitted d0 matter in the bulk?  GBM (c, eta) vs (c, eta, d0), cross-fit predictions, R^2 inside / outside |fitted d0| < 2 mm
    d0s = {}
    inside = np.abs(Fo["d0_mm"]) < 2
    for nm in Y:
        r = {}
        for tag, cols in (("c+eta_fit", ["c", "eta_fit"]), ("c+eta_fit+d0_mm", ["c", "eta_fit", "d0_mm"])):
            M = np.c_[tuple(Fo[c] for c in cols)]
            ps = [gbm_cross(M, Yc[nm], k) for k in range(5)]
            r[tag] = dict(r2_clipped_all=float(np.mean([r2(Yc[nm], p) for p in ps])), r2_clipped_abs_d0_lt_2mm=float(np.mean([r2(Yc[nm][inside], p[inside]) for p in ps])),
                          r2_clipped_abs_d0_ge_2mm=float(np.mean([r2(Yc[nm][~inside], p[~inside]) for p in ps])), n_inside=int(inside.sum()), n_outside=int((~inside).sum()))
        d0s[nm] = r
    out["d0_dependence_gbm"] = d0s

    # ----- 3. what the plain fit's bias looks like, and whether the corrections are its mirror image
    pk = lambda m: m & ok
    def bytab(v, ed):
        o = {}
        for lo, hi in zip(ed[:-1], ed[1:]):
            m = pk((v >= lo) & (v < hi))
            if m.sum() >= 30:
                o[f"{lo:g}..{hi:g}"] = dict(n=int(m.sum()), e_plain_median=float(np.median(e0[m])), e_w_median=float(np.median(ew[m])), nn3_median=float(np.median(cn[m])),
                                           deck_median=float(np.median(ck[m])), nn3_p16=float(np.percentile(cn[m], 15.87)), nn3_p84=float(np.percentile(cn[m], 84.13)),
                                           sig_pt_median=float(np.median(F["sig_pt"][m])))
        return o
    out["bias_by"] = dict(
        nhits=bytab(F["nhits"], np.array([2.5, 3.5, 4.5, 5.5, 6.5])), abs_eta_fit=bytab(F["abs_eta_fit"], np.array([0, .3, .6, .9, 1.2, 1.6, 2.0, 2.4])),
        abs_eta_true=bytab(d["abseta"], np.array([0, .3, .6, .9, 1.2, 1.6, 2.0, 2.4])),
        fitted_pt_GeV=bytab(F["pt_fit"], np.array([0, 10, 20, 30, 45, 65, 100, 135, 1e4])), true_pt_GeV=bytab(ptv, np.array([0, 10, 20, 30, 45, 65, 100, 135, 1e4])),
        d0q_mm=bytab(F["d0q_mm"], np.array([-1e3, -4, -3, -2, -1, 0, 1, 2, 3, 4, 1e3])), sig_pt=bytab(F["sig_pt"], np.array([0, 2, 3, 5, 8, 15, 1e4])),
        charge=bytab(F["q"], np.array([-2, 0, 2])))
    # hypotheses fitted on the plain fit alone (no net): -median(e_plain | x) tables, cross-fitted
    eo = e0[ok]
    hb = {}
    for tag, xs, nbs in (("abs_eta_fit", ["abs_eta_fit"], [20]), ("abs_eta_fit x nhits", ["abs_eta_fit", "nhits"], [10, np.array([3.5, 4.5, 5.5])]), ("abs_eta_fit x d0q_mm (fixed mm edges)", ["abs_eta_fit", "d0q_mm"], [10, np.array([-3, -2, -1, 0, 1, 2, 3])]),
                         ("abs_eta_fit x pt_fit", ["abs_eta_fit", "pt_fit"], [10, 10]), ("abs_eta_fit x sig_pt", ["abs_eta_fit", "sig_pt"], [10, 10])):
        ps = [cross_table([Fo[x] for x in xs], -eo, nbs, k) for k in range(N_SPLIT)]
        hb[tag] = dict(corr_with_nn3_clipped=float(np.mean([pearson(clip(p), Yc["nn3"]) for p in ps])), corr_with_deck_clipped=float(np.mean([pearson(clip(p), Yc["deck"]) for p in ps])),
                       spearman_with_nn3=float(np.mean([spearman(p, Y["nn3"]) for p in ps])), spearman_with_deck=float(np.mean([spearman(p, Y["deck"]) for p in ps])))
    out["minus_median_plain_error_tables"] = hb
    # prior-edge conditional-mean update of kappa (true d0 flat in +-2 mm; fitted |d0| > 2 mm partly error, kappa-d correlation): does it predict the plain error / the corrections?
    C = X[:, 59:69]
    kap, sk, sd, rho = -K_FF * X[:, 0], np.exp(X[:, 5]), np.exp(X[:, 7]), C[:, 1]
    dcm = -X[:, 3]
    form = np.nan_to_num(100 * (np.abs(kap) / np.abs(kap + rho * sk / sd * (np.clip(dcm, -0.2, 0.2) - dcm)) - 1))
    edge = np.abs(F["d0_mm"]) > 2
    ee = edge[ok]
    pe = {"n_abs_d0_gt_2mm": int(ee.sum())}
    f_ = form[ok]
    for nm, y in (("nn3_mean_corr", cn[ok]), ("deck_mean_corr", ck[ok]), ("minus_e_plain", -e0[ok])):
        lo, hi = np.percentile(y[ee], [2, 98])
        m = ee & (y > lo) & (y < hi)
        pe[nm] = dict(slope=float(np.polyfit(f_[m], y[m], 1)[0]), pearson=pearson(f_[m], y[m]), n=int(m.sum()))
    out["prior_edge_formula"] = pe

    # ----- 4. simple rules on e_plain, fitted on the other half (cross-fit), 10 random splits
    simple = {}  # name -> (xs, nbs, target, stat)
    DE = np.array([-3, -2, -1, 0, 1, 2, 3])
    for tname, tgt in (("NN3 corr", Yc["nn3"]), ("-e_plain", clip(-eo))):
        for stat_name, stat in (("median", np.median), ("mean", np.mean)):
            if tname == "-e_plain" and stat_name == "mean":
                tg = tgt
            else:
                tg = tgt
            for sn, xs, nbs in (("|eta| 20 bins", ["abs_eta_fit"], [20]), ("|eta| 40 bins", ["abs_eta_fit"], [40]), ("|eta| x nhits", ["abs_eta_fit", "nhits"], [20, np.array([3.5, 4.5, 5.5])]),
                                ("|eta| x d0q", ["abs_eta_fit", "d0q_mm"], [10, DE]), ("|eta| x d0q 20 eta bins", ["abs_eta_fit", "d0q_mm"], [20, DE]), ("|eta| x pT_fit 10x10", ["abs_eta_fit", "pt_fit"], [10, 10]),
                                ("|eta| x pT_fit 15x15", ["abs_eta_fit", "pt_fit"], [15, 15]), ("|eta| x sigma_pT", ["abs_eta_fit", "sig_pt"], [10, 10]), ("sigma_pT 20 bins", ["sig_pt"], [20]),
                                ("sigma_pT x d0q", ["sig_pt", "d0q_mm"], [10, DE])):
                simple[f"{sn} | {stat_name} of {tname}"] = (xs, nbs, tg, stat, tname)
    def rule_pred(key, k):
        xs, nbs, tg, stat, _ = simple[key]
        p = np.zeros(len(ok))
        p[ok] = cross_table([Fo[x] for x in xs], tg, nbs, k, stat)
        return p
    base = EV.s68(e0)
    rres = {}
    for key in simple:
        rs = [s68g(e0 + rule_pred(key, k), ptv) for k in range(N_SPLIT)]
        rres[key] = dict(s68_all_mean_sel=float(np.mean([r["all"] for r in rs[:N_SEL]])), s68_all_mean_rest=float(np.mean([r["all"] for r in rs[N_SEL:]])),
                         s68_all_mean=float(np.mean([r["all"] for r in rs])), per_group_mean={g: float(np.mean([r[g] for r in rs])) for g in rs[0]})
    best = min(rres, key=lambda k: rres[k]["s68_all_mean_sel"])
    out["simple_rules"] = dict(candidates=rres, best_by_splits_0_to_4=best, note="best chosen on the s68 mean over splits 0..%d; the candidates differ by ~0.01 % of pT, so the pick is mildly optimistic" % (N_SEL - 1, N_SEL - 1))
    print("simple rules (s68 all, mean over splits 0-4):", flush=True)
    for k, v in sorted(rres.items(), key=lambda t: t[1]["s68_all_mean_sel"]):
        print(f"   {k:60s} {v['s68_all_mean_sel']:.4f} ({v['s68_all_mean_rest']:.4f}) " + " ".join(f"{g}:{v['per_group_mean'][g]:.3f}" for g in EV.BINS), flush=True)
    # best rule not using the nets at all
    best_nonet = min((k for k in rres if "-e_plain" in k), key=lambda k: rres[k]["s68_all_mean_sel"])

    # ----- 5. surrogate (GBM) gain over the splits: trained on NN3 mean correction (clipped), applied to e_plain
    sur = {}
    for tag, cols in (("GBM(c, eta_fit, sigma_pT, d0_mm)", ["c", "eta_fit", "sig_pt", "d0_mm"]), ("GBM(c, eta_fit)", ["c", "eta_fit"]), ("GBM(all 70 NN3 inputs)", None)):
        M = X[ok] if cols is None else np.c_[tuple(Fo[c] for c in cols)]
        g = []
        for k in range(N_SPLIT):
            p = np.zeros(len(ok))
            p[ok] = gbm_cross(M, Yc["nn3"], k)
            g.append(base - EV.s68(e0 + p))
        sur[tag] = dict(gains=g, mean=float(np.mean(g)), min=float(np.min(g)), max=float(np.max(g)))
    rob = {}
    for key in (best, best_nonet, "|eta| 20 bins | median of -e_plain"):
        rs = [base - EV.s68(e0 + rule_pred(key, k)) for k in range(N_SPLIT)]
        rob[key] = dict(gains=rs, mean=float(np.mean(rs)), min=float(np.min(rs)), max=float(np.max(rs)), significant=bool(np.min(rs) > 0))
    for v in sur.values():
        v["significant"] = bool(v["min"] > 0)
    gn = base - EV.s68(e0 + cn)
    # ----- 6. headline s68 table (rule: split 0, every track predicted by a table fitted on the other half), paired bootstrap vs the base fit
    pr = rule_pred(best, 0)
    pn = rule_pred(best_nonet, 0)
    E = {"plain fit": e0, "plain + NN3 (seed mean)": e0 + cn, "W fit (deck)": ew, "W fit + deck nets (seed mean)": ew + ck, f"simple rule: {best}": e0 + pr, f"simple rule without net: {best_nonet}": e0 + pn}
    base_of = {"plain + NN3 (seed mean)": e0, "W fit + deck nets (seed mean)": ew, f"simple rule: {best}": e0, f"simple rule without net: {best_nonet}": e0}
    tab = {k: dict(s68=s68g(v, ptv), **({"diff_to_base": boot_groups(v, base_of[k], ptv)} if k in base_of else {})) for k, v in E.items()}
    tab["NN3 single seeds"] = {f"s{s}": EV.s68(e0 + nn3[i]) for i, s in enumerate(("1", "2", "3"))}
    tab["deck single seeds"] = [EV.s68(ew + deck[i]) for i in range(len(deck))]
    for k, v in tab.items():
        if isinstance(v, dict) and "s68" in v:
            print(f"{k:70s} " + " ".join(f"{g}:{v['s68'][g]:.3f}" for g in v["s68"]) + (" | diff all %.3f [%.3f, %.3f]" % (v["diff_to_base"]["all"]["diff"], v["diff_to_base"]["all"]["lo"], v["diff_to_base"]["all"]["hi"]) if "diff_to_base" in v else ""), flush=True)

    out["headline"] = headline(out, tab, rob, sur, gn, best, best_nonet)
    out["headline"]["s68"]["table"] = tab
    Path(HERE / "learn_pt.json").write_text(json.dumps(out, indent=1, default=float))
    plot(d, F, ok, cn, ck, e0)


def headline(out, tab, rob, sur, gn, best, best_nonet):
    return _headline(out, tab, rob, sur, gn, best, best_nonet)


def _headline(out, tab, rob, sur, gn, best, best_nonet):
    ex, ss = out["explained"], out["seed_stats"]
    return dict(
        function=FUNCTION_TEXT(out, tab, rob, sur, best, best_nonet),
        s68=dict(units="pT error, % of pT (1 sigma = (P84.13 - P15.87) / 2); groups = true pT 0-30, 30-65, 65-100, 100-135, >=135 GeV; held-out: simple rule and surrogates cross-fitted (split 0)",
                 note="deck seed mean = mean over the 10 per-seed corrections added to the W fit error (results.json deck5 uses the mean prediction: 3.177)"),
        robustness=dict(n_random_half_splits=N_SPLIT, gain_definition="s68(plain fit) - s68(plain fit + correction) over all tracks [% of pT]; significant only if min over splits > 0",
                        NN3_seed_mean_gain=gn, simple_rules=rob, surrogates=sur),
        seeds=dict(all_tracks={k: ss["all"][k] for k in ss["all"]}, core_tracks={k: ss["core"][k] for k in ss["core"]}, core_definition=ss["core_definition"], n_core=ss["n_core"],
                   note="raw Pearson on all tracks is set by < 1 % of the tracks (top 1 % carry > 99.9 % of the variance of the corrections, see variance_concentration): read the clipped (P1-P99) Pearson and the Spearman",
                   variance_concentration=ss["variance_concentration"]),
        explained=EXPLAINED_SUMMARY(ex),
        unexplained=UNEXPLAINED_TEXT(out, ex))


def EXPLAINED_SUMMARY(ex):
    pick = lambda nm, v: v
    o = {}
    for nm in ("nn3", "deck"):
        e = ex[nm]
        o[nm] = {"1D table |eta_fit| 20 bins": e["tab1d_20bins"]["abs_eta_fit"], "1D table sigma_pT 20 bins": e["tab1d_20bins"]["sig_pt"], "1D table fitted pT 20 bins": e["tab1d_20bins"]["pt_fit"],
                 "1D table charge": e["tab_charge_only"], "2D table |eta_fit| x fitted pT 10x10": e["tab_abseta_x_abs_c_10x10 (= |eta| x fitted pT)"],
                 "2D table |eta_fit| x fitted d0*q 10x10": {"clipped": e["tab2d_10x10"].get("abs_eta_fit|d0q_mm")}, "linear all 70 inputs (ridge)": e["linear_all70_ridge"], "GBM": e["gbm"]}
    return dict(models="out-of-sample (2-fold cross-fit over random halves; 10 splits for tables / linear, 5 for GBM), target = seed-mean correction (NN3: seeds 1-3; deck: 10 seeds), clipped = P1-P99 of the target; inputs: fitted variables named in the keys; 'all 70' = the 70 raw NN3 input features",
                values=o)


def FUNCTION_TEXT(out, tab, rob, sur, best, best_nonet):
    b = out["bias_by"]
    g = lambda k, bin_, f: b[k][bin_][f]
    ex = out["explained"]
    r2d = lambda nm: ex[nm]["tab_abseta_x_abs_c_10x10 (= |eta| x fitted pT)"]["clipped"]
    return dict(
        NN3=(f"A smooth, negative-valued function of the fitted track: it removes the plain fit's median pT over-estimate, which depends on fitted |eta| (median correction {g('abs_eta_fit', '0..0.3', 'nn3_median'):+.2f} % of pT at |eta| < 0.3, "
             f"{g('abs_eta_fit', '1.2..1.6', 'nn3_median'):+.2f} at 1.2-1.6, {g('abs_eta_fit', '2..2.4', 'nn3_median'):+.2f} at 2.0-2.4) and on fitted pT (larger below 65 GeV); it is larger still when the plain fit's predicted sigma(pT) is above 8 % of pT "
             f"({g('sig_pt', '15..10000', 'nn3_median'):+.1f} % of pT above 15 %) and it depends on fitted d0 x sign(c) (a 10 x 10 table on |eta_fit| x fitted pT explains {r2d('nn3'):.2f} of the clipped variance out of sample, "
             f"gradient boosting on (c, eta, d0) {ex['nn3']['gbm']['c+eta_fit+d0_mm']['clipped']:.2f}, on all 70 inputs {ex['nn3']['gbm']['all 70 NN3 inputs']['clipped']:.2f}); charge alone carries nothing (R^2 0.00)."),
        deck=(f"The same kind of function, a bias removal as a function of fitted |eta|, fitted pT, predicted sigma(pT) and fitted d0 x sign(c), with a smaller explained fraction ({r2d('deck'):.2f} for the |eta_fit| x fitted pT table, "
              f"{ex['deck']['gbm']['c+eta_fit+d0_mm']['clipped']:.2f} with d0 added, {ex['deck']['gbm']['all 70 NN3 inputs']['clipped']:.2f} all 70 inputs) and a larger correction at low fitted pT ({g('fitted_pt_GeV', '0..10', 'deck_median'):+.2f} % of pT at 0-10 GeV vs NN3 {g('fitted_pt_GeV', '0..10', 'nn3_median'):+.2f})."),
        same_function=(f"Similar but not identical: rank correlation of the seed-mean corrections {out['seed_stats']['all']['nn3_mean_vs_deck_mean']['spearman']:.2f} (all tracks) / {out['seed_stats']['core']['nn3_mean_vs_deck_mean']['spearman']:.2f} (core), "
                       f"Pearson on P1-P99-clipped corrections {out['seed_stats']['all']['nn3_mean_vs_deck_mean']['pearson_clipped_p1_p99']:.2f}; the deck nets differ in the tails (d0 x sign(c) < -2 mm: deck median correction {g('d0q_mm', '-4..-3', 'deck_median'):+.1f} % of pT, NN3 {g('d0q_mm', '-4..-3', 'nn3_median'):+.1f}). "
                       f"Neither net is a linear function of its inputs (ridge on all 70 inputs: {ex['nn3']['linear_all70_ridge']['clipped']:.2f} NN3, {ex['deck']['linear_all70_ridge']['clipped']:.2f} deck, clipped R^2)."),
        simple_rule=("A 20-bin table of minus the plain fit's median pT error on fitted |eta| alone (fitted on the other half of the tracks, no net) reproduces most of the s68 gain; adding fitted d0 x sign(c) (table fitted to the NN3 correction) adds little."))


def UNEXPLAINED_TEXT(out, ex):
    t, sd = out["tail_tracks_top1pct"], out["seed_stats"]
    return [
        "Why the plain fit over-estimates pT (median error +3.4 % of pT at fitted |eta| 2.0-2.4, +3.3 / +3.6 % with 3 / 4 hits, +0.3 % with 6 hits) is not identified: I tested no cause (unconverged 2 Gauss-Newton steps, hit-error model, material). Energy loss would make the fitted pT too small, the opposite sign.",
        f"The d0 x sign(c) dependence is documented, not explained: at fitted d0 x sign(c) of +2..+3 mm the plain fit's median error is +6.4 % of pT and the nets correct only -3.7 (NN3) / -5.0 (deck) % of pT; below -2 mm the plain median error is -4.6 / -36 / -64 % of pT while the nets correct +0.2 / +1.4 / +1.1 (NN3), +1.0 / +7.3 / +12.3 (deck). The conditional-mean prior-edge formula (true d0 flat in +-2 mm) correlates only {out['prior_edge_formula']['nn3_mean_corr']['pearson']:.2f} (NN3), {out['prior_edge_formula']['deck_mean_corr']['pearson']:.2f} (deck), {out['prior_edge_formula']['minus_e_plain']['pearson']:.2f} (minus plain error) on the 782 tracks with |fitted d0| > 2 mm.",
        f"Unexplained clipped variance with all 70 inputs: {1 - ex['nn3']['gbm']['all 70 NN3 inputs']['clipped']:.2f} (NN3), {1 - ex['deck']['gbm']['all 70 NN3 inputs']['clipped']:.2f} (deck); seed noise of the seed mean is only {sd['nn3_seedmean_noise_share_of_variance_clipped']:.3f} / {sd['deck_seedmean_noise_share_of_variance_clipped']:.3f} of its variance, so most of the remainder is reproducible structure that the surrogates miss.",
        f"The top 1 % of tracks (|correction - median| above {t['nn3_mean']['abs_corr_threshold']:.0f} % of pT NN3 / {t['deck_mean']['abs_corr_threshold']:.0f} deck) carry {out['seed_stats']['variance_concentration']['nn3_mean']['share_of_variance_from_top1pct_tracks']:.4f} (NN3) / {out['seed_stats']['variance_concentration']['deck_mean']['share_of_variance_from_top1pct_tracks']:.5f} (deck) of the raw variance of the corrections, so raw R^2 is 0 for every model; what the nets do on these tracks is not modelled (see tail_tracks_top1pct).",
        "Deck seeds disagree in the tails (Pearson between seed corrections, core tracks, mean 0.26, min -0.15; Spearman mean 0.86): single deck seeds are unreliable there.",
        "The best simple rule is picked among 40 candidates on the same tracks (candidates within 0.01-0.02 % of pT), so its gain is mildly optimistic; the pick uses 5 splits and robustness uses all 10. The 29 tracks with an unusable plain fit get no rule correction. The deck s68 uses the mean of the per-seed corrections (3.184 % of pT); results.json uses the mean prediction (3.177)."]


def binned(x, y, nb=20, edges_=None):
    if edges_ is not None:
        ed = edges_
        ix = np.clip(np.searchsorted(ed, x, side="right") - 1, 0, len(ed) - 2)
        k = len(ed) - 1
    else:
        ed = np.unique(np.quantile(x, np.linspace(0, 1, nb + 1)))
        ix = np.clip(np.searchsorted(ed, x, side="right") - 1, 0, len(ed) - 2)
        k = len(ed) - 1
    js = [j for j in range(k) if (ix == j).sum() >= 25]
    xs = np.array([np.median(x[ix == j]) for j in js])
    q = np.array([np.percentile(y[ix == j], [15.87, 50, 84.13]) for j in js])
    return xs, q


def plot(d, F, ok, cn, ck, e0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7})
    fig, ax = plt.subplots(2, 2, figsize=(6.4, 4.6))
    pan = [("abs_eta_fit", None, None), ("pt_fit", "log", None), ("sig_pt", "log", None), ("d0q_mm", None, np.array([-4, -3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4.0]))]
    col = {"NN3 alone (3 seeds)": ("#7570b3", cn), "deck Step 5 (10 seeds)": ("#d95f02", ck)}
    for a, (v, sc, ed) in zip(ax.flat, pan):
        a.tick_params(length=2.5)
        x = F[v][ok]
        m = np.ones(len(x), bool) if ed is None else (x > ed[0]) & (x < ed[-1])
        for nm, (c, y) in col.items():
            xs, q = binned(x[m], y[ok][m], 20, ed)
            a.plot(xs, q[:, 1], "-", color=c, lw=1.2, label=nm)
            a.fill_between(xs, q[:, 0], q[:, 2], color=c, alpha=0.2, lw=0)
        xs, q = binned(x[m], -e0[ok][m], 20, ed)
        a.plot(xs, q[:, 1], "--", color="0.25", lw=1, label=r"$-$ median plain-fit error")
        a.axhline(0, color="0.6", lw=0.5)
        a.set_xlabel(LAB[v])
        if sc:
            a.set_xscale(sc)
        a.set_ylim(-12, 4)
    for a in ax[:, 0]:
        a.set_ylabel(r"correction [% of $p_T$]")
    ax[0, 0].legend(loc="lower left", frameon=False)
    fig.subplots_adjust(left=0.11, right=0.99, top=0.98, bottom=0.09, wspace=0.28, hspace=0.32)
    (HERE / "plots").mkdir(exist_ok=True)
    fig.savefig(HERE / "plots" / "learn_pt.pdf")


def plot_only():
    d = np.load(CACHE)
    X = np.nan_to_num(d["X"])
    F = dict(abs_eta_fit=np.abs(X[:, 1]), sig_pt=d["sig"], d0q_mm=10 * X[:, 3] * np.sign(X[:, 0]), nhits=X[:, 58], pt_fit=d["pt_fit"])
    plot(d, F, d["ok"], d["nn3"].mean(0), d["deck"].mean(0), d["e_plain"])


if __name__ == "__main__":
    plot_only() if "--plot-only" in sys.argv else main()
