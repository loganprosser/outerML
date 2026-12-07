"""manual-gigafitter: what function the net after the fit learns for target eta -> learn_eta.json (top-level "headline"), plots/learn_eta.pdf (run through run.sh, CPU only)
Corrections (report units, eta 1e-4), test_disp, 12,126 tracks: NN3 alone 16x16, seeds 1-3 (seed mean) = e_nn3 - e_plain; deck Step 5 nets (10 seeds, seed mean) = the deck net's own output,
deck error = e_w + correction (e_w = error of the deck's own weighted fit, learn_vars.load); the deck side is always measured against e_w, the NN3 side against e_plain.
All R^2 are out of sample: tables / linear fits / surrogates fitted on a random half of the tracks, R^2 = 1 - SSE / SST on the other half (SST about that half's mean); clipped = target and prediction clipped at P1-P99 of the fitting half.
Variables: the NN3 input vector (gf.track_feats: fitted params, log sigmas, 12 hit residuals, chi2) rebuilt as in explain.py, plus the fit's pT and nhits; u = rz_1 - rz_3.
Residual naming: rphi_k / rz_k = hit k (1 = innermost) minus the fitted helix point [um], along the transverse normal / the other normal (the r-z direction) to the track.
Simple rules are fitted on half A and evaluated on the held-out half B; the robustness section repeats this on 10 random half splits (seeds 100-109) with a paired bootstrap interval per split."""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch

import evaluate as EV
import gf as G
import learn_vars as LV

torch.set_num_threads(8)
HERE = Path(__file__).resolve().parent
NB1, NB2 = 20, 10
rng = np.random.default_rng(0)


def edges(x, nb):
    return np.unique(np.quantile(x, np.linspace(0, 1, nb + 1)[1:-1]))


def table(xs_a, ya, xs_b, nb):
    """median of ya per quantile cell of the variables xs_a (1 or 2); predicts on xs_b with the same cell edges"""
    es = [edges(x, nb) for x in xs_a]
    ka = np.zeros(len(ya), int)
    kb = np.zeros(len(xs_b[0]), int)
    for e, xa, xb in zip(es, xs_a, xs_b):
        ka, kb = ka * (len(e) + 1) + np.searchsorted(e, xa), kb * (len(e) + 1) + np.searchsorted(e, xb)
    med = {k: np.median(ya[ka == k]) for k in np.unique(ka)}
    g = np.median(ya)
    return np.array([med.get(k, g) for k in kb])


def r2(y, p):
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def clipfit(Fa, Fb):
    lo, hi = np.percentile(Fa, [1, 99], 0)
    return np.clip(Fa, lo, hi), np.clip(Fb, lo, hi)


def lin(Xa, ya, Xb, lam=1e-3):
    """ridge-regularised least squares on standardised columns; columns winsorised at the training half's P1 / P99 (the residuals have outliers of 10^4 um)"""
    Xa, Xb = clipfit(Xa, Xb)
    mu, sd = Xa.mean(0), Xa.std(0) + 1e-12
    A = np.c_[(Xa - mu) / sd, np.ones(len(Xa))]
    w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ ya)
    return np.c_[(Xb - mu) / sd, np.ones(len(Xb))] @ w


def gam(Xa, ya, Xb, k=8):
    """additive model: every column gets its own piecewise-linear function (hinge basis, k knots between P2 and P98), ridge 5; no interaction between columns"""
    Xa, Xb = clipfit(Xa, Xb)
    kn = np.percentile(Xa, np.linspace(2, 98, k), 0)
    f = lambda X: np.concatenate([X] + [np.maximum(X - kn[i], 0) for i in range(k)], 1)
    return lin(f(Xa), ya, f(Xb), 5.0)


def mlp(Xa, ya, Xb, seed=0, epochs=600):
    """surrogate only: 3 x 64 tanh net on robustly scaled inputs, Adam, weight decay; no early stopping on the evaluation half"""
    med, iq = np.median(Xa, 0), np.subtract(*np.percentile(Xa, [75, 25], 0)) + 1e-9
    f = lambda X: torch.tensor(np.clip((X - med) / iq, -8, 8), dtype=torch.float32)
    ym, ys = ya.mean(), ya.std()
    torch.manual_seed(seed)
    n_in = Xa.shape[1]
    net = torch.nn.Sequential(torch.nn.Linear(n_in, 64), torch.nn.Tanh(), torch.nn.Linear(64, 64), torch.nn.Tanh(), torch.nn.Linear(64, 1))
    opt = torch.optim.Adam(net.parameters(), 3e-3, weight_decay=1e-4)
    xa, y = f(Xa), torch.tensor((ya - ym) / ys, dtype=torch.float32)
    for ep in range(epochs):
        perm = torch.randperm(len(xa))
        for i in range(0, len(xa), 512):
            ix = perm[i:i + 512]
            opt.zero_grad()
            torch.nn.functional.huber_loss(net(xa[ix])[:, 0], y[ix], delta=2.0).backward()
            opt.step()
    with torch.no_grad():
        return net(f(Xb))[:, 0].numpy() * ys + ym


DZ_T = {}  # chosen thresholds [um], filled by deadzone()
DZ_GRID = (300, 500, 750, 1000, 1500, 2000, 3000)


def deadzone(Fa, ya, Fb, tag=None):
    """correction = sum over the columns k of  a_k sign(r_k) 1(|r_k| > T) + b_k r_k 1(|r_k| > T) [r in mm]: zero inside +-T, a jump and a slope outside; T [um] common to all
    columns, chosen on the fitting half by the smallest squared error; coefficients by least squares (no clipping of the residuals)"""
    def feats(F, T):
        o = np.abs(F) > T
        return np.concatenate([np.sign(F) * o, F / 1000 * o, np.ones((len(F), 1))], 1)
    best = None
    for T in DZ_GRID:
        M = feats(Fa, T)
        w = np.linalg.solve(M.T @ M + 1e-6 * np.eye(M.shape[1]), M.T @ ya)
        sse = np.sum((ya - M @ w) ** 2)
        if best is None or sse < best[0]:
            best = (sse, T, w)
    DZ_T[tag] = best[1]
    return feats(Fb, best[1]) @ best[2]


def piecewise_lin(Xa, ya, Xb, ka, kb, minn=40):
    """separate linear fit (Xa columns + constant) in every group of ka; groups too small fall back to the global fit"""
    pg = lin(Xa, ya, np.vstack([Xa, Xb]))[len(Xa):]
    out = pg.copy()
    for k in np.unique(ka):
        ia, ib = ka == k, kb == k
        if ia.sum() >= minn and ib.any():
            out[ib] = lin(Xa[ia], ya[ia], Xb[ib])
    return out


def get_data():
    """cluster: rebuild from runs/ + data/ (as explain.py); LEARN_ETA_CACHE=path: arrays saved by learn_eta_cache.py (same numbers, for local iteration)"""
    import os
    if os.environ.get("LEARN_ETA_CACHE"):
        d = dict(np.load(os.environ["LEARN_ETA_CACHE"]))
        d["nn3_seeds"] = [str(x) for x in d["nn3_seeds"]]
        return d
    v = LV.load("eta")
    te, _ = G.load(HERE / "data" / "test_disp.npz", torch.device("cpu"))
    G.cache(te, G.PAR.index("eta"), True)
    assert np.allclose(te["e_base"].numpy(), v["e_plain"], equal_nan=True, atol=1e-6 * np.nanstd(v["e_plain"])), "rebuilt inputs do not match the stored plain-fit errors"
    d = dict(v, X=te["t2c"].numpy().astype(np.float64), mk=te["mk"].numpy())
    d["e_gn"] = gn_errors(te)
    return d


def gn_errors(te, ks=(3, 4, 6)):
    """plain-fit eta error [1e-4] with k Gauss-Newton steps instead of 2 (G.N_GN is read at call time) -> [len(ks), N]; test of 'the net is the missing iterations'"""
    out = []
    try:
        for k in ks:
            G.N_GN = k
            G.cache(te, G.PAR.index("eta"), False)
            out.append(te["e_base"].numpy().astype(np.float64))
    finally:
        G.N_GN = 2
    return np.stack(out)


def analyse(V, X, rz, rp, ps, y_all, sel, A, B, names, out, tag, v_z0):
    """out-of-sample R^2 of tables / linear / additive / MLP / boosting fits to the corrections y_all = {nn3, deck} on the tracks in sel (half A fit, half B evaluate);
    raw = fit and evaluated on the correction; clipped = both clipped to the P1-P99 range of half A (removes the influence of the 1-2 % extreme tracks)"""
    A, B = A[sel[A]], B[sel[B]]
    Y = {}
    for k, y in y_all.items():
        lo, hi = np.percentile(y[A], [1, 99])
        Y[k] = dict(raw=y, clipped=np.clip(y, lo, hi))
    R = {k: {m: {} for m in ("raw", "clipped")} for k in y_all}

    def run(group, name, f):
        for k in y_all:
            for m in ("raw", "clipped"):
                y = Y[k][m]
                R[k][m].setdefault(group, {})[name] = r2(y[B], f(y))
    t1 = {}
    for n in names:
        run("1d_20bins", n, lambda y, n=n: table([V[n][A]], y[A], [V[n][B]], NB1))
    rank = sorted(names, key=lambda n: -np.mean([R[k]["clipped"]["1d_20bins"][n] + R[k]["raw"]["1d_20bins"][n] for k in y_all]))
    cand = list(dict.fromkeys(rank[:10] + ["eta_fit", "pT_fit [GeV]", "rz_1 [um]", "rz_2 [um]", "rz_3 [um]"]))
    for a, b in itertools.combinations(cand, 2):
        run("2d_10x10", f"{a} x {b}", lambda y, a=a, b=b: table([V[a][A], V[b][A]], y[A], [V[a][B], V[b][B]], NB2))
    sres = X[:, 10:22]
    eta = X[:, 1:2]
    lpt = np.log(V["pT_fit [GeV]"])[:, None]
    noRes = np.delete(X, range(10, 22), 1)
    psr = rz[:, :3]
    uu = (rz[:, 0] - rz[:, 2])[:, None]
    q4 = edges(np.abs(X[A, 1]), 4)
    kA, kB = np.searchsorted(q4, np.abs(X[A, 1])), np.searchsorted(q4, np.abs(X[B, 1]))
    models = {
        "linear, all 70 NN3 inputs": lambda F, y: lin(X[A], y[A], X[B]),
        "linear, 12 hit residuals": lambda F, y: lin(sres[A], y[A], sres[B]),
        "linear, 6 rz residuals": lambda F, y: lin(rz[A], y[A], rz[B]),
        "linear, 6 rphi residuals": lambda F, y: lin(rp[A], y[A], rp[B]),
        "linear, rz residuals of the PS hits only (hit 1-3)": lambda F, y: lin(psr[A], y[A], psr[B]),
        "linear, rz residuals of the 2S hits only (hit 4-6)": lambda F, y: lin(rz[:, 3:][A], y[A], rz[:, 3:][B]),
        "linear, all inputs except the 12 residuals": lambda F, y: lin(noRes[A], y[A], noRes[B]),
        "linear, 6 rz residuals, separate per |eta_fit| quartile": lambda F, y: piecewise_lin(rz[A], y[A], rz[B], kA, kB),
        "linear, 6 rz residuals x [1, eta_fit, log pT_fit]": lambda F, y: lin(np.hstack([rz, rz * eta, rz * lpt])[A], y[A], np.hstack([rz, rz * eta, rz * lpt])[B]),
        "dead zone + step + slope, 3 PS rz residuals": lambda F, y: deadzone(psr[A], y[A], psr[B], (tag, id(y))),
        "additive (hinge), 3 PS rz residuals": lambda F, y: gam(psr[A], y[A], psr[B]),
        "additive (hinge), 6 rz residuals": lambda F, y: gam(rz[A], y[A], rz[B]),
        "additive (hinge), 12 residuals": lambda F, y: gam(sres[A], y[A], sres[B]),
        "additive (hinge), all 70 inputs": lambda F, y: gam(X[A], y[A], X[B], 6),
        "additive (hinge, 12 knots), u = rz_1 - rz_3 (one variable)": lambda F, y: gam(uu[A], y[A], uu[B], 12),
        "additive (hinge, 12 knots), 3 PS rz residuals": lambda F, y: gam(psr[A], y[A], psr[B], 12),
        "MLP 3x64, 6 rz residuals": lambda F, y: mlp(rz[A], y[A], rz[B], epochs=300),
        "MLP 3x64, 6 rz residuals + eta_fit + log pT_fit": lambda F, y: mlp(np.c_[rz, eta, lpt][A], y[A], np.c_[rz, eta, lpt][B], epochs=300),
        "MLP 3x64, all inputs except the 12 residuals": lambda F, y: mlp(noRes[A], y[A], noRes[B], epochs=300),
        "MLP 3x64, all 70 inputs": lambda F, y: mlp(X[A], y[A], X[B], epochs=300),
    }
    try:
        from sklearn.ensemble import HistGradientBoostingRegressor as HGB
        models["gradient boosting, all 70 inputs"] = lambda F, y: HGB(max_iter=300, learning_rate=0.05, random_state=0).fit(X[A], y[A]).predict(X[B])
        hg = lambda F_: (lambda F, y: HGB(max_iter=150, learning_rate=0.05, max_depth=4, random_state=0).fit(F_[A], y[A]).predict(F_[B]))
        models["gradient boosting, u = rz_1 - rz_3"] = hg(uu)
        models["gradient boosting, rz_1, rz_3"] = hg(rz[:, [0, 2]])
        models["gradient boosting, 3 PS rz residuals"] = hg(psr)
        models["gradient boosting, rz_1, rz_3, log pT_fit, log chi2/ndf"] = hg(np.c_[rz[:, [0, 2]], lpt, X[:, 69]])
        models["gradient boosting, 3 PS rz residuals, z0_fit, log pT_fit, log chi2/ndf"] = hg(np.c_[psr, v_z0, lpt, X[:, 69]])
        models["gradient boosting, all inputs except the 12 residuals"] = hg(noRes)
    except Exception as ex:  # noqa: BLE001
        out["gbm_note"] = f"sklearn unavailable: {ex}"
    preds = {}
    for name, f in models.items():
        for k in y_all:
            for m in ("raw", "clipped"):
                p = f(None, Y[k][m])
                if name.startswith("dead zone"):
                    R[k][m].setdefault("dead_zone_T_um", DZ_T[(tag, id(Y[k][m]))])
                R[k][m].setdefault("models", {})[name] = r2(Y[k][m][B], p)
                preds[(k, m, name)] = p
        print(tag, name, {k: (round(R[k]["raw"]["models"][name], 3), round(R[k]["clipped"]["models"][name], 3)) for k in y_all}, flush=True)
    top = {g: {k: dict(sorted(R[k]["clipped"][g].items(), key=lambda kv: -kv[1])[:8]) for k in y_all} for g in ("1d_20bins", "2d_10x10")}
    return dict(n_A=int(len(A)), n_B=int(len(B)), R2=R, rank_1d=rank[:12], top_clipped=top), preds, A, B


def sym_edges():
    """symmetric residual bins [um]: 0, 0.25, 0.5, 1, 2, 5, 10, 20 mm each side"""
    e = np.array([250, 500, 1000, 2000, 5000, 10000, 20000.0])
    return np.r_[-e[::-1], e]

N_SPLITS, SPLIT_SEED0 = 10, 100
RULE = "u-hinge"  # the best simple rule: a one-variable piecewise-linear function of u = rz_1 - rz_3, fitted on half A to the NN3 seed-mean correction


def split(ok, seed):
    perm = np.random.default_rng(seed).permutation(np.flatnonzero(ok))
    return np.sort(perm[:len(perm) // 2]), np.sort(perm[len(perm) // 2:])


def fit_models(A, B, y, ep, rz, X, lpt, z0):
    """rules fitted on half A to the target y (a net correction, or -(plain error) winsorised), predicted on half B -> {name: prediction}"""
    u = (rz[:, 0] - rz[:, 2])[:, None]
    psr = rz[:, :3]
    yc = np.clip(y, *np.percentile(y[A], [1, 99]))  # the simple rules are fitted to the target clipped at P1-P99 of half A (the extreme 1-2 % of tracks would otherwise set the fit)
    P = {"u-hinge": gam(u[A], yc[A], u[B], 12), "u-hinge, unclipped target": gam(u[A], y[A], u[B], 12), "3PS-hinge": gam(psr[A], yc[A], psr[B], 12), "3PS-hinge, unclipped target": gam(psr[A], y[A], psr[B], 12), "3PS-deadzone": deadzone(psr[A], y[A], psr[B], None),
         "table rz3 x rz1 (10x10, median)": table([rz[A, 2], rz[A, 0]], y[A], [rz[B, 2], rz[B, 0]], NB2)}
    from sklearn.ensemble import HistGradientBoostingRegressor as HGB
    P["GBM rz1, rz3"] = HGB(max_iter=150, learning_rate=0.05, max_depth=4, random_state=0).fit(rz[A][:, [0, 2]], y[A]).predict(rz[B][:, [0, 2]])
    P["GBM all 70 inputs"] = HGB(max_iter=300, learning_rate=0.05, random_state=0).fit(X[A], y[A]).predict(X[B])
    return P


def main():
    v = get_data()
    keep = [i for i, s in enumerate(v["nn3_seeds"]) if s in ("1", "2", "3")]
    assert len(keep) == 3, v["nn3_seeds"]
    N3, DK, X, mk = v["nn3"][keep], v["deck"], v["X"], v["mk"] > 0
    ok = v["ok"].astype(bool)
    N = len(ok)
    pt_t, ep, ew = v["pt"], v["e_plain"], v["e_w"]
    c3, cd = N3.mean(0), DK.mean(0)
    s68p = EV.s68(ep[ok])
    core = ok & (np.abs(ep) <= 3 * s68p)
    out = dict(n_tracks=int(N), n_ok=int(ok.sum()), n_core=int(core.sum()), nn3_seeds=[v["nn3_seeds"][i] for i in keep], n_deck_seeds=int(len(DK)),
               units="eta 1e-4; pT GeV; residuals um; rz_k / rphi_k = residual of hit k (1 = innermost) in the r-z / r-phi direction",
               rebuilt_from_cache=bool(__import__("os").environ.get("LEARN_ETA_CACHE")),
               definitions=dict(corrections="NN3 correction = e_nn3 - e_plain (seed mean of 3 seeds); deck correction = the deck net's own output, deck error = e_w + correction (e_w = error of the deck's W fit, reco-final w_fit.npz); both measured on the same 12,126 test_disp tracks",
                                core_tracks="|e_plain| <= 3 x s68(e_plain)", s68="(P84.13 - P15.87)/2", u="u = rz_1 - rz_3 [um], difference of the r-z residuals of hit 1 and hit 3 (both PS-module hits)"))

    def share_top1(c, m):
        a = np.sort(c[m] ** 2)
        return float(a[-max(1, len(a) // 100):].sum() / a.sum())

    def stat(c):
        return dict(mean=float(np.mean(c[ok])), std=float(np.std(c[ok])), half_width_central_68=EV.s68(c[ok]), median_abs=float(np.median(np.abs(c[ok]))),
                    p0p1=float(np.percentile(c[ok], 0.1)), p2p5=float(np.percentile(c[ok], 2.5)), p97p5=float(np.percentile(c[ok], 97.5)), p99p9=float(np.percentile(c[ok], 99.9)),
                    frac_abs_gt_5=float((np.abs(c[ok]) > 5).mean()), frac_abs_gt_50=float((np.abs(c[ok]) > 50).mean()),
                    share_of_variance_from_top_1pct_of_tracks=share_top1(c, ok), share_of_variance_from_top_1pct_of_core_tracks=share_top1(c, core))
    out["correction_stats_1e-4"] = dict(nn3=stat(c3), deck=stat(cd), plain_error_s68=s68p, plain_error_std=float(np.std(ep[ok])), w_fit_error_s68=EV.s68(ew[ok]), w_fit_error_std=float(np.std(ew[ok])),
                                        top1pct_share_per_seed=dict(nn3=[share_top1(m, ok) for m in N3], deck=[share_top1(m, ok) for m in DK]))

    # seed reproducibility: all tracks and core tracks, Pearson and Spearman
    def rk(a):
        return np.argsort(np.argsort(a))

    def pe(a, b, m):
        return float(np.corrcoef(a[m], b[m])[0, 1])

    def sp(a, b, m):
        return float(np.corrcoef(rk(a[m]), rk(b[m]))[0, 1])

    def summ(vals):
        return dict(mean=float(np.mean(vals)), min=float(np.min(vals)), max=float(np.max(vals)), n=len(vals), all=[float(x) for x in vals])

    def pairs(M):
        P = list(itertools.combinations(range(len(M)), 2))
        return {mn: dict(pearson=summ([pe(M[i], M[j], m) for i, j in P]), spearman=summ([sp(M[i], M[j], m) for i, j in P])) for mn, m in (("all_tracks", ok), ("core_tracks", core))}

    seeds = dict(nn3_pairs=pairs(N3), deck_pairs=pairs(DK),
                 nn3_mean_vs_deck_mean={mn: dict(pearson=pe(c3, cd, m), spearman=sp(c3, cd, m)) for mn, m in (("all_tracks", ok), ("core_tracks", core))},
                 nn3_seed_vs_deck_mean={mn: [dict(pearson=pe(a, cd, m), spearman=sp(a, cd, m)) for a in N3] for mn, m in (("all_tracks", ok), ("core_tracks", core))},
                 nn3_mean_vs_minus_plain_error={mn: dict(pearson=pe(c3, -ep, m), spearman=sp(c3, -ep, m)) for mn, m in (("all_tracks", ok), ("core_tracks", core))},
                 deck_mean_vs_minus_W_fit_error={mn: dict(pearson=pe(cd, -ew, m), spearman=sp(cd, -ew, m)) for mn, m in (("all_tracks", ok), ("core_tracks", core))},
                 top_1pct_share_of_correction_variance=dict(nn3_mean_all=share_top1(c3, ok), deck_mean_all=share_top1(cd, ok), nn3_mean_core=share_top1(c3, core), deck_mean_core=share_top1(cd, core)),
                 core_std_1e4_units=dict(nn3_mean=float(c3[core].std()), deck_mean=float(cd[core].std())),
                 note="deck corrections are the deck nets' own outputs (W fit not subtracted from the plain fit)")
    # clipped at P1-P99 of the all-track distribution (second view of the same pairs)
    clipv = lambda a: np.clip(a, *np.percentile(a[ok], [1, 99]))
    seeds["pearson_clipped_P1_P99_all_tracks"] = dict(nn3_pairs=summ([pe(clipv(N3[i]), clipv(N3[j]), ok) for i, j in itertools.combinations(range(3), 2)]),
                                                      deck_pairs=summ([pe(clipv(DK[i]), clipv(DK[j]), ok) for i, j in itertools.combinations(range(len(DK)), 2)]),
                                                      nn3_mean_vs_deck_mean=pe(clipv(c3), clipv(cd), ok))
    out["seeds"] = seeds
    print("seeds", json.dumps({k: seeds[k] for k in ("nn3_mean_vs_deck_mean", "top_1pct_share_of_correction_variance")}), flush=True)

    if "e_gn" in v:
        gg = {}
        for k, e_k in zip((3, 4, 6), v["e_gn"]):
            dlt = e_k - ep  # change of the plain fit's eta error by the extra steps
            gg[str(k)] = dict(s68_plain_k_steps=EV.s68(e_k[ok]), s68_plain_2_steps=EV.s68(ep[ok]), std_change=float(np.std(dlt[ok])), median_abs_change=float(np.median(np.abs(dlt[ok]))),
                              frac_tracks_changed_gt_1=float((np.abs(dlt[ok]) > 1).mean()), corr_change_with_nn3=float(np.corrcoef(dlt[ok], c3[ok])[0, 1]), s68_with_nn3_on_k_steps=EV.s68((e_k + c3)[ok]))
        out["extra_gauss_newton_steps"] = gg
        print("extra GN", json.dumps(gg), flush=True)

    # variables
    nh = v["nhits"].astype(float)
    V = {"pT_fit [GeV]": v["pt_fit"], "charge q": v["q"], "eta_fit": X[:, 1], "|eta_fit|": np.abs(X[:, 1]), "phi_rel [mrad]": v["phi_rel"], "d0_fit [um]": v["d0_fit"],
         "z0_fit [mm]": v["z0_fit"], "nhits": nh, "log chi2/ndf": X[:, 69]}
    for i, n in enumerate(("c", "eta", "phi", "d0", "z0")):
        V[f"log sigma_{n}"] = X[:, 5 + i]
    rz, rp = X[:, 11:22:2], X[:, 10:22:2]
    for k in range(6):
        V[f"rphi_{k + 1} [um]"], V[f"rz_{k + 1} [um]"] = rp[:, k], rz[:, k]
    u = rz[:, 0] - rz[:, 2]
    V["u = rz_1 - rz_3 [um]"] = u
    ps = mk & (10 ** X[:, 52:58] < 2000)  # PS module: stated along-strip sigma < 2 mm (median 0.42 mm; 2S: 14.5 mm)
    a = np.where(ps, np.abs(rz), 0)
    mx = a.max(1)
    V["worst PS rz (signed) [um]"] = rz[np.arange(N), a.argmax(1)]
    V["max |rz| of the PS hits [um]"] = mx
    V["mean rz [um]"] = (rz * mk).sum(1) / np.maximum(nh, 1)
    names = list(V)
    out["ps_hits"] = dict(frac_of_hits_by_index=(ps.sum(0) / mk.sum(0).clip(1)).tolist(), along_sigma_median_um=dict(PS=float(np.median(10 ** X[:, 52:58][ps])), S2=float(np.median(10 ** X[:, 52:58][mk & ~ps]))),
                          rz_1sigma_um=dict(PS=EV.s68(rz[ps]), S2=EV.s68(rz[mk & ~ps])), rz_std_um=dict(PS=float(rz[ps].std()), S2=float(rz[mk & ~ps].std())),
                          rz_1sigma_um_by_hit=[EV.s68(rz[mk[:, k], k]) for k in range(6)], rz_std_um_by_hit=[float(rz[mk[:, k], k].std()) for k in range(6)],
                          mean_hit_r_cm_6hit_tracks=[float(X[v["nhits"] == 6, 28 + k].mean()) for k in range(6)])
    A, B = split(ok, 0)
    out["half_sizes"] = [len(A), len(B)]
    T = {"nn3": c3, "deck": cd}
    res_all, preds, A1, B1 = analyse(V, X, rz, rp, ps, T, ok.copy(), A, B, names, out, "all", v["z0_fit"])
    out["analysis_all_tracks"] = res_all
    out["bulk_definition"] = "tracks whose largest |rz residual| over the PS hits is <= 1000 um"
    res_bulk, _, _, _ = analyse(V, X, rz, rp, ps, T, ok & (mx <= 1000), A, B, names, out, "bulk", v["z0_fit"])
    out["analysis_bulk_tracks"] = res_bulk

    # outlier-hit decomposition (nn3 against the plain fit, deck against its own W fit)
    dec = {}
    for Tm in (500, 1000, 2000, 5000):
        f = ok & (mx > Tm)
        g = ok & ~f
        dec[str(Tm)] = dict(frac_tracks=float(f.sum() / ok.sum()), mean_abs_nn3_in_out=[float(np.abs(c3[f]).mean()), float(np.abs(c3[g]).mean())],
                            mean_abs_deck_in_out=[float(np.abs(cd[f]).mean()), float(np.abs(cd[g]).mean())], s68_plain_in_out=[EV.s68(ep[f]), EV.s68(ep[g])], s68_w_fit_in_out=[EV.s68(ew[f]), EV.s68(ew[g])],
                            std_plain_in_out=[float(ep[f].std()), float(ep[g].std())], share_nn3_variance_in=float((c3[f] ** 2).sum() / (c3[ok] ** 2).sum()), share_deck_variance_in=float((cd[f] ** 2).sum() / (cd[ok] ** 2).sum()),
                            corr_with_minus_own_base_error_in=dict(nn3_vs_minus_plain=float(np.corrcoef(c3[f], -ep[f])[0, 1]), deck_vs_minus_W=float(np.corrcoef(cd[f], -ew[f])[0, 1])),
                            corr_with_minus_own_base_error_out=dict(nn3_vs_minus_plain=float(np.corrcoef(c3[g], -ep[g])[0, 1]), deck_vs_minus_W=float(np.corrcoef(cd[g], -ew[g])[0, 1])),
                            s68_corr_applied_only_in=dict(nn3=EV.s68((ep + np.where(f, c3, 0))[ok]), deck=EV.s68((ew + np.where(f, cd, 0))[ok])),
                            s68_corr_applied_only_out=dict(nn3=EV.s68((ep + np.where(g, c3, 0))[ok]), deck=EV.s68((ew + np.where(g, cd, 0))[ok])))
    out["ps_outlier_split_all_tracks"] = dict(s68_plain=s68p, s68_w_fit=EV.s68(ew[ok]), s68_nn3=EV.s68((ep + c3)[ok]), s68_deck=EV.s68((ew + cd)[ok]), by_threshold_um=dec)

    # linear response to the residuals: coefficients [1e-4 per mm of rz], winsorised columns / targets (full sample), and per-hit shape
    Fc = np.clip(rz, *np.percentile(rz[ok], [1, 99], 0))
    coef = {}
    for nm, y in (("nn3", c3), ("deck", cd), ("minus_plain_error", -ep), ("minus_W_fit_error", -ew)):
        yc = np.clip(y, *np.percentile(y[ok], [1, 99]))
        coef[nm] = (np.linalg.lstsq(np.c_[Fc[ok], np.ones(ok.sum())], yc[ok], rcond=None)[0][:6] * 1e3).tolist()
    out["linear_coef_rz_1e-4_per_mm_winsorised_P1_P99"] = coef
    se = sym_edges()
    shape = {}
    curves = (("nn3", c3), ("deck", cd), ("minus_plain_error", -ep), ("minus_W_fit_error", -ew))
    for k in range(3):
        m = ok & mk[:, k]
        ib = np.searchsorted(se, rz[m, k])
        row = dict(bin_lo_um=[], bin_hi_um=[], n=[])
        for nm, y in curves:
            row[nm + "_p16_p50_p84"] = []
        for b in range(len(se) + 1):
            s_ = ib == b
            if s_.sum() < 5:
                continue
            row["bin_lo_um"].append(float(se[b - 1]) if b > 0 else None)
            row["bin_hi_um"].append(float(se[b]) if b < len(se) else None)
            row["n"].append(int(s_.sum()))
            for nm, y in curves:
                row[nm + "_p16_p50_p84"].append(np.percentile(y[m][s_], [16, 50, 84]).tolist())
        shape[f"rz_{k + 1}"] = row
    out["median_correction_vs_rz_symmetric_bins"] = shape
    # same against u = rz_1 - rz_3 in 20 quantile bins (all tracks)
    qe = np.quantile(u[ok], np.linspace(0, 1, 21))
    iu = np.clip(np.searchsorted(qe[1:-1], u), 0, 19)
    ushape = dict(bin_lo_um=qe[:-1].tolist(), bin_hi_um=qe[1:].tolist(), n=[int((ok & (iu == b)).sum()) for b in range(20)])
    for nm, y in curves:
        ushape[nm + "_p16_p50_p84"] = [np.percentile(y[ok & (iu == b)], [16, 50, 84]).tolist() for b in range(20)]
        ushape[nm + "_mean"] = [float(y[ok & (iu == b)].mean()) for b in range(20)]
    out["correction_vs_u_20_quantile_bins"] = ushape

    # ---- s68 on the held-out half B (main split) and all tracks, paired bootstrap of the difference to the base fit
    mod_nn3 = fit_models(A1, B1, c3, ep, rz, X, np.log(v["pt_fit"]), v["z0_fit"])
    mod_deck_u = gam(u[A1][:, None], np.clip(cd, *np.percentile(cd[A1], [1, 99]))[A1], u[B1][:, None], 12)
    yw = np.clip(-ep, *np.percentile(-ep[A1], [1, 99]))
    mod_direct = fit_models(A1, B1, yw, ep, rz, X, np.log(v["pt_fit"]), v["z0_fit"])
    rule_B = mod_nn3["u-hinge"]
    groups = {"all": np.ones(N, bool)} | {f"pT {EV.BINS[b]} GeV": (pt_t >= EV.PT[b]) & (pt_t < EV.PT[b + 1]) for b in range(len(EV.BINS))}
    rng_b = np.random.default_rng(7)

    def cell(e_new, e_base, m):
        d_ = [float(x) for x in EV.boot(e_new[m], e_base[m], rng_b)]
        return dict(s68=EV.s68(e_new[m]), s68_base=EV.s68(e_base[m]), diff=d_[0], ci95=[d_[1], d_[2]])

    def fullB(pB, base):  # prediction on half B -> array of length N (nan outside B)
        z = np.full(N, np.nan)
        z[B1] = pB
        return z
    simple_ep = ep + fullB(rule_B, None)
    s68t = {}
    for g, m in groups.items():
        mB = np.zeros(N, bool)
        mB[B1] = m[B1]
        s68t[g] = dict(n_heldout=int(mB.sum()), n_all=int((m & ok).sum()),
                       plain_fit=dict(s68=EV.s68(ep[mB]), base="-"),
                       nn3_seed_mean=cell(ep + c3, ep, mB), nn3_seed_mean_all_tracks=cell(ep + c3, ep, m & ok),
                       w_fit=dict(s68=EV.s68(ew[mB]), diff_vs_plain=[float(x) for x in EV.boot(ew[mB], ep[mB], rng_b)], s68_all_tracks=EV.s68(ew[m & ok])),
                       deck_seed_mean=cell(ew + cd, ew, mB), deck_seed_mean_all_tracks=cell(ew + cd, ew, m & ok),
                       simple_rule_u_hinge_fitted_to_nn3=cell(simple_ep, ep, mB),
                       nn3_seed_1_2_3=[cell(ep + N3[i], ep, mB) for i in range(3)])
        for nm, P_ in (("simple_rule_u_hinge_fitted_directly_to_minus_plain_error", mod_direct["u-hinge"]), ("simple_rule_u_hinge_fitted_to_unclipped_nn3", mod_nn3["u-hinge, unclipped target"]), ("rule_3PS_hinge_fitted_to_nn3", mod_nn3["3PS-hinge"]), ("rule_3PS_hinge_fitted_to_unclipped_nn3", mod_nn3["3PS-hinge, unclipped target"]), ("rule_3PS_deadzone_fitted_to_nn3", mod_nn3["3PS-deadzone"]),
                       ("rule_3PS_deadzone_fitted_directly", mod_direct["3PS-deadzone"]), ("table_rz3_x_rz1_fitted_to_nn3", mod_nn3["table rz3 x rz1 (10x10, median)"]),
                       ("surrogate_GBM_rz1_rz3_fitted_to_nn3", mod_nn3["GBM rz1, rz3"]), ("surrogate_GBM_all70_fitted_to_nn3", mod_nn3["GBM all 70 inputs"]),
                       ("surrogate_MLP_all70_fitted_to_nn3", preds[("nn3", "raw", "MLP 3x64, all 70 inputs")])):
            s68t[g][nm] = cell(ep + fullB(P_, None), ep, mB)
        s68t[g]["rule_u_hinge_fitted_to_deck_applied_to_W_fit"] = cell(ew + fullB(mod_deck_u, None), ew, mB)
    out["s68_1e-4_heldout_half_B_and_all_tracks"] = s68t
    print("s68 all", json.dumps({k: (x["s68"] if isinstance(x, dict) and "s68" in x else None) for k, x in s68t["all"].items() if isinstance(x, dict)}), flush=True)

    # ---- robustness over random half splits: gain = s68(base + rule) - s68(base) on the held-out half
    rob = {}
    r2s = {}
    pgroups = [m for g, m in groups.items() if g != "all"]
    rng_r = np.random.default_rng(11)
    lpt = np.log(v["pt_fit"])
    for sd in range(SPLIT_SEED0, SPLIT_SEED0 + N_SPLITS):
        As, Bs = split(ok, sd)
        ywA = np.clip(-ep, *np.percentile(-ep[As], [1, 99]))
        Pn = fit_models(As, Bs, c3, ep, rz, X, lpt, v["z0_fit"])
        Pd = fit_models(As, Bs, ywA, ep, rz, X, lpt, v["z0_fit"])
        Pk = fit_models(As, Bs, cd, ew, rz, X, lpt, v["z0_fit"])
        cand = {"nn3_net_seed_mean": (ep, c3[Bs]), "deck_net_seed_mean": (ew, cd[Bs]), "simple u-hinge fitted to NN3": (ep, Pn["u-hinge"]),
                "simple u-hinge fitted directly to -(plain error)": (ep, Pd["u-hinge"]), "u-hinge fitted to the deck correction, applied to the W fit": (ew, Pk["u-hinge"]), "u-hinge fitted to the unclipped NN3 correction": (ep, Pn["u-hinge, unclipped target"]),
                "u-hinge fitted to the unclipped deck correction, applied to the W fit": (ew, Pk["u-hinge, unclipped target"]), "u-hinge fitted to the NN3 correction, applied to the W fit": (ew, Pn["u-hinge"]),
                "3PS-hinge fitted to NN3": (ep, Pn["3PS-hinge"]), "3PS-hinge fitted to unclipped NN3": (ep, Pn["3PS-hinge, unclipped target"]), "3PS-deadzone fitted to NN3": (ep, Pn["3PS-deadzone"]), "3PS-deadzone fitted directly": (ep, Pd["3PS-deadzone"]),
                "table rz3 x rz1 fitted to NN3": (ep, Pn["table rz3 x rz1 (10x10, median)"]), "surrogate GBM rz1, rz3 fitted to NN3": (ep, Pn["GBM rz1, rz3"]),
                "surrogate GBM all 70 inputs fitted to NN3": (ep, Pn["GBM all 70 inputs"]),
                "surrogate GBM all 70 inputs fitted to the deck correction, applied to the W fit": (ew, Pk["GBM all 70 inputs"])}
        for nm, (base, pB) in cand.items():
            e_new = base[Bs] + pB
            d_ = [float(x) for x in EV.boot(e_new, base[Bs], rng_r)]
            r = rob.setdefault(nm, dict(gain=[], ci_lo=[], ci_hi=[], pt_group_gain=[]))
            r["gain"].append(d_[0])
            r["ci_lo"].append(d_[1])
            r["ci_hi"].append(d_[2])
            r["pt_group_gain"].append([EV.s68(e_new[m[Bs]]) - EV.s68(base[Bs][m[Bs]]) if m[Bs].sum() > 50 else float("nan") for m in pgroups])
        for tn, y, Pm, yb in (("nn3", c3, Pn, ep), ("deck", cd, Pk, ew)):
            lo, hi = np.percentile(y[As], [1, 99])
            for mn, pB in Pm.items():
                if "unclipped" in mn:
                    continue
                for m_, yy, pp in (("raw", y[Bs], pB), ("clipped", np.clip(y[Bs], lo, hi), np.clip(pB, lo, hi))):
                    r2s.setdefault(f"{tn}|{mn}", {}).setdefault(m_, []).append(r2(yy, pp))
        print("split", sd, {k: round(r_["gain"][-1], 2) for k, r_ in rob.items()}, flush=True)
    for nm, r_ in rob.items():
        g_ = np.array(r_["gain"])
        r_["gain_mean"], r_["gain_min"], r_["gain_max"] = float(g_.mean()), float(g_.min()), float(g_.max())
        r_["negative_on_every_split"] = bool((g_ < 0).all())
        r_["ci95_excludes_0_on_every_split"] = bool((np.array(r_["ci_hi"]) < 0).all())
        pg = np.array(r_.pop("pt_group_gain"), dtype=float)
        r_["pt_group_gain_mean_min_max"] = {EV.BINS[b]: [float(np.nanmean(pg[:, b])), float(np.nanmin(pg[:, b])), float(np.nanmax(pg[:, b]))] for b in range(len(EV.BINS))}
        r_["pt_group_negative_on_every_split"] = {EV.BINS[b]: bool((pg[:, b] < 0).all()) for b in range(len(EV.BINS))}
    out["robustness_splits"] = dict(n_splits=N_SPLITS, split_seeds=list(range(SPLIT_SEED0, SPLIT_SEED0 + N_SPLITS)), unit="gain = s68(base + correction) - s68(base) on the held-out half [1e-4]; negative = better",
                                    gains=rob, R2_out_of_sample_over_splits={k: {m: dict(mean=float(np.mean(x)), min=float(np.min(x)), max=float(np.max(x))) for m, x in d_.items()} for k, d_ in r2s.items()})

    # ---- figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7})
    fig = plt.figure(figsize=(6.4, 6.0), constrained_layout=True)

    def symy(ax, lim):
        ax.set_yscale("symlog", linthresh=1)
        tk = [t_ for t_ in (-1000, -100, -10, -1, 0, 1, 10, 100, 1000) if abs(t_) <= lim]
        ax.set_yticks(tk, [str(t_) for t_ in tk])
        ax.set_ylim(-lim, lim)
        ax.minorticks_off()
    gs = fig.add_gridspec(2, 3)
    cols = {"nn3": "#7570b3", "deck": "#1b9e77"}
    lab = {"nn3": "NN3 alone 16x16 (3 seeds)", "deck": "deck Step 5 nets (10 seeds)"}
    lines = (("minus_plain_error", "k", "--", r"$-$(plain-fit error), median"), ("minus_W_fit_error", "0.45", ":", r"$-$(W-fit error), median"),
             ("deck", cols["deck"], "-", lab["deck"] + ", median"), ("nn3", cols["nn3"], "-", lab["nn3"] + ", median"))
    for k, hk in enumerate((0, 2)):
        ax = fig.add_subplot(gs[0, k])
        sh = shape[f"rz_{hk + 1}"]
        lo = [x if x is not None else -40000.0 for x in sh["bin_lo_um"]]
        hi = [x if x is not None else 40000.0 for x in sh["bin_hi_um"]]
        xm = np.array([(l + h) / 2 if l * h < 0 else np.sign(l) * np.sqrt(abs(l * h)) for l, h in zip(lo, hi)]) / 1000
        for nm, c, ls, lb in lines:
            q = np.array(sh[nm + "_p16_p50_p84"])
            ax.plot(xm, q[:, 1], ls, marker="o", ms=2.2, lw=1, color=c, label=lb)
            if nm in cols:
                ax.fill_between(xm, q[:, 0], q[:, 2], color=c, alpha=0.13, lw=0)
        ax.set_xscale("symlog", linthresh=0.25)
        symy(ax, 1000)
        ax.set_xticks([-10, -1, 0, 1, 10], ["-10", "-1", "0", "1", "10"])
        ax.axhline(0, color="k", lw=0.4)
        ax.axvspan(-1, 1, color="0.9", lw=0, zorder=0)
        ax.set_xlabel(rf"$r_z$ residual, hit {hk + 1} [mm]")
        ax.set_ylabel(r"correction to $\eta$ [$10^{-4}$]" if k == 0 else "")
        ax.grid(alpha=0.25)
    h, l = fig.axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=2, frameon=False, fontsize=6)
    ax = fig.add_subplot(gs[0, 2])
    xm = (qe[:-1] + qe[1:]) / 2000
    xm[0], xm[-1] = 1.4 * qe[1] / 1000, 1.4 * qe[-2] / 1000  # the two outer bins are open-ended (plotted just outside P5 / P95 of u)
    for nm, c, ls, lb in lines:
        q = np.array(ushape[nm + "_p16_p50_p84"])
        ax.plot(xm, q[:, 1], ls, marker="o", ms=2.2, lw=1, color=c)
        if nm in cols:
            ax.fill_between(xm, q[:, 0], q[:, 2], color=c, alpha=0.13, lw=0)
    ug = np.linspace(np.percentile(u[A1], 1), np.percentile(u[A1], 99), 200)
    ax.plot(ug / 1000, gam(u[A1][:, None], c3[A1], ug[:, None], 12), "-", color="#d95f02", lw=1.2, label="simple rule")
    ax.set_xscale("symlog", linthresh=0.3)
    symy(ax, 100)
    ax.set_xlim(-1.5, 1.5)
    ax.set_xticks([-1, -0.3, 0, 0.3, 1], ["-1", "-0.3", "0", "0.3", "1"])
    ax.axhline(0, color="k", lw=0.4)
    ax.set_xlabel(r"$u = r_{z,1} - r_{z,3}$ [mm]")
    ax.legend(frameon=False, loc="upper left", fontsize=6)
    ax.grid(alpha=0.25)
    for j, kk in enumerate(("nn3", "deck")):
        ax = fig.add_subplot(gs[1, j])
        e2 = np.r_[-np.inf, -2000, -500, -200, 200, 500, 2000, np.inf]
        i1, i3 = np.searchsorted(e2, rz[:, 0]) - 1, np.searchsorted(e2, rz[:, 2]) - 1
        M = np.full((7, 7), np.nan)
        for p in range(7):
            for q_ in range(7):
                s_ = ok & (i1 == p) & (i3 == q_)
                if s_.sum() >= 5:
                    M[q_, p] = np.median(T[kk][s_])
        lim = 400
        im = ax.imshow(M, origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="equal")
        lb = ["<-2", "-2..-0.5", "-0.5..-0.2", "+-0.2", "0.2..0.5", "0.5..2", ">2"]
        ax.set_xticks(range(7), lb, fontsize=5.5, rotation=60)
        ax.set_yticks(range(7), lb, fontsize=5.5)
        ax.set_xlim(-0.5, 6.5)
        ax.set_xlabel(r"$r_z$ residual hit 1 [mm]")
        ax.set_ylabel(r"$r_z$ residual hit 3 [mm]" if j == 0 else "")
        ax.set_title(f"{'NN3' if kk == 'nn3' else 'deck'}: median correction", fontsize=7)
        if j == 1:
            fig.colorbar(im, ax=ax, label=r"median correction [$10^{-4}$]", shrink=0.8)
        out.setdefault("map_2d_rz1_rz3", {})[kk] = dict(edges_um=[-2000, -500, -200, 200, 500, 2000], matrix_rows_rz3_cols_rz1=np.where(np.isfinite(M), M, None).tolist())
    ax = fig.add_subplot(gs[1, 2])
    ax.plot([-1000, 1000], [-1000, 1000], "r-", lw=0.6)
    ax.scatter(c3[ok], cd[ok], s=1, alpha=0.25, color="0.3", rasterized=True)
    ax.set_xscale("symlog", linthresh=1)
    symy(ax, 1000)
    ax.set_xticks([-100, -1, 0, 1, 100], ["-100", "-1", "0", "1", "100"])
    ax.set_xlim(-1500, 1500)
    ax.set_xlabel(r"NN3 correction [$10^{-4}$]")
    ax.set_ylabel(r"deck correction [$10^{-4}$]")
    ax.set_title(f"per track, Pearson r = {seeds['nn3_mean_vs_deck_mean']['all_tracks']['pearson']:.2f}", fontsize=7)
    ax.grid(alpha=0.25)
    fig.savefig(HERE / "plots" / "learn_eta.pdf")

    out["headline"] = headline(out, s68t, rob, res_all, res_bulk, dec, coef)
    Path(HERE / "learn_eta.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out["headline"], indent=1, default=float)[:6000])


def headline(out, s68t, rob, res_all, res_bulk, dec, coef):
    f = lambda x: f"{x:.2f}"
    g = s68t["all"]
    sr = rob["simple u-hinge fitted to NN3"]
    ps = out["ps_outlier_split_all_tracks"]["by_threshold_um"]["1000"]
    sd = out["seeds"]
    H = dict()
    sh = out["median_correction_vs_rz_symmetric_bins"]
    def med(hit, who, lo):  # median correction of the symmetric bin starting at lo [um]
        r = sh[f"rz_{hit}"]
        return r[who + "_p16_p50_p84"][r["bin_lo_um"].index(lo)][1]
    tl = lambda hit, who, los: " / ".join(f"{med(hit, who, lo):+.0f}" for lo in los)
    cs = out["correction_stats_1e-4"]
    nn_only_out, nn_only_in = ps["s68_corr_applied_only_out"]["nn3"], ps["s68_corr_applied_only_in"]["nn3"]
    dk_only_out, dk_only_in = ps["s68_corr_applied_only_out"]["deck"], ps["s68_corr_applied_only_in"]["deck"]
    r2u = out["robustness_splits"]["R2_out_of_sample_over_splits"]
    H["function"] = dict(
        nn3_and_deck=(f"Both nets read the r-z residuals of the three inner PS-module hits (hits 1-3) and subtract the eta error that the plain fit makes when one of them is an outlier: about 0 within +-1 mm of residual, then (median, residual bins 1-2 / 2-5 / 5-10 mm, x 1e-4) hit 1: NN3 {tl(1, 'nn3', (1000.0, 2000.0, 5000.0))}, deck {tl(1, 'deck', (1000.0, 2000.0, 5000.0))}; hit 3: NN3 {tl(3, 'nn3', (1000.0, 2000.0, 5000.0))}, deck {tl(3, 'deck', (1000.0, 2000.0, 5000.0))}, a dead zone plus step and slope, not a linear function. "
                      "On the other 95 % of tracks (largest PS |rz| <= 1 mm) the correction is small and is, to first order, a function of the single variable u = rz_1 - rz_3 (difference of the r-z residuals of hits 1 and 3): median about 0 for |u| < 0.1 mm, rising to about +-2 x 1e-4 at |u| of 0.2-0.6 mm (same sign as u), sign reversed beyond the P5/P95 of u (|u| > 0.6 mm), see the binned medians. "
                      f"The top 1 % of tracks carry {100 * sd['top_1pct_share_of_correction_variance']['nn3_mean_all']:.0f} % (NN3) and {100 * sd['top_1pct_share_of_correction_variance']['deck_mean_all']:.0f} % (deck) of the correction variance on all tracks, {100 * sd['top_1pct_share_of_correction_variance']['nn3_mean_core']:.0f} % / {100 * sd['top_1pct_share_of_correction_variance']['deck_mean_core']:.0f} % on core tracks. "
                      f"Correction std over all tracks: NN3 {cs['nn3']['std']:.0f}, deck {cs['deck']['std']:.0f} x 1e-4; over core tracks: NN3 {sd['core_std_1e4_units']['nn3_mean']:.1f}, deck {sd['core_std_1e4_units']['deck_mean']:.1f} x 1e-4."),
        same_function=(f"Mostly the same function, not identical: NN3 seed mean vs deck seed mean Pearson {sd['nn3_mean_vs_deck_mean']['all_tracks']['pearson']:.2f} on all tracks, {sd['nn3_mean_vs_deck_mean']['core_tracks']['pearson']:.2f} on core tracks "
                       f"(Spearman {sd['nn3_mean_vs_deck_mean']['all_tracks']['spearman']:.2f} / {sd['nn3_mean_vs_deck_mean']['core_tracks']['spearman']:.2f}), against {sd['nn3_pairs']['all_tracks']['pearson']['mean']:.2f} / {sd['deck_pairs']['all_tracks']['pearson']['mean']:.2f} between seeds of NN3 / deck (all tracks). "
                       f"Core tracks: NN3 seed pairs {sd['nn3_pairs']['core_tracks']['pearson']['mean']:.2f}, deck seed pairs {sd['deck_pairs']['core_tracks']['pearson']['mean']:.2f} (min {sd['deck_pairs']['core_tracks']['pearson']['min']:.2f}). "
                       "Same inputs (PS rz residuals, u) and same dead-zone shape; they differ in the extreme residual bins (|rz| > 10 mm, fewer than 30 tracks per bin) and in the bulk."),
        gain_location=(f"The 1 sigma gain over all 12,126 tracks is split between the two parts: applying NN3 only on tracks with a PS hit beyond 1 mm ({100 * ps['frac_tracks']:.1f} % of tracks) gives {nn_only_in:.2f}, only on the other tracks {nn_only_out:.2f} "
                       f"(plain {out['ps_outlier_split_all_tracks']['s68_plain']:.2f}, full NN3 {out['ps_outlier_split_all_tracks']['s68_nn3']:.2f}) x 1e-4; deck on the same split: only outliers {dk_only_in:.2f}, only the rest {dk_only_out:.2f} "
                       f"(W fit {out['ps_outlier_split_all_tracks']['s68_w_fit']:.2f}, full deck {out['ps_outlier_split_all_tracks']['s68_deck']:.2f}) x 1e-4. The bulk part is therefore as large a share of the 1 sigma gain as the outlier part."),
        simple_rule=(f"Best simple rule: a one-variable piecewise-linear function of u (12 knots, fitted on one half to the NN3 correction clipped at P1-P99, applied to the other half) gains {rob['simple u-hinge fitted to NN3']['gain_mean']:.2f} x 1e-4 "
                     f"(min {rob['simple u-hinge fitted to NN3']['gain_min']:.2f}, max {rob['simple u-hinge fitted to NN3']['gain_max']:.2f} over {len(rob['simple u-hinge fitted to NN3']['gain'])} splits) of the NN3 net's {rob['nn3_net_seed_mean']['gain_mean']:.2f}, i.e. about half; the rest needs interactions (log pT_fit, chi2/ndf, z0_fit, rz_2, rz_1 and rz_3 separately)."))
    H["s68"] = dict(unit="1e-4 (eta), held-out half B of the main split, paired bootstrap 95 % interval of the difference to the base fit in brackets; negative = better", groups=s68t)
    H["robustness"] = dict(n_splits=out["robustness_splits"]["n_splits"], gains={k: dict(mean=r["gain_mean"], min=r["gain_min"], max=r["gain_max"], negative_on_every_split=r["negative_on_every_split"],
                                                                                    ci95_excludes_0_on_every_split=r["ci95_excludes_0_on_every_split"]) for k, r in rob.items()},
                           rule="significant = the bootstrap 95 % interval of the held-out gain excludes 0 on every split")
    H["seeds"] = sd
    key = ["linear, 6 rz residuals", "linear, rz residuals of the PS hits only (hit 1-3)", "dead zone + step + slope, 3 PS rz residuals", "additive (hinge, 12 knots), u = rz_1 - rz_3 (one variable)",
           "additive (hinge, 12 knots), 3 PS rz residuals", "gradient boosting, u = rz_1 - rz_3", "gradient boosting, rz_1, rz_3", "gradient boosting, rz_1, rz_3, log pT_fit, log chi2/ndf",
           "gradient boosting, 3 PS rz residuals, z0_fit, log pT_fit, log chi2/ndf", "gradient boosting, all 70 inputs", "gradient boosting, all inputs except the 12 residuals", "MLP 3x64, all 70 inputs",
           "MLP 3x64, all inputs except the 12 residuals"]
    H["explained"] = dict(note="out-of-sample R^2 = 1 - SSE/SST on held-out half B, models fitted on half A to the net correction; clipped = target and prediction clipped at P1-P99 of half A; linear / additive models winsorise inputs at P1-P99 of half A",
                          single_split={t: {sel: {m: {k: res[ "R2"][t][m]["models"].get(k) for k in key} for m in ("raw", "clipped")} for sel, res in (("all_tracks", res_all), ("bulk_tracks_max_PS_rz_le_1mm", res_bulk))} for t in ("nn3", "deck")},
                          over_splits=out["robustness_splits"]["R2_out_of_sample_over_splits"])
    gb = "gradient boosting, 3 PS rz residuals, z0_fit, log pT_fit, log chi2/ndf"
    H["unexplained"] = [
        f"Half of the NN3 1 sigma gain: the one-variable rule in u gains {rob['simple u-hinge fitted to NN3']['gain_mean']:.2f} of the net's {rob['nn3_net_seed_mean']['gain_mean']:.2f} x 1e-4; a gradient-boosted surrogate on all 70 inputs gains {rob['surrogate GBM all 70 inputs fitted to NN3']['gain_mean']:.2f}. The part between them is an interaction of the PS residuals with other inputs (log pT_fit, log chi2/ndf, z0_fit); its closed form was not found.",
        f"Bulk tracks (largest PS |rz| <= 1 mm): best small model (3 PS rz + z0_fit + log pT_fit + log chi2/ndf, gradient boosting) explains R^2 {res_bulk['R2']['nn3']['raw']['models'][gb]:.2f} raw / {res_bulk['R2']['nn3']['clipped']['models'][gb]:.2f} clipped of the NN3 correction (deck {res_bulk['R2']['deck']['raw']['models'][gb]:.2f} / {res_bulk['R2']['deck']['clipped']['models'][gb]:.2f}); all 70 inputs {res_bulk['R2']['nn3']['raw']['models']['gradient boosting, all 70 inputs']:.2f} / {res_bulk['R2']['nn3']['clipped']['models']['gradient boosting, all 70 inputs']:.2f} (deck {res_bulk['R2']['deck']['raw']['models']['gradient boosting, all 70 inputs']:.2f} / {res_bulk['R2']['deck']['clipped']['models']['gradient boosting, all 70 inputs']:.2f}).",
        "Physical origin of the bulk part (why the median correction follows u with positive slope inside about 0.6 mm and reverses beyond) was not established; a mismatch between the hit errors used by the fit and the true reco hit errors is a hypothesis, not tested here.",
        f"The deck seeds disagree in the core: Pearson of deck seed pairs on core tracks {sd['deck_pairs']['core_tracks']['pearson']['mean']:.2f} on average (min {sd['deck_pairs']['core_tracks']['pearson']['min']:.2f}, max {sd['deck_pairs']['core_tracks']['pearson']['max']:.2f}), Spearman {sd['deck_pairs']['core_tracks']['spearman']['mean']:.2f}; the deck's own core structure is therefore known only from the seed mean.",
        "The rule fitted to the unclipped deck correction does not gain (the extreme tracks set the fit); only the P1-P99 clipped fit is robust. The deck nets use a different input set (reco-final meta 'C') than NN3; all surrogates here use the 70 NN3 inputs.",
        "Not tested: that the linear (no hidden layer) NN3 loses against the plain fit because of the dead zone.",
        "Extreme residual bins (|rz| > 10 mm) hold fewer than 30 tracks per bin; the two nets' corrections there are not constrained by the held-out data."]
    return H


if __name__ == "__main__":
    main()
