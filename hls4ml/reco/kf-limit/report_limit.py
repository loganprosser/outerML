"""Tasks 3-6 numbers: measured 1 sigma / Cramer-Rao 1 sigma per bin, pulls, bias, information gains.  Reuses kf-holistic report.py (errs, off_err, with_lut, cell_mask, s68) and kf-improve rows.
Limit 1 sigma of a bin = (P84.13 - P15.87)/2 of the mixture of N(0, sigma_i^2), sigma_i = the predicted sigma of muon i (solved by bisection on mean_i Phi(x / sigma_i) = 0.8413);
pT: errors of c = N(0, (x_i c)^2) mapped to pT/pT_true - 1 = 1/(1+dc/c) - 1  ->  1 sigma = 100 x / (1 - x^2) % with x the mixture quantile of sigma_c/|c|.
Bootstrap: B muon resamples (same muons for measured and limit), 16/84 percentiles of the ratio.
usage: report_limit.py [B]   -> results.json, tables.md, kf_limit.png, kf_limit_free.png"""
import json
import sys
from multiprocessing import Pool

import numpy as np
from scipy.special import ndtr

import common as K
import report as HR  # kf-holistic/report.py
import lib as L

HERE = L.HERE
FW = L.RECO / "kf-firmware"
IMP = L.RECO / "kf-improve"
HOL = L.RECO / "kf-holistic"
PT, BINS, PAR, UNIT, REG, s68, wrap = K.PT, K.BINS, K.PAR, K.UNIT, K.REG, K.s68, K.wrap
B = int(sys.argv[1]) if len(sys.argv) > 1 else 200
FINAL, K4C = "P2 pre-kink 0.08 at 8cm", "K4c material before first stub (outside-in)"
Q84 = 0.8413447460685429
SIGU = dict(d0=1.0, z0=1e-3, phi=1.0, pt=100.0, eta=1.0)  # lib.sig_ff column -> report units (d0 um, z0 mm, phi mrad, pT %, eta 1e-4)
COL = dict(d0=0, z0=1, phi=2, pt=3, eta=4)
LIMSETS = ["L0n", "L1n", "L2n", "L0", "L1", "L0p", "L1p", "L2", "L4", "L1m", "L2m", "L4m", "L4ms", "Xnp", "Xpl", "Xpb", "X2a", "X2b", "Xr3", "Xr3t", "Xr6", "Xr6t", "L4sl", "Lmh", "Lmhs"]


def mix1s(sig, par):
    """1 sigma of the Gaussian mixture"""
    sig = sig[np.isfinite(sig)]
    if len(sig) < 20:
        return np.nan
    lo, hi = 0.0, 4 * sig.max()
    for _ in range(45):
        x = 0.5 * (lo + hi)
        if ndtr(x / sig).mean() < Q84:
            lo = x
        else:
            hi = x
    return float(100 * x / (1 - x * x)) if par == "pt" else float(x)


def load():
    D, rows, lim, pull = {}, {}, [], []
    for n in "AB":
        h = np.load(HOL / f"hol_{n}_final.npz")
        im = np.load(IMP / f"imp_{n}_main.npz")
        lm = np.load(HERE / f"lim_{n}.npz")
        pl = np.load(HERE / f"pull_{n}.npz")
        assert np.array_equal(h["evt"], lm["evt"]) and np.array_equal(h["tp"], im["tp"]) and np.array_equal(h["tp"], lm["tp"])
        for k in h.files:
            if k not in ("res", "drop", "nh", "rows"):
                D.setdefault(k, []).append(h[k])
        D.setdefault("sample", []).append(np.full(len(h["pt"]), n))
        rows.setdefault("final", []).append(h["res"][:, :, list(h["rows"]).index(FINAL)])
        rows.setdefault("k4c", []).append(im["res"][:, :, list(im["rows"]).index(K4C)])
        lim.append(lm["sig"])
        pull.append({k: pl[k] for k in pl.files})
        names = list(lm["names"])
    D = {k: np.concatenate(v) for k, v in D.items()}
    rows = {k: np.concatenate(v) for k, v in rows.items()}
    lim = np.concatenate(lim)
    pull = {k: np.concatenate([p[k] for p in pull]) for k in pull[0]}
    return D, rows, lim, names, pull


def firmware(D):
    F = {}
    for s in "AB":
        f = np.load(FW / f"fw_{s}.npz")
        for k in f.files:
            if f[k].ndim:
                F.setdefault(k, []).append(f[k])
    F = {k: np.concatenate(v) for k, v in F.items()}
    key = lambda pt, eta, phi: np.stack([np.round(pt, 4), np.round(eta, 4), np.round(phi, 4)], 1)
    fk = {tuple(r): i for i, r in enumerate(key(F["tp_pt"], F["tp_eta"], F["tp_phi"]))}
    idx = np.array([fk.get(tuple(r), -1) for r in key(D["pt"], D["eta"], D["phi"])])
    found = idx >= 0
    g = lambda k: np.where(found, F[k][np.maximum(idx, 0)], np.nan)
    has = found & (g("nmatch") > 0) & (g("m_pt") > 0)
    n = len(D["pt"])
    E = dict(d0=np.full(n, np.nan), z0=10 * (g("m_z0") - D["z0h"]), phi=1e3 * wrap(g("m_phi") - D["phi"]), pt=100 * (g("m_pt") / D["pt"] - 1), eta=1e4 * (g("m_eta") - D["eta"]))
    return {k: np.where(has, v, np.nan) for k, v in E.items()}, has


def smooth_lut(e_all, P, common, ev, par, deg=4):
    """diagnostic (not a deliverable): bias model = robust polynomial of degree `deg` in (eta, log pT_est) per charge sign, parity cross-fitted; replaces the 48-cell-per-eta LUT to measure
    how much of the gap to the limit is residual bias.  pT: multiplicative."""
    out = np.full(len(e_all), np.nan)
    ok = np.isfinite(e_all) & np.isfinite(P).all(1) & common
    u = P[:, 1] / 2.4
    v = (np.log(1 / np.maximum(np.abs(np.nan_to_num(P[:, 0], nan=1.0)), 1e-6)) - np.log(30)) / 2.5
    cols = [u ** i * v ** j for i in range(deg + 1) for j in range(deg + 1 - i)]
    X = np.stack(cols, 1)
    pos = P[:, 0] > 0
    for p_ in (0, 1):
        for sg in (True, False):
            tr = ok & (ev % 2 == p_) & (pos == sg)
            te = ok & (ev % 2 != p_) & (pos == sg)
            w = np.ones(tr.sum(), bool)
            y = e_all[tr]
            for _ in range(5):
                beta = np.linalg.lstsq(X[tr][w], y[w], rcond=None)[0]
                r = y - X[tr] @ beta
                w = np.abs(r) < 3 * s68(r)
            out[te] = e_all[te] - X[te] @ beta if par != "pt" else 100 * ((1 + e_all[te] / 100) / (1 + X[te] @ beta / 100) - 1)
    return out


G = {}  # globals for the pool


def cell(task):
    mode, par, reg, b = task
    g = G[mode]
    m = g["common"] & HR.cell_mask(g["D"], reg, b)
    n = int(m.sum())
    rng = np.random.default_rng(1000 + b * 10 + sum(map(ord, mode + par + reg)))
    out = dict(n=n)
    if n < 30:
        return task, out
    es = {f: g["E"][f][par][m] for f in g["fits"]}
    ls = {s: g["lim"][s][par][m] for s in g["lsets"]}
    ok = np.ones(n, bool)
    for v in list(es.values()) + list(ls.values()):
        ok &= np.isfinite(v)
    es = {k: v[ok] for k, v in es.items()}
    ls = {k: v[ok] for k, v in ls.items()}
    n = int(ok.sum())
    meas = {f: s68(es[f]) for f in es}
    lim = {s: mix1s(ls[s], par) for s in ls}
    boot = {f: {s: [] for s in ls} for f in es}
    for _ in range(B):
        ix = rng.integers(0, n, n)
        lb = {s: mix1s(ls[s][ix], par) for s in ls}
        for f in es:
            mf = s68(es[f][ix])
            for s in ls:
                boot[f][s].append(mf / lb[s])
    out.update(n=n, meas=meas, lim=lim, ratio={f: {s: dict(r=meas[f] / lim[s], lo=float(np.percentile(boot[f][s], 15.87)), hi=float(np.percentile(boot[f][s], 84.13))) for s in ls} for f in es})
    return task, out


def pullcell(task):
    mode, par, reg, b = task
    g = G[mode]
    m = g["common"] & HR.cell_mask(g["D"], reg, b)
    out = {}
    for f, (e, sg) in g["pulls"].items():
        mm = m & np.isfinite(e[par]) & np.isfinite(sg[par]) & (sg[par] > 0)
        if mm.sum() < 30:
            continue
        z = e[par][mm] / sg[par][mm]
        out[f] = dict(n=int(mm.sum()), pull_s68=s68(z), tail2=float(np.diff(np.percentile(z, [2.275, 97.725]))[0] / 2 / s68(z)), pull_median=float(np.median(z)), mean_pred=float(np.mean(sg[par][mm])), meas=s68(e[par][mm]), pred_mixture=mix1s(sg[par][mm] / (100.0 if par == "pt" else 1.0), par))
    return task, out


def main():
    D, rows, lim, names, pull = load()
    n = len(D["pt"])
    ev = D["evt"].astype(int)
    Efw, has_fw = firmware(D)
    res = dict(B=B, n_muons=n)
    md = []
    for mode, c in (("beam", 0), ("free", 1)):
        S = np.isfinite(D[f"off{c}_pt"])
        Pf, Pk = rows["final"][:, c], rows["k4c"][:, c]
        L_ = {s: lim[:, c, names.index(s)] for s in LIMSETS}
        common = S & np.isfinite(Pf).all(1) & np.isfinite(Pk).all(1) & np.isfinite(L_["L4m"]).all(1) & np.isfinite(L_["L0p"]).all(1)
        if mode == "beam":
            common &= has_fw
        E = {"official KF": HR.off_err(D, c), "ours (kf-holistic final)": HR.errs(D, Pf), "improved KF (K4c)": HR.errs(D, Pk)}
        E["ours + LUT"] = HR.with_lut(E["ours (kf-holistic final)"], Pf, common, ev)
        E["improved KF (K4c) + LUT"] = HR.with_lut(E["improved KF (K4c)"], Pk, common, ev)
        E["ours + smooth bias model (diagnostic)"] = {p: smooth_lut(E["ours (kf-holistic final)"][p], Pf, common, ev, p) for p in PAR}
        po = np.stack([np.sign(Pf[:, 0]) * 0.3 * 3.8 / (100 * D[f"off{c}_pt"]), D[f"off{c}_eta"], np.zeros(n), np.zeros(n), np.zeros(n)], 1)
        E["official KF + LUT"] = HR.with_lut(E["official KF"], po, common, ev)
        if mode == "beam":
            E["firmware KF"] = Efw
        fits = list(E)
        pars = PAR if mode == "free" else ("z0", "phi", "pt", "eta")
        lim_u = {s: {p: L_[s][:, COL[p]] * SIGU[p] for p in PAR} for s in LIMSETS}
        for s in LIMSETS:  # pT column holds sigma_c/|c|: keep as x in 'pt' for the mixture, in % otherwise
            lim_u[s]["pt"] = L_[s][:, COL["pt"]]
        pulls = {"official KF": (E["official KF"], {"d0": 1e4 * 0 + pull["sig_off"][:, c, 0], "z0": pull["sig_off"][:, c, 1] * 1e-3, "phi": pull["sig_off"][:, c, 2], "pt": 100 * pull["sig_off"][:, c, 3], "eta": pull["sig_off"][:, c, 4]}),
                 "ours + LUT": (E["ours + LUT"], {"d0": pull["sig_our"][:, c, 0], "z0": pull["sig_our"][:, c, 1] * 1e-3, "phi": pull["sig_our"][:, c, 2], "pt": 100 * pull["sig_our"][:, c, 3], "eta": pull["sig_our"][:, c, 4]}),
                 "ours (kf-holistic final)": (E["ours (kf-holistic final)"], {"d0": pull["sig_our"][:, c, 0], "z0": pull["sig_our"][:, c, 1] * 1e-3, "phi": pull["sig_our"][:, c, 2], "pt": 100 * pull["sig_our"][:, c, 3], "eta": pull["sig_our"][:, c, 4]})}
        lsets = ["L4m", "L4", "L0p", "L4sl"]
        G[mode] = dict(D=D, common=common, E=E, fits=fits, lim=lim_u, lsets=lsets, pulls=pulls)
        res[mode] = dict(n_common=int(common.sum()), fits=fits, cells={}, pulls={}, sets={}, bias={})
        tasks = [(mode, p, r, b) for p in pars for r in REG for b in range(len(BINS))]
        with Pool(20) as pool:
            for t, o in pool.map(cell, tasks, chunksize=2):
                res[mode]["cells"]["|".join([t[1], t[2], BINS[t[3]]])] = o
            for t, o in pool.map(pullcell, tasks, chunksize=4):
                res[mode]["pulls"]["|".join([t[1], t[2], BINS[t[3]]])] = o
        # all limit sets: mixture 1 sigma per cell (no bootstrap) and median bias of the fits
        for p in pars:
            for r in REG:
                for b in range(len(BINS)):
                    m = common & HR.cell_mask(D, r, b)
                    key = "|".join([p, r, BINS[b]])
                    res[mode]["sets"][key] = {s: mix1s(lim_u[s][p][m], p) for s in LIMSETS}
                    res[mode]["bias"][key] = {f: float(np.nanmedian(E[f][p][m])) for f in fits}
        print(mode, "done", int(common.sum()), flush=True)
    json.dump(res, open(HERE / "results.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
