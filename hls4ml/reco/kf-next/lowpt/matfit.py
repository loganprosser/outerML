"""kf-next/lowpt: the holistic final fit (kf-holistic 'P2 pre-kink 0.08 at 8cm') with its scattering widths calibrated on Geant4 truth.
Calibration (truth.py module and pre kinks): factor f = mean of the 1 sigma of (realised kink / model width) in the bending plane and in dip, per class
(PS / 2S x barrel / disk) and |eta| bin of 0.2 (track |eta| from the kink's local dip angle), and for the kink before the first stub per |eta| bin.
Event-parity cross-fitted: the table built on even events is applied to odd-event muons and vice versa (as the LUT).  The fit uses only FPGA-available
inputs: class from the module table, |eta| from its own W-fit seed.
Rows (beam mode coll 0, free mode coll 1): base = kf-holistic final; M1 = module kinks scaled by f; M2 = M1 + pre-kink scaled; M3 = pre-kink scaled only.
-> mat_{A,B}.npz (kf-holistic hol_*.npz format).  Run: bash run.sh matfit.py A,B   (RI_PROCS processes)"""
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

import common as K
import fitlib as FL
import fits as FT

HERE = Path(__file__).resolve().parent
HOL = HERE.parents[1] / "kf-holistic"
G17 = HERE.parents[1] / "l1-vs-offline" / "gun17" / "fits"
T = pickle.load(open(HOL / "modtab.pkl", "rb"))
NE = 12  # |eta| bins of 0.2
PRE, SM = 0.08, 8.0
ROWS = ("base", "M1 module kinks calibrated", "M2 module + pre-kink calibrated", "M3 pre-kink calibrated")


def ebin(eta):
    return np.minimum(np.abs(eta) // 0.2, NE - 1).astype(int)


def calib():
    """-> {parity used for calibration: (module table [2 ps, 2 barrel, NE], pre table [NE])}"""
    M = {k: np.concatenate([np.load(HERE / f"truth_{n}.npz")[k] for n in "AB"]) for k in
         ("mod_key", "mod_sub", "mod_ps", "mod_tl", "mod_kb", "mod_kd", "mod_th", "pre_key", "pre_tl", "pre_kb", "pre_kd", "pre_th")}
    out = {}
    for par in (0, 1):
        m = (M["mod_key"] // 1000) % 2 == par
        tab = np.ones((2, 2, NE))
        for ps in (0, 1):
            for br in (0, 1):
                c = m & (M["mod_ps"] == ps) & ((M["mod_sub"] == 5) == br)
                eb = ebin(np.arcsinh(M["mod_tl"]))
                allc = 0.5 * (K.s68(M["mod_kb"][c] / M["mod_th"][c]) + K.s68(M["mod_kd"][c] / M["mod_th"][c])) if c.sum() > 50 else 1.0
                for e in range(NE):
                    cc = c & (eb == e)
                    tab[ps, br, e] = 0.5 * (K.s68(M["mod_kb"][cc] / M["mod_th"][cc]) + K.s68(M["mod_kd"][cc] / M["mod_th"][cc])) if cc.sum() > 50 else allc
        m = (M["pre_key"] // 1000) % 2 == par
        eb = ebin(np.arcsinh(M["pre_tl"]))
        pre = np.array([0.5 * (K.s68(M["pre_kb"][m & (eb == e)] / M["pre_th"][m & (eb == e)]) + K.s68(M["pre_kd"][m & (eb == e)] / M["pre_th"][m & (eb == e)]))
                        for e in range(NE)])
        out[par] = (tab, pre)
    return out


CAL = None


def gfit_f(H, C, R, fh, bs, fpre):
    """kf-holistic common.gfit (pre-kink at SM) with the kink widths multiplied per hit by fh and the pre-kink width by fpre (fh = 1, fpre = 1: identical)"""
    w, S, A = FL._w(H, C)
    n, q = len(H), w.x
    pt = 0.3 * 3.8 / (100 * abs(q[0]))
    p_tot = pt * np.sqrt(1 + q[4] ** 2)
    th = K.theta0(R[:-1], H[:-1, 2], p_tot, q[4], 1.0) * fh[:-1]
    x = PRE * np.sqrt(1 + q[4] ** 2)
    th0 = 0.0136 / p_tot * np.sqrt(x) * (1 + 0.038 * np.log(x)) * fpre
    nk = 2 * (n - 1)
    white = lambda v: np.einsum("nij,nj->ni", A, H - K.traj_pre(v[:5], v[5:5 + n], v[5 + n:5 + n + nk].reshape(-1, 2), v[5 + n + nk:], SM)).ravel()
    pri = lambda v: np.r_[v[5 + n:5 + n + nk] / np.repeat(th, 2), v[5 + n + nk:] / th0]
    x0 = np.r_[q, np.zeros(nk + 2)]
    xs = np.r_[S, np.repeat(th, 2), th0, th0]
    res = (lambda v: np.r_[white(v), pri(v)]) if bs is None else (lambda v: np.r_[white(v), pri(v), v[2] / bs])
    g = least_squares(res, x0, method="lm", x_scale=xs, xtol=1e-12, ftol=1e-12)
    return FL.params(H, g.x[:5])


def one(job):
    tab, pret = CAL[1 - job["evt"] % 2]  # table calibrated on the other event parity
    res = np.full((2, len(ROWS), 5), np.nan)
    nst = np.zeros(2, int)
    for c in (0, 1):
        if c not in job["off"]:
            continue
        S = job["off"][c]["stubs"]
        nst[c] = len(S)
        if len(S) < 3:
            continue
        try:
            H, C, Rr, si, isps = K.assemble(S, T, lorentz=True, bend=True)
            o = np.argsort([np.linalg.norm(s["Pin"]) for s in S])
            det = np.array([S[k]["detId"] for k in o])[si]
            ps = np.array([int(T[d]["ps"]) for d in det])
            br = np.array([int(T[d]["barrel"]) for d in det])
            eta = np.arcsinh(FL._w(H, C)[0].x[4])
            e = ebin(np.array([eta]))[0]
            f = np.where(isps, 1.0, tab[ps, br, e])
            fp = pret[e]
            bs = FL.BS if c == 0 else None
            one_ = np.ones(len(H))
            for r, (fh, fpp) in enumerate(((one_, 1.0), (f, 1.0), (f, fp), (one_, fp))):
                res[c, r] = gfit_f(H, C, Rr, fh, bs, fpp)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError, KeyError):
            pass
    return res, nst


def main(name):
    global CAL
    CAL = calib()
    for par in (0, 1):
        tab, pre = CAL[par]
        print(f"calibration from parity {par}: PS barrel {tab[1, 1].round(2)}\n 2S barrel {tab[0, 1].round(2)}\n PS disk {tab[1, 0].round(2)}\n 2S disk {tab[0, 0].round(2)}\n pre {pre.round(2)}", flush=True)
    jobs = pickle.load(open(G17 / f"jobs_{name}.pkl", "rb"))
    with Pool(int(os.environ.get("RI_PROCS", 24))) as p:
        out = p.map(one, jobs, chunksize=8)
    res = np.array([o[0] for o in out])
    nst = np.array([o[1] for o in out])
    meta = {k: np.array([j[k] for j in jobs]) for k in ("evt", "tp", "q", "pt", "eta", "phi", "d0h", "z0h")}
    off = {f"off{c}_{k}": np.array([j["off"][c][k] if c in j["off"] else np.nan for j in jobs]) for c in (0, 1) for k in ("pt", "eta", "phi", "z0", "d0")}
    np.savez_compressed(HERE / f"mat_{name}.npz", res=res, nst=nst, rows=np.array(ROWS), **meta, **off)
    h = np.load(HOL / f"hol_{name}_final.npz")
    r = list(map(str, h["rows"])).index("P2 pre-kink 0.08 at 8cm")
    d = np.abs(res[:, :, 0] - h["res"][:, :, r])
    print(name, "base vs kf-holistic final: max |difference| per parameter", np.nanmax(d.reshape(-1, 5), 0), flush=True)


if __name__ == "__main__":
    for n in sys.argv[1].split(","):
        main(n)
