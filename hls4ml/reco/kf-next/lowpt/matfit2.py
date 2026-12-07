"""kf-next/lowpt: matfit.py rows with the kink widths scaled to the 99.5 %-trimmed rms of the Geant4 kinks (instead of their 1 sigma core), event-parity
cross-fitted the same way.  Rows: base, M4 module + pre-kink rms-calibrated, M5 module kinks rms-calibrated.  -> mat2_{A,B}.npz.  Run: bash run.sh matfit2.py A,B"""
import os
import pickle
import sys
from multiprocessing import Pool

import numpy as np

import common as K
import matfit as MF
import synth as SY

ROWS = ("base", "M4 module + pre-kink rms-calibrated", "M5 module kinks rms-calibrated")


def trms(u):
    u = u[np.isfinite(u)]
    if len(u) < 50:
        return np.nan
    c = np.quantile(np.abs(u), 0.995)
    return float(np.sqrt(np.mean(u[np.abs(u) <= c] ** 2)))


def calib_rms():
    M = {k: np.concatenate([np.load(MF.HERE / f"truth_{n}.npz")[k] for n in "AB"]) for k in
         ("mod_key", "mod_sub", "mod_ps", "mod_tl", "mod_kb", "mod_kd", "mod_th", "pre_key", "pre_tl", "pre_kb", "pre_kd", "pre_th")}
    out = {}
    for par in (0, 1):
        m = (M["mod_key"] // 1000) % 2 == par
        eb = MF.ebin(np.arcsinh(M["mod_tl"]))
        tab = np.ones((2, 2, MF.NE))
        for ps in (0, 1):
            for br in (0, 1):
                c = m & (M["mod_ps"] == ps) & ((M["mod_sub"] == 5) == br)
                allc = trms(np.r_[M["mod_kb"][c] / M["mod_th"][c], M["mod_kd"][c] / M["mod_th"][c]])
                for e in range(MF.NE):
                    cc = c & (eb == e)
                    v = trms(np.r_[M["mod_kb"][cc] / M["mod_th"][cc], M["mod_kd"][cc] / M["mod_th"][cc]])
                    tab[ps, br, e] = v if np.isfinite(v) else allc
        m = (M["pre_key"] // 1000) % 2 == par
        eb = MF.ebin(np.arcsinh(M["pre_tl"]))
        pre = np.array([trms(np.r_[M["pre_kb"][m & (eb == e)] / M["pre_th"][m & (eb == e)], M["pre_kd"][m & (eb == e)] / M["pre_th"][m & (eb == e)]]) for e in range(MF.NE)])
        out[par] = (tab, pre)
    return out


def one(job):
    tab, pret = MF.CAL[1 - job["evt"] % 2]
    res = np.full((2, len(ROWS), 5), np.nan)
    nst = np.zeros(2, int)
    for c in (0, 1):
        if c not in job["off"] or len(job["off"][c]["stubs"]) < 3:
            continue
        S = job["off"][c]["stubs"]
        nst[c] = len(S)
        try:
            H, C, Rr, si, isps = K.assemble(S, MF.T, lorentz=True, bend=True)
            o = np.argsort([np.linalg.norm(s["Pin"]) for s in S])
            det = np.array([S[k]["detId"] for k in o])[si]
            ps = np.array([int(MF.T[d]["ps"]) for d in det])
            br = np.array([int(MF.T[d]["barrel"]) for d in det])
            e = MF.ebin(np.array([np.arcsinh(MF.FL._w(H, C)[0].x[4])]))[0]
            f = np.where(isps, 1.0, tab[ps, br, e])
            bs = MF.FL.BS if c == 0 else None
            one_ = np.ones(len(H))
            for r, (fh, fp) in enumerate(((one_, 1.0), (f, pret[e]), (f, 1.0))):
                res[c, r] = MF.gfit_f(H, C, Rr, fh, bs, fp)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError, KeyError):
            pass
    return res, nst


def main(name):
    MF.CAL = calib_rms()
    jobs = pickle.load(open(MF.G17 / f"jobs_{name}.pkl", "rb"))
    with Pool(int(os.environ.get("RI_PROCS", 24))) as p:
        out = p.map(one, jobs, chunksize=8)
    res = np.array([o[0] for o in out])
    meta = {k: np.array([j[k] for j in jobs]) for k in ("evt", "tp", "q", "pt", "eta", "phi", "d0h", "z0h")}
    np.savez_compressed(MF.HERE / f"mat2_{name}.npz", res=res, rows=np.array(ROWS), **meta)
    print(name, "done", flush=True)


if __name__ == "__main__":
    for n in sys.argv[1].split(","):
        main(n)
