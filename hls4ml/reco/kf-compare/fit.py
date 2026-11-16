"""kf-compare: gun17 official stubs refitted with W / robust W / G / robust G, per official collection (0 prompt: beam mode, 1 extended: free d0).
Hit set = exactly fits/fit.py row (3): the official track's stub inner-cluster positions (Pin) + the matched offline rechit's covariance.
Variants (axis 2 of res): 0 plain W (no drop), 1 robust W (= gun17 row (3)), 2 plain G, 3 robust G (drop chosen by the W rule, then G on the kept hits),
 4 robust G with the drop chosen by the G chi2 (kink priors included).
G = fitlib.gfit with the Highland width scaled by sqrt(MAT_SCALE). radL per hit: NOT in the gun17 dump -> PS 0.043, 2S 0.0189 (medians of ph2_radL
by module type in reco-hits/reco_hits.npz, CMSSW_12_2 ntuple); path-length factors as reco-study theta0.
Output kfc_{A,B}[_mS].npz.  Run (cluster): bash run.sh fit.py A B [limit]   with env MAT_SCALE (default 1), RI_PROCS."""
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

os.environ["L1_SNAP"] = "1"
import fitlib as FL
import fits as FT

G17 = Path("/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/l1-vs-offline/gun17/fits")
HERE = Path(__file__).resolve().parent
MS = float(os.environ.get("MAT_SCALE", 1.0))
RADL_PS, RADL_2S = 0.043, 0.0189
NV = ("plain W", "robust W", "plain G", "robust G (W drop)", "robust G (G drop)")


def gfit_ms(hits, C, radl, bs=None, ms=1.0):
    """fitlib.gfit with theta0 scaled by sqrt(ms) (ms=1 is gfit exactly)"""
    from scipy.optimize import least_squares
    w, S, A = FL._w(hits, C)
    n, q = len(hits), w.x
    pt = 0.3 * 3.8 / (100 * abs(q[0]))
    th = np.sqrt(ms) * FT.theta0(radl[:-1], hits[:-1, 2], pt * np.sqrt(1 + q[4] ** 2), q[4])
    white = lambda x: np.einsum("nij,nj->ni", A, hits - FT.traj(x[:5], x[5:5 + n], x[5 + n:].reshape(-1, 2))).ravel()
    res = lambda x: np.r_[white(x), x[5 + n:] / np.repeat(th, 2)] if bs is None else np.r_[white(x), x[5 + n:] / np.repeat(th, 2), x[2] / bs]
    g = least_squares(res, np.r_[q, np.zeros(2 * (n - 1))], method="lm", x_scale=np.r_[S, np.repeat(th, 2)], xtol=1e-12, ftol=1e-12)
    return FL.params(hits, g.x[:5]), 2 * g.cost


def robust_g(H, C, R, ms, g_free):
    """R2's rule with the G chi2 (kink priors included): drop the hit whose removal lowers chi2 by > CUT (>= 5 hits, chi2 > CUT) -> keep mask"""
    n = len(H)
    if g_free[1] > FL.CUT and n >= 5:
        loo = [gfit_ms(np.delete(H, i, 0), np.delete(C, i, 0), np.delete(R, i), None, ms)[1] for i in range(n)]
        i = int(np.argmin(loo))
        if g_free[1] - loo[i] > FL.CUT:
            return np.arange(n) != i
    return np.ones(n, bool)


def run(H, C, R, beam):
    """-> [4 variants, 5 params] (NaN on failure); beam: beam line d0 = 0 +- 10 um on the hits kept by the free robust fit (as gun17 fit.py)"""
    out = np.full((5, 5), np.nan)
    if len(H) < 3:
        return out
    o = np.argsort(np.linalg.norm(H, axis=1))
    H, C, R = H[o], C[o], R[o]
    bs = FL.BS if beam else None
    w = r = None
    try:
        w = FL.wfit(H, C)
        r = FL.robust(H, C, out=w)
        keep = np.arange(len(H)) != r[4]
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        return out
    def tryfit(f, *a):
        try:
            return f(*a)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            return np.full(5, np.nan)
    out[0] = tryfit(lambda: FL.wfit(H, C, bs)[0])
    out[1] = r[0] if not beam else tryfit(lambda: FL.wfit(H[keep], C[keep], bs)[0])
    out[2] = tryfit(lambda: gfit_ms(H, C, R, bs, MS)[0])
    out[3] = tryfit(lambda: gfit_ms(H[keep], C[keep], R[keep], bs, MS)[0])
    try:
        gk = robust_g(H, C, R, MS, gfit_ms(H, C, R, None, MS))
        out[4] = gfit_ms(H[gk], C[gk], R[gk], bs, MS)[0]
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        pass
    return out


def one(job):
    res = np.full((2, 5, 5), np.nan)
    nh = np.zeros(2, int)
    for c in (0, 1):
        if c not in job["off"]:
            continue
        S = job["off"][c]["stubs"]
        if len(S) < 3:
            continue
        H = np.array([s["Pin"] for s in S])
        C = np.array([s["Crh"] for s in S])
        R = np.array([RADL_PS if s["ps"] else RADL_2S for s in S])
        res[c] = run(H, C, R, beam=(c == 0))
        nh[c] = len(H)
    return res, nh


def main(name, limit=None):
    jobs = pickle.load(open(G17 / f"jobs_{name}.pkl", "rb"))[:limit]
    with Pool(int(os.environ.get("RI_PROCS", 32))) as p:
        out = p.map(one, jobs, chunksize=16)
    res, nh = (np.array([o[i] for o in out]) for i in range(2))
    meta = {k: np.array([j[k] for j in jobs]) for k in ("evt", "tp", "q", "pt", "eta", "phi", "d0h", "z0h")}
    off = {f"off{c}_{k}": np.array([j["off"][c][k] if c in j["off"] else np.nan for j in jobs]) for c in (0, 1) for k in ("pt", "eta", "phi", "z0", "d0")}
    tag = ("_test" if limit else "") + ("" if MS == 1 else f"_m{MS:g}")
    np.savez_compressed(HERE / f"kfc_{name}{tag}.npz", res=res, nh=nh, **meta, **off)
    print(name, len(jobs), "done; NaN frac per variant", np.isnan(res[:, 0, :, 0]).mean(0).round(3), np.isnan(res[:, 1, :, 0]).mean(0).round(3), flush=True)


if __name__ == "__main__":
    lim = int(sys.argv[-1]) if sys.argv[-1].isdigit() else None
    for n in (sys.argv[1:-1] if lim else sys.argv[1:]):
        main(n, lim)
