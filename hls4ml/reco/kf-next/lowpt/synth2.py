"""kf-next/lowpt: synth.py's S-real trajectory (Geant4 kinks on the fit's model trajectory) with the curvature of each segment taken from Geant4:
  S-real               constant curvature (= synth.py S-real)
  S-real+eloss         segment curvature x pT(vertex) / pT at the segment's first stub (Geant4 pT at its lower simhit; vertex before the first stub)
  S-real+eloss+field   and x B_eff / 3.8112 T (bending field of truth.py, mean of the two stubs' simhits; 3.8112 T before the first stub)
-> syn2_{A,B}.npz.  Run: bash run.sh synth2.py A,B"""
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
import synth as SY  # noqa: E402  (this folder's synth.py; it adds kf-limit to the path itself, which has its own synth.py)
import truth as TR  # noqa: E402

L, K, FL, MF = SY.L, SY.K, SY.FL, SY.MF
ROWS = ("S-real", "S-real+eloss", "S-real+eloss+field")


def traj_k(p, ds, kinks, k0, sm, kseg):
    """kf-holistic common.traj_pre with a curvature per segment (kseg[i] for the segment ending at hit i; kseg[0] after the pre-kink)"""
    k, f, d, z, tl = p
    P = np.array([d * np.sin(f), -d * np.cos(f), z])
    chord = sm * np.sinc(k * sm / (2 * np.pi))
    P = P + np.array([chord * np.cos(f + k * sm / 2), chord * np.sin(f + k * sm / 2), tl * sm])
    f = f + k * sm
    lam = np.arctan(tl)
    f = f + k0[0] / np.cos(lam)
    tl = np.tan(lam + k0[1])
    out = []
    for i, s in enumerate(ds):
        s = s - sm if i == 0 else s
        kk = kseg[i]
        chord = s * np.sinc(kk * s / (2 * np.pi))
        P = P + np.array([chord * np.cos(f + kk * s / 2), chord * np.sin(f + kk * s / 2), tl * s])
        f += kk * s
        out.append(P)
        if i < len(kinks):
            lam = np.arctan(tl)
            f += kinks[i, 0] / np.cos(lam)
            tl = np.tan(lam + kinks[i, 1])
    return np.array(out)


def synth_hits(q, Hr, det, ds, kinks, k0, kseg):
    P = traj_k(q, ds, kinks, k0, MF.SM, kseg)
    eps = 1e-3
    out = []
    for i in range(len(Hr)):
        dd = ds.copy()
        dd[i] += eps
        Pe = traj_k(q, dd[:i + 1], kinks[:i], k0, MF.SM, kseg)[-1]
        u = (Pe - P[i]) / np.linalg.norm(Pe - P[i])
        t = L.T[det[i]]
        X = P[i] + ((Hr[i] - P[i]) @ t["n"]) / (u @ t["n"]) * u
        out.append(X + ((Hr[i] - X) @ t["v"]) * t["v"])
    return np.array(out)


def stub_truth(job, S, o):
    """pT and bending field at each stub's lower simhit (|Pin| order)"""
    sp = SY.SIM["span"].get(job["evt"] * 1000 + job["tp"])
    h = SY.SIM["h"]
    pt, be = [], []
    for k in o:
        P = S[k]["Pin"] + L.T[S[k]["detId"]]["shift"]
        d = np.linalg.norm(h["mid"][sp[0]:sp[1]] - P, axis=1)
        d[h["detId"][sp[0]:sp[1]] != S[k]["detId"]] = np.inf
        i = sp[0] + int(np.argmin(d))
        pt.append(np.hypot(h["px"][i], h["py"][i]))
        be.append(TR.beff(h["px"][i], h["py"][i], h["pz"][i], h["bx"][i], h["by"][i], h["bz"][i]))
    return np.array(pt), np.array(be)


def one(job):
    res = np.full((2, len(ROWS), 5), np.nan)
    q = L.true_q(job)
    for c in (0, 1):
        if c not in job["off"] or len(job["off"][c]["stubs"]) < 3:
            continue
        S = job["off"][c]["stubs"]
        try:
            o = np.argsort([np.linalg.norm(s["Pin"]) for s in S])
            H, C, R, si, isp, det = L.hits_of(S, True, "exact")
            kr = SY.kinks_of(job, S, o)
            if kr is None:
                continue
            s = L.arcs(q, H, det)
            if np.isnan(s).any():
                continue
            ds = np.diff(np.r_[0.0, s])
            n = len(H)
            kin = np.zeros((n - 1, 2))
            for i in range(n - 1):
                if not (isp[i] or si[i] == si.max()):
                    kin[i] = kr[1 + si[i]]
            pts, bes = stub_truth(job, S, o)
            # segment i ends at hit i; it starts after hit i-1, whose stub is si[i-1] (vertex for i = 0)
            ptv = job["pt"]
            st = np.r_[-1, si[:-1]]
            pt_seg = np.where(st < 0, ptv, pts[np.maximum(st, 0)])
            b_end = bes[si]
            b_start = np.where(st < 0, TR.B0, bes[np.maximum(st, 0)])
            b_seg = 0.5 * (b_start + b_end)
            for r, ks in enumerate((np.full(n, q[0]), q[0] * ptv / pt_seg, q[0] * ptv / pt_seg * b_seg / TR.B0)):
                Hs = synth_hits(q, H, det, ds, kin, kr[0], ks)
                res[c, r] = K.gfit(Hs, C, R, FL.BS if c == 0 else None, 1.0, 0.08, 8.0)[0]
        except (ValueError, np.linalg.LinAlgError, FloatingPointError, KeyError, IndexError):
            continue
    return res


def main(name):
    SY.RMS = SY.rms_tables()
    SY.SIM = SY.load_sim(name)
    jobs = pickle.load(open(L.G17 / f"jobs_{name}.pkl", "rb"))
    with Pool(int(os.environ.get("RI_PROCS", 24))) as p:
        res = np.array(p.map(one, jobs, chunksize=8))
    meta = {k: np.array([j[k] for j in jobs]) for k in ("evt", "tp", "q", "pt", "eta", "phi", "d0h", "z0h")}
    np.savez_compressed(HERE / f"syn2_{name}.npz", res=res, rows=np.array(ROWS), **meta)
    print(name, "done, finite rows (beam):", np.isfinite(res[:, 0, :, 0]).mean(0).round(3), flush=True)


if __name__ == "__main__":
    for n in sys.argv[1].split(","):
        main(n)
