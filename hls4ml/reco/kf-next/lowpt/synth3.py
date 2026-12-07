"""kf-next/lowpt: the endcap chain of the low-pT decomposition.  In the disks the along-strip coordinate runs along r and enters pT, and synth.py / synth2.py keep
the real (box-quantised) along coordinate.  Here the along coordinate is exact too:
  SA-gauss-model      Gaussian kinks at the fit's model width, exact hits (across and along)
  SA-real             Geant4 kinks, exact hits
  SA-real+eloss+field Geant4 kinks, Geant4 energy loss and field per segment, exact hits
  RA-ideal-all        the real Geant4 trajectory: lower hit and bend pseudo-hit at the Geant4 points in all coordinates (replay.py with along also exact)
Chain to the real fit: RA-ideal-all -> replay 'ideal' (real along coordinate) -> real stubs.  -> syn3_{A,B}.npz.  Run: bash run.sh synth3.py A,B"""
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
import synth as SY  # noqa: E402  (this folder's synth.py first; it puts kf-limit on the path)
import synth2 as S2  # noqa: E402
import replay as RP_  # noqa: E402
import truth as TR  # noqa: E402

L, K, FL, MF = SY.L, SY.K, SY.FL, SY.MF
ROWS = ("SA-gauss-model", "SA-real", "SA-real+eloss+field", "RA-ideal-all")


def exact_hits(q, Hr, det, ds, kinks, k0, kseg):
    """synth2.synth_hits without putting back the real along coordinate"""
    P = S2.traj_k(q, ds, kinks, k0, MF.SM, kseg)
    eps = 1e-3
    out = []
    for i in range(len(Hr)):
        dd = ds.copy()
        dd[i] += eps
        Pe = S2.traj_k(q, dd[:i + 1], kinks[:i], k0, MF.SM, kseg)[-1]
        u = (Pe - P[i]) / np.linalg.norm(Pe - P[i])
        n = L.T[det[i]]["n"]
        out.append(P[i] + ((Hr[i] - P[i]) @ n) / (u @ n) * u)
    return np.array(out)


def replay_all(S, job):
    """replay.hits with the full Geant4 point (all coordinates) for the lower hit and the bend pseudo-hit; None if any stub lacks a match"""
    sp = RP_.SIM["span"].get(job["evt"] * 1000 + job["tp"])
    if sp is None:
        return None
    o = np.argsort([np.linalg.norm(s["Pin"]) for s in S])
    H = []
    for k in o:
        s = S[k]
        hs = K.stub_hits(s, L.T, lorentz=True, bend=True)
        M, low, det = RP_.SIM["mid"][sp[0]:sp[1]], RP_.SIM["low"][sp[0]:sp[1]], RP_.SIM["det"][sp[0]:sp[1]]
        d = np.linalg.norm(M - hs[0][0], axis=1)
        d[(low != 1) | (det != s["detId"])] = np.inf
        il = int(np.argmin(d))
        if not np.isfinite(d[il]):
            return None
        du = np.linalg.norm(M - M[il], axis=1)
        du[low != 0] = np.inf
        iu = int(np.argmin(du))
        for m in range(len(hs)):
            if m == 1 and du[iu] >= 1.0:
                return None
            H.append(M[il] if m == 0 else M[iu])
    return np.array(H)


def one(job):
    res = np.full((2, len(ROWS), 5), np.nan)
    rng = np.random.default_rng([job["evt"], job["tp"], 31])
    q = L.true_q(job)
    for c in (0, 1):
        if c not in job["off"] or len(job["off"][c]["stubs"]) < 3:
            continue
        S = job["off"][c]["stubs"]
        try:
            o = np.argsort([np.linalg.norm(s["Pin"]) for s in S])
            H, C, R, si, isp, det = L.hits_of(S, True, "exact")
            bs = FL.BS if c == 0 else None
            Hra = replay_all(S, job)
            if Hra is not None:
                res[c, 3] = K.gfit(Hra, C, R, bs, 1.0, 0.08, 8.0)[0]
            kr = SY.kinks_of(job, S, o)
            if kr is None:
                continue
            s = L.arcs(q, H, det)
            if np.isnan(s).any():
                continue
            ds = np.diff(np.r_[0.0, s])
            n = len(H)
            kin = np.zeros((n - 1, 2))
            thm = np.zeros(n - 1)
            th_m, th0_m = L.prior_widths(R, H, q, 1)
            for i in range(n - 1):
                if not (isp[i] or si[i] == si.max()):
                    kin[i] = kr[1 + si[i]]
                    thm[i] = th_m[i]
            pts, bes = S2.stub_truth(job, S, o)
            ptv = job["pt"]
            st = np.r_[-1, si[:-1]]
            pt_seg = np.where(st < 0, ptv, pts[np.maximum(st, 0)])
            b_seg = 0.5 * (np.where(st < 0, TR.B0, bes[np.maximum(st, 0)]) + bes[si])
            kc = np.full(n, q[0])
            rows = ((rng.normal(0, 1, kin.shape) * thm[:, None], rng.normal(0, th0_m, 2), kc), (kin, kr[0], kc),
                    (kin, kr[0], q[0] * ptv / pt_seg * b_seg / TR.B0))
            for r, (kk, k0, ks) in enumerate(rows):
                res[c, r] = K.gfit(exact_hits(q, H, det, ds, kk, k0, ks), C, R, bs, 1.0, 0.08, 8.0)[0]
        except (ValueError, np.linalg.LinAlgError, FloatingPointError, KeyError, IndexError):
            continue
    return res


def main(name):
    SY.RMS = SY.rms_tables()
    SY.SIM = SY.load_sim(name)
    RP_.SIM = RP_.load_sim(name)
    jobs = pickle.load(open(L.G17 / f"jobs_{name}.pkl", "rb"))
    lim = int(os.environ.get("SYN_LIMIT", 0)) or None
    jobs = jobs[:lim]
    with Pool(int(os.environ.get("RI_PROCS", 24))) as p:
        res = np.array(p.map(one, jobs, chunksize=8))
    meta = {k: np.array([j[k] for j in jobs]) for k in ("evt", "tp", "q", "pt", "eta", "phi", "d0h", "z0h")}
    np.savez_compressed(HERE / f"syn3_{name}{'_test' if lim else ''}.npz", res=res, rows=np.array(ROWS), **meta)
    print(name, "done, finite rows (beam):", np.isfinite(res[:, 0, :, 0]).mean(0).round(3), flush=True)


if __name__ == "__main__":
    for n in sys.argv[1].split(","):
        main(n)
