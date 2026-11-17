"""Task 1: real stub measurement error per module type, from the true helix extrapolated to each module (B sample, official prompt-track stubs).
residual = (Lorentz corrected stub position) - (true helix at the module plane), split along the module axes x (across strips), v (along strips).
Pseudo-hit of the bend: residual at the upper-sensor plane along x (= upper cluster error + bend code quantisation).
usage: validate.py [limit]   -> val_hits.npz (per stub-hit rows)  then validate_summary.py"""
import os
import pickle
import sys
from multiprocessing import Pool

import numpy as np

import lib as L
import common as K
import kfimp as M

T = L.T


def one(job):
    if 0 not in job["off"] or job["pt"] < 30:
        return []
    St = job["off"][0]["stubs"]
    q = L.true_q(job)
    out = []
    try:
        H, C, R, si, isp, det = L.hits_of(St, True)
        s = L.arcs(q, H, det)
    except (ValueError, KeyError, np.linalg.LinAlgError):
        return []
    if np.isnan(s).any():
        return []
    n = len(H)
    J = L.jac_traj(q, np.diff(np.r_[0.0, s]), 1)
    th, th0 = L.prior_widths(R, H, q, 1)
    thk = np.r_[np.repeat(th, 2), th0, th0]  # kink widths in the column order of J (after q5 and n arc lengths)
    o = np.argsort([np.linalg.norm(x["Pin"]) for x in St])
    for i in range(n):
        t = T[det[i]]
        d = H[i] - M.hpos(q, s[i])
        px = J[i, :, 5 + n:].T @ t["x"]  # d (hit . x) / d kink columns
        vsc = float(((px * thk) ** 2).sum())  # model scattering variance of the residual along x [cm^2]
        g = 1
        if isp[i]:
            b = int(round(2 * St[o[si[i]]]["bendFE"]))
            g = K.degrade_info(bool(t["ps"]), t["w"], b)[1] if abs(b) <= t["w"] else 1
        out.append((int(det[i]), bool(isp[i]), float(d @ t["x"]), float(d @ t["v"]), float(d @ t["n"]), job["pt"], job["eta"], int(si[i]), vsc, g))
    return out


if __name__ == "__main__":
    lim = int(sys.argv[1]) if len(sys.argv) > 1 else None
    jobs = pickle.load(open(L.G17 / "jobs_B.pkl", "rb"))[:lim]
    with Pool(min(int(os.environ.get("RI_PROCS", 24)), 24)) as p:
        res = p.map(one, jobs, chunksize=32)
    rows = [r for x in res for r in x]
    a = np.array(rows, dtype=object)
    np.savez_compressed(L.HERE / ("val_hits_test.npz" if lim else "val_hits.npz"), det=np.array([r[0] for r in rows]), pseudo=np.array([r[1] for r in rows]), dx=np.array([r[2] for r in rows]),
                        dv=np.array([r[3] for r in rows]), dn=np.array([r[4] for r in rows]), pt=np.array([r[5] for r in rows]), eta=np.array([r[6] for r in rows]), si=np.array([r[7] for r in rows]),
                        vsc=np.array([r[8] for r in rows]), g=np.array([r[9] for r in rows]))
    print("hits", len(rows), "tracks", len(jobs))
