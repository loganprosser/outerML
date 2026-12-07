"""kf-next/lowpt: the field-aware trajectory in a gigafitter-like fit (lower stub hits + Lorentz table, no bend pseudo-hit, no scattering kinks, converged
weighted least squares; the gigafitter's 2 Gauss-Newton steps equal it within 0.5 %, boxcheap report).
Rows: W base (constant curvature) | W FA (curvature per segment x (B_z - tan(lambda) B_r) / 3.8112 T, fafit.py's per-module field table).
The base row is checked against kf-holistic common.wfit on the same hits.  -> fa2_{A,B}.npz, 'pu' -> fa2pu_{A,B}.npz.  Run: bash run.sh fafit2.py A,B | pu"""
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

import common as K
import fitlib as FL
import fafit as FA

HERE = Path(__file__).resolve().parent
ROWS = ("W base", "W FA field-aware trajectory")


def wfit_f(H, C, bs, bz, br, field):
    """kf-holistic wfit (FL._w: 5 parameters + one arc length per hit, beam row if bs) with the field-aware trajectory if field"""
    w, S, A = FL._w(H, C, bs)
    n = len(H)
    if not field:
        return FL.params(H, w.x[:5])
    bz0, br0 = np.r_[FA.B0, bz], np.r_[0.0, br]
    z2 = np.zeros((n - 1, 2))
    fseg = lambda tl: 0.5 * ((bz0 - tl * br0)[:-1] + (bz0 - tl * br0)[1:]) / FA.B0
    white = lambda v: np.einsum("nij,nj->ni", A, H - FA.traj_f(v[:5], v[5:5 + n], z2, np.zeros(2), fseg(v[4]))).ravel()
    res = white if bs is None else (lambda v: np.r_[white(v), v[2] / bs])
    g = least_squares(res, w.x, method="lm", x_scale=S, xtol=1e-12, ftol=1e-12)
    return FL.params(H, g.x[:5])


def one(job):
    res = np.full((2, len(ROWS) + 1, 5), np.nan)
    for c in (0, 1):
        if c not in job["off"] or len(job["off"][c]["stubs"]) < 3:
            continue
        S = job["off"][c]["stubs"]
        try:
            H, C, Rr, si, isps = K.assemble(S, FA.T, lorentz=True, bend=False)
            o = np.argsort([np.linalg.norm(s["Pin"]) for s in S])
            det = np.array([S[k]["detId"] for k in o])[si]
            bzr = np.array([FA.BTAB.get(int(d), (FA.B0, 0.0)) for d in det])
            bs = FL.BS if c == 0 else None
            res[c, 0] = wfit_f(H, C, bs, bzr[:, 0], bzr[:, 1], False)
            res[c, 1] = wfit_f(H, C, bs, bzr[:, 0], bzr[:, 1], True)
            res[c, 2] = K.wfit(H, C, bs)[0]  # check only
        except (ValueError, np.linalg.LinAlgError, FloatingPointError, KeyError):
            pass
    return res


def main(name):
    FA.BTAB = FA.field_table()
    if name == "pu":
        sys.path.insert(0, str(HERE.parent / "boxfast"))
        import run_bf as RB
        jobs = RB.jobs_for("pu", None)
    else:
        jobs = pickle.load(open(FA.G17 / f"jobs_{name}.pkl", "rb"))
    lim = int(os.environ.get("FA_LIMIT", 0)) or None
    jobs = jobs[:lim]
    with Pool(int(os.environ.get("RI_PROCS", 24))) as p:
        res = np.array(p.map(one, jobs, chunksize=8))
    d = np.abs(res[:, :, 0] - res[:, :, 2])
    print(name, "W base vs common.wfit: median / 99.9th percentile / max |difference| per parameter",
          np.nanmedian(d.reshape(-1, 5), 0), np.nanpercentile(d.reshape(-1, 5), 99.9, 0), np.nanmax(d.reshape(-1, 5), 0), flush=True)
    res = res[:, :, :2]
    meta = {k: np.array([j[k] for j in jobs]) for k in ("evt", "tp", "q", "pt", "eta", "phi", "d0h", "z0h")}
    if name == "pu":
        h = len(jobs) // 2
        for part, sl in (("A", slice(0, h)), ("B", slice(h, None))):
            np.savez_compressed(HERE / f"fa2pu_{part}.npz", res=res[sl], rows=np.array(ROWS), **{k: v[sl] for k, v in meta.items()})
    else:
        np.savez_compressed(HERE / f"fa2_{name}{'_test' if lim else ''}.npz", res=res, rows=np.array(ROWS), **meta)
    print(name, "done", flush=True)


if __name__ == "__main__":
    for n in sys.argv[1].split(","):
        main(n)
