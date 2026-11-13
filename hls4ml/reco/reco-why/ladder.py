"""Track-level ladder on the 12,126 muon test tracks (test_disp for d0, phi, pT, eta; test_prompt for z0), the same robust weighted fit
(reco-improve fitlib: wfit + one-hit removal, 'R2') at every step, only the hit positions change. Weights: the stated ph2 covariance of the
first linked cluster of each (sensor, slot) in every step.
  A0 : exact simhits at every lower slot with a simhit, INCLUDING the lower slots whose simhit made no cluster (covariance: nearest same-slot
       cluster of the muon sample in (r, z), rotated to the hit's phi); upper sensors only where a cluster exists (missing upper simhits were not extracted)
  A  : exact simhits at the slots that have a first cluster (multiple scattering is the only noise)
  B  : A + Gaussian noise with the stated covariance (ideal Gaussian detector)
  C1 : A with the precise coordinate snapped to the half-strip grid (nodes every pitch/2, lattice phase taken from the reco cluster of that sensor),
       along-strip coordinate snapped to the macro-pixel / strip-segment grid (PS 1.467 mm, 2S 5.025 cm: the strip centre), normal coordinate exact
  C2 : as C1 with the precise grid at the full pitch (single-strip clusters only)
  DL, EL : first / chi2-chosen cluster, lower sensor only (D, E with both sensors are reco-improve's 'R2 first' / 'R2 chosen')
  DC : R2 first recomputed here on the first 300 rows, to check against fits_test_*.npz
Run on lnx4555 from outerML (as reco-improve/run.sh), RW_PROCS workers:  ../venv/bin/python hls4ml/reco/reco-why/ladder.py
"""
import os, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

import run_fits as RF
import fitlib as FL
import fits as FT

HERE = Path(__file__).resolve().parent
VAR = ("A0", "A", "B", "C1", "C2", "DL", "EL", "DC")
H = dict(np.load(RF.HERE / "hits_mu.npz"))
_ok = ~np.isnan(H["cand"][:, 0, :, 0, 0])
DON = []  # per slot: tree on (r, z), cov6, phi of the first lower clusters
for k in range(6):
    m = _ok[:, k]
    c = H["cand"][m, 0, k, 0]
    DON.append((cKDTree(np.c_[np.hypot(c[:, 0], c[:, 1]), c[:, 2]]), H["cov"][m, 0, k, 0], np.arctan2(c[:, 1], c[:, 0])))


def donor_cov(k, s):
    tree, cov, phi = DON[k]
    _, j = tree.query([np.hypot(s[0], s[1]), s[2]])
    a = np.arctan2(s[1], s[0]) - phi[j]
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    C = R @ FT.cov3(cov[j]) @ R.T
    return np.array([C[0, 0], C[0, 1], C[1, 1], C[2, 2], C[1, 2], C[0, 2]])


def snap(c0, C, s, step_u):
    lam, U = np.linalg.eigh(C)
    n, u, w = U[:, 0], U[:, 1], U[:, 2]
    p, L = np.sqrt(12 * max(lam[1], 1e-12)), np.sqrt(12 * max(lam[2], 1e-12))
    d = s - c0
    au, aw, an = d @ u, d @ w, d @ n
    st = p * step_u
    return c0 + st * np.round(au / st) * u + L * np.round(aw / L) * w + an * n


def variant_job(job, kind, rng):
    cand, cov, sim, merged, truth, delta, mirror = job
    cand, cov = cand.copy(), cov.copy()
    for s in range(2):
        for k in range(6):
            sp, c0 = sim[s, k], cand[s, k, 0]
            if np.isnan(c0[0]):
                if kind == "A0" and s == 0 and not np.isnan(sp[0]):
                    cand[s, k, 0], cov[s, k, 0] = sp, donor_cov(k, sp)
                continue
            if np.isnan(sp[0]):
                continue
            C = FT.cov3(cov[s, k, 0])
            if kind in ("A", "A0"):
                cand[s, k, 0] = sp
            elif kind == "B":
                lam, U = np.linalg.eigh(C)
                cand[s, k, 0] = sp + U @ (np.sqrt(np.maximum(lam, 0)) * rng.normal(size=3))
            elif kind in ("C1", "C2"):
                cand[s, k, 0] = snap(c0.astype(np.float64), C, sp.astype(np.float64), 0.5 if kind == "C1" else 1.0)
    return cand, cov, sim, merged, truth, delta, mirror


def r2(P, Cv, sel, idx, ff):
    H_, C_ = FL.ordered([P[i] for i in idx], [Cv[i] for i in idx], [sel[i] for i in idx])
    try:
        return FT.offsets(FL.robust(H_, C_)[0], ff)
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        return np.full(5, np.nan)


def one(arg):
    row, job = arg
    out = np.full((len(VAR), 5), np.nan)
    ff = RF.prepare(job)[-1]
    rng = np.random.default_rng(1000 + row)
    for v, kind in enumerate(VAR[:5]):
        P, Cv, S, M, _, low, _ = RF.prepare(variant_job(job, kind, rng))
        out[v] = r2(P, Cv, [0] * len(P), range(len(P)), ff)
    P, Cv, S, M, _, low, _ = RF.prepare(job)
    out[5] = r2(P, Cv, [0] * len(P), low, ff)
    sub = [P[i] for i in low]
    sel = FL.choose(sub, [Cv[i] for i in low])
    out[6] = r2(sub, [Cv[i] for i in low], sel, range(len(low)), ff)
    if row < 300:
        out[7] = r2(P, Cv, [0] * len(P), range(len(P)), ff)
    return out


if __name__ == "__main__":
    jobs = RF.mu_jobs(("test_prompt", "test_disp"))
    n = int(os.environ.get("RW_N", 0)) or None
    res = {}
    for name, (jb, sel, _) in jobs.items():
        jb = jb[:n]
        with Pool(int(os.environ.get("RW_PROCS", 16))) as pool:
            o = np.array(pool.map(one, list(enumerate(jb)), chunksize=8))
        res[name] = o
        print(name, len(o), "failed:", {v: int(np.isnan(o[:, i, 0]).sum()) for i, v in enumerate(VAR[:7])}, flush=True)
    np.savez_compressed(HERE / ("ladder_test.npz" if n else "ladder.npz"), variants=VAR, **res)
