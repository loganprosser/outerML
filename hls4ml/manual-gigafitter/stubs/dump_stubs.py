"""manual-gigafitter/stubs: the official final stub list of every muon as the gigafitter's arrays (as ../dump.py), raw and Lorentz-shifted hits.
Hit = lower-sensor stub position (kf-holistic common.assemble, bend=False: no bend pseudo-hit) with the geometric stub covariance of kf-holistic (pitch/sqrt12 across the strip,
length/sqrt12 along, rotated by the module axes; the +EPS = (5 um)^2 floor on the normal is added by ../dump.axes as in the reco-hit dump).
  hr [n,3] raw stub position (what L1 sees), hl [n,3] with kf-holistic's per-module Lorentz shift (0 DSP), U [n,3,3] / lam [n,3] error ellipse axes and variances (../dump.axes), radl [n],
  truth as kf-nn run_feat jobs (evt, tp, q, pt, eta, phi, d0h, z0h, samp), nst = number of stubs.  Hits sorted along the track (|Pin|), padded to the largest n of the set; fit/loader pad further.
  dump_stubs.py OUT.npz gun17 COLL [limit=N] | dump_stubs.py OUT.npz prep COLL F1.npz,F2.npz [genuine=0|1] [limit=N]      (run.sh; RI_PROCS processes)
The track selection is feat.featurize's first test (>= 3 stubs, all modules in the module table); tracks the Kalman fits fail on stay here (they drop out of the common set in evaluate_stubs.py)."""
import importlib.util
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import feat as F  # kf-nn
import run_feat as RF

K, T = F.K, F.T
MG = Path(__file__).resolve().parents[1]
_s = importlib.util.spec_from_file_location("mg_dump", MG / "dump.py")
MGD = importlib.util.module_from_spec(_s)
_s.loader.exec_module(MGD)  # axes()


def track(a):
    j, c = a
    off = j["off"].get(c)
    if off is None:
        return None
    S0 = off["stubs"]
    if len(S0) < 3 or any(s["detId"] not in T for s in S0):
        return None
    try:
        Hr, C, R, si, ps_ = K.assemble(S0, T, lorentz=False, bend=False)
        Hl = K.assemble(S0, T, lorentz=True, bend=False)[0]
        U, lam = MGD.axes(Hr, C)
    except (ValueError, np.linalg.LinAlgError, FloatingPointError, KeyError, IndexError):
        return None
    return dict(hr=Hr, hl=Hl, U=U, lam=lam, radl=R)


def main():
    a = sys.argv[1:]
    kw = dict(x.split("=") for x in a if "=" in x)
    pos = [x for x in a if "=" not in x]
    out, src, coll = pos[0], pos[1], int(pos[2])
    jobs = RF.jobs_gun17() if src == "gun17" else RF.jobs_prep(pos[3].split(","), [coll], kw.get("genuine", "1") == "1")
    jobs = [j for j in jobs if coll in j["off"]][: int(kw["limit"]) if "limit" in kw else None]
    with Pool(int(os.environ.get("RI_PROCS", 40))) as p:
        res = p.map(track, [(j, coll) for j in jobs], chunksize=64)
    ok = np.array([r is not None for r in res])
    keep = [r for r in res if r is not None]
    jk = [j for j, r in zip(jobs, res) if r is not None]
    ns = max(len(r["hr"]) for r in keep)
    D = dict(hr=np.zeros((len(keep), ns, 3)), hl=np.zeros((len(keep), ns, 3)), U=np.tile(np.eye(3), (len(keep), ns, 1, 1)), lam=np.ones((len(keep), ns, 3)), radl=np.zeros((len(keep), ns)),
             mk=np.zeros((len(keep), ns)))
    for i, r in enumerate(keep):
        n = len(r["hr"])
        for k in ("hr", "hl", "U", "lam", "radl"):
            D[k][i, :n] = r[k]
        D["mk"][i, :n] = 1
    for k in ("evt", "tp", "q", "pt", "eta", "phi", "d0h", "z0h", "samp"):
        D[k] = np.array([j[k] for j in jk])
    D["nst"] = D["mk"].sum(1).astype(int)
    D["n_tracks"] = len(jobs)
    print(src, coll, "tracks", len(jobs), "dumped", int(ok.sum()), "max stubs", ns, "mean stubs", float(D["nst"].mean()), flush=True)
    np.savez(out, **D)


if __name__ == "__main__":
    main()
