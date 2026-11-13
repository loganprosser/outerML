"""gun17 fits of the five hit sets (1)-(5), free d0 and beam line d0 = 0 +- 10 um, with reco-improve's fitlib (R2 chosen recipe).
 (1) offline rechits, both sensors, cluster chosen by W chi2   (2) same, lower sensor only
 (3) official track's stubs: stub inner-cluster position + the matched offline rechit's covariance (no Lorentz correction)
 (4) as (3) with the matched offline rechit's (Lorentz-corrected) position
 (5) (4) + upper sensor as the bend pseudo-hit (bendFE, bendOffset; stubs_lib's construction with L1_SNAP=1: displacement on the half-strip grid)
 Each: free = robust W fit (drop one hit if chi2 falls by > CUT); beam = W fit with the beam-line measurement on the hits kept by the free fit.
Output fits_{A,B}.npz: res [N, 2 official coll (prompt, extended), 5 variants, 2 modes, 5 params (FastFit conventions c, eta, phi, d0, z0)] etc.
Run (cluster, from outerML, PYTHONPATH as reco-improve/run.sh + ../hls4ml/reco/l1-vs-offline/emulate):  python .../gun17/fits/fit.py A B [limit]
Official-stub variants (3)-(5) are fitted per official collection (coll 0 prompt track's stubs, coll 1 extended track's stubs)."""
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

os.environ["L1_SNAP"] = "1"
import fitlib as FL
import stubs_lib as SL

HERE = Path(__file__).resolve().parent
NV = ("rechits both", "rechits lower", "stubs raw", "stubs corrected", "stubs corrected + bend")


def run(H, C):
    """-> [2 modes, 5] params or NaN: free, beam"""
    out = np.full((2, 5), np.nan)
    if len(H) < 3:
        return out
    o = np.argsort(np.linalg.norm(H, axis=1))
    H, C = H[o], C[o]
    try:
        w = FL.wfit(H, C)
        r = FL.robust(H, C, out=w)
        out[0] = r[0]
        keep = np.arange(len(H)) != r[4]
        out[1] = FL.wfit(H[keep], C[keep], FL.BS)[0]
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        pass
    return out


def select(job, cut=25.0):
    """truth-assisted choice of the muon's own clusters (the analogue of the simhit link in reco-improve/extract.py): the TP's helix (production vertex,
    pT, eta, phi, charge; B = 3.8 T) is sampled; a rechit with tpIdx == muon is kept if its Mahalanobis distance to the nearest helix point, with the
    hit's covariance + (0.1 + 0.5 / pT [GeV] cm)^2 of multiple-scattering allowance, is < sqrt(cut). This removes delta-ray/shower clusters that carry the
    muon's tpIdx (merged truth); positions are never taken from the truth."""
    h = job["hits"]
    pt, q = job["pt"], job["q"]
    k = -q * 0.3 * 3.8 / (100.0 * pt)  # dphi / ds_T [1/cm]
    s = np.arange(0.0, 140.0, 0.1)
    phi = job["phi"] + k * s
    x = job["vx"] + (np.sin(phi) - np.sin(job["phi"])) / k
    y = job["vy"] - (np.cos(phi) - np.cos(job["phi"])) / k
    z = job["vz"] + s * np.sinh(job["eta"])
    T = np.stack([x, y, z], 1)
    keep = np.zeros(len(h["P"]), bool)
    sl = (0.1 + 0.5 / pt) ** 2
    for i, (P, C) in enumerate(zip(h["P"], h["C"])):
        j = np.argmin(((T - P) ** 2).sum(1))
        r = P - T[j]
        keep[i] = r @ np.linalg.solve(C + sl * np.eye(3), r) < cut
    return {k_: v[keep] for k_, v in h.items()}


def module_options(h, lower_only):
    """entries (stack, sensor) -> candidate arrays; chosen by the lowest W chi2 (fitlib.choose)"""
    P, C = [], []
    for stk in np.unique(h["stack"]):
        for lo in ((True,) if lower_only else (True, False)):
            m = (h["stack"] == stk) & (h["lower"] == lo)
            if m.any():
                P.append(h["P"][m]), C.append(h["C"][m])
    sel = FL.choose(P, C)
    return FL.ordered(P, C, sel)


def pseudo(s):
    """pseudo-hit of the upper sensor from the stub: lower (corrected) position + sensor separation along n + official displacement along u
    (bendFE + bendOffset strips of the stub's pitch, sign from the module's local x axis) + along the strip the line through the origin"""
    P, Cl = s["Prh"], s["Crh"]
    n, u, v = SL.axes(Cl)
    sep = (s["Qout"] - s["Pin"]) @ n  # module geometry (plane separation); signed with n
    # orientation of local x relative to u: from this stub's own out cluster (|dg.u| = |dlx| exactly); 0 displacement -> sign irrelevant (+1)
    eps = np.sign(((s["Qout"] - s["Pin"]) @ u) * s["dlx"]) if abs(s["dlx"]) > 1e-6 else 1.0
    dhat = (s["bendFE"] + s["bendOff"]) * s["pitch"]
    pos = P + sep * n + eps * dhat * u + ((P @ v) * sep / (P @ n)) * v
    q = s["pitch"] / 2
    C = s.get("Cup", Cl) + q * q / 12 * np.outer(u, u) + 100.0 * np.outer(v, v)
    return pos, C


def one(job):
    res = np.full((2, 5, 2, 5), np.nan)
    nh = np.zeros((2, 5), int)
    nsel = np.zeros(1, int)
    h = select(job)
    nsel[0] = len(h["P"])
    for v, lower_only in ((0, False), (1, True)):
        try:
            H, C = module_options(h, lower_only)
        except (ValueError, np.linalg.LinAlgError):
            continue
        r = run(H, C)
        res[:, v] = r  # same for both collections: the hit set does not depend on the official track
        nh[:, v] = len(H)
    for c in (0, 1):
        if c not in job["off"]:
            continue
        S = job["off"][c]["stubs"]
        if len(S) < 3:
            continue
        sets = {2: ([s["Pin"] for s in S], [s["Crh"] for s in S]), 3: ([s["Prh"] for s in S], [s["Crh"] for s in S])}
        Hp, Cp = list(sets[3][0]), list(sets[3][1])
        for s in S:
            p, cv = pseudo(s)
            Hp.append(p), Cp.append(cv)
        sets[4] = (Hp, Cp)
        for v, (H, C) in sets.items():
            res[c, v] = run(np.array(H), np.array(C))
            nh[c, v] = len(H)
    return res, nh, nsel


def main(name, limit=None):
    jobs = pickle.load(open(HERE / f"jobs_{name}.pkl", "rb"))[:limit]
    with Pool(int(os.environ.get("RI_PROCS", 8))) as p:
        out = p.map(one, jobs, chunksize=32)
    res, nh, nsel = (np.array([o[i] for o in out]) for i in range(3))
    meta = {k: np.array([j[k] for j in jobs]) for k in ("evt", "tp", "q", "pt", "eta", "phi", "d0h", "z0h")}
    off = {}
    for c in (0, 1):
        for k in ("pt", "eta", "phi", "z0", "d0", "chi2red", "nstub", "nstub_found"):
            off[f"off{c}_{k}"] = np.array([j["off"][c][k] if c in j["off"] else np.nan for j in jobs])
    np.savez_compressed(HERE / f"fits_{name}{'_test' if limit else ''}.npz", res=res, nh=nh, nsel=nsel, nall=np.array([len(j['hits']['P']) for j in jobs]), **meta, **off)
    print(name, len(jobs), "fits done; NaN fractions per variant (free):", np.isnan(res[:, 0, :, 0, 0]).mean(0).round(3), np.isnan(res[:, 1, :, 0, 0]).mean(0).round(3), flush=True)


if __name__ == "__main__":
    for n in (sys.argv[1:-1] if sys.argv[-1].isdigit() else sys.argv[1:]):
        main(n, int(sys.argv[-1]) if sys.argv[-1].isdigit() else None)
