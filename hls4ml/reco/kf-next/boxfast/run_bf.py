"""boxfast runs. Usage (cluster, run.sh):  run_bf.py MODE SPECSET [limit]
MODE: test (gun17 jobs A+B, both collections) | hold (training holdout, beam coll 0) | trainb (training non-holdout, beam) | trainf (non-holdout free, w samples) | diag (non-holdout beam: per-hit p, c for the cavity table)
Output out/bf_{MODE}_{SPECSET}[_n{limit}].npz: res0 / res1 [N, 1 + sum(nit), 5] (row 0 Gaussian final), meta."""
import json
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import common as K
import fitlib as FL
import lin as L
import bflib as B

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
O = Path("/nfs/cms/tracktrigger/logan/claude_autorun/outerML")
G17 = O / "hls4ml/reco/l1-vs-offline/gun17/fits"
NN = O / "hls4ml/kalman/kf-nn/data"
T = pickle.load(open(O / "hls4ml/reco/kf-holistic/modtab.pkl", "rb"))
E = lambda **k: dict(k)
V = lambda sel="both", mode="ep", cav="exact", lut=None, nit=3, **k: dict(sel=sel, mode=mode, cav=cav, lut=lut, nit=nit, **k)
SPECSETS = {
    "tune2": [V(cav="tab"), V(cav="tab", sel="ps"), V(cav="tab", lut=(0.25, 0.25)), V(cav="tab", lut=(0.5, 0.5)), V(cav="tab", mode="naive"), V(w=0.9), V(w=1.1), V(cav="tab", w=0.9), V(cav="tab", w=1.1)],
    "fin": [V(cav="tab"), V(cav="tab", lut=(0.25, 0.25)), V(cav="tab", lut=(0.5, 0.5)), V(cav="tab", sel="ps"), V(cav="tab", sel="2s"), V(cav="exact"), V(cav="tab", mode="naive"), V(mode="naive", cav="full")],
    "tune1": [V(), V(sel="ps"), V(sel="2s"), V(mode="naive"), V(mode="naive", cav="full"), V(cav="tab"), V(lut=(0.25, 0.25)), V(cav="tab", lut=(0.25, 0.25))],
}
TABC = {0: {}, 1: {}}
P_PU = O / "hls4ml/reco/kf-pileup/data"


def cls_of(S, o):
    return np.array([("B" if T[S[k]["detId"]]["barrel"] else "E") + str(int(T[S[k]["detId"]]["layer"])) + ("P" if T[S[k]["detId"]]["ps"] else "S") for k in o])


def one(a):
    job, colls, specs, diag = a
    out, dg = {}, []
    for c in colls:
        res = np.full((1 + sum(v["nit"] for v in specs), 5), np.nan)
        if c in job["off"]:
            S = job["off"][c]["stubs"]
            if len(S) >= 3 and all(s["detId"] in T for s in S):
                try:
                    H, C, Rr, si, isp = K.assemble(S, T, lorentz=True, bend=True, bend_w=1.0, bend_quant=True, rd=1.0)
                    o = np.argsort([np.linalg.norm(s["Pin"]) for s in S])
                    cl = cls_of(S, o)[si]
                    res = B.fit_all(H, C, Rr, FL.BS if c == 0 else None, cl, specs, TABC[c], diag=dg if diag else None)[0]
                except (ValueError, np.linalg.LinAlgError, FloatingPointError, KeyError):
                    pass
        out[c] = res
    return out, dg


def jobs_for(mode, limit):
    if mode == "test":
        jobs = []
        for n in "AB":
            for j in pickle.load(open(G17 / f"jobs_{n}.pkl", "rb")):
                jobs.append(dict(evt=j["evt"] + (10_000_000 if n == "B" else 0), tp=j["tp"], q=j["q"], pt=j["pt"], eta=j["eta"], phi=j["phi"], d0h=j["d0h"], z0h=j["z0h"], off=j["off"]))
        return jobs[:limit]
    import run_feat as RF
    if mode == "pu":  # PU200 muons as the harness dump (loosely genuine), both collections, event numbers as jobs_prep
        jobs = RF.jobs_prep([str(P_PU / "puA.npz"), str(P_PU / "puB.npz")], [0, 1], False)
        return jobs[:limit]
    files, c = ([NN / "trA.npz", NN / "trB.npz"], 0) if mode in ("hold", "trainb", "diag") else ([NN / "wA.npz", NN / "wB.npz"], 1)
    jobs = RF.jobs_prep([str(f) for f in files], [c], True)
    jobs = [j for j in jobs if c in j["off"]]
    ho = np.array([(j["evt"] // 7) % 10 == 0 for j in jobs])
    keep = np.flatnonzero(ho if mode == "hold" else ~ho)
    rng = np.random.default_rng(1)
    keep = np.sort(rng.permutation(keep)[:limit]) if limit else keep
    return [jobs[i] for i in keep]


def main():
    global TABC
    mode, ss = sys.argv[1], sys.argv[2]
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else None
    specs = SPECSETS[ss] if ss in SPECSETS else json.load(open(HERE / f"specs_{ss}.json"))
    for v in specs:
        if v.get("lut"):
            v["lut"] = tuple(v["lut"])
    for c in (0, 1):
        if (HERE / f"cavtab_{c}.json").exists():
            TABC[c] = json.load(open(HERE / f"cavtab_{c}.json"))
    colls = (0, 1) if mode in ("test", "pu") else ((1,) if mode in ("trainf", "diagf") else (0,))
    jobs = jobs_for(mode, limit)
    print(mode, len(jobs), "jobs", len(specs), "variants", flush=True)
    with Pool(min(int(os.environ.get("RI_PROCS", 12)), 16)) as p:
        out = p.map(one, [(j, colls, specs, mode.startswith("diag")) for j in jobs], chunksize=8)
    if mode.startswith("diag"):
        pickle.dump([d for o in out for d in o[1]], open(OUT / f"bf_{mode}_n{limit}.pkl", "wb"))
        return
    d = {f"res{c}": np.array([o[0][c] for o in out]) for c in colls}
    meta = {k: np.array([j[k] for j in jobs]) for k in ("evt", "tp", "q", "pt", "eta", "phi", "d0h", "z0h")}
    np.savez_compressed(OUT / f"bf_{mode}_{ss}{'_n' + str(limit) if limit else ''}.npz", specs=np.array([json.dumps(s) for s in specs]), **d, **meta)
    for c in colls:
        print("coll", c, "NaN fraction per row:", np.isnan(d[f"res{c}"][:, :, 0]).mean(0).round(4), flush=True)


if __name__ == "__main__":
    main()
