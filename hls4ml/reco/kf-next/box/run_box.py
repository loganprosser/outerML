"""box runs. Usage (cluster, run.sh):  run_box.py MODE SPECSET [limit]
MODE: test (gun17 jobs A+B, official muons; both collections) | hold (training holdout subset, beam coll 0) | trainb (training subsample for the beam LUT) | trainf (free-mode training subsample, w samples)
Output out/box_{MODE}_{SPECSET}[_test].npz: res [N, 1+nspec, 5], coll = 0 (beam) for test/hold/trainb, 1 (free) for trainf; test saves both: res0, res1."""
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import common as K
import fitlib as FL
import lin as L
import boxlib as B

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
O = Path("/nfs/cms/tracktrigger/logan/claude_autorun/outerML")
G17 = O / "hls4ml/reco/l1-vs-offline/gun17/fits"
NN = O / "hls4ml/kalman/kf-nn/data"
T = pickle.load(open(O / "hls4ml/reco/kf-holistic/modtab.pkl", "rb"))

E = lambda **k: dict(k)
SPECSETS = {
    "tune": [E(w=w, eps=e) for w in (0.95, 1.0, 1.05, 1.1) for e in (0.0, 0.1, 0.2, 0.3)],
    "fin": [E(w=1.0, eps=0.1), E(w=1.0, eps=0.0)],
    "ns": [E(w=1.0, eps=0.1, n=n) for n in (16, 32, 64, 128, 256, 1000, 4000)],
    "t2": [E(w=1.0, eps=0.0), E(w=1.0, eps=0.1), E(w=1.0, eps=0.3), E(w=0.9, eps=0.0), E(w=1.1, eps=0.0), E(w=0.9, eps=0.1)],
}


def seed_pt(H):
    p = L.seed(H)
    return 0.3 * 3.8 / (100 * abs(p[0]))


def one(a):
    job, colls, specs = a
    out = {}
    for c in colls:
        res = np.full((1 + len(specs), 5), np.nan)
        if c in job["off"]:
            S = job["off"][c]["stubs"]
            if len(S) >= 3 and all(s["detId"] in T for s in S):
                try:
                    H, C, Rr, si, isps = K.assemble(S, T, lorentz=True, bend=True, bend_w=1.0, bend_quant=True, rd=1.0)
                    res = B.fit_all(H, C, Rr, FL.BS if c == 0 else None, specs)[0]
                except (ValueError, np.linalg.LinAlgError, FloatingPointError, KeyError):
                    pass
        out[c] = res
    return out


def jobs_for(mode, limit):
    if mode == "test":
        jobs = []
        for n in "AB":
            for j in pickle.load(open(G17 / f"jobs_{n}.pkl", "rb")):
                jobs.append(dict(evt=j["evt"] + (10_000_000 if n == "B" else 0), tp=j["tp"], q=j["q"], pt=j["pt"], eta=j["eta"], phi=j["phi"], d0h=j["d0h"], z0h=j["z0h"], off=j["off"]))
        return jobs[:limit]
    import run_feat as RF
    files, c = ([NN / "trA.npz", NN / "trB.npz"], 0) if mode in ("hold", "trainb") else ([NN / "wA.npz", NN / "wB.npz"], 1)
    jobs = RF.jobs_prep([str(f) for f in files], [c], True)
    jobs = [j for j in jobs if c in j["off"]]
    ho = np.array([(j["evt"] // 7) % 10 == 0 for j in jobs])
    keep = np.flatnonzero(ho if mode == "hold" else ~ho)
    rng = np.random.default_rng(1)
    keep = np.sort(rng.permutation(keep)[:limit]) if limit else keep
    return [jobs[i] for i in keep]


def main():
    mode, ss = sys.argv[1], sys.argv[2]
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else None
    specs = SPECSETS[ss]
    colls = (0, 1) if mode == "test" else ((1,) if mode == "trainf" else (0,))
    jobs = jobs_for(mode, limit)
    print(mode, len(jobs), "jobs", flush=True)
    with Pool(min(int(os.environ.get("RI_PROCS", 12)), 16)) as p:
        out = p.map(one, [(j, colls, specs) for j in jobs], chunksize=8)
    d = {f"res{c}": np.array([o[c] for o in out]) for c in colls}
    meta = {k: np.array([j[k] for j in jobs]) for k in ("evt", "tp", "q", "pt", "eta", "phi", "d0h", "z0h")}
    np.savez_compressed(OUT / f"box_{mode}_{ss}{'_n' + str(limit) if limit else ''}.npz", specs=np.array([str(s) for s in specs]), **d, **meta)
    for c in colls:
        print("coll", c, "NaN fraction per row:", np.isnan(d[f"res{c}"][:, :, 0]).mean(0).round(4), flush=True)


if __name__ == "__main__":
    main()
