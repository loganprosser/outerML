"""kf-nn: fit products (feat.featurize) for every signal muon of one sample -> OUT.npz  (keys: meta evt, tp, q, pt, eta, phi, d0h, z0h, samp; per collection c: c{c}_{key}, c{c}_ok).
  run_feat.py gun17 OUT.npz [colls=0,1] [limit=N]                        gun17 jobs_{A,B}.pkl (genuine track per collection, as kf-holistic); samp 0 = A, 1 = B
  run_feat.py prep OUT.npz PREP1.npz[,PREP2.npz] [colls=0,1] [genuine=1] [limit=N]   prep_pu.py dumps: best-chi2 (loosely) genuine track of every signal muon (|pdg| 13, event 0, bx 0) per collection
Run through run.sh (env RI_PROCS)."""
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import feat as F

G17 = Path("/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/l1-vs-offline/gun17/fits")
key = lambda evt, idx: evt.astype(np.int64) * (1 << 24) + idx.astype(np.int64)


def jobs_gun17():
    out, samp = [], []
    for si, n in enumerate("AB"):
        for j in pickle.load(open(G17 / f"jobs_{n}.pkl", "rb")):
            out.append(dict(evt=j["evt"] + 10_000_000 * si, tp=j["tp"], q=j["q"], pt=j["pt"], eta=j["eta"], phi=j["phi"], d0h=j["d0h"], z0h=j["z0h"], samp=si,
                            off={c: {k: o[k] for k in ("stubs", "pt", "eta", "phi", "z0", "d0", "chi2red", "nstub")} for c, o in j["off"].items()}))
    return out


def best_track(P, c, genuine_only):
    ok = (P["tr_coll"] == c) & (P["tr_tpIdx"] >= 0) & ((P["tr_genuine"] == 1) if genuine_only else (P["tr_looselyGenuine"] == 1))
    ix = np.flatnonzero(ok)
    k = key(P["tr_evt"][ix], P["tr_tpIdx"][ix])
    o = np.lexsort((P["tr_chi2red"][ix], k))
    ix, k = ix[o], k[o]
    first = np.r_[True, k[1:] != k[:-1]]
    return dict(zip(k[first], ix[first]))


def jobs_prep(files, colls, genuine_only):
    out = []
    for fi, f in enumerate(files):
        P = np.load(f)
        P = {k: P[k] for k in P.files}
        ti = np.flatnonzero((P["tp_event"] == 0) & (P["tp_bx"] == 0) & (np.abs(P["tp_pdgId"]) == 13))
        tk = key(P["tp_evt"][ti], P["tp_idx"][ti])
        bts = {c: best_track(P, c, genuine_only) for c in colls}
        off = P["st_off"]
        for i, k in zip(ti, tk):
            o = {}
            for c in colls:
                t = bts[c].get(k)
                if t is None:
                    continue
                s = slice(off[t], off[t + 1])
                stubs = [dict(Pin=P["st_pin"][s][m], detId=int(P["st_detId"][s][m]), bendFE=float(P["st_bendFE"][s][m]), bendOff=float(P["st_bendOff"][s][m])) for m in range(off[t + 1] - off[t])]
                o[c] = dict(stubs=stubs, pt=float(P["tr_pt"][t]), eta=float(P["tr_eta"][t]), phi=float(P["tr_phi"][t]), z0=float(P["tr_z0"][t]), d0=float(P["tr_d0"][t]),
                            chi2red=float(P["tr_chi2red"][t]), nstub=int(P["tr_ns"][t]))
            if o:
                out.append(dict(evt=int(P["tp_evt"][i]) + 1_000_000 * fi, tp=int(P["tp_idx"][i]), q=int(P["tp_charge"][i]), pt=float(P["tp_pt"][i]), eta=float(P["tp_eta"][i]), phi=float(P["tp_phi"][i]),
                                d0h=float(P["tp_d0_helix"][i]), z0h=float(P["tp_z0_helix"][i]), samp=fi, off=o))
    return out


def one(a):
    j, colls = a
    return [F.featurize(j["off"][c], c == 0) if c in j["off"] else None for c in colls]


def main():
    a = sys.argv[1:]
    kw = dict(x.split("=") for x in a if "=" in x)
    pos = [x for x in a if "=" not in x]
    colls = [int(c) for c in kw.get("colls", "0,1").split(",")]
    lim = int(kw["limit"]) if "limit" in kw else None
    if pos[0] == "gun17":
        jobs, out = jobs_gun17(), pos[1]
    else:
        jobs, out = jobs_prep(pos[2].split(","), colls, kw.get("genuine", "1") == "1"), pos[1]
    jobs = jobs[:lim]
    print(len(jobs), "muons", flush=True)
    with Pool(int(os.environ.get("RI_PROCS", 24))) as p:
        res = p.map(one, [(j, colls) for j in jobs], chunksize=64)
    D = {k: np.array([j[k] for j in jobs]) for k in ("evt", "tp", "q", "pt", "eta", "phi", "d0h", "z0h", "samp")}
    for ci, c in enumerate(colls):
        S = F.stack([r[ci] for r in res])
        for k, v in S.items():
            D[f"c{c}_{k}"] = v
        print("coll", c, "tracks", sum(c in j["off"] for j in jobs), "featurized", int(S["ok"].sum()), flush=True)
    np.savez_compressed(out, **D)


if __name__ == "__main__":
    main()
