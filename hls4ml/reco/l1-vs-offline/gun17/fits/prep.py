"""gun17: per-muon jobs from the dump trees (A, B): offline rechits of the muon, the official prompt/extended track of the muon with its stubs
(stub inner cluster, matched offline rechit, module axes, bend) -> jobs_{A,B}.pkl.  Run: python prep.py   (cluster, venv python; no CMSSW needed)"""
import pickle
import sys
from pathlib import Path

import numpy as np
import uproot
import awkward as ak

G = Path("/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/l1-vs-offline/gun17")
HERE = Path(__file__).resolve().parent


def cov3(r, j):
    return np.array([[r["gxx"][j], r["gxy"][j], r["gzx"][j]], [r["gxy"][j], r["gyy"][j], r["gyz"][j]], [r["gzx"][j], r["gyz"][j], r["gzz"][j]]], float)


def rng(evt, e):
    return np.searchsorted(evt, e, "left"), np.searchsorted(evt, e, "right")


def nearest(r, rows, pos):
    d = np.linalg.norm(np.stack([r["gx"][rows], r["gy"][rows], r["gz"][rows]], 1) - pos, axis=1)
    return rows[int(np.argmin(d))], float(d.min())


def main(name):
    f = uproot.open(G / "dump" / f"{name}_dump.root")
    st, rh, tp = (f[k].arrays(library="np") for k in ("stubs", "rechits", "tps"))
    tr = f["tracks"].arrays(library="ak")
    trn = {k: ak.to_numpy(tr[k]) for k in ("evt", "coll", "idx", "genuine", "tpIdx", "pt", "eta", "phi", "z0", "d0", "chi2red", "nstub")}
    keys = tr["stubKeys"]
    srt = lambda d: (lambda o: {k: v[o] for k, v in d.items()})(np.argsort(d["evt"], kind="stable"))
    st, rh, tp = srt(st), srt(rh), srt(tp)
    o = np.argsort(trn["evt"], kind="stable")
    trn, keys = {k: v[o] for k, v in trn.items()}, keys[o]
    for t in (st["evt"], rh["evt"], tp["evt"], trn["evt"]):
        assert np.all(np.diff(t) >= 0)
    # module-orientation table: local x vs the canonical measuring axis, from stubs with a nonzero local displacement (exact: |dg.u| = |dl|)
    jobs, nofit = [], 0
    sk = {}
    for e in np.unique(tp["evt"]):
        a, b = rng(st["evt"], e)
        sk[e] = a
    for e in np.unique(tp["evt"]):
        ta, tb = rng(tp["evt"], e)
        ra, rb = rng(rh["evt"], e)
        sa, sb = rng(st["evt"], e)
        xa, xb = rng(trn["evt"], e)
        rows_e = np.arange(ra, rb)
        for i in range(ta, tb):
            if tp["event"][i] != 0 or abs(tp["pdgId"][i]) != 13:
                continue
            idx = tp["idx"][i]
            m = rows_e[rh["tpIdx"][rows_e] == idx]
            if len(m) == 0:
                continue
            hits = dict(P=np.stack([rh["gx"][m], rh["gy"][m], rh["gz"][m]], 1).astype(float), C=np.array([cov3(rh, j) for j in m]),
                        stack=(rh["detId"][m] >> 2).astype(np.int64), lower=rh["isLower"][m].astype(bool), ps=rh["isPS"][m].astype(bool))
            job = dict(name=name, evt=int(e), tp=int(idx), q=int(tp["charge"][i]), pt=float(tp["pt"][i]), eta=float(tp["eta"][i]), phi=float(tp["phi"][i]),
                       vx=float(tp["vx"][i]), vy=float(tp["vy"][i]), vz=float(tp["vz"][i]), d0h=float(tp["d0_helix"][i]), z0h=float(tp["z0_helix"][i]), hits=hits, off={})
            for c in (0, 1):
                cand = [x for x in range(xa, xb) if trn["coll"][x] == c and trn["tpIdx"][x] == idx and trn["genuine"][x] == 1]
                if not cand:
                    continue
                x = min(cand, key=lambda x: trn["chi2red"][x])
                stubs = []
                for key in keys[x]:
                    s = sa + int(np.searchsorted(st["stubKey"][sa:sb], key)) if np.all(np.diff(st["stubKey"][sa:sb]) >= 0) else sa + int(np.flatnonzero(st["stubKey"][sa:sb] == key)[0])
                    assert st["stubKey"][s] == key
                    Pin = np.array([st["in_gx"][s], st["in_gy"][s], st["in_gz"][s]], float)
                    Qout = np.array([st["out_gx"][s], st["out_gy"][s], st["out_gz"][s]], float)
                    lo = np.flatnonzero(rh["detId"][ra:rb] == st["in_detId"][s]) + ra
                    up = np.flatnonzero(rh["detId"][ra:rb] == st["out_detId"][s]) + ra
                    if len(lo) == 0:
                        continue
                    j, dj = nearest(rh, lo, Pin)
                    d = dict(Pin=Pin, Prh=np.array([rh["gx"][j], rh["gy"][j], rh["gz"][j]], float), Crh=cov3(rh, j), dist=dj, detId=int(st["in_detId"][s]),
                             bendFE=float(st["bendFE"][s]), bendOff=float(st["bendOffset"][s]), rawBend=float(st["rawBend"][s]), pitch=float(st["in_pitchx"][s]),
                             ps=bool(st["isPS"][s]), barrel=bool(st["isBarrel"][s]), layer=int(st["layer"][s]), Qout=Qout, dlx=float(st["out_lx"][s] - st["in_lx"][s]))
                    if len(up):
                        j2, d2 = nearest(rh, up, Qout)
                        d["Cup"] = cov3(rh, j2)
                    stubs.append(d)
                job["off"][c] = dict(pt=float(trn["pt"][x]), eta=float(trn["eta"][x]), phi=float(trn["phi"][x]), z0=float(trn["z0"][x]), d0=float(trn["d0"][x]),
                                     chi2red=float(trn["chi2red"][x]), nstub=int(trn["nstub"][x]), stubs=stubs, nstub_found=len(stubs))
            jobs.append(job)
    pickle.dump(jobs, open(HERE / f"jobs_{name}.pkl", "wb"))
    print(name, len(jobs), "muons with rechits; prompt", sum(0 in j["off"] for j in jobs), "extended", sum(1 in j["off"] for j in jobs))


if __name__ == "__main__":
    for n in sys.argv[1:]:
        main(n)
