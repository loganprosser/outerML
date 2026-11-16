"""Premise check: layer/disk ids of kept and (b) hits per test track, duplicates, hits per track, and the stub content of official L1 tracks (gun17).
Run on lnx4555 from outerML:  ../venv/bin/python hls4ml/reco/reco-allhits/premise.py > hls4ml/reco/reco-allhits/premise.log"""
import json, pickle, sys
from collections import Counter
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "reco-hits"))
import extract as X
A = dict(np.load(HERE / "hits_table.npz"))
R = np.load(HERE.parent / "reco-hits" / "reco_hits.npz")
nh = (R["reco"][:, :, 0] != -999).sum(1)
test_rows = np.flatnonzero(nh >= 3)[np.load(HERE.parent.parent / "hits-signal" / "data" / "split.npz")["test"]]
eta = np.abs(R["truth"][:, 1])
out = {}
order = np.argsort(A["trk"], kind="stable"); starts = np.searchsorted(A["trk"][order], np.arange(len(nh) + 1))
key = lambda i: (int(A["subdet"][i]), int(A["layer"][i]), int(A["side"][i]))
reg = {"all": lambda e: e >= 0, "barrel |eta|<0.9": lambda e: e < 0.9, "transition": lambda e: (e >= 0.9) & (e < 1.6), "endcap |eta|>=1.6": lambda e: e >= 1.6}
dup_kept_b = dup_b_b = tracks_b = nb = kept_dup_tracks = 0
n_kept, n_kb, n_kb_dedup, n_all, nl_kept, nl_kb = [], [], [], [], [], []
ids_kept, ids_kb = Counter(), Counter()
for r in test_rows:
    idx = order[starts[r]:starts[r + 1]]
    idx = idx[A["hasreco"][idx]]
    K = [i for i in idx if A["kind"][i] == 0]; B = [i for i in idx if A["kind"][i] == 2]
    kk = [key(i) for i in K]; bk = [key(i) for i in B]
    kept_dup_tracks += len(set(kk)) != len(kk)
    dup_kept_b += sum(k in kk for k in bk)
    dup_b_b += len(bk) - len(set(bk))
    nb += len(bk); tracks_b += len(bk) > 0
    n_kept.append(len(K)); n_kb.append(len(K) + len(B))
    seen = set(kk); add = 0
    for k in bk:
        if k not in seen: seen.add(k); add += 1
    n_kb_dedup.append(len(K) + add)
    n_all.append(len(idx))
    nl_kept.append(len(set(kk))); nl_kb.append(len(set(kk + bk)))
    ids_kept.update(kk); ids_kb.update(set(kk + bk))
n_kept, n_kb, n_kb_dedup, n_all = map(np.array, (n_kept, n_kb, n_kb_dedup, n_all))
out["test tracks"] = len(test_rows)
out["(b) hits with reco in test"] = nb; out["tracks with a (b) hit"] = tracks_b
out["(b) hits whose (subdet,layer,side) is already a kept hit"] = dup_kept_b
out["(b) hits whose (subdet,layer,side) repeats among (b) of the same track"] = dup_b_b
out["test tracks whose kept hits repeat a (subdet,layer,side)"] = kept_dup_tracks
te = eta[test_rows]
for name, f in reg.items():
    m = f(te)
    d = {"tracks": int(m.sum())}
    for lab, n in (("kept", n_kept), ("kept+(b)", n_kb), ("kept+(b) one per layer/disk", n_kb_dedup), ("kept+(a)+(b)", n_all)):
        d[lab] = {"mean": float(n[m].mean()), "max": int(n[m].max()), "hist": {int(k): int(v) for k, v in zip(*np.unique(n[m], return_counts=True))}}
    out.setdefault("hits per test track", {})[name] = d
out["layer/disk ids kept, tracks"] = {str(k): v for k, v in sorted(ids_kept.items())}
out["layer/disk ids kept+(b), tracks"] = {str(k): v for k, v in sorted(ids_kb.items())}
# all-muon count of (b) hits that duplicate a kept layer/disk (whole sample)
dk = 0
for r in range(len(nh)):
    idx = order[starts[r]:starts[r + 1]]
    kk = {key(i) for i in idx if A["kind"][i] == 0}
    dk += sum(key(i) in kk for i in idx if A["kind"][i] == 2)
out["all muons: (b) simhits with a kept layer/disk id (incl. no reco)"] = dk

# official L1 tracks (gun17): stubs per track, and how many would collide in a radius band
L1 = {}
G = HERE.parent / "l1-vs-offline" / "gun17" / "fits"
for name in ("A", "B"):
    jobs = pickle.load(open(G / f"jobs_{name}.pkl", "rb"))
    for c, cname in ((0, "prompt (4-par)"), (1, "extended (5-par)")):
        rows = []
        for j in jobs:
            o = j["off"].get(c)
            if o is None: continue
            st = o["stubs"]
            keys = [(s["barrel"], s["layer"]) for s in st]
            bands = [X.slot(s["Pin"][0], s["Pin"][1]) for s in st]
            rows.append((abs(j["eta"]), o["nstub"], len(st), len(set(keys)), len(set(bands)), sum(not s["barrel"] for s in st)))
        L1[f"{name} {cname}"] = np.array(rows, float)
for k, a in L1.items():
    d = {"tracks": len(a)}
    for lab, m in (("all", a[:, 0] >= 0), ("barrel", a[:, 0] < 0.9), ("endcap", a[:, 0] >= 1.6)):
        s = a[m]
        d[lab] = {"tracks": int(m.sum()), "nstub (ntuple)": float(s[:, 1].mean()), "stubs found in dump": float(s[:, 2].mean()),
                  "distinct (barrel,layer)": float(s[:, 3].mean()), "distinct radius bands": float(s[:, 4].mean()),
                  "frac tracks with >=2 stubs in one band": float((s[:, 2] > s[:, 4]).mean()),
                  "frac tracks with 2 stubs same layer": float((s[:, 2] > s[:, 3]).mean()), "mean endcap stubs": float(s[:, 5].mean())}
    out.setdefault("L1 tracks (gun17)", {})[k] = d
# pooled over A+B, prompt collection, to compare with the 5.74 of the report
json.dump(out, open(HERE / "premise.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if "ids" not in k}, indent=1))
