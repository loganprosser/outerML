"""All hits per (track, radius slot) incl. detId and simhit truth: the kept hit (extract.py's choice) and every later simhit of the same
band (extras, cat 0 = same subdet/layer/side other detId, 1 = other layer/disk, 2 = same detId). Same selection/loop as
reco-overlap/extras.py; track order = reco-hits/reco_hits.npz (asserted).
Run on lnx4555 from outerML:  ../venv/bin/python hls4ml/reco/reco-edges/extract.py  -> reco-edges/hits.npz"""
import sys
from pathlib import Path
import numpy as np
import uproot

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "reco-hits"))
import extract as X

BR = X.BR + ["simhit_detId", "simhit_subdet", "simhit_layer", "simhit_side", "ph2_detId"]
with uproot.open(X.INPUT) as f:
    t = f["trackingNtuple/tree"]
    d = {b: t[b].array(library="np") for b in BR}
R = np.load(HERE.parent / "reco-hits" / "reco_hits.npz")
rec = {k: [] for k in ("trk", "slot", "kind", "cat", "detId", "subdet", "layer", "side", "sim", "reco", "cov", "ph2det")}
ntrk = 0
for ev in range(len(d["sim_pdgId"])):
    for i in range(len(d["sim_pdgId"][ev])):
        q, pt = d["sim_q"][ev][i], d["sim_pt"][ev][i]
        if pt < X.PTCUT or abs(d["sim_pdgId"][ev][i]) != X.MUON or q == 0:
            continue
        kept = {}
        for h in d["sim_simHitIdx"][ev][i]:
            types = d["simhit_hitType"][ev][h]
            if (types[0] if len(types) else -1) != X.HITTYPE or d["simhit_isLower"][ev][h] != 1:
                continue
            x, y, z = d["simhit_x"][ev][h], d["simhit_y"][ev][h], d["simhit_z"][ev][h]
            k = X.slot(x, y)
            if k < 0:
                continue
            key = (d["simhit_subdet"][ev][h], d["simhit_layer"][ev][h], d["simhit_side"][ev][h], d["simhit_detId"][ev][h])
            if k not in kept:
                kept[k], kind, cat = key, 0, -1
            else:
                kk = kept[k]
                kind, cat = 1, (2 if key[3] == kk[3] else (0 if key[:3] == kk[:3] else 1))
            cand = [j for j, ty in zip(d["simhit_hitIdx"][ev][h], types) if ty == X.HITTYPE]
            for kname, v in (("trk", ntrk), ("slot", k), ("kind", kind), ("cat", cat), ("detId", key[3]), ("subdet", key[0]),
                             ("layer", key[1]), ("side", key[2]), ("sim", [x, y, z])):
                rec[kname].append(v)
            if cand:
                j = cand[0]
                rec["reco"].append([d["ph2_x"][ev][j], d["ph2_y"][ev][j], d["ph2_z"][ev][j]])
                rec["cov"].append([d[f"ph2_{c}"][ev][j] for c in X.COV]); rec["ph2det"].append(d["ph2_detId"][ev][j])
            else:
                rec["reco"].append([np.nan] * 3); rec["cov"].append([np.nan] * 6); rec["ph2det"].append(-1)
        ntrk += 1
assert ntrk == len(R["truth"]), (ntrk, len(R["truth"]))
np.savez_compressed(HERE / "hits.npz", **{k: np.array(v) for k, v in rec.items()})
print(ntrk, "tracks;", len(rec["trk"]), "hits")
