"""Per-hit table of every lower-sensor OT simhit of the selected muons that falls in a radius band, with its layer/disk id: the hit extract.py keeps
(kind 0) and the ones it discards (kind 1 = (a) same layer/disk other module, 2 = (b) other layer/disk, 3 = (c) same module; as reco-overlap/extras.py).
Saved per hit: track row (same order as reco-hits/reco_hits.npz, asserted), band slot, subdet (4 endcap, 5 barrel), layer, side, detId, sim xyz, reco xyz,
covariance (xx xy yy zz yz zx), ph2 radL, hasreco. Run on lnx4555 from outerML:  ../venv/bin/python hls4ml/reco/reco-allhits/hits_table.py"""
import sys
from pathlib import Path
import numpy as np
import uproot

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "reco-hits"))
import extract as X

BR = X.BR + ["simhit_detId", "simhit_subdet", "simhit_layer", "simhit_side"]
with uproot.open(X.INPUT) as f:
    t = f["trackingNtuple/tree"]
    d = {b: t[b].array(library="np") for b in BR}
R = np.load(HERE.parent / "reco-hits" / "reco_hits.npz")
K = ("trk", "kind", "slot", "subdet", "layer", "side", "detId", "hasreco", "radl")
rec = {k: [] for k in K + ("sim", "xyz", "cov")}
kept_check, ntrk = [], 0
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
                kept[k] = key
                kind = 0
            else:
                kk = kept[k]
                kind = 3 if key[3] == kk[3] else (1 if key[:3] == kk[:3] else 2)
            cand = [j for j, ty in zip(d["simhit_hitIdx"][ev][h], types) if ty == X.HITTYPE]
            for n, v in zip(K[:7], (ntrk, kind, k) + key):
                rec[n].append(v)
            rec["hasreco"].append(bool(cand)); rec["sim"].append([x, y, z])
            if cand:
                j = cand[0]
                rec["xyz"].append([d["ph2_x"][ev][j], d["ph2_y"][ev][j], d["ph2_z"][ev][j]])
                rec["cov"].append([d[f"ph2_{c}"][ev][j] for c in X.COV]); rec["radl"].append(d["ph2_radL"][ev][j])
            else:
                rec["xyz"].append([np.nan] * 3); rec["cov"].append([np.nan] * 6); rec["radl"].append(np.nan)
        kept_check.append(len(kept))
        ntrk += 1
assert ntrk == len(R["truth"]), (ntrk, len(R["truth"]))
assert np.array_equal(np.array(kept_check), (R["sim"][:, :, 0] != -999).sum(1)), "kept simhits differ from extract.py"
A = {k: np.array(v) for k, v in rec.items()}
# kept hits must be the reco_hits.npz entries
m = (A["kind"] == 0) & A["hasreco"]
assert np.allclose(A["xyz"][m], R["reco"][A["trk"][m], A["slot"][m]]), "kept reco hits differ"
np.savez_compressed(HERE / "hits_table.npz", **A)
print(ntrk, "tracks;", len(A["trk"]), "hits; by kind", np.bincount(A["kind"]), "layer range", A["layer"].min(), A["layer"].max())
