"""Find the lower-sensor OT simhits that extract.py throws away (a later simhit in an already-filled radius band) and classify them
against the kept hit of that band: cat 0 = same layer/disk, other module (overlap); 1 = other layer/disk (same subdet+side differs
or layer differs); 2 = same module (detId). Also saves each extra's reco hit. Same track order as reco-hits/reco_hits.npz (asserted).
Run on lnx4555 from outerML:  ../venv/bin/python hls4ml/reco/reco-overlap/extras.py   -> reco-overlap/extras.npz"""
import sys
from pathlib import Path
import numpy as np
import uproot

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "reco-hits"))
import extract as X  # constants and slot() only; main() is not run

BR = X.BR + ["simhit_detId", "simhit_subdet", "simhit_layer", "simhit_side", "ph2_subdet", "ph2_detId"]
with uproot.open(X.INPUT) as f:
    t = f["trackingNtuple/tree"]
    d = {b: t[b].array(library="np") for b in BR}
R = np.load(HERE.parent / "reco-hits" / "reco_hits.npz")
rec = dict(trk=[], slot=[], cat=[], subdet=[], xyz=[], cov=[], hasreco=[], kept_subdet=[], kept_xyz=[], r=[])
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
                continue
            kk = kept[k]
            cat = 2 if key[3] == kk[3] else (0 if key[:3] == kk[:3] else 1)
            cand = [j for j, ty in zip(d["simhit_hitIdx"][ev][h], types) if ty == X.HITTYPE]
            rec["trk"].append(ntrk), rec["slot"].append(k), rec["cat"].append(cat), rec["subdet"].append(key[0])
            rec["kept_subdet"].append(kk[0]), rec["r"].append(np.hypot(x, y)), rec["hasreco"].append(bool(cand))
            if cand:
                j = cand[0]
                rec["xyz"].append([d["ph2_x"][ev][j], d["ph2_y"][ev][j], d["ph2_z"][ev][j]])
                rec["cov"].append([d[f"ph2_{c}"][ev][j] for c in X.COV])
            else:
                rec["xyz"].append([np.nan] * 3), rec["cov"].append([np.nan] * 6)
        kept_check.append(len(kept))
        ntrk += 1
assert ntrk == len(R["truth"]), (ntrk, len(R["truth"]))
assert np.array_equal(np.array(kept_check), (R["sim"][:, :, 0] != -999).sum(1)), "kept simhits differ from extract.py"
np.savez_compressed(HERE / "extras.npz", **{k: np.array(v) for k, v in rec.items()})
print(ntrk, "tracks;", len(rec["trk"]), "extra simhits")
