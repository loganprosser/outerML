"""Own read of the muon-gun ntuple: OT simhits (simhit_subdet 4 or 5, i.e. by the detector, not by radius) of muons with sim_pt >= 1.9 GeV, q != 0.
Counts simhits with no cluster of any type, with no type-4 (ph2) cluster, with > 1 type-4 cluster, first type-4 cluster merged.
-> verify-why/rootcheck.json.  Run from hls4ml: ../../venv/bin/python reco/verify-why/rootcheck.py"""
import json
from pathlib import Path
import numpy as np
import uproot

F = "/data2/segmentlinking/CMSSW_12_2_0_pre2/trackingNtuple_10mu_pt_0p5_50.root"
BR = ["sim_q", "sim_pt", "sim_pdgId", "sim_simHitIdx", "simhit_subdet", "simhit_isLower", "simhit_isUpper", "simhit_hitType", "simhit_hitIdx",
      "simhit_simTrkIdx", "ph2_simHitIdx", "simhit_x", "simhit_y", "simhit_z", "simhit_particle", "simhit_eloss"]
rows = []  # track, pt, subdet, lower, upper, nty, n4, merged_first4, r, z, particle, eloss
ntrk = 0
for d in uproot.open(F)["trackingNtuple/tree"].iterate(BR, step_size=1000, library="np"):
    for ev in range(len(d["sim_pt"])):
        g = {b: d[b][ev] for b in BR}
        for i in range(len(g["sim_pt"])):
            if g["sim_pt"][i] < 1.9 or abs(g["sim_pdgId"][i]) != 13 or g["sim_q"][i] == 0:
                continue
            for h in g["sim_simHitIdx"][i]:
                sd = g["simhit_subdet"][h]
                if sd not in (4, 5):
                    continue
                ty, ix = np.asarray(g["simhit_hitType"][h]), np.asarray(g["simhit_hitIdx"][h])
                c4 = ix[ty == 4]
                mf = bool(len(c4)) and bool((g["simhit_simTrkIdx"][np.asarray(g["ph2_simHitIdx"][c4[0]])] != i).any())
                rows.append((ntrk, g["sim_pt"][i], sd, g["simhit_isLower"][h], g["simhit_isUpper"][h], len(ty), len(c4), mf,
                             np.hypot(g["simhit_x"][h], g["simhit_y"][h]), g["simhit_z"][h], g["simhit_particle"][h], g["simhit_eloss"][h]))
            ntrk += 1
a = np.array(rows, dtype=np.float64)
trk, pt, sd, lo, up, nty, n4, mf, r, z, part, eloss = a.T
none, no4, multi = nty == 0, n4 == 0, n4 > 1
o = dict(tracks=ntrk, ot_simhits=int(len(a)), lower=int((lo == 1).sum()), upper=int((up == 1).sum()), neither=int(((lo != 1) & (up != 1)).sum()),
         no_cluster_any=int(none.sum()), no_cluster_any_rate=float(none.mean()),
         no_cluster_any_lower_upper=[float(none[lo == 1].mean()), float(none[up == 1].mean())],
         linked_but_no_type4=int((~none & no4).sum()), no_type4_total=int(no4.sum()),
         missing_by_pt={f"{lo_}-{hi}": float(none[(pt >= lo_) & (pt < hi)].mean()) for lo_, hi in ((0, 5), (5, 30), (30, 65), (65, 100), (100, 135), (135, 1e9))},
         missing_by_subdet={int(s): float(none[sd == s].mean()) for s in (4, 5)},
         missing_PS_r_lt_60_vs_2S=[float(none[r < 60].mean()), float(none[r >= 60].mean())],
         tracks_with_ot=int(len(np.unique(trk))), tracks_with_missing=int(len(np.unique(trk[none]))),
         tracks_with_2plus_missing=int((np.bincount(trk[none].astype(int)) >= 2).sum()),
         missing_particle=np.unique(part[none], return_counts=True)[0].tolist(), missing_particle_counts=np.unique(part[none], return_counts=True)[1].tolist(),
         missing_eloss_median_keV=float(1e6 * np.median(eloss[none])), all_eloss_median_keV=float(1e6 * np.median(eloss)),
         multi_any_simhit_lower_upper=[float(multi[lo == 1].mean()), float(multi[up == 1].mean())],
         merged_first_lower_upper=[float(mf[(lo == 1) & ~no4].mean()), float(mf[(up == 1) & ~no4].mean())])
print(json.dumps(o, indent=1))
(Path(__file__).parent / "rootcheck.json").write_text(json.dumps(o, indent=1))
