"""Every simhit of every selected track (muon gun: pdg 13, pT >= 1.9 GeV, q != 0; same selection as reco-improve/extract.py), BOTH sensors
independently and all radii (not only the first simhit per radius slot): is it an OT simhit (first hitType 4), how many type-4 clusters did it make,
did a cluster also hold another sim track's simhit. -> simhits_mu.npz (flat table). Run on lnx4555 from reco-why: ../../../../venv/bin/python extract_all.py [nevents]"""
import sys, time
import numpy as np, uproot
INPUT = "/data2/segmentlinking/CMSSW_12_2_0_pre2/trackingNtuple_10mu_pt_0p5_50.root"
BR = ["sim_q", "sim_pt", "sim_pdgId", "sim_simHitIdx", "sim_pca_eta", "simhit_x", "simhit_y", "simhit_z", "simhit_hitType", "simhit_isLower",
      "simhit_isUpper", "simhit_hitIdx", "ph2_simHitIdx", "simhit_simTrkIdx"]
HT, EDGES = 4, (30, 45, 60, 80, 100, 120)
n_ev = int(sys.argv[1]) if len(sys.argv) > 1 else None
t = uproot.open(INPUT)["trackingNtuple/tree"]
rows = []; trk = []; t0 = time.time(); n_trk = 0
for d in t.iterate(BR, step_size=500, library="np", entry_stop=n_ev):
    for ev in range(len(d["sim_pdgId"])):
        g = lambda b: d[b][ev]
        for i in range(len(g("sim_pdgId"))):
            if g("sim_pt")[i] < 1.9 or abs(g("sim_pdgId")[i]) != 13 or g("sim_q")[i] == 0:
                continue
            trk.append((g("sim_pt")[i], g("sim_pca_eta")[i]))
            for h in g("sim_simHitIdx")[i]:
                ty = g("simhit_hitType")[h]; x, y, z = g("simhit_x")[h], g("simhit_y")[h], g("simhit_z")[h]
                r = np.hypot(x, y)
                cl = [j for j, a in zip(g("simhit_hitIdx")[h], ty) if a == HT]
                mer = any(bool((g("simhit_simTrkIdx")[g("ph2_simHitIdx")[j]] != i).any()) for j in cl[:1])
                rows.append((n_trk, len(ty) and ty[0], 0 if g("simhit_isLower")[h] == 1 else 1 if g("simhit_isUpper")[h] == 1 else 2, r, z, len(cl), len(ty), mer))
            n_trk += 1
a = np.array(rows, dtype=np.float64)
np.savez_compressed("simhits_mu.npz", track=a[:, 0].astype(np.int64), htype=a[:, 1], sensor=a[:, 2], r=a[:, 3], z=a[:, 4], ncl=a[:, 5], nty=a[:, 6], merged=a[:, 7],
                    pt=np.array(trk)[:, 0], eta=np.array(trk)[:, 1])
print(n_trk, "tracks", len(a), "simhits", f"{time.time()-t0:.0f} s")
