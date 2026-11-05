"""Reco (Phase-2 OT, ph2) hits for the tracks of small-NN/data/filtered_particles_noEta.csv.
Track and hit selection = SimToRecoDL/rootToCSV.py without the |eta| cut: muons, pT >= 1.9 GeV, q != 0; outer-tracker simhits
(first hitType 4), lower sensor, first hit per radius bin [0,30,45,60,80,100,120) cm. For each chosen simhit, the reco hit it produced:
the first entry of simhit_hitIdx whose simhit_hitType is 4 (an index into ph2_*). A slot whose simhit left no reco hit is masked.
Writes
  filtered_particles_reco.csv : same columns as noEta, reco positions (sentinel -999, mask 0 for missing)
  reco_hits.npz               : per track x slot: sim xyz, reco xyz, reco covariance (xx xy yy zz yz zx), radL, isBarrel, layer,
                                number of ph2 candidates; plus the truth columns, to check the row order against noEta.
Run on lnx4555, where the ntuple lives:  venv/bin/python reco-hits/extract.py
"""
import numpy as np
import pandas as pd
import uproot

INPUT = "/data2/segmentlinking/CMSSW_12_2_0_pre2/trackingNtuple_10mu_pt_0p5_50.root"
PTCUT, HITTYPE, MUON, N, SENTINEL = 1.9, 4, 13, 6, -999.0
EDGES = (30, 45, 60, 80, 100, 120)
COV = ("xx", "xy", "yy", "zz", "yz", "zx")
BR = (["sim_q", "sim_pt", "sim_pdgId", "sim_simHitIdx", "sim_pca_pt", "sim_pca_eta", "sim_pca_phi", "sim_pca_dxy", "sim_pca_dz",
       "simhit_x", "simhit_y", "simhit_z", "simhit_hitType", "simhit_isLower", "simhit_hitIdx",
       "ph2_x", "ph2_y", "ph2_z", "ph2_radL", "ph2_isBarrel", "ph2_layer"] + [f"ph2_{c}" for c in COV])


def slot(x, y):
    r = np.hypot(x, y)
    return int(np.searchsorted(EDGES, r, side="right")) if r < EDGES[-1] else -1


def main():
    with uproot.open(INPUT) as f:
        t = f["trackingNtuple/tree"]
        d = {b: t[b].array(library="np") for b in BR}
    rows, sim, reco, cov, aux = [], [], [], [], []
    for ev in range(len(d["sim_pdgId"])):
        for i in range(len(d["sim_pdgId"][ev])):
            q, pt = d["sim_q"][ev][i], d["sim_pt"][ev][i]
            if pt < PTCUT or abs(d["sim_pdgId"][ev][i]) != MUON or q == 0:
                continue
            S, Rh, Cv = np.full((N, 3), SENTINEL), np.full((N, 3), SENTINEL), np.full((N, 6), np.nan)
            A = np.full((N, 4), -1.0)  # radL, isBarrel, layer, n ph2 candidates
            seen = np.zeros(N, bool)
            for h in d["sim_simHitIdx"][ev][i]:
                types = d["simhit_hitType"][ev][h]
                if (types[0] if len(types) else -1) != HITTYPE or d["simhit_isLower"][ev][h] != 1:
                    continue
                x, y, z = d["simhit_x"][ev][h], d["simhit_y"][ev][h], d["simhit_z"][ev][h]
                k = slot(x, y)
                if k < 0 or seen[k]:
                    continue
                seen[k] = True
                S[k] = x, y, z
                cand = [j for j, ty in zip(d["simhit_hitIdx"][ev][h], types) if ty == HITTYPE]
                A[k, 3] = len(cand)
                if cand:
                    j = cand[0]
                    Rh[k] = d["ph2_x"][ev][j], d["ph2_y"][ev][j], d["ph2_z"][ev][j]
                    Cv[k] = [d[f"ph2_{c}"][ev][j] for c in COV]
                    A[k, :3] = d["ph2_radL"][ev][j], d["ph2_isBarrel"][ev][j], d["ph2_layer"][ev][j]
                if seen.all():
                    break
            row = dict(pca_c=q / d["sim_pca_pt"][ev][i], pca_eta=d["sim_pca_eta"][ev][i], pca_phi=d["sim_pca_phi"][ev][i],
                       pca_dxy=d["sim_pca_dxy"][ev][i], pca_dz=d["sim_pca_dz"][ev][i])
            for k in range(N):
                ok = Rh[k, 0] != SENTINEL
                row.update({f"hit_{k + 1}_x": Rh[k, 0], f"hit_{k + 1}_y": Rh[k, 1], f"hit_{k + 1}_z": Rh[k, 2],
                            f"hit_{k + 1}_r": np.hypot(Rh[k, 0], Rh[k, 1]), f"hit_{k + 1}_mask": float(ok)})
            rows.append(row)
            sim.append(S), reco.append(Rh), cov.append(Cv), aux.append(A)
    df = pd.DataFrame(rows)
    df.to_csv("reco-hits/filtered_particles_reco.csv", index=False)
    np.savez_compressed("reco-hits/reco_hits.npz", sim=np.array(sim), reco=np.array(reco), cov=np.array(cov), aux=np.array(aux),
                        truth=df[["pca_c", "pca_eta", "pca_phi", "pca_dxy", "pca_dz"]].to_numpy())
    S, Rh = np.array(sim), np.array(reco)
    has_sim, has_reco = S[:, :, 0] != SENTINEL, Rh[:, :, 0] != SENTINEL
    print(f"{len(df)} tracks; sim hits {has_sim.sum()}, with a reco hit {has_reco.sum()} ({has_reco.sum() / has_sim.sum():.4f})")


if __name__ == "__main__":
    main()
