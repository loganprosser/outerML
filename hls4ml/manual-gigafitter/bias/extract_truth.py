"""bias study: per track extras from the ntuple, same track loop and order as reco-hits/extract.py -> data/truth_extra.npz
  sim_pt, sim_eta, sim_phi, sim_px/py/pz (momentum at the production vertex), pca_pt, pca_dxy, pca_dz, q, parent vertex xyz (simvtx), summed eloss of the track's simhits
  [GeV, all subdetectors] and of the 6 chosen slots; plus the checks of the alignment with reco_hits.npz['truth'] (pca_c = q / pca_pt, pca_dxy, pca_dz)."""
import sys
from pathlib import Path
import numpy as np
import uproot

O = Path("/nfs/cms/tracktrigger/logan/claude_autorun/outerML")
INPUT = "/data2/segmentlinking/CMSSW_12_2_0_pre2/trackingNtuple_10mu_pt_0p5_50.root"
PTCUT, HITTYPE, MUON, N = 1.9, 4, 13, 6
EDGES = (30, 45, 60, 80, 100, 120)
BR = ["sim_q", "sim_pt", "sim_eta", "sim_phi", "sim_px", "sim_py", "sim_pz", "sim_pdgId", "sim_simHitIdx", "sim_parentVtxIdx", "sim_pca_pt", "sim_pca_dxy", "sim_pca_dz",
      "simvtx_x", "simvtx_y", "simvtx_z", "simhit_x", "simhit_y", "simhit_z", "simhit_hitType", "simhit_isLower", "simhit_eloss", "simhit_subdet"]


def slot(x, y):
    r = np.hypot(x, y)
    return int(np.searchsorted(EDGES, r, side="right")) if r < EDGES[-1] else -1


with uproot.open(INPUT) as f:
    t = f["trackingNtuple/tree"]
    d = {b: t[b].array(library="np") for b in BR}
rows = []
for ev in range(len(d["sim_pdgId"])):
    for i in range(len(d["sim_pdgId"][ev])):
        q, pt = d["sim_q"][ev][i], d["sim_pt"][ev][i]
        if pt < PTCUT or abs(d["sim_pdgId"][ev][i]) != MUON or q == 0:
            continue
        seen = np.zeros(N, bool)
        el_slot = np.zeros(N)
        for h in d["sim_simHitIdx"][ev][i]:
            types = d["simhit_hitType"][ev][h]
            if (types[0] if len(types) else -1) != HITTYPE or d["simhit_isLower"][ev][h] != 1:
                continue
            k = slot(d["simhit_x"][ev][h], d["simhit_y"][ev][h])
            if k < 0 or seen[k]:
                continue
            seen[k] = True
            el_slot[k] = d["simhit_eloss"][ev][h]
            if seen.all():
                break
        hs = np.asarray(d["sim_simHitIdx"][ev][i], dtype=int)
        el_all = float(np.sum(d["simhit_eloss"][ev][hs])) if len(hs) else 0.0
        pv = d["sim_parentVtxIdx"][ev][i]
        v = (d["simvtx_x"][ev][pv], d["simvtx_y"][ev][pv], d["simvtx_z"][ev][pv]) if 0 <= pv < len(d["simvtx_x"][ev]) else (np.nan,) * 3
        rows.append([q, pt, d["sim_eta"][ev][i], d["sim_phi"][ev][i], d["sim_px"][ev][i], d["sim_py"][ev][i], d["sim_pz"][ev][i], d["sim_pca_pt"][ev][i],
                     d["sim_pca_dxy"][ev][i], d["sim_pca_dz"][ev][i], *v, el_all, len(hs), *el_slot])
R = np.array(rows, dtype=np.float64)
names = ["q", "sim_pt", "sim_eta", "sim_phi", "px", "py", "pz", "pca_pt", "pca_dxy", "pca_dz", "vx", "vy", "vz", "eloss_all", "n_simhits"] + [f"eloss_slot{k}" for k in range(N)]
out = {n: R[:, j] for j, n in enumerate(names)}
T = np.load(O / "hls4ml/reco/reco-hits/reco_hits.npz")["truth"]
assert len(T) == len(R), (len(T), len(R))
chk = dict(c=np.abs(T[:, 0] - R[:, 0] / R[:, 7]).max(), dxy=np.abs(T[:, 3] - R[:, 8]).max(), dz=np.abs(T[:, 4] - R[:, 9]).max())
print("alignment with reco_hits truth (max abs diff):", chk)
assert max(chk.values()) < 1e-5, chk
np.savez(Path(__file__).resolve().parent / "data" / "truth_extra.npz", **out)
print(len(R), "tracks")
