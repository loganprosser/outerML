"""The other sensor of each module: for every track and slot of reco-hits/extract.py (lower-sensor simhit, first per radius bin), the
first upper-sensor simhit (hitType 4, isUpper) of the same track in the same radius bin and the reco hit it produced. A stub is built
from this pair; here the two hits simply enter the fit as two measurements. Writes stubs/upper_hits.npz (track x slot:
reco xyz, error matrix xx xy yy zz yz zx, and the truth columns to check the row order against reco_hits.npz).

Run on lnx4555 from claude_autorun/outerML:  ../venv/bin/python hls4ml/reco/stubs/extract_upper.py
"""
import importlib.util
from pathlib import Path

import numpy as np
import uproot

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("extract", HERE.parent / "reco-hits" / "extract.py")
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)
BR = E.BR + ["simhit_isUpper"]


def main():
    with uproot.open(E.INPUT) as f:
        t = f["trackingNtuple/tree"]
        d = {b: t[b].array(library="np") for b in BR}
    reco, cov, truth = [], [], []
    for ev in range(len(d["sim_pdgId"])):
        for i in range(len(d["sim_pdgId"][ev])):
            q, pt = d["sim_q"][ev][i], d["sim_pt"][ev][i]
            if pt < E.PTCUT or abs(d["sim_pdgId"][ev][i]) != E.MUON or q == 0:
                continue
            lower = np.zeros(E.N, bool)
            Rh, Cv = np.full((E.N, 3), E.SENTINEL), np.full((E.N, 6), np.nan)
            seen = np.zeros(E.N, bool)
            for h in d["sim_simHitIdx"][ev][i]:
                types = d["simhit_hitType"][ev][h]
                if (types[0] if len(types) else -1) != E.HITTYPE:
                    continue
                k = E.slot(d["simhit_x"][ev][h], d["simhit_y"][ev][h])
                if k < 0:
                    continue
                if d["simhit_isLower"][ev][h] == 1:
                    lower[k] = True  # as extract.py: this slot has a lower hit
                    continue
                if d["simhit_isUpper"][ev][h] != 1 or seen[k]:
                    continue
                cand = [j for j, ty in zip(d["simhit_hitIdx"][ev][h], types) if ty == E.HITTYPE]
                if cand:
                    j = cand[0]
                    seen[k] = True
                    Rh[k] = d["ph2_x"][ev][j], d["ph2_y"][ev][j], d["ph2_z"][ev][j]
                    Cv[k] = [d[f"ph2_{c}"][ev][j] for c in E.COV]
            Rh[~lower], Cv[~lower] = E.SENTINEL, np.nan  # only modules whose lower hit is used
            reco.append(Rh), cov.append(Cv)
            truth.append([q / d["sim_pca_pt"][ev][i], d["sim_pca_eta"][ev][i], d["sim_pca_phi"][ev][i], d["sim_pca_dxy"][ev][i], d["sim_pca_dz"][ev][i]])
    reco = np.array(reco)
    np.savez_compressed(HERE / "upper_hits.npz", reco=reco, cov=np.array(cov), truth=np.array(truth))
    print(f"{len(reco)} tracks; slots with an upper reco hit {np.mean(reco[:, :, 0] != E.SENTINEL):.3f}")


if __name__ == "__main__":
    main()
