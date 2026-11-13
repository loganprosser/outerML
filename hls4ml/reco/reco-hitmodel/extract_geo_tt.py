"""Module geometry ids of every cluster candidate of reco-improve/hits_tt.npz (ttbar PU200), as l1-vs-offline/emulate/extract_geo.py does for the muons
(same traversal as reco-improve/extract.py, imported not edited; asserts the candidate pattern equals hits_tt.npz). Writes geo_tt.npz  geo [N,2,6,K,6].
Run from outerML with run.sh: hls4ml/reco/reco-hitmodel/extract_geo_tt.py"""
import importlib.util
import time
from pathlib import Path
import numpy as np
import uproot

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("eg", HERE.parent / "l1-vs-offline" / "emulate" / "extract_geo.py")
EG = importlib.util.module_from_spec(spec)
spec.loader.exec_module(EG)
X, E = EG.X, EG.E


def main():
    t0, rows = time.time(), []
    t = uproot.open(X.TT)["trackingNtuple/tree"]
    for d in t.iterate(EG.BR + ["sim_bunchCrossing"], step_size=4, library="np"):
        for ev in range(len(d["sim_pdgId"])):
            for i in range(len(d["sim_pdgId"][ev])):
                q, pt = d["sim_q"][ev][i], d["sim_pt"][ev][i]
                if pt < E.PTCUT or q == 0 or d["sim_bunchCrossing"][ev][i] != 0:
                    continue
                G = EG.track(d, ev, i)
                if (G[0, :, 0, 0] >= 0).sum() < 3:  # extract.py: >= 3 lower slots with a cluster
                    continue
                rows.append(G)
    G = np.array(rows)
    H = np.load(X.HERE / "hits_tt.npz")
    ok = ~np.isnan(H["cand"][..., 0])
    print(f"{len(G)} tracks (hits_tt: {len(H['cand'])}), {time.time() - t0:.0f} s")
    assert len(G) == len(H["cand"]) and np.array_equal(G[..., 0] >= 0, ok), "candidate pattern differs from hits_tt.npz"
    np.savez_compressed(HERE / "geo_tt.npz", geo=G)


if __name__ == "__main__":
    main()
