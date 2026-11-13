"""Module geometry ids (detId, subdet, layer, side, rod, ring) of every cluster candidate in reco-improve/hits_mu.npz, same traversal
as reco-improve/extract.py (imported, not edited): rows, slots and candidate order are identical, which main() asserts against hits_mu.npz.
Writes geo_mu.npz: geo [N,2,6,K,6] int64 (-1 = no candidate).  Run on lnx4555 from outerML:
  ../venv/bin/python hls4ml/reco/l1-vs-offline/emulate/extract_geo.py
"""
import importlib.util
import time
from pathlib import Path

import numpy as np
import uproot

HERE = Path(__file__).resolve().parent
RI = HERE.parents[1] / "reco-improve"
spec = importlib.util.spec_from_file_location("ri_extract", RI / "extract.py")
X = importlib.util.module_from_spec(spec)
spec.loader.exec_module(X)
E, K = X.E, X.K
GEO = ("detId", "subdet", "layer", "side", "rod", "ring")
BR = X.BR + [f"ph2_{g}" for g in GEO]


def track(d, ev, i):
    G = np.full((2, E.N, K, len(GEO)), -1, np.int64)
    g = lambda b: d[b][ev]
    cands = lambda h, types: [j for j, ty in zip(g("simhit_hitIdx")[h], types) if ty == E.HITTYPE]

    def fill(s, k, cand):
        for a, j in enumerate(cand[:K]):
            G[s, k, a] = [g(f"ph2_{n}")[j] for n in GEO]

    seen, useen = np.zeros(E.N, bool), np.zeros(E.N, bool)
    for h in g("sim_simHitIdx")[i]:
        types = g("simhit_hitType")[h]
        if (types[0] if len(types) else -1) != E.HITTYPE or g("simhit_isLower")[h] != 1:
            continue
        k = E.slot(g("simhit_x")[h], g("simhit_y")[h])
        if k < 0 or seen[k]:
            continue
        seen[k] = True
        fill(0, k, cands(h, types))
        if seen.all():
            break
    for h in g("sim_simHitIdx")[i]:
        types = g("simhit_hitType")[h]
        if (types[0] if len(types) else -1) != E.HITTYPE or g("simhit_isUpper")[h] != 1:
            continue
        k = E.slot(g("simhit_x")[h], g("simhit_y")[h])
        if k < 0 or useen[k] or not seen[k]:
            continue
        cand = cands(h, types)
        if cand:
            useen[k] = True
            fill(1, k, cand)
    return G


def main():
    t0, rows = time.time(), []
    t = uproot.open(X.E.INPUT)["trackingNtuple/tree"]
    for d in t.iterate(BR, step_size=1000, library="np"):
        for ev in range(len(d["sim_pdgId"])):
            for i in range(len(d["sim_pdgId"][ev])):
                q, pt, pdg = d["sim_q"][ev][i], d["sim_pt"][ev][i], d["sim_pdgId"][ev][i]
                if pt < E.PTCUT or q == 0 or abs(pdg) != E.MUON:
                    continue
                rows.append(track(d, ev, i))
    G = np.array(rows)
    H = np.load(RI / "hits_mu.npz")
    ok = ~np.isnan(H["cand"][..., 0])
    print(f"{len(G)} tracks (hits_mu: {len(H['cand'])}), {time.time() - t0:.0f} s")
    assert len(G) == len(H["cand"]) and np.array_equal(G[..., 0] >= 0, ok), "candidate pattern differs from hits_mu.npz"
    np.savez_compressed(HERE / "geo_mu.npz", geo=G)
    for s in (0, 1):
        for nm, c in (("subdet", 1), ("layer", 2), ("side", 3)):
            v, n = np.unique(G[:, s, :, :, c][G[:, s, :, :, 0] >= 0], return_counts=True)
            print(("lower" if s == 0 else "upper"), nm, dict(zip(v.tolist(), n.tolist())))


if __name__ == "__main__":
    main()
