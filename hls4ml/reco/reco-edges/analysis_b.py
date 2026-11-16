"""B: box-intersection of the two cells of every same-layer overlap pair, validated against the simhits.
For each pair (kept hit i, extra hit j; both with reco hits; track has >= 3 kept reco hits) the W fit on the kept hits gives the tangent at hit i;
core.interval gives the allowed crossing offset [lo, hi] along u_i. Truth: a_true = u_i.(sim_i - h_i).
Writes pairs_box.npz. Run from outerML: PYTHONPATH=hls4ml/reco/reco-edges RS_PROCS=24 ../venv/bin/python hls4ml/reco/reco-edges/analysis_b.py"""
import os
from multiprocessing import Pool
import numpy as np
import ed, core

H = ed.load()
G = dict(np.load(ed.HERE / "pairs_geo.npz", allow_pickle=True))
R = np.load(ed.HERE.parent / "reco-hits" / "reco_hits.npz")
nh = (R["reco"][:, :, 0] != -999).sum(1)
ok = ~np.isnan(H["reco"][:, 0])
U, V, N, LL, WW = ed.frame(np.nan_to_num(H["cov"]))
pair_of = {}
for p, (i, j) in enumerate(zip(G["I"], G["J"])):
    pair_of.setdefault(int(H["trk"][i]), []).append(p)
rows_of = {}
for r in np.flatnonzero((H["kind"] == 0) & ok):
    rows_of.setdefault(int(H["trk"][r]), []).append(r)


def one(trk):
    kept = rows_of[trk]
    hits, C = H["reco"][kept].astype(float), np.array([core.fits.cov3(c) for c in H["cov"][kept]])
    try:
        _, t = core.wfit_tangent(hits, C)
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        return []
    pos = {r: k for k, r in enumerate(kept)}
    out = []
    for p in pair_of[trk]:
        i, j = int(G["I"][p]), int(G["J"][p])
        lo, hi, aj, be = core.interval(H["reco"][i], U[i], N[i], LL[i], H["reco"][j], U[j], N[j], LL[j], t[pos[i]])
        out.append((p, lo, hi, aj, be, *t[pos[i]]))
    return out


if __name__ == "__main__":
    trks = [t for t in pair_of if nh[t] >= 3 and t in rows_of]
    with Pool(int(os.environ.get("RS_PROCS", 24))) as pool:
        res = pool.map(one, trks, chunksize=64)
    res = np.array([x for r in res for x in r])
    p = res[:, 0].astype(int)
    np.savez_compressed(ed.HERE / "pairs_box.npz", p=p, lo=res[:, 1], hi=res[:, 2], aj=res[:, 3], beta=res[:, 4], t=res[:, 5:8])
    print("pairs", len(p), "of", len(G["I"]), "tracks", len(trks))
