"""Which hit does the robust fit (extras.py WR) drop? On the prompt test tracks: per slot, how often it is dropped, how often that hit
had more than one reco cluster for its simhit (reco_hits.npz aux n candidates), and the reco - sim distance of dropped vs kept hits.
Run on lnx4555 from outerML as extras.py:  ... ../venv/bin/python hls4ml/reco/reco-study/dropped.py
"""
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import extras as X
import fits as FT

HERE = Path(__file__).resolve().parent


def one(job):
    row, truth, delta, mirror, cov, radl = job
    slots = [k for k, g in enumerate(FT.GROUPS) if row[g["mask"]] > 0.5]
    hits = np.array([[row[FT.GROUPS[k]["x"]], row[FT.GROUPS[k]["y"]], row[FT.GROUPS[k]["z"]]] for k in slots], dtype=np.float64)
    C = np.array([FT.cov3(cov[k]) for k in slots])
    if len(hits) < 5:
        return -1
    try:
        chi = X.w_fit(hits, C)[1]
        loo = [X.w_fit(np.delete(hits, i, 0), np.delete(C, i, 0))[1] for i in range(len(hits))]
    except (ValueError, np.linalg.LinAlgError):
        return -1
    i = int(np.argmin(loo))
    return slots[i] if chi - loo[i] > X.CUT else -1


def main():
    R = np.load(HERE.parent / "reco-hits" / "reco_hits.npz")
    nh = (R["reco"][:, :, 0] != -999).sum(1)
    sim, reco, aux = R["sim"][nh >= 3], R["reco"][nh >= 3], R["aux"][nh >= 3]
    snn = FT.D.module("snn_train", HERE.parents[2] / "small-NN" / "z0d0_64x64" / "train.py")
    _, _, va, _ = snn.load("direct", "ff_only", cols=[3])
    J = FT.jobs(["test_prompt"])["test_prompt"]
    with Pool(60) as pool:
        drop = np.array(pool.map(one, J, chunksize=32))
    s, r, a = sim[va], reco[va], aux[va]
    dist = 1e4 * np.linalg.norm(r - s, axis=2)  # um
    has = r[:, :, 0] != -999
    print(f"tracks {len(drop)}, dropped a hit {np.mean(drop >= 0):.3f}")
    for k in range(6):
        m = drop == k
        kept = has[:, k] & (drop != k)
        print(f"slot {k + 1}: dropped on {m.mean():.3f} of tracks | >1 cluster: dropped {np.mean(a[m, k, 3] > 1):.2f} vs kept {np.mean(a[kept, k, 3] > 1):.3f}"
              f" | reco-sim distance median: dropped {np.median(dist[m, k]):.0f} um, kept {np.median(dist[kept, k]):.0f} um")


if __name__ == "__main__":
    main()
