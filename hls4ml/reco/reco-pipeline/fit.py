"""Stage 4: fits per track, on four inputs:
  lower       : the track's own lower-sensor cluster per slot (every study so far)
  both        : + its own upper-sensor clusters
  stubs       : its own stubs (truth association; slots without a kept stub drop out), each = lower cluster + upper point from the quantised bend
  road        : the stubs the road picked (stage 3), whoever made them: the pileup case
For each: FastFit (on the lower-cluster positions) and the FPGA-shaped robust fit (fitlib.robust). Writes out/fits_<sample>.npz:
  <input>_ff, <input>_rob [N, 5] (c, eta, phi, d0, z0; raw frame), <input>_chi2, <input>_drop, <input>_n (points fitted); nan if < 3 points.

Run on lnx4555 from claude_autorun/outerML/hls4ml/reco/reco-pipeline:
  PYTHONPATH=../../../small-NN ../../../../venv/bin/python fit.py muongun
"""
import os
import sys
from multiprocessing import Pool

import numpy as np

import config as CFG
import fitlib as FL

INPUTS = ("lower", "both", "stubs", "road")
G = {}  # arrays shared with the forked workers


def points(t, kind):
    """(positions [n, 3], error matrices [n, 3, 3], number of lower-cluster positions first) of one track's input"""
    f, T, A, S = G["f"], G["T"], G["A"], G["S"]
    if kind in ("lower", "both"):
        lo = [c for c in T["lower"][t] if c >= 0]
        up = [c for c in T["upper"][t] if c >= 0] if kind == "both" else []
        idx = lo + up
        return f[idx, :3].astype(np.float64), np.array([FL.cov3(c) for c in f[idx, 3:9].astype(np.float64)]).reshape(-1, 3, 3), len(lo)
    st = A["truth" if kind == "stubs" else "road"][t]
    P, C, lows = [], [], []
    for s in st[st >= 0]:
        lo, up = S["lower"][s], S["upper"][s]
        pts, covs = FL.stub_points(f[lo, :3].astype(np.float64), f[up, :3].astype(np.float64), FL.cov3(f[lo, 3:9].astype(np.float64)),
                                   FL.cov3(f[up, 3:9].astype(np.float64)), S["bend_q"][s], S["pitch"][s])
        P.append(pts), C.append(covs), lows.append(pts[0])
    if not P:
        return np.zeros((0, 3)), np.zeros((0, 3, 3)), 0
    P, C = np.concatenate(P), np.concatenate(C)
    order = np.r_[np.arange(0, len(P), 2), np.arange(1, len(P), 2)]  # lower points first
    return P[order], C[order], len(P) // 2


def one(t):
    out = {}
    for kind in INPUTS:
        H, C, n_lo = points(t, kind)
        ff = rob = np.full(5, np.nan)
        chi, drop = np.nan, -1
        if n_lo >= 3:
            try:
                ff = FL.fastfit(H[:n_lo])
                rob, chi, drop = FL.robust(H, C)
            except (ValueError, np.linalg.LinAlgError, FloatingPointError):
                pass
        out[kind] = (ff, rob, chi, drop, len(H))
    return out


def main():
    sample = sys.argv[1]
    G["f"] = np.load(CFG.OUT / f"clusters_{sample}.npz")["f"]
    G["T"] = dict(np.load(CFG.OUT / f"tracks_{sample}.npz"))
    G["A"] = dict(np.load(CFG.OUT / f"assoc_{sample}.npz"))
    G["S"] = dict(np.load(CFG.OUT / f"stubs_{sample}.npz"))
    n = len(G["T"]["truth"])
    with Pool(int(os.environ.get("RS_PROCS", 60))) as pool:
        res = pool.map(one, range(n), chunksize=256)
    out = {}
    for kind in INPUTS:
        out[f"{kind}_ff"] = np.array([r[kind][0] for r in res])
        out[f"{kind}_rob"] = np.array([r[kind][1] for r in res])
        out[f"{kind}_chi2"] = np.array([r[kind][2] for r in res])
        out[f"{kind}_drop"] = np.array([r[kind][3] for r in res])
        out[f"{kind}_n"] = np.array([r[kind][4] for r in res])
    np.savez_compressed(CFG.OUT / f"fits_{sample}.npz", **out)
    for kind in INPUTS:
        ok = np.isfinite(out[f"{kind}_rob"]).all(1)
        print(f"{sample} {kind}: fitted {ok.mean():.4f}, points per track {np.mean(out[f'{kind}_n']):.2f}, dropped a point {np.mean(out[f'{kind}_drop'][ok] >= 0):.3f}",
              flush=True)


if __name__ == "__main__":
    main()
