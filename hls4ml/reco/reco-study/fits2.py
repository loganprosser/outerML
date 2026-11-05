"""Round 2 base: the best classical fit of extras.py, for every row of the reco datasets. R2 = the hit-error-weighted helix fit W on
both sensors of each module, refitted without the one hit whose removal lowers chi2 by more than 11 (with >= 5 hits; the
leave-one-out search runs only when chi2 > 11, which cannot change the outcome). Writes fpga-config/data_recor2 from data_recofit:
  X[:, :5] = R2 (c, eta, canonical phi, d0, z0); 63-67 FastFit - R2 and 68-72 G - R2 (train.py units); 73-78 as fits.py;
  79 R2 chi2/ndf, 80 1 if a hit was dropped. Failed fits fall back to G.
Run on lnx4555 from outerML (as fits.py):
  FC_DATA=data_reco FC_HITS_CSV=$PWD/hls4ml/reco/reco-hits/filtered_particles_reco.csv PYTHONPATH=small-NN:small-NN/z0d0_64x64:hls4ml/reco/reco-study \
    ../venv/bin/python hls4ml/reco/reco-study/fits2.py
"""
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import extras as X
import fits as FT
import swap as S

HERE = Path(__file__).resolve().parent
hs, GROUPS = FT.hs, FT.GROUPS


def one(job):
    row, truth, delta, mirror, cov, radl, up, upcov = job
    slots = [k for k, g in enumerate(GROUPS) if row[g["mask"]] > 0.5]
    hits = np.array([[row[GROUPS[k]["x"]], row[GROUPS[k]["y"]], row[GROUPS[k]["z"]]] for k in slots], dtype=np.float64)
    us = [k for k in slots if up[k, 0] != -999]
    both = np.r_[hits, up[us]]
    C = np.array([FT.cov3(c) for c in np.r_[cov[slots], upcov[us].reshape(-1, 6)]])
    truth = np.array(truth, dtype=np.float64)
    if mirror:  # as fits.one
        both[:, 2] *= -1
        truth[[1, 4]] *= -1
        C[:, :2, 2] *= -1
        C[:, 2, :2] *= -1
    if delta:
        both = hs.repropagate(both, truth, delta)[0]
    ff = FT.fit_helix_xyz_pca_linearized(both[:len(slots)]).astype(np.float64)  # FastFit on the lower hits, as in X
    o = np.argsort(np.linalg.norm(both, axis=1))
    both, C = both[o], C[o]
    try:
        p, chi = X.w_fit(both, C)
        ndf, drop = max(2 * len(both) - 5, 1), 0.0
        if chi > X.CUT and len(both) >= 5:
            loo = [X.w_fit(np.delete(both, i, 0), np.delete(C, i, 0)) for i in range(len(both))]
            i = int(np.argmin([c for _, c in loo]))
            if chi - loo[i][1] > X.CUT:
                p, chi, ndf, drop = loo[i][0], loo[i][1], max(2 * len(both) - 7, 1), 1.0
        return np.r_[FT.offsets(p, ff), chi / ndf, drop], ff[[0, 1, 3, 4]]
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        return np.full(7, np.nan), ff[[0, 1, 3, 4]]


def main():
    U = np.load(HERE.parent / "stubs" / "upper_hits.npz")
    R = np.load(HERE.parent / "reco-hits" / "reco_hits.npz")
    nh = (R["reco"][:, :, 0] != -999).sum(1)
    up, upcov = U["reco"][nh >= 3], U["cov"][nh >= 3]
    snn = FT.D.module("snn_train", HERE.parents[2] / "small-NN" / "z0d0_64x64" / "train.py")
    _, _, va, _ = snn.load("direct", "ff_only", cols=[3])
    sp = np.load(hs.OUT / "split.npz")
    idx = dict(test_prompt=va, test_disp=va, hold_disp=sp["hold"], train_disp=np.tile(sp["fit"], hs.K))  # as fits.jobs
    out_dir = FT.FC / "data_recor2"
    out_dir.mkdir(exist_ok=True)
    for name, J in FT.jobs(list(idx)).items():
        with Pool(int(os.environ.get("RS_PROCS", 60))) as pool:
            res = pool.map(one, [j + (up[i], upcov[i]) for j, i in zip(J, idx[name])], chunksize=64)
        new, ff = np.array([r[0] for r in res]), np.array([r[1] for r in res])
        d = dict(np.load(FT.FC / "data_recofit" / f"{name}.npz"))
        Xd = d["X"]
        assert Xd.shape[1] == 81 and np.allclose(ff, Xd[:, [0, 1, 3, 4]], rtol=1e-6, atol=1e-7), name  # same rows and hits
        base = Xd[:, :5].copy()
        g = S.absolute(base, Xd[:, 68:73])
        bad = np.isnan(new).any(1)
        r2 = np.where(bad[:, None], g, S.absolute(base, np.nan_to_num(new[:, :5])))
        Xd[:, :5], Xd[:, 63:68], Xd[:, 68:73] = r2, S.relative(base, r2), S.relative(g, r2)
        Xd[:, 79], Xd[:, 80] = np.where(bad, Xd[:, 80], new[:, 5]), np.where(bad, 0.0, new[:, 6])
        np.savez_compressed(out_dir / f"{name}.npz", **d)
        print(f"{name}: {len(new):,} rows, failed {bad.sum()}, dropped a hit {np.nanmean(new[:, 6]):.3f}", flush=True)


if __name__ == "__main__":
    main()
