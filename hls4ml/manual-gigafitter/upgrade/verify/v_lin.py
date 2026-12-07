"""verifier: independent per-track check from the ORIGINAL sources: reco-study lin.one() (raw reco hits, upper_hits.npz, repropagate, lin.py's own fit and scoring)
on a random sample of rows of both test sets, against fits.npz U0 (lower, odr 2), U1 (both, odr 2), U2 (both, odr 2 + removal), U2L (lower, odr 2 + removal).
Run: bash ../run.sh verify/v_lin.py   (cwd upgrade/)"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

import lin
import fits as FT

N = int(os.environ.get("VN", 1200))
VAR = {"U0": (0, 1), "U1": (1, 1), "U2": (1, 3), "U2L": (0, 3)}  # (lower/both, variant index in lin.VARIANTS)


def main():
    assert lin.VARIANTS[1] == "odr 2 steps" and lin.VARIANTS[3] == "odr 2 steps + removal"
    F = np.load("fits.npz")
    U = np.load(lin.HERE.parent / "stubs" / "upper_hits.npz")
    R = np.load(lin.HERE.parent / "reco-hits" / "reco_hits.npz")
    nh = (R["reco"][:, :, 0] != -999).sum(1)
    up, upcov = U["reco"][nh >= 3], U["cov"][nh >= 3]
    snn = FT.D.module("snn_train", lin.HERE.parents[2] / "small-NN" / "z0d0_64x64" / "train.py")
    _, _, va, _ = snn.load("direct", "ff_only", cols=[3])
    T = FT.module("fc_train", FT.FC / "train.py")
    rng = np.random.default_rng(2026)
    out = {}
    J = FT.jobs(["test_prompt", "test_disp"])
    for name in ("test_prompt", "test_disp"):
        d = dict(np.load(FT.D.DATA / f"{name}.npz"))
        assert len(J[name]) == 12126 == len(d["d0"]), len(J[name])
        # sample: random rows + rows where U2 removed a hit
        drop = F[f"{name}|U2|drop"] > 0
        rows = np.unique(np.r_[rng.choice(12126, N, replace=False), rng.choice(np.flatnonzero(drop), N // 3, replace=False)])
        jobs = [J[name][i] + (up[va[i]], upcov[va[i]]) for i in rows]
        with Pool(int(os.environ.get("VP", 16))) as pool:
            new = np.array(pool.map(lin.one, jobs, chunksize=8))
        for t_i, t in enumerate(T.TARGETS):
            y, base = T.target(d, t)[rows], (1e4 * d["X"][rows, 3] if t == "d0" else 0.0)
            k = ("d0", "z0", "phi", "pt", "eta").index(t)
            for v, (j, vi) in VAR.items():
                o = new[:, j, vi, t_i]
                e = 100 * ((1 + y / 100) / (1 + o / 100) - 1) if t == "pt" else (base + o - y) * (1e-3 if t == "phi" else 1.0)
                if t == "z0":
                    e = e / 1e3  # um -> mm
                f = F[f"{name}|{v}|e"][rows, k]
                dd = np.abs(e - f)
                sc = np.diff(np.percentile(f, [15.87, 84.13]))[0] / 2
                out[f"{name}|{v}|{t}"] = dict(n=len(rows), median_absdiff=float(np.median(dd)), p99=float(np.quantile(dd, 0.99)), max=float(dd.max()),
                                              n_above_1pct_of_s68=int((dd > 0.01 * sc).sum()), sample_s68_lin=float(np.diff(np.percentile(e, [15.87, 84.13]))[0] / 2),
                                              sample_s68_fits=float(sc))
                print(name, v, t, out[f"{name}|{v}|{t}"], flush=True)
    json.dump(out, open("verify/v_lin.json", "w"), indent=1)


if __name__ == "__main__":
    main()
