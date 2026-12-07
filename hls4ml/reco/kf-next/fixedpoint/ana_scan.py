"""scan metric: 1 sigma ((P84.13-P15.87)/2 of estimate - truth) of every config / mode relative to row 'float' of the same run, per cell (7 pT bins x [all, barrel |eta|<0.9, transition, endcap |eta|>=1.6]) and parameter.
usage: ana_scan.py out/fp_X.npz [coll] -> per config: worst ratio, number of cells with ratio > 1.02, worst ratio per parameter (d0 only for coll 1 = free)"""
import json
import sys
import numpy as np

EDG = [2, 5, 10, 30, 65, 100, 135, 1e9]
REG = {"all": (0, 9), "barrel": (0, 0.9), "trans": (0.9, 1.6), "endcap": (1.6, 9)}
NAMES = ["c", "eta", "phi", "d0", "z0"]


def sig(v):
    return 0.5 * (np.percentile(v, 84.13) - np.percentile(v, 15.87))


def errs(P, d):
    k = np.nanmedian(P[:, 0] * d["pt"] / d["q"])
    e = {"c": P[:, 0] / (k * d["q"] / d["pt"]) - 1, "eta": P[:, 1] - d["eta"], "phi": (P[:, 2] - d["phi"] + np.pi) % (2 * np.pi) - np.pi, "d0": P[:, 3] - d["d0h"], "z0": P[:, 4] - d["z0h"]}
    return e


def main():
    f = sys.argv[1]
    c = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    d = np.load(f, allow_pickle=True)
    specs = [json.loads(s) for s in d["specs"]]
    modes = list(d["modes"])
    R = d[f"res{c}"]
    ok = np.isfinite(R[:, 0]).all((1, 2))
    R = np.where(np.isfinite(R), R, 1e9)  # failed fits count as huge errors in every cell
    meta = {k: d[k][ok] for k in ("pt", "eta", "phi", "d0h", "z0h", "q")}
    R = R[ok]
    ae = np.abs(meta["eta"])
    pars = ["c", "eta", "phi", "z0"] + (["d0"] if c == 1 else [])
    print(f"{ok.sum()} tracks, coll {c}")
    for j, m in enumerate(modes):
        base = errs(R[:, 0, j], meta)
        for k in range(1, R.shape[1]):
            e = errs(R[:, k, j], meta)
            worst = {p: 0.0 for p in pars}
            nbad = 0
            for p in pars:
                for g, (lo, hi) in REG.items():
                    for b in range(7):
                        s = (meta["pt"] >= EDG[b]) & (meta["pt"] < EDG[b + 1]) & (ae >= lo) & (ae < hi)
                        if s.sum() < 30:
                            continue
                        r = sig(e[p][s]) / sig(base[p][s])
                        worst[p] = max(worst[p], r)
                        nbad += r > 1.02
            print(f"{modes[j]:4s} {specs[k]['name'][:48]:48s} bad(>1.02) {nbad:3d}  worst " + " ".join(f"{p} {worst[p]:.3f}" for p in pars))


main()
