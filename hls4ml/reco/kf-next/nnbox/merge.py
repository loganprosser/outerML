"""nnbox: kf-nn fit products (FastFit, K4c, official, pattern) + B1 products (b1feat.py, same job order) -> two feature files on the SAME muons (both fits succeeded):
  data/fk_TAG.npz = kf-nn's file, ok &= B1 ok                       (control arm: K4c columns)
  data/fb_TAG.npz = kf-nn's file with kf, kf_sig, kf_corr, kf_chi, kf_res replaced by B1's, + ep, ok &= K4c ok   (test arm)
usage: merge.py KFNN_F.npz B1_F.npz TAG colls"""
import sys

import numpy as np

KEYS = ("kf", "kf_sig", "kf_corr", "kf_chi", "kf_res")


def main():
    fk, fb, tag, colls = sys.argv[1], sys.argv[2], sys.argv[3], [int(c) for c in sys.argv[4].split(",")]
    A, Bn = dict(np.load(fk)), dict(np.load(fb))
    for k in ("evt", "tp", "pt", "eta", "phi"):
        assert np.array_equal(A[k], Bn[k]), k  # same muons in the same order
    K_, B_ = dict(A), dict(A)
    for c in colls:
        ok = A[f"c{c}_ok"] & Bn[f"c{c}_ok"]
        print(f"coll {c}: K4c ok {int(A[f'c{c}_ok'].sum())}, B1 ok {int(Bn[f'c{c}_ok'].sum())}, both {int(ok.sum())} of {len(ok)}", flush=True)
        K_[f"c{c}_ok"] = ok
        B_[f"c{c}_ok"] = ok
        for k in KEYS + ("ep",):
            B_[f"c{c}_{k}"] = Bn[f"c{c}_{k}"]
    np.savez_compressed(f"data/fk_{tag}.npz", **K_)
    np.savez_compressed(f"data/fb_{tag}.npz", **B_)


if __name__ == "__main__":
    main()
