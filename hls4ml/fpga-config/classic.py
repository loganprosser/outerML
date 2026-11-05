"""Classical inner-hit estimates as extra inputs (appended to data/*.npz as X columns 59..62, in um, relative to FastFit).
Multiple scattering makes the outer hits less useful for extrapolating to the beamline than FastFit's equal-weight fit assumes:
  59 d0_in2R : circle with FastFit's radius through the 2 innermost hits (centre nearest FastFit's), minus FastFit d0
  60 d0_in3  : circle through the 3 innermost hits, minus FastFit d0
  61 z0_in2  : line z(s) through the 2 innermost hits (s = FastFit's arc length from its PCA), minus FastFit z0
  62 z0_in1  : innermost hit with FastFit's tan(lambda), minus FastFit z0
FPGA cost: a few multiplies, 2-3 square roots and one division per track, all on hits FastFit already has.

Run from outerML (after data.py):
  PYTHONPATH=small-NN:small-NN/z0d0_64x64 ../SimToRecoDL/venv/bin/python hls4ml/fpga-config/classic.py
"""
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from pipeline_full import _estimate_s_pca, _signed_arc_lengths

HERE = Path(__file__).resolve().parent
DATA, RUNS = (HERE / os.environ.get(k, v) for k, v in (("FC_DATA", "data"), ("FC_RUNS", "runs")))  # e.g. FC_DATA=data_reco for the reco-hit datasets
N_BASE = 59


def classic(row):
    raw = row[5:35].reshape(6, 5)
    h = raw[raw[:, 4] > 0.5][:, :3]
    A = np.c_[h[:, 0], h[:, 1], np.ones(len(h))]
    a, b, c = np.linalg.lstsq(A, -(h[:, :2] ** 2).sum(1), rcond=None)[0]
    C = np.array([-a / 2, -b / 2])
    R = np.sqrt(C @ C - c)
    sign = -1.0 if row[0] < 0 else 1.0
    out = np.zeros(4)
    P1, P2 = h[0, :2], h[1, :2]
    M, half = (P1 + P2) / 2, np.linalg.norm(P2 - P1) / 2
    n = np.array([-(P2 - P1)[1], (P2 - P1)[0]]) / (2 * half)
    k = np.sqrt(max(R * R - half * half, 0.0))
    C2 = min((M + k * n, M - k * n), key=lambda q: np.linalg.norm(q - C))
    out[0] = -sign * (np.linalg.norm(C2) - np.linalg.norm(C))
    try:
        a3, b3, c3 = np.linalg.solve(np.c_[h[:3, 0], h[:3, 1], np.ones(3)], -(h[:3, :2] ** 2).sum(1))
        C3 = np.array([-a3 / 2, -b3 / 2])
        out[1] = sign * ((np.sqrt(C3 @ C3 - c3) - np.linalg.norm(C3)) - (R - np.linalg.norm(C)))
    except (np.linalg.LinAlgError, FloatingPointError):
        pass  # collinear triplet: no correction
    s, unwrapped, flip = _signed_arc_lengths(h[:, 0], h[:, 1], C[0], C[1], R)
    s = s - _estimate_s_pca(C[0], C[1], R, unwrapped, flip)
    line = np.linalg.lstsq(np.c_[np.ones_like(s), s], h[:, 2], rcond=None)[0]  # FastFit's own z(s) line
    out[2] = (h[0, 2] - (h[1, 2] - h[0, 2]) / (s[1] - s[0]) * s[0]) - line[0]
    out[3] = (h[0, 2] - line[1] * s[0]) - line[0]
    return 1e4 * np.nan_to_num(out)


def main():
    for name in ("test_prompt", "test_disp", "hold_disp", "train_disp"):
        f = DATA / f"{name}.npz"
        d = dict(np.load(f))
        X = d["X"][:, :N_BASE]
        with Pool(12) as pool:
            C = np.array(pool.map(classic, list(X), chunksize=512))
        d["X"] = np.c_[X, C]
        np.savez_compressed(f, **d)
        s68 = lambda e: np.diff(np.percentile(e, [15.87, 84.13]))[0] / 2
        b = d["eta"] < 0.9
        e0, e2 = 1e4 * (X[:, 3] - d["d0"]), 1e4 * (X[:, 3] - d["d0"]) + C[:, 0]
        print(f"{name}: d0 core FastFit {s68(e0):.1f} / in2R {s68(e2):.1f} (barrel {s68(e0[b]):.1f} / {s68(e2[b]):.1f})", flush=True)


if __name__ == "__main__":
    main()
