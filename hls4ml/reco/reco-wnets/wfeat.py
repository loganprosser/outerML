"""Features anchored on a parameter set p = [c, eta, canonical phi, d0, z0] (W, or FastFit for the validation), from X alone (no refit).
Raw hits are X[:, 5:35] (6 slots x [x, y, z, r, mask], canonical frame), p is in the same frame.
  residuals (24, per slot r [cm], distance to p's circle [um], z residual to p's z(s) line [um], mask): hits-signal/data.py features() 'local' block
      with p's circle (data.circle: centre, R, charge sign) and p's line z0 + sinh(eta) s, s = arc length from p's point of closest approach
      (pipeline_full._signed_arc_lengths / _estimate_s_pca, as data.py and classic.py)
  inner fits (4, um relative to p): fpga-config/classic.py classic() with p's circle and p's z line in place of the hits' own lstsq fits:
      d0_in2R, d0_in3, z0_in2, z0_in1
Writes data_recowf = data_recow + 24 + 4 columns (81-104 residuals, 105-108 inner fits). Validation (--check): with FastFit p
(data_recofit X[:, :5]) the residuals and inner fits must reproduce data_recofit cols 35-62.

Run from outerML:  PYTHONPATH=small-NN:small-NN/z0d0_64x64 ../venv/bin/python hls4ml/reco/reco-wnets/wfeat.py [--check]
"""
import importlib.util
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from pipeline_full import _estimate_s_pca, _signed_arc_lengths

FC = Path(__file__).resolve().parents[2] / "fpga-config"
_spec = importlib.util.spec_from_file_location("hs_data", FC.parent / "hits-signal" / "data.py")
hs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hs)  # circle(); its module-level hit groups are not used here


def feats(args):
    raw, p = args
    raw = raw.reshape(6, 5)
    slots = np.flatnonzero(raw[:, 4] > 0.5)
    h = raw[slots, :3]
    C, R, sign, _ = hs.circle(p)
    s, unw, flip = _signed_arc_lengths(h[:, 0], h[:, 1], C[0], C[1], R)
    s = s - _estimate_s_pca(C[0], C[1], R, unw, flip)
    tanl = np.sinh(p[1])
    dxy = np.hypot(h[:, 0] - C[0], h[:, 1] - C[1]) - R
    dz = h[:, 2] - (p[4] + tanl * s)
    local = np.zeros(24)
    for k, a, b in zip(slots, dxy, dz):
        local[4 * k:4 * k + 4] = raw[k, 3], 1e4 * a, 1e4 * b, 1.0
    out = np.zeros(4)  # classic.py with p's circle and line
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
        pass
    out[2] = (h[0, 2] - (h[1, 2] - h[0, 2]) / (s[1] - s[0]) * s[0]) - p[4]
    out[3] = (h[0, 2] - tanl * s[0]) - p[4]
    return np.concatenate([local, 1e4 * np.nan_to_num(out)])


def compute(X, P, pool):
    return np.array(pool.map(feats, [(r, p) for r, p in zip(X[:, 5:35], P)], chunksize=512))


def check(pool):
    d = np.load(FC / "data_recofit" / "test_disp.npz")["X"]
    n = 3000
    F = compute(d[:n], d[:n, :5], pool)
    old = np.c_[d[:n, 35:59], d[:n, 59:63]]
    m = F[:, 0::4][:, :6] > 0  # unused
    for name, a, b in (("residual dxy", F[:, 1:24:4], old[:, 1:24:4]), ("residual dz", F[:, 2:24:4], old[:, 2:24:4]), ("r", F[:, 0:24:4], old[:, 0:24:4]),
                       ("d0_in2R", F[:, 24], old[:, 24]), ("d0_in3", F[:, 25], old[:, 25]), ("z0_in2", F[:, 26], old[:, 26]), ("z0_in1", F[:, 27], old[:, 27])):
        e = np.abs(a - b)
        print(f"{name:14s} rms old {np.sqrt(np.mean(b ** 2)):10.3f}  rms diff {np.sqrt(np.mean(e ** 2)):9.4f}  P99 |diff| {np.percentile(e, 99):9.4f}  max {e.max():9.3f}", flush=True)


def main():
    with Pool(8) as pool:
        if "--check" in sys.argv:
            return check(pool)
        out = FC / "data_recowf"
        out.mkdir(exist_ok=True)
        for name in ("test_prompt", "test_disp", "hold_disp", "train_disp"):
            d = dict(np.load(FC / "data_recow" / f"{name}.npz"))
            X = d["X"]
            assert X.shape[1] == 81
            F = compute(X, X[:, :5], pool)
            d["X"] = np.c_[X, F].astype(X.dtype)
            np.savez_compressed(out / f"{name}.npz", **d)
            print(name, d["X"].shape, flush=True)


if __name__ == "__main__":
    main()
