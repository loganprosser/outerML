"""Reco datasets with the W fit (hit-error-weighted helix, fits.py) as the base instead of FastFit: X[:, :5] = W (c, eta, canonical phi, d0, z0);
63-67 = FastFit - W and 68-72 = G - W, in train.py's target units; 0-62 otherwise and 73-80 unchanged. train.py's targets are then
corrections to W, and its input set 'ff' is the W fit. fpga-config/data_recofit -> fpga-config/data_recow.

Run from outerML:  ../venv/bin/python hls4ml/reco/reco-wnets/swap_w.py
"""
from pathlib import Path

import numpy as np

FC = Path(__file__).resolve().parents[2] / "fpga-config"
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi


def absolute(base, off):
    """[c, eta, phi, d0, z0] from offsets (d0, z0 um; phi urad; pt %; eta 1e-4) relative to base"""
    p = base.copy()
    p[:, 0] = base[:, 0] * (1 + off[:, 3] / 100)  # |c| scales, the charge stays
    p[:, 1] += off[:, 4] / 1e4
    p[:, 2] = wrap(base[:, 2] + off[:, 2] / 1e6)
    p[:, 3] += off[:, 0] / 1e4
    p[:, 4] += off[:, 1] / 1e4
    return p


def relative(p, base):
    return np.column_stack([1e4 * (p[:, 3] - base[:, 3]), 1e4 * (p[:, 4] - base[:, 4]), 1e6 * wrap(p[:, 2] - base[:, 2]),
                            100 * (np.abs(p[:, 0] / base[:, 0]) - 1), 1e4 * (p[:, 1] - base[:, 1])])


def main():
    (FC / "data_recow").mkdir(exist_ok=True)
    for name in ("test_prompt", "test_disp", "hold_disp", "train_disp"):
        d = dict(np.load(FC / "data_recofit" / f"{name}.npz"))
        X = d["X"]
        assert X.shape[1] == 81, name
        ff = X[:, :5].copy()
        g, w = absolute(ff, X[:, 68:73]), absolute(ff, X[:, 63:68])  # 63-67 = W - FF, 68-72 = G - FF
        assert np.allclose(relative(g, ff), X[:, 68:73], rtol=1e-6, atol=1e-6), name  # round trip
        assert np.allclose(relative(w, ff), X[:, 63:68], rtol=1e-6, atol=1e-6), name
        X[:, :5], X[:, 63:68], X[:, 68:73] = w, relative(ff, w), relative(g, w)
        np.savez_compressed(FC / "data_recow" / f"{name}.npz", **d)
        print(name, X.shape, flush=True)


if __name__ == "__main__":
    main()
