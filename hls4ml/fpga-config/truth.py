"""True c, eta and phi for every row of data/*.npz (data.py saved only the d0 and z0 truth), added as c_t, eta_t, phi_t.
The displacement keeps c and phi0 and the z-mirror flips eta; phi is in the canonical frame (innermost hit at phi = 0), which
turns with the re-propagated innermost hit. Checks: same rows as data.py (d0 = truth + delta), |eta_t| = the saved |eta|, and
FastFit's phi error is the same on prompt and displaced tracks (each hit keeps its scatter).

Run from outerML (after data.py):
  PYTHONPATH=small-NN:small-NN/z0d0_64x64 ../SimToRecoDL/venv/bin/python hls4ml/fpga-config/truth.py
"""
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import data

HERE = Path(__file__).resolve().parent
hs = data.hs
s68 = lambda e: np.diff(np.percentile(e, [15.87, 84.13]))[0] / 2


def one(job):
    """(raw hit row, truth, delta, mirror) -> (c, eta, canonical phi, d0), as hits-signal's one() moves the innermost hit"""
    row, truth, delta, mirror = job
    g = next(g for g in hs.GROUPS if row[g["mask"]] > 0.5)
    h = np.array([[row[g["x"]], row[g["y"]], row[g["z"]]]])
    truth = np.array(truth, dtype=np.float64)
    if mirror:
        h[:, 2] *= -1
        truth[[1, 4]] *= -1
    if delta:
        h = hs.repropagate(h, truth, delta)[0]
    return truth[0], truth[1], hs.wrap(truth[2] - np.arctan2(h[0, 1], h[0, 0])), truth[3] + delta


def main():
    for name, (rows, T, deltas, mirrors, _, _) in data.jobs().items():
        f = data.DATA / f"{name}.npz"
        d = dict(np.load(f))
        with Pool(12) as pool:
            c, eta, phi, d0 = np.array(pool.map(one, list(zip(rows, T, deltas, mirrors)), chunksize=1024)).T
        assert np.array_equal(d0, d["d0"]) and np.allclose(np.abs(eta), d["eta"], atol=1e-5), name
        d |= dict(c_t=c, eta_t=eta, phi_t=phi)
        np.savez_compressed(f, **d)
        b = d["eta"] < 0.9
        e = dict(phi=1e3 * hs.wrap(d["X"][:, 2] - phi), pt=100 * (np.abs(c / d["X"][:, 0]) - 1), eta=1e4 * (d["X"][:, 1] - eta))
        print(f"{name}: FastFit error core (barrel), median | phi {s68(e['phi']):.3f} ({s68(e['phi'][b]):.3f}) mrad, {np.median(e['phi']):+.4f} | "
              f"pT {s68(e['pt']):.2f} ({s68(e['pt'][b]):.2f}) %, {np.median(e['pt']):+.2f} | "
              f"eta {s68(e['eta']):.2f} ({s68(e['eta'][b]):.2f}) 1e-4, {np.median(e['eta']):+.2f} | corr(c) {np.corrcoef(c, d['X'][:, 0])[0, 1]:.6f}",
              flush=True)


if __name__ == "__main__":
    main()
