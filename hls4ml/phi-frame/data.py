"""Datasets for the phi-frame test: the fpga-config datasets with FastFit's phi in the global frame (no rotation) as X column 63.
The nets see X[:, 2] = wrap(phi_FF - phi1), phi1 the azimuth of the innermost hit (re-propagated on displaced rows), and truth.py's
phi_t = wrap(phi_true - phi1) on the same rows. So phi1 = wrap(phi_true - phi_t) and the global FastFit phi = wrap(X[:, 2] + phi1).
Check: FastFit refit on the raw (global-frame) hits, re-propagated as in hits-signal, gives the same phi on 2,000 prompt and
2,000 displaced test tracks.

Step 1, where the CSV is (local), writes data/phi_global.npz; step 2, --assemble (numpy only, beside fpga-config/data), writes
data/{train_disp,hold_disp,test_disp,test_prompt}.npz.
Run from outerML:
  PYTHONPATH=small-NN:small-NN/z0d0_64x64 ../SimToRecoDL/venv/bin/python hls4ml/phi-frame/data.py
  python hls4ml/phi-frame/data.py --assemble
PF_TAG=_reco (with FC_HITS_CSV, run_reco.sh): reco hits, fpga-config/data_reco -> data_reco.
"""
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FC = HERE.parent / "fpga-config"
TAG = os.environ.get("PF_TAG", "")
SRC, DST = FC / f"data{TAG}", HERE / f"data{TAG}"
NAMES = ("train_disp", "hold_disp", "test_disp", "test_prompt")
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    from pipeline_full import fit_helix_xyz_pca_linearized
    fc = module("fc_data", FC / "data.py")
    hs = fc.hs
    out = {}
    for name, (rows, T, deltas, mirrors, _, _) in fc.jobs().items():
        d = np.load(SRC / f"{name}.npz")
        assert np.array_equal(T[:, 3] + deltas, d["d0"]), name  # same rows, same order (as truth.py)
        out[name] = wrap(d["X"][:, 2] + wrap(T[:, 2] - d["phi_t"]))
        if name.startswith("test"):
            dev = []
            for row, t, delta, phi in zip(rows[:2000], T[:2000], deltas[:2000], out[name][:2000]):
                slots = [k for k, g in enumerate(hs.GROUPS) if row[g["mask"]] > 0.5]
                h = np.array([[row[hs.GROUPS[k][c]] for c in "xyz"] for k in slots], dtype=np.float64)
                if delta:
                    h = hs.repropagate(h, np.array(t, dtype=np.float64), delta)[0]
                dev.append(wrap(fit_helix_xyz_pca_linearized(h)[2] - phi))
            print(f"{name}: global FastFit phi vs refit on the raw hits, max |diff| {np.abs(dev).max():.1e} rad", flush=True)
            assert np.abs(dev).max() < 1e-5
        print(f"{name}: {len(out[name]):,} rows, global phi 1-99%: {np.round(np.percentile(out[name], [1, 99]), 3)} rad, "
              f"rotated {np.round(np.percentile(d['X'][:, 2], [1, 99]), 3)} rad", flush=True)
    np.savez_compressed(DST / "phi_global.npz", **out)


def assemble():
    g = np.load(DST / "phi_global.npz")
    for name in NAMES:
        d = dict(np.load(SRC / f"{name}.npz"))
        assert d["X"].shape == (len(g[name]), 63), name
        d["X"] = np.c_[d["X"], g[name]]
        np.savez(DST / f"{name}.npz", **d)
        print(f"{name}: X {d['X'].shape}", flush=True)


if __name__ == "__main__":
    DST.mkdir(exist_ok=True)
    assemble() if "--assemble" in sys.argv else main()
