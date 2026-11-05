"""Datasets for the FPGA-sized d0 and z0 nets: hits-signal/data.py's leak-free displacement and inputs, plus the true z0.
Saves data/{test_prompt,test_disp,hold_disp,train_disp}.npz with X [N,59] (ff 5, raw 30, local 24; hits-signal/data.py),
d0 and z0 truth [cm], pt, |eta|. Same tracks, deltas and mirrors as hits-signal (same seeds). truth.py adds the
true c, eta, phi.

Run from outerML:
  PYTHONPATH=small-NN:small-NN/z0d0_64x64 ../SimToRecoDL/venv/bin/python hls4ml/fpga-config/data.py
"""
import importlib.util
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA, RUNS = (HERE / os.environ.get(k, v) for k, v in (("FC_DATA", "data"), ("FC_RUNS", "runs")))  # e.g. FC_DATA=data_reco for the reco-hit datasets


def module(name, path):
    """import by path: hits-signal's data.py and small-NN's train.py share names with the scripts here"""
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


hs = module("hs_data", HERE.parent / "hits-signal" / "data.py")
OUT = DATA


def one(job):
    row, truth, delta, mirror = job
    out = hs.one(job)
    if out is None:
        return None
    return out[0], out[1], (-1 if mirror else 1) * truth[4]  # z0 is unchanged by the displacement


def build(name, rows, truth, deltas, mirrors, pt, eta):
    with Pool(12) as pool:
        res = pool.map(one, list(zip(rows, truth, deltas, mirrors)), chunksize=256)
    ok = np.array([r is not None for r in res])
    X = np.array([r[0] for r in res if r is not None])
    d0 = np.array([r[1] for r in res if r is not None])
    z0 = np.array([r[2] for r in res if r is not None])
    np.savez_compressed(OUT / f"{name}.npz", X=X, d0=d0, z0=z0, pt=pt[ok], eta=eta[ok])
    print(f"{name}: {ok.sum():,} of {len(ok):,}", flush=True)


def jobs():
    """name -> (raw hit rows, truth, deltas, mirrors, pt, |eta|): the hits-signal tracks, deltas and mirrors (same seeds)"""
    from hitfeat import raw_hits
    snn = module("snn_train", HERE.parents[1] / "small-NN" / "z0d0_64x64" / "train.py")
    a, _, va, _ = snn.load("direct", "ff_only", cols=[3])
    raw = raw_hits(os.environ.get("FC_HITS_CSV", snn.CSV))  # same tracks; FC_HITS_CSV swaps the hits (reco/reco-hits/).astype(np.float64)
    T, pt, eta = a["y_truth_raw"].astype(np.float64), a["pt_gev"], a["abs_eta"]
    sp = np.load(hs.OUT / "split.npz")
    fit, hold = sp["fit"], sp["hold"]
    assert (sp["test"] == va).all()
    U = lambda n, seed: np.random.default_rng(seed).uniform(-hs.W_CM, hs.W_CM, n)
    z = lambda n: np.zeros(n, bool)
    many = np.tile(fit, hs.K)
    sel = dict(test_prompt=(va, np.zeros(len(va)), z(len(va))), test_disp=(va, U(len(va), 101), z(len(va))),
               hold_disp=(hold, U(len(hold), 102), z(len(hold))),
               train_disp=(many, U(len(many), 103), np.repeat(np.arange(hs.K) % 2 == 1, len(fit))))
    return {k: (raw[i], T[i], d, m, pt[i], eta[i]) for k, (i, d, m) in sel.items()}


def main():
    OUT.mkdir(exist_ok=True)
    for name, job in jobs().items():
        build(name, *job)
    # same rows as the hits-signal study
    for n in ("test_disp", "train_disp"):
        assert np.array_equal(np.load(OUT / f"{n}.npz")["d0"], np.load(hs.OUT / f"{n}.npz")["y"]), n
    print("identical to hits-signal datasets")


if __name__ == "__main__":
    main()
