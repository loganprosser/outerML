"""compare.tex: Cramer-Rao limit of the gigafitter's own inputs on the official stubs, with kf-limit's limit.py imported unchanged (kf-limit's files are not written).
L1pm = stub positions without the bend, measured stub errors, scattering + pre-first-stub kink, beam line in beam mode (= L4m without the bend).
L4m is recomputed alongside as a check against kf-limit's lim_{A,B}.npz.
cluster (kf-limit env): cd $O && PYTHONPATH=<kf-limit/run.sh's> ../venv/bin/python hls4ml/manual-gigafitter/stubs/lim_extra.py A,B
-> data/lim_extra_{A,B}.npz  sig [N, 2 coll (beam, free), 2 sets (L1pm, L4m), 5] in kf-limit's units"""
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import limit as LM  # kf-limit

LM.SPEC = {"L1pm": dict(bend=0, scat=1, pre=1, over=LM.over_meas), "L4m": LM.SPEC["L4m"]}
LM.NAMES = list(LM.SPEC) + LM.EXTRA  # one() fills the EXTRA sets too; only the first two are kept
OUT = Path(__file__).resolve().parent / "data"


def run(name):
    jobs = pickle.load(open(LM.L.G17 / f"jobs_{name}.pkl", "rb"))
    with Pool(min(int(os.environ.get("RI_PROCS", 16)), 24)) as p:
        res = p.map(LM.one, jobs, chunksize=8)
    sig = np.array([r[0] for r in res])[:, :, :2]
    old = np.load(LM.L.HERE / f"lim_{name}.npz")
    assert np.array_equal(old["evt"], [j["evt"] for j in jobs]) and np.array_equal(old["tp"], [j["tp"] for j in jobs])
    ref = old["sig"][:, :, list(old["names"]).index("L4m")]
    d = float(np.nanmax(np.abs(sig[:, :, 1] / ref - 1)))
    same_nan = bool(np.array_equal(np.isnan(sig[:, :, 1]), np.isnan(ref)))
    print(name, len(jobs), "L4m vs kf-limit: max rel diff", d, "same NaN", same_nan, "| NaN fraction L1pm (beam z0)", float(np.isnan(sig[:, 0, 0, 1]).mean()), flush=True)
    assert d < 1e-9 and same_nan
    np.savez_compressed(OUT / f"lim_extra_{name}.npz", sig=sig, names=np.array(["L1pm", "L4m"]), evt=old["evt"], tp=old["tp"])


if __name__ == "__main__":
    for n in sys.argv[1].split(","):
        run(n)
