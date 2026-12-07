"""kf-next/lowpt: lim5.py with the scattering widths set to the 99.5 %-trimmed rms of the Geant4 kinks (synth.rms_tables) instead of their 1 sigma core:
the Gaussian limit for kinks of the real variance.  Sets as lim5 (L5 -> rms widths in both estimator and truth, L5s -> model estimator, rms truth).
-> lim6_{A,B}.npz.  Run: bash run.sh lim6.py A,B"""
import os
import pickle
import sys
from multiprocessing import Pool

import numpy as np

import synth as SY  # first: lim5 puts kf-limit (which has its own synth.py) on the path
import lim5 as L5

L5.TAB, L5.PRET = SY.rms_tables()


def main(name):
    jobs = pickle.load(open(L5.L.G17 / f"jobs_{name}.pkl", "rb"))
    with Pool(int(os.environ.get("RI_PROCS", 24))) as p:
        sig = np.array(p.map(L5.one, jobs, chunksize=8))
    meta = {k: np.array([j[k] for j in jobs]) for k in ("evt", "tp", "q", "pt", "eta")}
    np.savez_compressed(L5.HERE / f"lim6_{name}.npz", sig=sig, names=np.array(L5.SETS), **meta)
    print(name, "done", flush=True)


if __name__ == "__main__":
    for n in sys.argv[1].split(","):
        main(n)
