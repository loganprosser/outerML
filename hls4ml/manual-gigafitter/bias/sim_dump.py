"""bias study: the dump of manual-gigafitter/dump.py, but with the SIM hit positions (truth positions, same slots, same mirrors / displacements / frame rotation / error matrices as
the reco rows) -> data/{name}_sim.npz.  Same rows as data/{name}.npz of manual-gigafitter (checked: mask, truth and the reco rows themselves reproduce it).
Run: bash run.sh sim_dump.py [names...]   (RS_PROCS processes, default 12)"""
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import dump as DM
import fits as FT

HERE = Path(__file__).resolve().parent
M = DM.HERE  # manual-gigafitter


def sim_jobs(names):
    R = np.load(FT.HERE.parent / "reco-hits" / "reco_hits.npz")
    nh = (R["reco"][:, :, 0] != -999).sum(1)
    sim_all, reco_all = R["sim"][nh >= 3], R["reco"][nh >= 3]
    snn = FT.D.module("snn_train", FT.HERE.parents[2] / "small-NN" / "z0d0_64x64" / "train.py")
    va = snn.load("direct", "ff_only", cols=[3])[2]
    sp = np.load(FT.hs.OUT / "split.npz")
    idx = dict(test_prompt=va, test_disp=va, hold_disp=sp["hold"], train_disp=np.tile(sp["fit"], FT.hs.K))
    out = {}
    for name, J in FT.jobs(names).items():
        i, S, Rc, jobs = idx[name], None, None, []
        for n, (row, T, d, m, cov, radl) in zip(i, J):
            row = row.copy()
            for k, g in enumerate(FT.GROUPS):
                if row[g["mask"]] > 0.5:
                    assert np.allclose(row[[g["x"], g["y"], g["z"]]], reco_all[n, k], atol=1e-5), (name, n, k)  # row k = slot k of reco_hits
                    row[[g["x"], g["y"], g["z"]]] = sim_all[n, k]
            jobs.append((row, T, d, m, cov, radl, False))
        out[name] = (jobs, i)
    return out


def main():
    names = sys.argv[1:] or ["test_prompt", "test_disp", "hold_disp", "train_disp"]
    (HERE / "data").mkdir(exist_ok=True)
    for name, (J, idx) in sim_jobs(names).items():
        with Pool(int(os.environ.get("RS_PROCS", 12))) as pool:
            res = pool.map(DM.one, J, chunksize=256)
        ref = np.load(M / "data" / f"{name}.npz")
        out = {k: np.array([r[k] for r in res], dtype=np.float64 if k in ("h", "rot") else np.float32 if k in ("U", "lam", "radl", "mk") else np.float64) for k in res[0]}
        assert np.array_equal(out["mk"], ref["mk"]), name  # same hit pattern
        for k in ("d0", "z0", "c_t", "eta_t", "phi_t", "pt", "eta", "mirror", "rot"):  # rot too: phi_t is in the frame of the first RECO hit, so the sim rows must use the reco rot (verifier problem 1)
            out[k] = ref[k]
        np.savez(HERE / "data" / f"{name}_sim.npz", idx=idx, **out)
        d = np.abs(out["h"] - ref["h"]).max(-1)[ref["mk"] > 0]
        print(name, len(res), "rows; |sim - reco| hit distance [um] median", 1e4 * np.median(d), "P99", 1e4 * np.percentile(d, 99), flush=True)


if __name__ == "__main__":
    main()
