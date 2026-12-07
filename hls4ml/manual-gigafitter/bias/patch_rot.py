"""verifier problem 1: data/{name}_sim.npz had rot from the first SIM hit, but phi_t is in the frame of the first RECO hit. Only 'rot' differs (h, U, lam, mk untouched), so patch rot from the reco rows
in place (equal to a rerun of the fixed sim_dump.py, checked on test_prompt / test_disp by rerunning it into data/chk_*).   Run: bash run.sh patch_rot.py"""
import numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent
M = HERE.parent
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
for name in ("test_prompt", "test_disp", "hold_disp", "train_disp"):
    f = HERE / "data" / f"{name}_sim.npz"
    d = dict(np.load(f))
    r = np.load(M / "data" / f"{name}.npz")["rot"]
    assert len(r) == len(d["rot"]), name
    dr = 1e3 * wrap(d["rot"] - r)
    print(name, "rot sim - reco before [mrad]: median abs", np.median(np.abs(dr)), "max abs", np.abs(dr).max(), flush=True)
    if np.abs(dr).max() > 0:
        d["rot"] = r
        np.savez(f, **d)
