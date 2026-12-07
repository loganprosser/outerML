"""exactness check: float emulation (no quantisation, no LUT) against the torch fit rows (../data/rows_{SET}_lor.npz) on the full test set.
  bash run.sh fixedpoint/check.py [SET ...]   (default g17_0 g17_1)"""
import json
import sys
import time
from pathlib import Path

import numpy as np

import fx

HERE = Path(__file__).resolve().parent
DATA = str(HERE.parent / "data") + "/"
out = {}
ROT = "global" not in sys.argv
for name in ([a for a in sys.argv[1:] if a != "global"] or ["g17_0", "g17_1"]):
    beam = name.endswith("_0")
    D = np.load(DATA + name + ".npz")
    R = np.load(DATA + f"rows_{name}_lor.npz")
    t0 = time.time()
    T = fx.prepare(D, rotate=ROT)
    par, acc = fx.run({}, T, beam)
    ref = R["par"]
    ok = np.isfinite(ref).all(1) & np.isfinite(par).all(1)
    d = par - ref
    d[:, 2] = fx.wrap(d[:, 2])
    sc = np.nanmedian(np.abs(ref), 0)
    r = dict(n=len(ref), finite_both=int(ok.sum()), nan_ref_only=int((~np.isfinite(ref).all(1) & np.isfinite(par).all(1)).sum()), nan_emu_only=int((np.isfinite(ref).all(1) & ~np.isfinite(par).all(1)).sum()),
             max_abs_diff=dict(zip(["c", "eta", "phi", "d0", "z0"], np.abs(d[ok]).max(0).tolist())), median_abs_diff=dict(zip(["c", "eta", "phi", "d0", "z0"], np.median(np.abs(d[ok]), 0).tolist())),
             max_rel_diff_to_median_abs_value=dict(zip(["c", "eta", "phi", "d0", "z0"], (np.abs(d[ok]).max(0) / sc).tolist())), time_s=time.time() - t0)
    e_emu = np.stack([1e4 * (par[:, 3] + D["d0h"]), 10 * (par[:, 4] - D["z0h"]), 1e3 * fx.wrap(par[:, 2] - D["phi"]), 100 * (1 / np.abs(par[:, 0]) / D["pt"] - 1), 1e4 * (par[:, 1] - D["eta"])], 1)
    e_ref = np.stack([1e4 * (ref[:, 3] + D["d0h"]), 10 * (ref[:, 4] - D["z0h"]), 1e3 * fx.wrap(ref[:, 2] - D["phi"]), 100 * (1 / np.abs(ref[:, 0]) / D["pt"] - 1), 1e4 * (ref[:, 1] - D["eta"])], 1)
    r["max_abs_diff_error_units(d0 um, z0 mm, phi mrad, pT %, eta 1e-4)"] = np.abs((e_emu - e_ref)[ok]).max(0).tolist()
    ad = np.abs(d[ok]) / np.array([1e-3, 1e-4, 1e-3, 1e-4, 1e-2])  # scaled to a fraction of a typical 1 sigma (c 1e-3, eta 1e-4, phi 1 mrad, d0 1 um, z0 0.1 mm)
    r["frac_tracks_scaled_diff_gt_1e-9"] = (ad > 1e-9).mean(0).tolist()
    r["p99.9_scaled_diff"] = np.percentile(ad, 99.9, axis=0).tolist()
    out[name + ("" if ROT else "_globalframe")] = r
    print(name, json.dumps(r), flush=True)
json.dump(out, open(HERE / ("check.json" if ROT else "check_global.json"), "w"), indent=1)
