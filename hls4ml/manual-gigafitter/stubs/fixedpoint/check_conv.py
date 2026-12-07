"""why the tail of check.py is ~1e-6 and not 1e-12: the 2-step fit is not converged, so seed rounding noise (Kasa 3x3 solve, cond ~1e10 on straight tracks) survives.
Same comparison with 8 Gauss-Newton steps (torch gfs.plain_n vs the numpy emulation): the tail must collapse.   bash run.sh fixedpoint/check_conv.py [SET]"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

import fx
import gfs

HERE = Path(__file__).resolve().parent
gfs.set_ns(gfs.ns_all())
out = {}
for name in (sys.argv[1:] or ["g17_0", "g17_1"]):
    beam = name.endswith("_0")
    b, meta = gfs.load(name, "hl")
    D = np.load(gfs.DATA / f"{name}.npz")
    T = fx.prepare(D, rotate=False)
    r = {}
    for n in (2, 8):
        with torch.no_grad():
            p, C, chi, s = gfs.plain_n(b, beam, n)
        ref = gfs.params(p).numpy()
        acc = {}
        pe, E = fx.fit({}, T, beam, E=fx.Emu({}, None, False, acc), nstep=n)
        par = fx.params(pe, T["cen"])
        ok = np.isfinite(ref).all(1) & np.isfinite(par).all(1)
        d = par - ref
        d[:, 2] = fx.wrap(d[:, 2])
        rel = np.abs(d[ok]) / np.abs(ref[ok]).clip(1e-3)
        r[f"{n}_steps"] = dict(max_abs=np.abs(d[ok]).max(0).tolist(), max_rel=rel.max(0).tolist(), p99_9_rel=np.percentile(rel, 99.9, axis=0).tolist(), median_abs=np.median(np.abs(d[ok]), 0).tolist())
    out[name] = r
    print(name, json.dumps(r), flush=True)
json.dump(out, open(HERE / "check_conv.json", "w"), indent=1)
