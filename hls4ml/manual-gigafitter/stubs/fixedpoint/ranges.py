"""integer bits I of every class (profile max |x|, I = floor(log2) + 1 + GUARD; structural zeros skipped) -> ranges_{mode}.json.   bash run.sh fixedpoint/ranges.py"""
import json
import numpy as np
import fx, lib
for mode in ("beam", "free"):
    C = lib.Ctx(mode)
    w = {k: None for k in fx.CLASSES if k != "out"}
    w.update({k: 48 for k in lib.IN}, lor=None)
    prof = C.profile(lib.widths_cfg(w))
    out = {}
    for (cls, tag, step), pq in prof.items():
        a = np.asarray(pq, float)
        a = a[a > 0]
        if a.size == 0:
            continue
        I = np.floor(np.log2(a)) + 1 + fx.GUARD
        o = out.setdefault(cls, dict(I_min=1e9, I_max=-1e9, max_abs_max=0.0, min_nonzero_max_abs=1e300))
        o["I_min"], o["I_max"] = min(o["I_min"], float(I.min())), max(o["I_max"], float(I.max()))
        o["max_abs_max"], o["min_nonzero_max_abs"] = max(o["max_abs_max"], float(a.max())), min(o["min_nonzero_max_abs"], float(a.min()))
    json.dump(out, open(lib.HERE / f"ranges_{mode}.json", "w"), indent=1)
    print(mode, {k: (v["I_min"], v["I_max"]) for k, v in out.items()}, flush=True)
