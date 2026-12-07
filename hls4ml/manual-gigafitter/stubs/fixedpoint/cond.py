"""condition number of the Jacobi-scaled 5x5 normal matrix (unit diagonal) at the second Gauss-Newton step, per pT bin -> cond.json.   bash run.sh fixedpoint/cond.py"""
import json
import numpy as np
import fx, lib
out = {}
for mode in ("beam", "free"):
    C = lib.Ctx(mode, nprof=1000)
    T, beam = C.T, C.beam
    E = fx.Emu({}, None, False, {})
    h = fx.hits(E, T)
    p, s = fx.seed(h, T["mk"])
    p, s = E.gn(p, s, h, T["W"], T["mk"], beam)
    Np = E.normal(p, s, h, T["W"], T["mk"], beam)[0]
    d = 1 / np.sqrt(np.diagonal(Np, axis1=1, axis2=2))
    Ns = d[:, :, None] * Np * d[:, None, :]
    cond = np.linalg.cond(Ns)
    r = {}
    for b, (lo, hi) in enumerate(zip(fx_pt := [2, 5, 10, 30, 65, 100, 135], fx_pt[1:] + [1e9])):
        m = (C.D["pt"] >= lo) & (C.D["pt"] < hi) & np.isfinite(cond)
        r[f"{lo}-{hi if hi < 1e8 else 'inf'}"] = dict(median=float(np.median(cond[m])), p99=float(np.percentile(cond[m], 99)), max=float(cond[m].max()), log2_median=float(np.log2(np.median(cond[m]))))
    out[mode] = r
    print(mode, json.dumps(r), flush=True)
json.dump(out, open(lib.HERE / "cond.json", "w"), indent=1)
