import sys
sys.path.insert(0, "fixedpoint")
import numpy as np, fx, lib
C = lib.Ctx("beam", nprof=2000)
fine = dict(A_trig=16, F_trig=40, A_rcp=16, F_rcp=40, nr=2, interp=True)
p0, _ = fx.run({}, C.T, True)
p1, _ = fx.run({"lut": fine}, C.T, True)
D = C.D
def err(par):
    return np.stack([10 * (par[:, 4] - D["z0h"]), 1e3 * fx.wrap(par[:, 2] - D["phi"]), 100 * (1 / np.abs(par[:, 0]) / D["pt"] - 1), 1e4 * (par[:, 1] - D["eta"])], 1)
e0, e1 = err(p0), err(p1)
d = np.abs(e1 - e0)
print("units z0 mm, phi mrad, pt %, eta 1e-4")
print("median", np.median(d, 0), "p99.9", np.percentile(d, 99.9, 0), "max", d.max(0))
for j, n in enumerate(["z0", "phi", "pt", "eta"]):
    ix = np.argsort(-d[:, j])[:5]
    print(n, "top diffs", d[ix, j], "pt", D["pt"][ix], "eta", D["eta"][ix], "err0", e0[ix, j])
