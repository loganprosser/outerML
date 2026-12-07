"""d0 [um] of the plain fit after 2, 3, 4, 6, 10 Gauss-Newton steps (gf.N_GN is read at call time) -> learn_d0_gn.npz; run via run.sh (CPU)"""
import numpy as np, torch
import gf as G, evaluate as EV
te, _ = G.load(G.__file__.rsplit("/", 1)[0] + "/data/test_disp.npz", torch.device("cpu"))
out = {}
for n in (2, 3, 4, 6, 10):
    G.N_GN = n
    with torch.no_grad():
        r = G.chunks(te, len(te["h"]), lambda c: (lambda p, C, chi, s: torch.cat([-1e4 * p[:, 2:3], chi[:, None]], 1))(*G.plain(c)))
    r = torch.cat(r).numpy()
    out[f"d0_{n}"], out[f"chi_{n}"] = r[:, 0], r[:, 1]
    print(n, np.isfinite(r).all(), flush=True)
np.savez("learn_d0_gn.npz", **out)
