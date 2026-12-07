"""builds learn_phi_cache.npz (cluster, via run.sh): per-track arrays for learn_phi.py: the 70 NN3 inputs, fit variables, truth, NN3 / deck corrections of phi, d0, pt (units as learn_vars)"""
import numpy as np
import torch
from pathlib import Path
import evaluate as EV
import explain as EX
import gf as G
import learn_vars as LV

HERE = Path(__file__).resolve().parent
dev = torch.device("cpu")
torch.set_num_threads(8)
out = {}
sel = lambda v: [i for i, s in enumerate(v["nn3_seeds"]) if s in ("1", "2", "3")]
vs = {t: LV.load(t) for t in ("phi", "d0", "pt")}
v = vs["phi"]
te, _ = G.load(HERE / "data" / f"{EV.SET['phi']}.npz", dev)
G.cache(te, G.PAR.index("phi"), True)
X = te["t2c"].numpy().astype(np.float64)
ok = np.isfinite(X).all(1)
for t in vs:
    ok &= vs[t]["ok"]
out["ok"] = ok
out["X"] = X
for k in ("c", "pt_fit", "eta_fit", "d0_fit", "z0_fit", "phi_rel", "sig", "nhits", "pt", "abseta", "d0_true", "z0_true", "e_plain", "e_w"):
    out[k] = np.asarray(v[k])
out["nn3"] = v["nn3"][sel(v)]
out["deck"] = v["deck"]
for t in ("d0", "pt"):
    out[f"nn3_{t}"] = vs[t]["nn3"][sel(vs[t])]
    out[f"deck_{t}"] = vs[t]["deck"]
    out[f"e_plain_{t}"] = vs[t]["e_plain"]
    out[f"e_w_{t}"] = vs[t]["e_w"]
out["seeds"] = np.array(v["nn3_seeds"])[sel(v)]
np.savez(HERE / "learn_phi_cache.npz", **out)
print({k: np.shape(a) for k, a in out.items()}, "ok", ok.sum())
