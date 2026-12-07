"""dump the per-track arrays learn_d0.analyse uses to learn_d0_cache.npz (so the analysis can be iterated locally); run via run.sh"""
import numpy as np
import learn_d0 as L
import learn_vars as LV, gf as G, evaluate as EV, torch
from pathlib import Path
v = LV.load("d0")
keep = [i for i, s in enumerate(v["nn3_seeds"]) if s in L.SEEDS3]
te, _ = G.load(L.HERE / "data" / "test_disp.npz", torch.device("cpu"))
G.cache(te, 0, True)
X = te["t2c"].cpu().numpy().astype(np.float64)
np.savez("learn_d0_cache.npz", X=X, nn3=v["nn3"][keep], deck=v["deck"], ok=v["ok"], d0_true=v["d0_true"], z0_true=v["z0_true"], abseta=v["abseta"],
         **{k: v[k] for k in ("c", "q", "pt_fit", "eta_fit", "d0_fit", "z0_fit", "phi_rel", "sig", "nhits", "pt", "e_plain")})
