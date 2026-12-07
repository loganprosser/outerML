"""learn_phi_gn.py (cluster, run.sh): the plain fit with N Gauss-Newton steps (N = 2 is the plain fit) -> learn_phi_gn.npz: phi error [mrad], d0 error [um] and fitted d0 per N"""
import numpy as np
import torch
from pathlib import Path
import evaluate as EV
import gf as G

HERE = Path(__file__).resolve().parent
torch.set_num_threads(8)
dev = torch.device("cpu")
te, _ = G.load(HERE / "data" / f"{EV.SET['phi']}.npz", dev)
G.prep(te)
out = {}
for n in (2, 3, 4, 6, 10):
    G.N_GN = n
    for t in ("phi", "d0"):
        G.cache(te, G.PAR.index(t), False)
        out[f"e_{t}_{n}"] = te["e_base"].numpy()
    print(n, EV.s68(out[f"e_phi_{n}"]), EV.s68(out[f"e_d0_{n}"]), flush=True)
np.savez(HERE / "learn_phi_gn.npz", **out)
