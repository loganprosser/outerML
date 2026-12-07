"""manual-gigafitter/upgrade: parity of the torch fits with lin.py's numpy recipe, per track (test_disp, 12,126 tracks) -> parity.json
  per variant: median / p99 / max of |p_torch - p_lin| in the track's own sigma (perigee, all five parameters), tracks above 1e-3 sigma, removal decisions (slot) that differ,
  and the 1 sigma of all five parameters from lin.py's perigee fits and from the torch fits, both through gfu.errors() (the same conversion), to separate fit differences from conversion differences.
Run:  OMP_NUM_THREADS=4 bash run.sh parity.py"""
import json

import numpy as np
import torch

import gfu as G

dev = torch.device("cpu")
te, mte = G.load("test_disp", dev, "data")
O = dict(np.load(G.OLD / "test_disp.npz"))
op, mop = G.load("test_disp", dev, "data", True)
out = G.check(te, mte, O, (op, mop))
res = dict(fits=out["fits"], jac_rel_maxdiff=out["jac_rel_maxdiff"], sigma_from_lin_vs_torch={})
for name, spec, b, ref in (("U0", "U0", te, O["p_ref"]), ("U1", "U1", te, mte["p_u1"]), ("U2", "U2", te, mte["p_u2"]), ("U2L", "U2L", te, mte["p_l2r"]), ("U4", "U4", op, mop["p_u4"]), ("U4b", "U4b", op, mop["p_u4b"])):
    G.NL[0] = int((b["mk"] * (1 - b["sens"])).sum(1).max())
    n = len(b["h"])
    with torch.no_grad():
        e_t = torch.cat(G.chunks(b, n, lambda c: G.errors(G.plain(c, spec)[0], c))).numpy()
        e_l = G.errors(torch.tensor(ref), b).numpy()
    res["sigma_from_lin_vs_torch"][name] = dict(torch={k: G.s68(e_t[:, i]) for i, k in enumerate(G.PAR)}, lin={k: G.s68(e_l[:, i]) for i, k in enumerate(G.PAR)})
    print(name, res["sigma_from_lin_vs_torch"][name], flush=True)
json.dump(res, open("parity.json", "w"), indent=1)
