"""kf-reco: 2S-disk shift of the official model, with and without, on hold_disp (tracks not used for the LUT or the test) and, for reference, on test_disp.
1 sigma per |eta| region (all pT), all five parameters, 5-parameter official model O5 and the plain gigafit -> shift_check.json"""
import json, os, sys
import numpy as np, torch
from multiprocessing import Pool
import gf, kfr, evaluate as EV
from rows import ROWS
HERE = os.path.dirname(os.path.abspath(__file__)); GF = os.path.dirname(HERE)
KEYS = ("h", "mk", "U", "lam", "radl", "d0", "z0", "c_t", "eta_t", "phi_t", "rot")
_D = {}
def work(a):
    i0, i1 = a; torch.set_num_threads(1)
    b = {k: torch.tensor(_D[k][i0:i1], dtype=gf.f64) for k in KEYS}; o = {}
    with torch.no_grad():
        for sh in (True, False):
            kfr.SHIFT_2S = sh
            p, C = kfr.filt(b, **ROWS["O5"]); o[f"O5 shift={sh}"] = gf.errors(p, b).numpy()
        gf.N_GN = 2; p, C, _, _ = gf.plain(b); o["plain"] = gf.errors(p, b).numpy()
    return o
if __name__ == "__main__":
    out = {}
    for name in ("hold_disp", "test_disp"):
        D = dict(np.load(f"{GF}/data/{name}.npz")); _D.clear(); _D.update(D); N = len(D["mk"])
        with Pool(40) as pl: R = pl.map(work, [(i, min(i + 256, N)) for i in range(0, N, 256)])
        E = {k: np.concatenate([r[k] for r in R]) for k in R[0]}
        pt, eta = D["pt"], D["eta"]
        out[name] = dict(n_tracks=N, s68={k: {g: [EV.s68(v[EV.REG[g](eta), i]) for i in range(5)] for g in EV.REG} for k, v in E.items()}, par=list(gf.PAR))
        print(name, N, flush=True)
    json.dump(out, open(f"{HERE}/shift_check.json", "w"), indent=1)
    for name, o in out.items():
        print(name, o["n_tracks"], o["par"])
        for g in EV.REG:
            for k in o["s68"]: print(" ", g, k, [round(x, 4) for x in o["s68"][k][g]])
