"""kf-reco: every filter row on train_disp (LUT fit), test_prompt and test_disp (evaluation) -> out/{set}.npz (per track: c, eta, err[5] in report units, sig[5] predicted sigma
in report units; train: err and keys only), out/lut.json (tables fitted on train_disp only, frozen).  RK_PROCS = processes (cap 48 for this study; default 40).
  bash run.sh run_kf.py [--ntrain N]   (N = training tracks used for the tables, default all 1,397,056)"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import torch

import gf
import kfr
from rows import ROWS

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data")
KEYS = ("h", "mk", "U", "lam", "radl", "d0", "z0", "c_t", "eta_t", "phi_t", "rot")
_D = {}


def work(a):
    i0, i1, keep_sig = a
    torch.set_num_threads(1)
    b = {k: torch.tensor(_D[k][i0:i1], dtype=gf.f64) for k in KEYS}
    out = {}
    with torch.no_grad():
        for r, kw in ROWS.items():
            p, C = kfr.filt(b, **kw)
            out[r + "_c"], out[r + "_eta"] = (-p[:, 0] / gf.K_FF).numpy(), torch.asinh(p[:, 4]).numpy()
            out[r + "_err"] = gf.errors(p, b).numpy().astype(np.float32)
            if keep_sig:
                out[r + "_sig"] = gf.sigmas(p, C).numpy().astype(np.float32)
        gf.N_GN = 2  # control row P: the plain gigafit (fit 2, 2 Gauss-Newton steps) with the same LUT recipe
        p, C, _, _ = gf.plain(b)
        out["P_c"], out["P_eta"] = (-p[:, 0] / gf.K_FF).numpy(), torch.asinh(p[:, 4]).numpy()
        out["P_err"] = gf.errors(p, b).numpy().astype(np.float32)
    return out


def run_set(name, n, chunk, keep_sig, procs):
    t0 = time.time()
    D = np.load(f"{DATA}/{name}.npz", allow_pickle=False)
    _D.clear()
    _D.update({k: D[k] for k in KEYS})
    N = len(_D["mk"]) if n is None else n
    if n is not None:
        rng = np.random.default_rng(0)
        ix = np.sort(rng.choice(len(_D["mk"]), n, replace=False))
        _D.update({k: v[ix] for k, v in _D.items()})
    jobs = [(i, min(i + chunk, N), keep_sig) for i in range(0, N, chunk)]
    with Pool(procs) as p:
        res = p.map(work, jobs, chunksize=1)
    out = {k: np.concatenate([r[k] for r in res]) for k in res[0]}
    np.savez(f"{HERE}/out/{name}.npz", **out)
    print(name, N, "tracks", f"{time.time() - t0:.0f} s", flush=True)
    return out


if __name__ == "__main__":
    procs = int(os.environ.get("RK_PROCS", 40))
    ntrain = int(sys.argv[sys.argv.index("--ntrain") + 1]) if "--ntrain" in sys.argv else None
    os.makedirs(f"{HERE}/out", exist_ok=True)
    for nm in ("test_prompt", "test_disp"):
        run_set(nm, None, 512, True, procs)
    tr = run_set("train_disp", ntrain, 4096, False, procs)
    lut = {}
    for r in list(ROWS) + ["P"]:
        lut[r] = {}
        for i, t in enumerate(gf.PAR):
            edges, med = kfr.lut_fit(tr[r + "_err"][:, i].astype(np.float64), tr[r + "_c"], tr[r + "_eta"])
            lut[r][t] = dict(edges=edges.tolist(), med={str(k): v for k, v in med.items()})
    json.dump(dict(n_train=len(tr["I1_c"]), lut=lut), open(f"{HERE}/out/lut.json", "w"))
    print("lut written", flush=True)
