"""verifier: (1) recompute the fit variants with the CURRENT gfu.py on both test sets and compare per track with fits.npz;
(2) U3 = fits.npz U2 + lut.json applied with my own key code; (3) row track counts / finite counts; (4) 1 sigma of every row from fits.npz/ref.npz.
Run: bash ../run.sh verify/v_refit.py   (cwd upgrade/)"""
import json
import sys
from multiprocessing import Pool

import numpy as np
import torch

sys.path.insert(0, "..")
import gfu as G

KEYS = ("h", "mk", "U", "lam", "radl", "sens")
TRUTH = ("d0", "z0", "c_t", "eta_t", "phi_t", "rot")
_D = {}


def s68(e):
    e = e[np.isfinite(e)]
    return float(np.diff(np.percentile(e, [15.87, 84.13]))[0] / 2)


def run(a):
    i, j, spec, nl = a
    torch.set_num_threads(1)
    G.NL[0] = nl
    D, O = _D["D"], _D["O"]
    b = {k: torch.tensor(D[k][i:j], dtype=G.f64) for k in KEYS} | {k: torch.tensor(O[k][i:j], dtype=G.f64) for k in TRUTH}
    b = G.prep(b)
    with torch.no_grad():
        p, C, chi, s, mk = G.plain(b, spec)
        return G.errors(p, b).numpy(), (-p[:, 0] / G.K_FF).numpy(), torch.asinh(p[:, 4]).numpy()


def main():
    F = np.load("fits.npz")
    out = {}
    for name in ("test_prompt", "test_disp"):
        O = dict(np.load(f"../data/{name}.npz"))
        for spec, fn in (("U0", ""), ("U1", ""), ("U2", ""), ("U2L", ""), ("U4", "_oneper"), ("U4b", "_oneper")):
            D = dict(np.load(f"data/{name}{fn}.npz"))
            nl = int((D["mk"] * (1 - D["sens"])).sum(1).max())
            _D.update(D=D, O=O)
            n = len(D["mk"])
            with Pool(12) as pool:
                r = pool.map(run, [(i, min(i + 2048, n), spec, nl) for i in range(0, n, 2048)])
            e = np.concatenate([x[0] for x in r])
            c = np.concatenate([x[1] for x in r])
            et = np.concatenate([x[2] for x in r])
            ref = F[f"{name}|{spec}|e"]
            d = np.abs(e - ref)
            out[f"{name}|{spec}"] = dict(n=n, finite=int(np.isfinite(e).all(1).sum()), maxdiff=np.nanmax(d, 0).tolist(),
                                         c_maxdiff=float(np.nanmax(np.abs(c - F[f"{name}|{spec}|c"]))), eta_maxdiff=float(np.nanmax(np.abs(et - F[f"{name}|{spec}|eta"]))),
                                         s68=[s68(e[:, k]) for k in range(5)], nl=nl)
            print(name, spec, out[f"{name}|{spec}"], flush=True)
    # U3 from lut.json, my own key code
    L = json.load(open("lut.json"))
    for name in ("test_prompt", "test_disp"):
        e2, c, eta = F[f"{name}|U2|e"], F[f"{name}|U2|c"], F[f"{name}|U2|eta"]
        u3 = np.empty_like(e2)
        for k, t in enumerate(G.PAR):
            edges = np.array(L[t]["edges"])
            oc = np.searchsorted(edges, np.abs(c))
            key = np.where(c > 0, 1000, 0) + np.minimum(np.floor(np.abs(eta) / 0.2), 13).astype(int) * 10 + oc
            m = np.array([L[t]["table"].get(str(int(u)), 0.0) for u in key])
            miss = int(sum(str(int(u)) not in L[t]["table"] for u in key))
            u3[:, k] = 100 * ((1 + e2[:, k] / 100) / (1 + m / 100) - 1) if t == "pt" else e2[:, k] - m
            out[f"{name}|U3|{t}|missing_keys"] = miss
        out[f"{name}|U3"] = dict(maxdiff=np.nanmax(np.abs(u3 - F[f"{name}|U3|e"]), 0).tolist(), s68=[s68(u3[:, k]) for k in range(5)])
        print(name, "U3", out[f"{name}|U3"], flush=True)
    out["lut_n"] = {t: L[t]["n"] for t in L}
    R = np.load("ref.npz")
    out["ref_counts"] = {k: [int(R[k].shape[0]), int(np.isfinite(R[k]).all(1).sum())] for k in R.files}
    out["fits_counts"] = {k: [int(F[k].shape[0]), int(np.isfinite(F[k]).all(1).sum())] for k in F.files if k.endswith("|e")}
    json.dump(out, open("verify/v_refit.json", "w"), indent=1, default=float)
    print("lut n", out["lut_n"])
    print("ref counts", out["ref_counts"])
    print("fits counts", out["fits_counts"])


if __name__ == "__main__":
    main()
