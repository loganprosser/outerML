"""manual-gigafitter/upgrade: per-track errors of the fit variants (no nets) on manual-gigafitter's test tracks, and the 0-DSP lookup table of U3.
  fits.npz       '{set}|{variant}|e' [N,5] = estimate - truth in report units (d0 um, z0 mm, phi mrad, pT % of pT, eta 1e-4), set = test_prompt / test_disp, variant U0 U1 U2 U2L U3 U4 U4b;
                 '{set}|{variant}|c', '|eta': the fit's FastFit-convention c and eta (the LUT's key); '{set}|{variant}|drop': 1 where a hit was removed
  lut.json       U3's table: per target the key -> median error of the TRAINING tracks (train_disp, U2 fit; z0: un-mirrored copies only), as reco-study/analyze.py lut():
                 key = (charge of c > 0) x 1000 + min(|eta| // 0.2, 13) x 10 + octile of |c| (edges: training quantiles); correction: e - median (pT: (1 + e/100) / (1 + median/100) - 1)
Run:  bash run.sh fits_upgrade.py [--procs 24]     (CPU only, one thread per process)"""
import argparse
import json
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

import gfu as G

HERE = Path(__file__).resolve().parent
KEYS = ("h", "mk", "U", "lam", "radl", "sens")
TRUTH = ("d0", "z0", "c_t", "eta_t", "phi_t", "rot")
_D = {}


def batch(D, O, i, j, dev="cpu"):
    b = {k: torch.tensor(D[k][i:j], dtype=G.f64) for k in KEYS} | {k: torch.tensor(O[k][i:j], dtype=G.f64) for k in TRUTH}
    return G.prep(b)


def run(task):
    """U2 on a slice of train_disp -> errors [n,5], c, eta"""
    i, j, spec = task
    torch.set_num_threads(1)
    b = batch(_D["D"], _D["O"], i, j)
    with torch.no_grad():
        p, C, chi, s, mk = G.plain(b, spec)
        return G.errors(p, b).numpy(), (-p[:, 0] / G.K_FF).numpy(), torch.asinh(p[:, 4]).numpy(), ((b["mk"] - mk).amax(1) > 0).numpy()


def errors_of(D, O, spec, procs, size=4096):
    _D.update(D=D, O=O)
    with Pool(procs) as pool:  # forked after the data are in _D (and G.NL is set)
        out = pool.map(run, [(i, min(i + size, len(D["mk"])), spec) for i in range(0, len(D["mk"]), size)], chunksize=1)
    return [np.concatenate([o[k] for o in out]) for k in range(4)]


def keys(c, eta, edges):
    return (c > 0) * 1000 + np.minimum(np.abs(eta) // 0.2, 13).astype(int) * 10 + np.searchsorted(edges, np.abs(c))


def fit_lut(e, c, eta, rows):
    """median error per key of the training rows; edges = octiles of |c| over the same rows"""
    ok = rows & np.isfinite(e) & np.isfinite(c) & np.isfinite(eta)
    edges = np.quantile(np.abs(c[ok]), np.linspace(0, 1, 9)[1:-1])
    k = keys(c[ok], eta[ok], edges)
    return dict(edges=edges.tolist(), table={int(u): float(np.median(e[ok][k == u])) for u in np.unique(k)}, n=int(ok.sum()))


def apply_lut(L, e, c, eta, t):
    k = keys(c, eta, np.array(L["edges"]))
    m = np.array([L["table"].get(int(u), 0.0) for u in k])
    return 100 * ((1 + e / 100) / (1 + m / 100) - 1) if t == "pt" else e - m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=24)
    ap.add_argument("--no-lut", action="store_true")
    a = ap.parse_args()
    out = {}
    if True:
        for name in ("test_prompt", "test_disp"):
            O = dict(np.load(G.OLD / f"{name}.npz"))
            for spec in ("U0", "U1", "U2", "U2L"):
                D = dict(np.load(HERE / "data" / f"{name}.npz"))
                e, c, eta, dr = errors_of(D, O, spec, a.procs)
                out |= {f"{name}|{spec}|e": e, f"{name}|{spec}|c": c, f"{name}|{spec}|eta": eta, f"{name}|{spec}|drop": dr}
            for spec in ("U4", "U4b"):
                D = dict(np.load(HERE / "data" / f"{name}_oneper.npz"))
                G.NL[0] = int((D["mk"] * (1 - D["sens"])).sum(1).max())
                e, c, eta, dr = errors_of(D, O, spec, a.procs)
                out |= {f"{name}|{spec}|e": e, f"{name}|{spec}|c": c, f"{name}|{spec}|eta": eta, f"{name}|{spec}|drop": dr}
            G.NL[0] = 6
            print(name, {s: [round(G.s68(out[f"{name}|{s}|e"][:, i]), 4) for i in range(5)] for s in ("U0", "U1", "U2", "U2L", "U4", "U4b")}, flush=True)
        if not a.no_lut:
            O = dict(np.load(G.OLD / "train_disp.npz"))
            D = dict(np.load(HERE / "data" / "train_disp.npz"))
            e, c, eta, dr = errors_of(D, O, "U2", a.procs)
            print("train U2 fits:", len(e), "non-finite", int((~np.isfinite(e)).any(1).sum()), "hit removed on", float(dr.mean()), flush=True)
            mirror = O["mirror"].astype(bool)
            L = {t: fit_lut(e[:, i], c, eta, ~mirror if t == "z0" else np.ones(len(e), bool)) for i, t in enumerate(G.PAR)}
            json.dump(L, open(HERE / "lut.json", "w"))
            for name in ("test_prompt", "test_disp"):
                out |= {f"{name}|U3|e": np.stack([apply_lut(L[t], out[f"{name}|U2|e"][:, i], out[f"{name}|U2|c"], out[f"{name}|U2|eta"], t) for i, t in enumerate(G.PAR)], 1)}
                print(name, "U3", [round(G.s68(out[f"{name}|U3|e"][:, i]), 4) for i in range(5)], flush=True)
    np.savez(HERE / "fits.npz", **out)


if __name__ == "__main__":
    main()
