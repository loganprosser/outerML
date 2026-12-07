"""bias study: the gigafit with the field correction inside fit 2: the same FastFit seed and the same 2 weighted Gauss-Newton steps (gf.seed / gf.gn), but every step fits the hits minus the
first-order field displacement delta of field.py computed at that step's starting helix (steps: seed -> p1 -> p2).  No parameter is added, no net.
Variants:  'fix'  = delta in both steps (closed form: tables F, Gam),  'fixE' = fix + the energy-loss term, 'fixrm' = fix + lin.py's one-hit removal, 'fix_last' = delta only in step 2,  'fix_quad' = delta by quadrature (accuracy check), 'plain' = gf.plain.
-> data/fix_{name}_{kind}.npz  (p, e per variant for the 5 parameters, ok)      Run: bash run.sh fixed_fit.py [names...]"""
import sys
from pathlib import Path

import numpy as np
import torch

import field as FL
import gf as G

HERE = Path(__file__).resolve().parent
M = HERE.parent
torch.set_num_threads(8)
f64 = torch.float64


def fit_fix(b, tab, mode="fix", e0=0.0):
    h, mk, U, lam = b["h"], b["mk"], b["U"], b["lam"]
    W = G.wmat(U, lam)
    p, s = G.seed(h, mk)
    dfun = (lambda p_, s_: FL.delta_closed(p_, s_, tab) + (FL.delta_eloss(p_, s_, e0) if mode == "fixE" else 0)) if mode != "quad" else (lambda p_, s_: FL.delta_quad(p_, s_, lambda z: FL.interp(z, tab[0], tab[1])))
    for i in range(G.N_GN):
        use = (mode in ("fix", "fixE", "quad", "fixrm")) or (mode == "last" and i == G.N_GN - 1)
        hh = h
        if use:
            d = dfun(p, s * mk)
            hh = h - torch.cat([d, torch.zeros_like(d[..., :1])], -1) * mk[..., None]
        p, s = G.gn(p, s, hh, W, mk, None)
    if mode == "fixrm":  # lin.py's rule on the field-corrected hits: drop the hit with the largest chi2 if above CUT = 11 (>= 5 hits), one more step
        d = dfun(p, s * mk)
        hh = h - torch.cat([d, torch.zeros_like(d[..., :1])], -1) * mk[..., None]
        r = (hh - G.helix(p, s)[0]) * mk[..., None]
        ch = (r[..., None, :] @ W @ r[..., None])[..., 0, 0] * mk
        i = ch.argmax(1)
        rm = (ch.max(1).values > 11.0) & (mk.sum(1) >= 5)
        mk2 = mk.clone()
        mk2[torch.arange(len(h), device=h.device)[rm], i[rm]] = 0
        d = dfun(p, s * mk2)
        hh = h - torch.cat([d, torch.zeros_like(d[..., :1])], -1) * mk2[..., None]
        p2, _ = G.gn(p, s, hh, W, mk2, None)
        p = torch.where(rm[:, None], p2, p)
    return p


def run(path, coef, modes, nmax=None, e0=0.0):
    b, _ = G.load(path, torch.device("cpu"))
    n = min(len(b["h"]), nmax or 10 ** 9)
    tab = FL.tables(coef)
    out = {m: [] for m in modes}
    with torch.no_grad():
        for i in range(0, n, 8192):
            c = G.sub(b, slice(i, min(i + 8192, n)))
            for m in modes:
                p = G.plain(c)[0] if m == "plain" else fit_fix(c, tab, m, e0)
                out[m].append(G.errors(p, c))
    return {m: torch.cat(v).numpy() for m, v in out.items()}


if __name__ == "__main__":
    coef, e0 = FL.load_table(), FL.load_e0()
    for arg in sys.argv[1:] or ["test_prompt", "test_disp"]:
        name, _, nmax = arg.partition(":")  # train_disp:43658 = the first copy of the training tracks
        nmax = int(nmax) if nmax else None
        for kind, path in (("reco", M / "data" / f"{name}.npz"), ("sim", HERE / "data" / f"{name}_sim.npz")):
            r = run(path, coef, ["plain", "fix", "fixE", "fixrm", "last", "quad"] if not nmax else ["plain", "fix", "fixE"], nmax, e0)
            np.savez(HERE / "data" / f"fix_{name}_{kind}.npz", **{f"e_{m}": v for m, v in r.items()})
            s = lambda x: float(np.diff(np.nanpercentile(x, [15.87, 84.13]))[0] / 2)
            print(name, kind, {m: [round(s(v[:, j]), 4) for j in range(5)] for m, v in r.items()}, flush=True)
