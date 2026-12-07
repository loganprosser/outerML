"""bias study: the plain gigafit (FastFit seed + 2 weighted Gauss-Newton steps, gf.plain, float64) on reco and on SIM hits, plus the same with lin.py's one-hit removal
(largest per-hit chi2 above CUT = 11, then one more step; needs >= 5 hits) -> data/fit_{name}_{reco|sim}.npz:
  p [n,5] perigee (kappa, phi0, d, z0, tanl), e [n,5] errors (estimate - truth; d0 um, z0 mm, phi mrad, pT % of pT, eta 1e-4; gf.errors), sig [n,5] predicted sigma, chi [n], chi_hit [n,6],
  ok (gf.cache criteria), p_rm / e_rm / removed (hit index or -1)
Run: bash run.sh fit_all.py [names...]    (8 torch threads)"""
import sys
from pathlib import Path

import numpy as np
import torch

import gf as G

HERE = Path(__file__).resolve().parent
M = HERE.parent
CUT = 11.0
torch.set_num_threads(8)


def fit_chunk(c):
    p, C, chi, s = G.plain(c)
    h, mk = c["h"], c["mk"]
    W = G.wmat(c["U"], c["lam"])
    P = G.helix(p, s)[0]
    r = (h - P) * mk[..., None]
    ch = (r[..., None, :] @ W @ r[..., None])[..., 0, 0] * mk
    i = ch.argmax(1)
    rm = (ch.max(1).values > CUT) & (mk.sum(1) >= 5)
    mk2 = mk.clone()
    mk2[torch.arange(len(h))[rm], i[rm]] = 0
    p2, _ = G.gn(p, s, h, W, mk2, None)
    p2 = torch.where(rm[:, None], p2, p)
    good = (G.seed(h, mk)[0][:, 0].abs() < 0.01) & (p[:, 2].abs() < 3) & (p[:, 3].abs() < 50)
    return dict(p=p, e=G.errors(p, c), sig=G.sigmas(p, C), chi=chi, chi_hit=ch, ok=good, p_rm=p2, e_rm=G.errors(p2, c), removed=torch.where(rm, i, -torch.ones_like(i)))


def run(path, nmax=None):
    b, _ = G.load(path, torch.device("cpu"))
    n = min(len(b["h"]), nmax or 10 ** 9)  # train_disp:43658 = the first copy of the 43,658 training tracks (the file holds 32 displaced / mirrored copies)
    with torch.no_grad():
        out = [fit_chunk(G.sub(b, slice(i, min(i + 8192, n)))) for i in range(0, n, 8192)]
    return {k: torch.cat([o[k] for o in out]).numpy() for k in out[0]}


def main():
    for arg in sys.argv[1:] or ["test_prompt", "test_disp", "hold_disp", "train_disp:43658"]:
        name, _, nmax = arg.partition(":")
        nmax = int(nmax) if nmax else None
        for kind, path in (("reco", M / "data" / f"{name}.npz"), ("sim", HERE / "data" / f"{name}_sim.npz")):
            if not path.exists():
                print("missing", path)
                continue
            r = run(path, nmax)
            r["ok"] = r["ok"] & np.isfinite(r["e"]).all(1)
            np.savez(HERE / "data" / f"fit_{name}_{kind}.npz", **r)
            s = lambda x: np.diff(np.nanpercentile(x, [15.87, 84.13])) / 2
            print(name, kind, "n", len(r["e"]), "ok", int(r["ok"].sum()), "s68 d0 z0 phi pt eta", [round(float(s(r["e"][:, j])[0]), 4) for j in range(5)],
                  "removed", float((r["removed"] >= 0).mean()), flush=True)


if __name__ == "__main__":
    main()
