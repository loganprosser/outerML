"""bias study: gf.py with the field-corrected fit as 'the plain fit' (so NN3, trained on the fixed fit, shows what is left for a net).  gf.py is imported, not edited:
gf.plain is replaced by the fixed fit (FIXMODE=fix: hits minus the field displacement in both Gauss-Newton steps; FIXMODE=fixrm: + lin.py's one-hit removal) and gf.frame_res by the same on
field-corrected hits (the NN3 residual inputs).  Usage = gf.py's:  FIXMODE=fix bash run.sh gf_fixed.py DATA_DIR --cfg 3 --target pt --hidden 16 16 --seed 1 --out runs/NAME [--check --device cpu]
(--check: the fixed fit's 1 sigma on the test set, no training; expected pT 3.2994 on test_disp (after the rot fix))"""
import os

import torch

import field as FL
import gf as G

MODE = os.environ.get("FIXMODE", "fix")
assert MODE in ("fix", "fixrm"), MODE
TAB = FL.tables(FL.load_table())
_frame_res = G.frame_res


def _delta(p, s, mk):
    d = FL.delta_closed(p, s * mk, TAB)
    return torch.cat([d, torch.zeros_like(d[..., :1])], -1) * mk[..., None]


def plain_fixed(b):
    h, mk = b["h"], b["mk"]
    W = G.wmat(b["U"], b["lam"])
    p, s = G.seed(h, mk)
    for _ in range(G.N_GN):
        p, s = G.gn(p, s, h - _delta(p, s, mk), W, mk, None)
    mkf = mk
    if MODE == "fixrm":
        hh = h - _delta(p, s, mk)
        r = (hh - G.helix(p, s)[0]) * mk[..., None]
        ch = (r[..., None, :] @ W @ r[..., None])[..., 0, 0] * mk
        i = ch.argmax(1)
        rm = (ch.max(1).values > 11.0) & (mk.sum(1) >= 5)
        mk2 = mk.clone()
        mk2[torch.arange(len(h), device=h.device)[rm], i[rm]] = 0
        p2, _ = G.gn(p, s, h - _delta(p, s, mk2), W, mk2, None)
        p = torch.where(rm[:, None], p2, p)
        mkf = mk2
    Np, _, _, _, _, chi = G.normal(p, s, h - _delta(p, s, mkf), W, mkf, None)
    return p, G.solve(Np, torch.zeros_like(p))[1], chi, s


def frame_res_fixed(p, s, h, mk):
    return _frame_res(p, s, h - _delta(p, s, mk), mk)


G.plain, G.frame_res = plain_fixed, frame_res_fixed

if __name__ == "__main__":
    G.main()
