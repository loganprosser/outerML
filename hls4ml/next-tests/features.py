"""Phase 2 of PLAN.md: view-pure input representations. Appends per-track features to the fpga-config data (columns 63+) and
defines the input sets that train_views.py trains. All features are functions of FastFit and the hit offsets the nets already
get; they only change the representation.

Per view (xy for d0, z for z0), with v the slot offsets [um] (xy offsets multiplied by the charge sign: d0 is signed relative
to the circle centre, so the same offset moves d0 the opposite way for the other charge; phase01.py):
  sgn   v (6), the signed offsets
  mom   v x p/100 GeV (6): multiple-scattering deflection ~ 1/p puts every track on one scale (xy: pT, z: p = pT cosh eta)
  kink  v_j - the straight line through its neighbours, at the present hits 2..5 (4): the kick at each middle layer
  inl   v_j - the line through the 2 innermost hits, at hits 3..6 (4), and that line's value at r = 0 (1): the linearised
        2-hit estimate (d0 / z0 shift from FastFit) and how far the outer hits wandered from it
  prod  products of the 3 innermost v with each other and with c (9): degree-2 'kernel' terms
Hits are taken in radial order of the present slots (a missing slot is skipped); a feature with no hits for it is 0.

Run from outerML (writes hls4ml/next-tests/data/*.npz; self-check: --check):
  python hls4ml/next-tests/features.py
Fill predicted shapes: --hat TAG [pt phi eta]
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FC = HERE.parent / "fpga-config"
N_BASE = 63
FF, ETA = [0, 1, 2, 3, 4], 1
LOC = lambda f: [35 + 4 * k + "rxzm".index(f) for k in range(6)]
CL = list(range(59, 63))
BLOCKS = [(f"{v}_{name}", n) for v in ("xy", "z") for name, n in (("sgn", 6), ("mom", 6), ("kink", 4), ("inl", 5), ("prod", 9))]
# the track's shape per view, in train.py's target units (pt: % of FastFit's curvature, phi: urad, eta: 1e-4): or_* the truth
# (oracle: how much a perfect shape is worth), hat_* the out-of-fold predictions of train2.py --crossfit shape nets (fill_hat)
SHAPE = ("pt", "phi", "eta")
BLOCKS += [(f"{kind}_{t}", 1) for kind in ("or", "hat") for t in SHAPE]
COL, at = {}, N_BASE
for name, n in BLOCKS:
    COL[name] = list(range(at, at + n))
    at += n
N_COL = at


def compact(v, m, r):
    """present hits first, in slot (radial) order"""
    i = np.argsort(~m, axis=1, kind="stable")
    g = lambda a: np.take_along_axis(a, i, 1)
    return g(v), g(r), np.arange(6)[None, :] < m.sum(1, keepdims=True)


def view_features(v, m, r, c, scale):
    v = np.where(m, v, 0.0)
    vc, rc, pc = compact(v, m, r)
    kink = np.zeros((len(v), 4))
    for j in range(1, 5):
        ok = pc[:, j + 1]
        w = (rc[:, j + 1] - rc[:, j]) / np.where(ok, rc[:, j + 1] - rc[:, j - 1], 1)
        kink[:, j - 1] = np.where(ok, vc[:, j] - (w * vc[:, j - 1] + (1 - w) * vc[:, j + 1]), 0)
    slope = (vc[:, 1] - vc[:, 0]) / (rc[:, 1] - rc[:, 0])
    inl = np.zeros((len(v), 5))
    inl[:, 0] = vc[:, 0] - slope * rc[:, 0]  # the line through the 2 innermost hits, at r = 0
    for j in range(2, 6):
        inl[:, j - 1] = np.where(pc[:, j], vc[:, j] - (vc[:, 0] + slope * (rc[:, j] - rc[:, 0])), 0)
    s = vc[:, :3]
    cn = c / np.std(c)
    prod = np.c_[s[:, 0] * s[:, 0], s[:, 1] * s[:, 1], s[:, 2] * s[:, 2], s[:, 0] * s[:, 1], s[:, 0] * s[:, 2], s[:, 1] * s[:, 2],
                 s * cn[:, None]]
    return [v, v * scale[:, None] / 100, kink, inl, prod]


def build(d, k):
    X = d["X"][:, :N_BASE]
    L = X[:, 35:59].reshape(-1, 6, 4)
    r, m = L[:, :, 0], L[:, :, 3] > 0.5
    c = X[:, 0]
    pt = k / np.abs(c)
    xy = view_features(L[:, :, 1] * np.sign(c)[:, None], m, r, c, pt)
    z = view_features(L[:, :, 2], m, r, c, pt * np.cosh(X[:, ETA]))
    wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
    oracle = np.c_[100 * (np.abs(d["c_t"] / c) - 1), 1e6 * wrap(d["phi_t"] - X[:, 2]), 1e4 * (d["eta_t"] - X[:, ETA])]
    return np.c_[X, np.concatenate(xy + z, 1), oracle, np.zeros((len(X), len(SHAPE)))]


def fill_hat(tag, targets=SHAPE):
    """write the out-of-fold shape predictions of train2.py --crossfit (results/crossfit_{tag}_{target}.npz) into hat_*"""
    for t in targets:
        P = np.load(HERE / "results" / f"crossfit_{tag}_{t}.npz")
        for name in ("test_prompt", "test_disp", "hold_disp", "train_disp"):
            f = HERE / "data" / f"{name}.npz"
            d = dict(np.load(f))
            d["X"][:, COL[f"hat_{t}"][0]] = P[name]
            np.savez(f, **d)
        print(f"hat_{t}: filled from crossfit_{tag}_{t}", flush=True)


def sets():
    base_xy, base_z = FF + LOC("m"), FF + LOC("m")
    S = {}
    for v, tgt, base, pure, old in (("xy", "d0", base_xy, [0, 2, 3], "x"), ("z", "z0", base_z, [1, 4], "z")):
        c = lambda *names: sum((COL[f"{v}_{n}"] for n in names), [])
        S[f"{tgt}_old_{v}"] = FF + LOC(old) + LOC("m")  # fpga-config ff_xy / ff_z (unsigned offsets)
        S[f"{tgt}_old_cl"] = FF + CL  # fpga-config ff_cl, the current pick
        S[f"{tgt}_A"] = base + c("sgn")  # signed offsets, both views' FastFit
        S[f"{tgt}_A_pure"] = pure + LOC("m") + c("sgn")  # only this view's FastFit numbers
        S[f"{tgt}_B"] = base + c("sgn", "mom")
        S[f"{tgt}_C"] = base + c("sgn", "kink")
        S[f"{tgt}_D"] = base + c("inl")
        S[f"{tgt}_E"] = base + c("sgn", "prod")
        S[f"{tgt}_F"] = base + COL[f"{v}_sgn"][:3] + COL[f"{v}_kink"][:1] + COL[f"{v}_inl"][:1]  # inner 3 hits only
        S[f"{tgt}_ALL"] = base + c("sgn", "mom", "kink", "inl", "prod") + CL
    # shape per view: oracle (truth) and predicted (hat), added to the pick (FastFit + inner-hit fits) and to inner-only (F)
    o = lambda kind, *ts: [COL[f"{kind}_{t}"][0] for t in ts]
    for kind in ("or", "hat"):
        S[f"d0_cl_{kind}c"] = FF + CL + o(kind, "pt")
        S[f"d0_cl_{kind}cphi"] = FF + CL + o(kind, "pt", "phi")
        S[f"d0_F_{kind}cphi"] = S["d0_F"] + o(kind, "pt", "phi")
        S[f"z0_cl_{kind}eta"] = FF + CL + o(kind, "eta")
        S[f"z0_F_{kind}eta"] = S["z0_F"] + o(kind, "eta")
    S["d0_cl_orphi"] = FF + CL + o("or", "phi")
    S["shape_local_cl"] = FF + list(range(35, 59)) + CL  # fpga-config ff_local_cl: the inputs of the shape nets
    S["shape_local"] = FF + list(range(35, 59))  # fpga-config ff_local: the inputs of the chosen FPGA pT net (8x8)
    return S


SETS = sets()


def check():
    """a straight line of offsets has zero kinks and its own r = 0 intercept; the linearised 2-hit d0 shift follows classic.py"""
    r = np.tile(np.array([25.0, 37, 52, 67, 85, 107]), (3, 1))
    v = 2.0 + 0.1 * r
    m = np.ones_like(r, bool)
    m[2, 5] = False
    f = view_features(v, m, r, np.array([1.0, -2, 3]), np.ones(3))
    assert np.allclose(f[2], 0) and np.allclose(f[3][:, 0], 2.0) and np.allclose(f[3][:, 1:], 0), (f[2], f[3])
    d = np.load(FC / "data" / "test_prompt.npz")
    k = float(np.median(d["pt"] * np.abs(d["c_t"])))
    X = build(d, k)
    corr = np.corrcoef(X[:, COL["xy_inl"][0]], d["X"][:, 59])[0, 1]
    corr_z = np.corrcoef(X[:, COL["z_inl"][0]], d["X"][:, 61])[0, 1]
    print(f"check: linearised 2-hit shift vs classic.py: d0 corr {corr:+.3f}, z0 corr {corr_z:+.3f}")
    assert abs(corr) > 0.9 and abs(corr_z) > 0.9


def main():
    (HERE / "data").mkdir(exist_ok=True)
    tr = np.load(FC / "data" / "train_disp.npz")
    k = float(np.median(tr["pt"] * np.abs(tr["c_t"])))
    for name in ("test_prompt", "test_disp", "hold_disp", "train_disp"):
        d = dict(np.load(FC / "data" / f"{name}.npz"))
        d["X"] = build(d, k)
        assert d["X"].shape[1] == N_COL and np.isfinite(d["X"]).all(), name
        np.savez(HERE / "data" / f"{name}.npz", **d)
        print(f"{name}: {d['X'].shape}", flush=True)


if __name__ == "__main__":
    if "--check" in sys.argv:
        check()
    elif "--hat" in sys.argv:
        i = sys.argv.index("--hat")
        fill_hat(sys.argv[i + 1], sys.argv[i + 2:] or SHAPE)
    else:
        main()
