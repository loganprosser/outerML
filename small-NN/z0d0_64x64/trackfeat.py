"""More track information for the d0 net, on top of hitfeat.py. Groups (columns appended after hitfeat, see GROUPS):
  kernel : explicit nonlinear maps of FastFit c, eta: |c|, c^2, cot(theta), cosh(eta), |eta|, c*cosh(eta), 7 Gaussian RBFs in |eta|
  fitq   : rms / max |circle residual|, rms / max |z residual| [um]
  zres   : per-hit z residual to a straight line z(s) in arc length [um] (0 for a missing hit)
  geom   : hit radii r1..r6 [cm] (0 if missing), first radius, lever arm r_last - r_first
  loo    : leave-one-out FastFit d0 minus full FastFit d0, per hit slot [um] (0 if missing or < 4 hits)
  taubin : Taubin circle fit minus FastFit's Kasa fit, d0 [um] and c [1/GeV] (0 for 3 hits, where they are equal)
Computed from the unrotated CSV hits (hitfeat.raw_hits). For a displaced copy the hits are shifted first
(displace.shift_hits, same delta as displace.displace), so every feature is exact there too. Cached per delta.
geom CANNOT be tested on displaced copies (train.load refuses it): shifted radii leave the barrel layers by ~delta*r/2R, which
real hits never do, and unshifted radii + the circle fit give back the original FastFit d0, hence delta. Either way the net
reads the synthetic shift (prompt slope 0.10 / 0.30 instead of ~0.7). Only translation-invariant features are testable this way.
"""
import hashlib
from pathlib import Path

import numpy as np

from displace import shift_hits
from hitfeat import raw_hits
from pipeline import build_hit_groups
from pipeline_full import fit_helix_xyz_pca_linearized

HERE = Path(__file__).resolve().parent
RBF = np.round(np.arange(0.2, 2.7, 0.4), 1)
GROUPS = {
    "kernel": ["abs_c", "c2", "cot", "cosh", "abs_eta", "c_cosh"] + [f"rbf{c}" for c in RBF],
    "fitq": ["rms_xy", "max_xy", "rms_z", "max_z"],
    "zres": [f"zres{k}" for k in range(1, 7)],
    "geom": [f"r{k}" for k in range(1, 7)] + ["r_first", "lever"],
    "loo": [f"loo{k}" for k in range(1, 7)],
    "taubin": ["taubin_d0", "taubin_c"],
}
NAMES = [n for g in GROUPS.values() for n in g]
FIRST_COL = 48  # after x_full (35) + hitfeat (13)
COLS = {g: list(range(FIRST_COL + NAMES.index(n[0]), FIRST_COL + NAMES.index(n[0]) + len(n))) for g, n in GROUPS.items()}


def kasa(xy):
    A = np.column_stack([xy[:, 0], xy[:, 1], np.ones(len(xy))])
    a, b, c = np.linalg.lstsq(A, -(xy ** 2).sum(1), rcond=None)[0]
    xc, yc = -a / 2, -b / 2
    return xc, yc, np.sqrt(max(xc ** 2 + yc ** 2 - c, 1e-12))


def taubin(xy):
    """Taubin circle fit, SVD form (Chernov, 'Circular and linear regression', 2010)."""
    m = xy.mean(0)
    X = xy - m
    Z = (X ** 2).sum(1)
    zm = Z.mean()
    M = np.column_stack([(Z - zm) / (2 * np.sqrt(zm)), X[:, 0], X[:, 1]])
    A = np.linalg.svd(M, full_matrices=False)[2][-1]
    a0 = A[0] / (2 * np.sqrt(zm))
    xc, yc = -A[1] / (2 * a0) + m[0], -A[2] / (2 * a0) + m[1]
    return xc, yc, np.sqrt(A[1] ** 2 + A[2] ** 2 + 4 * a0 ** 2 * zm) / (2 * abs(a0))


def compute(x_hits):
    groups = build_hit_groups()
    out = np.zeros((len(x_hits), len(NAMES)), np.float32)
    col = {n: i for i, n in enumerate(NAMES)}
    for i, row in enumerate(x_hits):
        slots = [k for k, g in enumerate(groups) if row[g["mask"]] > 0.5]
        hits = np.array([[row[groups[k]["x"]], row[groups[k]["y"]], row[groups[k]["z"]]] for k in slots], dtype=float)
        n = len(hits)
        if n < 3:
            continue
        ff = fit_helix_xyz_pca_linearized(hits)
        c, eta, sign = float(ff[0]), float(ff[1]), (-1.0 if ff[0] < 0 else 1.0)
        out[i, col["abs_c"]:col["c_cosh"] + 1] = abs(c), c * c, np.sinh(eta), np.cosh(eta), abs(eta), c * np.cosh(eta)
        out[i, col["rbf0.2"]:col["rbf0.2"] + len(RBF)] = np.exp(-0.5 * ((abs(eta) - RBF) / 0.3) ** 2)
        xc, yc, R = kasa(hits[:, :2])
        res = 1e4 * (np.hypot(hits[:, 0] - xc, hits[:, 1] - yc) - R)
        ang = np.unwrap(np.arctan2(hits[:, 1] - yc, hits[:, 0] - xc))
        s = R * (ang - ang[0])
        zr = 1e4 * (hits[:, 2] - np.polyval(np.polyfit(s, hits[:, 2], 1), s))
        out[i, col["rms_xy"]:col["max_z"] + 1] = np.sqrt(np.mean(res ** 2)), np.abs(res).max(), np.sqrt(np.mean(zr ** 2)), np.abs(zr).max()
        r = np.hypot(hits[:, 0], hits[:, 1])
        for k, zk, rk in zip(slots, zr, r):
            out[i, col["zres1"] + k] = zk
            out[i, col["r1"] + k] = rk
        out[i, col["r_first"]], out[i, col["lever"]] = r[0], r[-1] - r[0]
        if n >= 4:
            for j, k in enumerate(slots):
                try:
                    out[i, col["loo1"] + k] = 1e4 * (fit_helix_xyz_pca_linearized(np.delete(hits, j, 0))[3] - ff[3])
                except ValueError:
                    pass
            xt, yt, Rt = taubin(hits[:, :2])
            # FastFit: d0 = sign * (R - |centre|), c = sign / (k R); report Taubin - Kasa in the same convention
            out[i, col["taubin_d0"]] = 1e4 * sign * ((Rt - np.hypot(xt, yt)) - (R - np.hypot(xc, yc)))
            out[i, col["taubin_c"]] = c * (R / Rt - 1.0)
    return out


def load_features(csv, arrays, delta_cm=None):
    """[n_used, len(NAMES)]; delta_cm = per-track d0 shift of a displaced copy (None = prompt)."""
    key = "prompt" if delta_cm is None else hashlib.md5(np.asarray(delta_cm, np.float64).tobytes()).hexdigest()[:10]
    cache = HERE / "results" / f"trackfeat_{key}.npz"
    if cache.exists():
        return np.load(cache)["features"]
    raw = raw_hits(csv)
    assert len(raw) == arrays["n_used"]
    if delta_cm is not None:
        raw = shift_hits(raw.astype(np.float64), arrays["y_truth_raw"], delta_cm)  # raw frame + raw truth phi, as in displace.__main__
    f = compute(raw)
    np.savez_compressed(cache, features=f, names=np.array(NAMES))
    return f
