"""Datasets for 'do the hits add d0 signal beyond FastFit?' (equal-size nets, hls4ml/hits-signal/).

Inputs per track (canonical frame: hits rotated so the innermost hit is at phi = 0, as in small-NN):
  ff    : FastFit c, eta, phi, d0, z0 (5)
  raw   : per hit slot x, y, z, r [cm], mask (30), the small-NN 'hits' block
  local : per hit slot r [cm], distance to the FastFit circle [um], z residual to the FastFit z(s) line [um], mask (24).
          Lossless: with ff and the slot order, every hit is recoverable from these. The d0 information sits in um
          deviations of ~100 cm coordinates; 'local' shows the same numbers on a um scale.
Regimes:
  prompt : the real tracks (+ a z-mirrored copy of each training track: z -> -z, eta -> -eta, z0 -> -z0 is an exact symmetry)
  disp   : flat d0 prior, delta ~ U(-2, 2) mm, K fresh draws per training track (odd draws z-mirrored).
           Re-propagated, not rigidly shifted (the rigid shift moves barrel hits off their layer radius, which leaks delta):
           a barrel hit (|z| < Z_DISK) keeps its radius exactly: it is rotated about the beam axis by the change in the
           helix's azimuth at that radius and moved in z by the change in the helix's z there; a disk hit keeps its z and
           moves with the circle (at fixed z the arc length is unchanged, so this is exact). Either way the hit keeps its
           scatter off the helix.
Test tracks: the 12,126 rng-42 test tracks of all earlier studies. Holdout for early stopping: 10% of the training tracks.
Writes data/{name}.npz. Self-check: --check.

Run from outerML:
  PYTHONPATH=small-NN:small-NN/z0d0_64x64 ../SimToRecoDL/venv/bin/python hls4ml/hits-signal/data.py [--check]
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from pipeline import build_hit_groups
from pipeline_full import PCA_C_TO_R_INV, _estimate_s_pca, _signed_arc_lengths, fit_helix_xyz_pca_linearized

HERE = Path(__file__).resolve().parent
OUT = HERE / "data"
Z_DISK = 120.0  # cm: barrel |z| < 115, first disk at 128
W_CM = 0.2
K = 32  # displaced draws per training track
GROUPS = build_hit_groups()
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi


def circle(p):
    """Circle centre, radius, curvature sign of [c, eta, phi, d0, z0] in FastFit's convention (pipeline_full)."""
    sign = -1.0 if p[0] < 0 else 1.0
    R = 1 / (PCA_C_TO_R_INV * abs(p[0]))
    phig = p[2] - np.pi if sign < 0 else p[2]
    u = np.array([np.sin(phig), -np.cos(phig)])  # origin -> centre (displace.centre_dir)
    return (R - sign * p[3]) * u, R, sign, u


def at_radius(C, R, r, near):
    """Point of circle (C, R) at distance r from the origin, the one of the two nearest `near`; None if they do not meet."""
    D = np.linalg.norm(C)
    a = (D * D + r * r - R * R) / (2 * D)
    if r * r < a * a:
        return None
    u = C / D
    v = np.array([-u[1], u[0]])
    h = np.sqrt(r * r - a * a)
    p, q = a * u + h * v, a * u - h * v
    return p if np.linalg.norm(p - near) < np.linalg.norm(q - near) else q


def repropagate(hits, truth, delta):
    """Hits of the same track with true d0 -> d0 + delta (cm); see the module docstring. Returns (hits, n_fallback)."""
    C, R, sign, u = circle(truth)
    t = -sign * delta * u  # the centre moves along origin->centre; d0 changes by delta (as displace.shift_hits)
    tanl = np.sinh(truth[1])
    th = np.arctan2(hits[:, 1] - C[1], hits[:, 0] - C[0])
    orient = 1.0 if wrap(th[-1] - th[0]) > 0 else -1.0  # direction of motion around the centre
    out, bad = hits.copy(), 0
    for i, h in enumerate(hits):
        if abs(h[2]) >= Z_DISK:
            out[i, :2] += t
            continue
        r = np.hypot(h[0], h[1])
        P = at_radius(C, R, r, h[:2])
        P2 = None if P is None else at_radius(C + t, R, r, P)
        if P2 is None:  # does not reach this radius any more (never seen in practice): rigid shift
            out[i, :2] += t
            bad += 1
            continue
        dphi = np.arctan2(P2[1], P2[0]) - np.arctan2(P[1], P[0])
        cs, sn = np.cos(dphi), np.sin(dphi)
        out[i, :2] = [cs * h[0] - sn * h[1], sn * h[0] + cs * h[1]]
        ds = R * orient * wrap(np.arctan2(P2[1] - C[1] - t[1], P2[0] - C[0] - t[0]) - np.arctan2(P[1] - C[1], P[0] - C[0]))
        out[i, 2] += tanl * ds
    return out, bad


def features(hits, slots):
    """ff (5, canonical phi), raw (30, canonical), local (24) for one track's hits in the raw frame."""
    ff = fit_helix_xyz_pca_linearized(hits).astype(np.float64)
    # FastFit's own circle and z(s) line, redone in float64 (its float32 c alone would put R off by ~um)
    A = np.column_stack([hits[:, 0], hits[:, 1], np.ones(len(hits))])
    a, b, c = np.linalg.lstsq(A, -(hits[:, :2] ** 2).sum(1), rcond=None)[0]
    xc, yc = -a / 2, -b / 2
    R = np.sqrt(xc * xc + yc * yc - c)
    s, unwrapped, flip = _signed_arc_lengths(hits[:, 0], hits[:, 1], xc, yc, R)
    s = s - _estimate_s_pca(xc, yc, R, unwrapped, flip)
    line = np.linalg.lstsq(np.column_stack([np.ones_like(s), s]), hits[:, 2], rcond=None)[0]
    dz = hits[:, 2] - (line[0] + line[1] * s)
    dxy = np.hypot(hits[:, 0] - xc, hits[:, 1] - yc) - R
    rot = -np.arctan2(hits[0, 1], hits[0, 0])
    cs, sn = np.cos(rot), np.sin(rot)
    raw, local = np.zeros(30), np.zeros(24)
    for k, h, a, b in zip(slots, hits, dxy, dz):
        r = np.hypot(h[0], h[1])
        raw[5 * k:5 * k + 5] = cs * h[0] - sn * h[1], sn * h[0] + cs * h[1], h[2], r, 1.0
        local[4 * k:4 * k + 4] = r, 1e4 * a, 1e4 * b, 1.0
    ff[2] = wrap(ff[2] + rot)
    return np.concatenate([ff, raw, local])


def one(job):
    """job = (x_hits row [30], truth [5], delta cm, mirror) -> (features [59], target d0 cm, n_fallback); None if unfittable."""
    row, truth, delta, mirror = job
    slots = [k for k, g in enumerate(GROUPS) if row[g["mask"]] > 0.5]
    hits = np.array([[row[GROUPS[k]["x"]], row[GROUPS[k]["y"]], row[GROUPS[k]["z"]]] for k in slots], dtype=np.float64)
    truth = np.array(truth, dtype=np.float64)
    if mirror:
        hits[:, 2] *= -1
        truth[[1, 4]] *= -1
    bad = 0
    if delta:
        hits, bad = repropagate(hits, truth, delta)
    try:
        return features(hits, slots), truth[3] + delta, bad
    except ValueError:
        return None


def build(name, rows, truth, deltas, mirrors, pt, eta):
    with Pool(12) as pool:
        res = pool.map(one, list(zip(rows, truth, deltas, mirrors)), chunksize=256)
    ok = np.array([r is not None for r in res])
    X = np.array([r[0] for r in res if r is not None])
    y = np.array([r[1] for r in res if r is not None])
    n_bad = sum(r[2] for r in res if r is not None)
    np.savez_compressed(OUT / f"{name}.npz", X=X.astype(np.float64), y=y, pt=pt[ok], eta=eta[ok], ok=ok)
    print(f"{name}: {ok.sum():,} of {len(ok):,} tracks, barrel fallbacks {n_bad}", flush=True)


def main():
    from train import CSV, load
    from hitfeat import raw_hits
    OUT.mkdir(exist_ok=True)
    a, tr, va, _ = load("direct", "ff_only", cols=[3])
    raw = raw_hits(CSV).astype(np.float64)
    T, pt, eta = a["y_truth_raw"].astype(np.float64), a["pt_gev"], a["abs_eta"]
    rng = np.random.default_rng(42)
    tr = rng.permutation(tr)
    hold, fit = tr[: len(tr) // 10], tr[len(tr) // 10:]
    np.savez(OUT / "split.npz", fit=fit, hold=hold, test=va)
    U = lambda n, seed: np.random.default_rng(seed).uniform(-W_CM, W_CM, n)
    z = lambda n: np.zeros(n, bool)
    build("test_prompt", raw[va], T[va], np.zeros(len(va)), z(len(va)), pt[va], eta[va])
    build("test_disp", raw[va], T[va], U(len(va), 101), z(len(va)), pt[va], eta[va])
    build("hold_prompt", raw[hold], T[hold], np.zeros(len(hold)), z(len(hold)), pt[hold], eta[hold])
    build("hold_disp", raw[hold], T[hold], U(len(hold), 102), z(len(hold)), pt[hold], eta[hold])
    two = np.r_[fit, fit]
    build("train_prompt", raw[two], T[two], np.zeros(len(two)), np.r_[z(len(fit)), ~z(len(fit))], pt[two], eta[two])
    many = np.tile(fit, K)
    build("train_disp", raw[many], T[many], U(len(many), 103), np.repeat(np.arange(K) % 2 == 1, len(fit)), pt[many], eta[many])


def check():
    from train import CSV, load
    from hitfeat import raw_hits
    a, _, va, _ = load("direct", "ff_only", cols=[3])
    raw, T = raw_hits(CSV).astype(np.float64)[va[:2000]], a["y_truth_raw"][va[:2000]].astype(np.float64)
    rng = np.random.default_rng(0)
    worst = dict(identity=0.0, r=0.0, zdisk=0.0, scatter=0.0)
    dff = []
    for row, t in zip(raw, T):
        slots = [k for k, g in enumerate(GROUPS) if row[g["mask"]] > 0.5]
        h = np.array([[row[GROUPS[k]["x"]], row[GROUPS[k]["y"]], row[GROUPS[k]["z"]]] for k in slots])
        worst["identity"] = max(worst["identity"], np.abs(repropagate(h, t, 0.0)[0] - h).max())
        d = rng.uniform(-W_CM, W_CM)
        h2, _ = repropagate(h, t, d)
        barrel = np.abs(h[:, 2]) < Z_DISK
        worst["r"] = max(worst["r"], np.abs(np.hypot(*h2[barrel, :2].T) - np.hypot(*h[barrel, :2].T)).max(initial=0))
        worst["zdisk"] = max(worst["zdisk"], np.abs(h2[~barrel, 2] - h[~barrel, 2]).max(initial=0))
        # scatter preserved: a barrel hit's r-phi offset from the helix crossing at its radius, a disk hit's offset from
        # the circle (translated with it), are the same before and after
        C, R, sign, u = circle(t)
        t2 = t.copy()
        t2[3] += d
        C2 = circle(t2)[0]
        for hb, hb2, b in zip(h, h2, barrel):
            r = np.hypot(*hb[:2])
            if b:
                P, P2 = at_radius(C, R, r, hb[:2]), at_radius(C2, R, r, hb2[:2])
                off = r * (wrap(np.arctan2(hb[1], hb[0]) - np.arctan2(P[1], P[0])) - wrap(np.arctan2(hb2[1], hb2[0]) - np.arctan2(P2[1], P2[0])))
            else:
                off = (np.hypot(*(hb2[:2] - C2)) - R) - (np.hypot(*(hb[:2] - C)) - R)
            worst["scatter"] = max(worst["scatter"], abs(off))
        try:
            dff.append(1e4 * (fit_helix_xyz_pca_linearized(h2)[3] - fit_helix_xyz_pca_linearized(h)[3] - d))
        except ValueError:
            pass
    um = {k: 1e4 * v for k, v in worst.items()}
    print("max |change| um:", {k: f"{v:.2g}" for k, v in um.items()})
    print(f"FastFit d0(new) - d0(old) - delta: median {np.median(dff):+.3f} um, core {np.diff(np.percentile(dff, [15.87, 84.13]))[0] / 2:.3f} um")
    f = np.array([one((row, t, 0.0, False))[0] for row, t in zip(raw[:300], T[:300])])
    m = f[:, 35 + 3::4] > 0.5
    print(f"local residuals (prompt, 300 tracks): rms dxy {np.sqrt(np.mean(f[:, 35 + 1::4][m] ** 2)):.2f} um, rms dz {np.sqrt(np.mean(f[:, 35 + 2::4][m] ** 2)):.2f} um")
    assert um["identity"] < 1e-4 and um["r"] < 1e-4 and um["zdisk"] == 0 and um["scatter"] < 1e-3
    print("check ok")


if __name__ == "__main__":
    check() if "--check" in sys.argv else main()
