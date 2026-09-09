"""Synthesize displaced tracks: this sample's real pca_dxy is ~9 microns
everywhere (prompt-vertex gun), so there's nothing genuinely displaced to
learn from. Take each real track's exact truth helix (known from pca_c,
pca_phi, pca_dxy), shift its impact parameter to a displaced value, and
recompute where its hits would fall on the same detector layers — this is
exact geometry (circle-circle intersection) for a pure helix, ignoring that
the real hits also carry their own multiple-scattering kink (we don't
re-simulate that for the synthetic copy — ponytail: known simplification,
the synthetic hits are cleaner than real ones would be; upgrade path is a
fast-sim re-propagation if this bites us).

z is kept at the original hit's z (approximation — an unchanged-eta helix's
z(arclength) mapping shifts only slightly for a small-to-moderate d0 change;
not re-derived here).
"""
import os

import numpy as np
import pandas as pd

import common

PCA_C_TO_R_INV = 0.01 * 2.99792458e8 * 3.8 * 1e-9  # same convention as baseline_circle_fit.py
OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
SEED = 123


def wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def circle_center_from_truth(pca_c, pca_phi, pca_dxy):
    """Invert the convention used in baseline_circle_fit.fit_helix_xyz:
    given (curvature, phi, dxy), return (x0, y0, radius)."""
    radius = 1.0 / (PCA_C_TO_R_INV * abs(pca_c))
    sign = np.sign(pca_c) if pca_c != 0 else 1.0
    if sign < 0:
        phi_geom = wrap_angle(pca_phi - np.pi)
        dxy_geom = -pca_dxy
    else:
        phi_geom = pca_phi
        dxy_geom = pca_dxy
    d_center = radius - dxy_geom
    x0 = d_center * np.sin(phi_geom)
    y0 = -d_center * np.cos(phi_geom)
    return x0, y0, radius, sign, phi_geom


def center_for_new_dxy(radius, phi_geom, sign, new_dxy):
    dxy_geom_new = -new_dxy if sign < 0 else new_dxy
    d_center = radius - dxy_geom_new
    x0 = d_center * np.sin(phi_geom)
    y0 = -d_center * np.cos(phi_geom)
    return x0, y0


def intersect_circle_with_layer(x0, y0, radius, r_layer, ref_x, ref_y):
    """Intersection of circle (center (x0,y0), radius `radius`) with the
    layer circle (center origin, radius r_layer). Returns the intersection
    point closest in angle to (ref_x, ref_y) (the original hit), or None if
    the shifted circle doesn't reach that layer radius at all."""
    d = np.hypot(x0, y0)
    if d < 1e-9 or d > radius + r_layer or d < abs(radius - r_layer):
        return None
    a = (r_layer**2 - radius**2 + d**2) / (2 * d)
    h_sq = r_layer**2 - a**2
    if h_sq < 0:
        return None
    h = np.sqrt(h_sq)
    px, py = a * x0 / d, a * y0 / d
    perp_x, perp_y = -y0 / d, x0 / d
    p1 = (px + h * perp_x, py + h * perp_y)
    p2 = (px - h * perp_x, py - h * perp_y)
    ref_angle = np.arctan2(ref_y, ref_x)
    a1 = np.arctan2(p1[1], p1[0])
    a2 = np.arctan2(p2[1], p2[0])
    d1 = abs(wrap_angle(a1 - ref_angle))
    d2 = abs(wrap_angle(a2 - ref_angle))
    return p1 if d1 < d2 else p2


def make_displaced_track(track, new_dxy):
    pca_c, pca_eta, pca_phi, pca_dxy, pca_dz = track["targets"]
    x0, y0, radius, sign, phi_geom = circle_center_from_truth(pca_c, pca_phi, pca_dxy)
    x0_new, y0_new = center_for_new_dxy(radius, phi_geom, sign, new_dxy)

    new_x, new_y, new_z, new_r = [], [], [], []
    for xh, yh, zh in zip(track["x"], track["y"], track["z"]):
        r_layer = np.hypot(xh, yh)
        pt = intersect_circle_with_layer(x0_new, y0_new, radius, r_layer, xh, yh)
        if pt is None:
            continue
        new_x.append(pt[0])
        new_y.append(pt[1])
        new_z.append(zh)
        new_r.append(np.hypot(pt[0], pt[1]))

    new_targets = np.array([pca_c, pca_eta, pca_phi, new_dxy, pca_dz], dtype=np.float64)
    order = np.argsort(new_r)
    return {
        "event": track["event"],
        "sim_idx": track["sim_idx"],
        "targets": new_targets,
        "r": np.array(new_r)[order],
        "x": np.array(new_x)[order],
        "y": np.array(new_y)[order],
        "z": np.array(new_z)[order],
    }


SYNTHETIC_SIM_IDX_OFFSET = 1_000_000  # keeps (event, sim_idx) unique vs real tracks


def main():
    clean = common.load_clean_hits()
    tracks = common.build_track_table(clean)
    rng = np.random.RandomState(SEED)

    # displacement scale: log-uniform 100um - 2mm, well above the ~9um prompt spread,
    # matching a plausible "clearly displaced / long-lived-particle-like" regime.
    log_lo, log_hi = np.log10(0.01), np.log10(0.2)  # cm: 100um to 2mm
    mags = 10 ** rng.uniform(log_lo, log_hi, size=len(tracks))
    signs = rng.choice([-1.0, 1.0], size=len(tracks))
    new_dxys = mags * signs

    rows = []
    n_dropped = 0
    for track, new_dxy in zip(tracks, new_dxys):
        dtrack = make_displaced_track(track, float(new_dxy))
        if len(dtrack["x"]) < 3:
            n_dropped += 1
            continue
        sim_idx_synth = int(dtrack["sim_idx"]) + SYNTHETIC_SIM_IDX_OFFSET
        pca_c, pca_eta, pca_phi, pca_dxy, pca_dz = dtrack["targets"]
        for xh, yh, zh, rh in zip(dtrack["x"], dtrack["y"], dtrack["z"], dtrack["r"]):
            rows.append(
                {
                    "event": dtrack["event"],
                    "sim_idx": sim_idx_synth,
                    "x": xh, "y": yh, "z": zh, "r": rh,
                    "pca_c": pca_c, "pca_eta": pca_eta, "pca_phi": pca_phi,
                    "pca_dxy": pca_dxy, "pca_dz": pca_dz,
                }
            )

    print(f"real tracks: {len(tracks):,}")
    n_synth = len(set((r["event"], r["sim_idx"]) for r in rows))
    print(f"displaced tracks synthesized: {n_synth:,} (dropped {n_dropped:,} with <3 recomputed hits)")
    print(f"injected |dxy| range: {mags.min()*1e4:.1f}-{mags.max()*1e4:.1f} um")

    out_path = os.path.join(OUT_DIR, "displaced_hits_long.csv")
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
