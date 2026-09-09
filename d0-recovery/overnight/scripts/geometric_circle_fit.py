"""Two circle-fit variants tried against the outer-tracker-only wall, both
still "just circle fit, no ML":

  B) geometric (orthogonal-distance) circle fit instead of Kasa's algebraic
     one — removes Kasa's known systematic bias directly.
  C) same geometric fit, but using BOTH stereo sensor hits per outer layer
     (not deduped to one hit/layer) — more points, same detector-only info.

Compared against (A) the existing Kasa baseline at the same cutoff.
"""
import os

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

import baseline_circle_fit as bcf
import common

RAW_CSV = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "..", "recovering-d0", "full_hits_output", "full_hits_long.csv",
)
OUTER_CUTOFF = 19.4994  # outer-tracker-only, matches radius_cutoffs.json


def refine_circle_geometric(xy, x0, y0, r0):
    def resid(p):
        cx, cy, r = p
        return np.hypot(xy[:, 0] - cx, xy[:, 1] - cy) - r

    sol = least_squares(resid, x0=[x0, y0, r0])
    return sol.x  # cx, cy, r


def fit_helix_xyz_geometric(xyz_hits):
    """Same as bcf.fit_helix_xyz, but the xy circle is refined by minimizing
    true geometric (orthogonal) distance instead of stopping at Kasa's
    algebraic solve."""
    x, y, z = xyz_hits[:, 0], xyz_hits[:, 1], xyz_hits[:, 2]

    design_xy = np.column_stack([x, y, np.ones_like(x)])
    target_xy = -(x**2 + y**2)
    coeffs, *_ = np.linalg.lstsq(design_xy, target_xy, rcond=None)
    a, b, c = coeffs
    x0_kasa, y0_kasa = -0.5 * a, -0.5 * b
    r_sq = x0_kasa**2 + y0_kasa**2 - c
    if r_sq <= 0.0:
        raise ValueError("degenerate Kasa init: non-positive radius^2")
    r_kasa = np.sqrt(r_sq)

    x0, y0, radius = refine_circle_geometric(xyz_hits[:, :2], x0_kasa, y0_kasa, r_kasa)
    if radius <= 0.0:
        raise ValueError("degenerate geometric fit: non-positive radius")

    abs_pca_c = 1.0 / (bcf.PCA_C_TO_R_INV * radius)
    phi_geom = bcf.wrap_angle(np.arctan2(x0, -y0))
    dxy_geom = radius - np.hypot(x0, y0)

    sign = bcf.infer_pca_c_sign(xyz_hits[:, :2], np.array([x0, y0]))
    if sign < 0.0:
        pca_phi = bcf.wrap_angle(phi_geom + np.pi)
        pca_dxy = -dxy_geom
    else:
        pca_phi = phi_geom
        pca_dxy = dxy_geom

    raw_angles = np.unwrap(np.arctan2(y - y0, x - x0))
    arc = radius * (raw_angles - raw_angles[0])
    if len(arc) > 1 and np.mean(np.diff(arc)) < 0.0:
        arc = -arc

    center_norm = np.hypot(x0, y0)
    if not np.isclose(center_norm, 0.0):
        x_pca, y_pca = x0 - radius * x0 / center_norm, y0 - radius * y0 / center_norm
        pca_angle = np.arctan2(y_pca - y0, x_pca - x0)
        shift = 2 * np.pi * np.round((np.mean(raw_angles) - pca_angle) / (2 * np.pi))
        s_pca = radius * ((pca_angle + shift) - raw_angles[0])
    else:
        s_pca = 0.0
    arc_from_pca = arc - s_pca

    design_z = np.column_stack([np.ones_like(arc_from_pca), arc_from_pca])
    (pca_dz, tan_lambda), *_ = np.linalg.lstsq(design_z, z, rcond=None)
    pca_eta = np.arcsinh(tan_lambda)

    return np.array([sign * abs_pca_c, pca_eta, pca_phi, pca_dxy, pca_dz])


def load_raw_outer_hits(cutoff):
    raw = pd.read_csv(RAW_CSV)
    raw = raw[(raw["hit_type"] == 4) & (raw["r"] >= cutoff)]
    out = {}
    for (event, sim_idx), g in raw.groupby(["event", "sim_idx"], sort=False):
        g = g.sort_values("r")
        out[(event, sim_idx)] = (
            g["x"].to_numpy(dtype=np.float64),
            g["y"].to_numpy(dtype=np.float64),
            g["z"].to_numpy(dtype=np.float64),
        )
    return out


def pearson_r(a, b):
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 2:
        return np.nan
    return float(np.corrcoef(a[mask], b[mask])[0, 1])


def main():
    clean = common.load_clean_hits()
    tracks = common.build_track_table(clean)
    _, val_idx = common.get_or_make_split(len(tracks))
    val_tracks = [tracks[i] for i in val_idx]

    raw_outer = load_raw_outer_hits(OUTER_CUTOFF)

    n = len(val_tracks)
    y_true = np.zeros(n)
    dxy_kasa = np.full(n, np.nan)
    dxy_geo_dedup = np.full(n, np.nan)
    dxy_geo_stereo = np.full(n, np.nan)
    n_hits_dedup = np.zeros(n, dtype=int)
    n_hits_stereo = np.zeros(n, dtype=int)

    for i, track in enumerate(val_tracks):
        y_true[i] = track["targets"][3]  # pca_dxy
        xs, ys, zs, rs = common.hits_above_cutoff(track, OUTER_CUTOFF)
        n_hits_dedup[i] = len(xs)
        if len(xs) >= 3:
            try:
                dxy_kasa[i] = bcf.fit_helix_xyz(np.column_stack([xs, ys, zs]))[3]
            except Exception:
                pass
            try:
                dxy_geo_dedup[i] = fit_helix_xyz_geometric(np.column_stack([xs, ys, zs]))[3]
            except Exception:
                pass

        key = (track["event"], track["sim_idx"])
        sx, sy, sz = raw_outer.get(key, (np.array([]), np.array([]), np.array([])))
        n_hits_stereo[i] = len(sx)
        if len(sx) >= 3:
            try:
                dxy_geo_stereo[i] = fit_helix_xyz_geometric(np.column_stack([sx, sy, sz]))[3]
            except Exception:
                pass

    def summarize(name, pred, n_hits_used):
        resid = pred - y_true
        finite = np.isfinite(resid)
        abs_r = np.abs(resid[finite])
        print(
            f"{name:24s}  n_ok={finite.sum():4d}/{n}  mean_hits={n_hits_used.mean():.2f}  "
            f"median|err|={np.median(abs_r)*1e4:6.2f}um  rms={np.sqrt(np.mean(resid[finite]**2))*1e4:7.2f}um  "
            f"r={pearson_r(y_true, pred):+.3f}"
        )

    print(f"outer-tracker-only, cutoff={OUTER_CUTOFF}cm, n_val={n}\n")
    summarize("A) Kasa (dedup, baseline)", dxy_kasa, n_hits_dedup)
    summarize("B) geometric fit (dedup)", dxy_geo_dedup, n_hits_dedup)
    summarize("C) geometric fit (stereo pairs)", dxy_geo_stereo, n_hits_stereo)


if __name__ == "__main__":
    main()
