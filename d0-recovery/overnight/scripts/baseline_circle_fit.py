"""Deterministic Kasa-style algebraic circle fit (xy) + linear fit (z vs arc
length), ported from SimToRecoDL/train_fastfit_residual_auto.py
(fit_helix_xyz_pca_linearized), generalized to a variable number of hits.
No ML — this is the "no NN needed, just basic" baseline every learned method
in this experiment is measured against.
"""
import json
import os

import numpy as np
import pandas as pd

import common

PCA_C_TO_R_INV = 0.01 * 2.99792458e8 * 3.8 * 1e-9  # matches old repo's convention (q/pt <-> curvature)
OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def infer_pca_c_sign(xy_hits, center):
    cross_values = []
    for i in range(len(xy_hits) - 1):
        tangent = xy_hits[i + 1] - xy_hits[i]
        radius_vector = xy_hits[i] - center
        cross_values.append(tangent[0] * radius_vector[1] - tangent[1] * radius_vector[0])
    mean_cross = np.mean(cross_values)
    return 1.0 if np.isclose(mean_cross, 0.0) else np.sign(mean_cross)


def fit_helix_xyz(xyz_hits):
    x, y, z = xyz_hits[:, 0], xyz_hits[:, 1], xyz_hits[:, 2]

    design_xy = np.column_stack([x, y, np.ones_like(x)])
    target_xy = -(x**2 + y**2)
    coeffs, *_ = np.linalg.lstsq(design_xy, target_xy, rcond=None)
    a, b, c = coeffs
    x0, y0 = -0.5 * a, -0.5 * b
    r_sq = x0**2 + y0**2 - c
    if r_sq <= 0.0:
        raise ValueError("degenerate fit: non-positive radius^2")
    radius = np.sqrt(r_sq)

    abs_pca_c = 1.0 / (PCA_C_TO_R_INV * radius)
    phi_geom = wrap_angle(np.arctan2(x0, -y0))
    dxy_geom = radius - np.hypot(x0, y0)

    sign = infer_pca_c_sign(xyz_hits[:, :2], np.array([x0, y0]))
    if sign < 0.0:
        pca_phi = wrap_angle(phi_geom + np.pi)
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


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    clean = common.load_clean_hits()
    cutoffs = common.load_cutoffs()
    tracks = common.build_track_table(clean)
    _, val_idx = common.get_or_make_split(len(tracks))
    val_tracks = [tracks[i] for i in val_idx]

    rows = []
    y_true_saved = None
    y_pred_by_cutoff = {}
    for cutoff in cutoffs:
        y_true = np.zeros((len(val_tracks), 5))
        y_pred = np.full((len(val_tracks), 5), np.nan)
        n_failed = 0
        n_hits_used = []
        for i, track in enumerate(val_tracks):
            y_true[i] = track["targets"]
            xs, ys, zs, rs = common.hits_above_cutoff(track, cutoff)
            n_hits_used.append(len(xs))
            if len(xs) < 3:
                n_failed += 1
                continue
            try:
                y_pred[i] = fit_helix_xyz(np.column_stack([xs, ys, zs]))
            except Exception:
                n_failed += 1

        metrics = common.resolution_metrics(y_true, y_pred)
        y_true_saved = y_true
        y_pred_by_cutoff[f"cutoff_{cutoff:.4f}"] = y_pred
        rows.append(
            {
                "cutoff_cm": cutoff,
                "n_val_tracks": len(val_tracks),
                "n_fit_failed": n_failed,
                "frac_fit_failed": n_failed / len(val_tracks),
                "mean_n_hits_used": float(np.mean(n_hits_used)),
                **{f"{name}_{stat}": metrics[name][stat] for name in metrics for stat in metrics[name]},
            }
        )
        print(
            f"cutoff={cutoff:7.2f}cm  failed={n_failed:5d}/{len(val_tracks)} "
            f"({100*n_failed/len(val_tracks):5.1f}%)  "
            f"dxy_median_abs={metrics['pca_dxy']['median_abs']:.5f}  "
            f"dxy_rms={metrics['pca_dxy']['rms']:.5f}"
        )

    df = pd.DataFrame(rows)
    out_path = os.path.join(OUT_DIR, "baseline_circle_fit_results.csv")
    df.to_csv(out_path, index=False)
    print(f"\nWrote {out_path}")

    pred_path = os.path.join(OUT_DIR, "baseline_circle_fit_predictions.npz")
    np.savez(pred_path, y_true=y_true_saved, cutoffs=np.array(cutoffs), **y_pred_by_cutoff)
    print(f"Wrote {pred_path}")


if __name__ == "__main__":
    main()
