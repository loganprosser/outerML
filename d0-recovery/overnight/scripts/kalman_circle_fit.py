"""A real sequential Kalman filter for the transverse circle fit, replacing
the one-shot Kasa least-squares solve with the same recursive-estimation
approach CMS's actual L1 track trigger uses (tracklet seed -> Kalman
filter). This is specifically aimed at dxy: pT/eta/phi come out fine from a
plain average-based fit, but dxy is a small residual (fitted-circle-center
distance from the origin) that's exquisitely sensitive to how you weight
each hit — which is exactly what a Kalman filter does properly and a
one-shot least-squares fit doesn't.

Same linear model as the Kasa fit (baseline_circle_fit.py):
    -(x_i^2 + y_i^2) = a*x_i + b*y_i + c,   a=-2*x0, b=-2*y0, c=x0^2+y0^2-R^2
but solved by processing hits one at a time (ascending radius = the order a
real particle crosses layers), injecting PROCESS NOISE between hits to
represent multiple scattering: the true circle isn't perfectly fixed
layer-to-layer, it kinks slightly at each layer's material. A one-shot
least-squares fit implicitly assumes a perfectly fixed circle and treats
every hit as equally trustworthy; a Kalman filter lets the fit "forget" old
hits at a rate controlled by the process noise, and weighs newer/farther
hits appropriately given the accumulated uncertainty.

ponytail: process noise is a single tuned scalar (q_scale), not a real
per-layer material-budget (radiation length) calculation via the Highland
multiple-scattering formula — we don't have a material map for this
dataset. Upgrade path: replace q_scale with per-layer scattering variance
if X0/layer becomes available.
"""
import os

import numpy as np
import pandas as pd

import common
from baseline_circle_fit import PCA_C_TO_R_INV, infer_pca_c_sign, wrap_angle

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def kf_fit_circle(x, y, q_scale, r_meas):
    """Sequential Kalman filter over state s=(a,b,c) for the linearized
    circle model. Returns (x0, y0, radius). Process noise is injected
    proportional to the radial gap since the previous hit (more material
    traversed = more accumulated scattering) — a constant per-hit noise
    regardless of gap size just biases toward whichever hits are processed
    last, independent of any real physics."""
    s = np.zeros(3)
    P = np.eye(3) * 1e8  # uninformative prior — first few hits dominate it fast
    r_hits = np.hypot(x, y)
    prev_r = r_hits[0]
    for xi, yi, ri in zip(x, y, r_hits):
        dr = max(ri - prev_r, 0.0)
        P = P + np.eye(3) * (q_scale * dr)  # process noise scales with distance traveled
        prev_r = ri
        H = np.array([xi, yi, 1.0])
        zi = -(xi**2 + yi**2)
        innovation_cov = H @ P @ H.T + r_meas
        K = (P @ H) / innovation_cov
        innovation = zi - H @ s
        s = s + K * innovation
        P = P - np.outer(K, H) @ P

    a, b, c = s
    x0, y0 = -0.5 * a, -0.5 * b
    r_sq = x0**2 + y0**2 - c
    if r_sq <= 0.0:
        raise ValueError("degenerate KF fit: non-positive radius^2")
    return x0, y0, np.sqrt(r_sq)


def kf_fit_helix_xyz(xyz_hits, q_scale=1.0, r_meas=1e-6):
    x, y, z = xyz_hits[:, 0], xyz_hits[:, 1], xyz_hits[:, 2]
    order = np.argsort(np.hypot(x, y))
    x, y, z = x[order], y[order], z[order]

    x0, y0, radius = kf_fit_circle(x, y, q_scale, r_meas)

    abs_pca_c = 1.0 / (PCA_C_TO_R_INV * radius)
    phi_geom = wrap_angle(np.array([np.arctan2(x0, -y0)]))[0]
    dxy_geom = radius - np.hypot(x0, y0)

    sign = infer_pca_c_sign(np.column_stack([x, y]), np.array([x0, y0]))
    if sign < 0.0:
        pca_phi = wrap_angle(np.array([phi_geom + np.pi]))[0]
        pca_dxy = -dxy_geom
    else:
        pca_phi = phi_geom
        pca_dxy = dxy_geom

    raw_angles = np.arctan2(y - y0, x - x0)
    unwrapped_angles = np.unwrap(raw_angles)
    arc = radius * (unwrapped_angles - unwrapped_angles[0])
    flip_applied = False
    if len(arc) > 1 and np.mean(np.diff(arc)) < 0.0:
        arc = -arc
        flip_applied = True

    center_norm = np.hypot(x0, y0)
    if not np.isclose(center_norm, 0.0):
        x_pca, y_pca = x0 - radius * x0 / center_norm, y0 - radius * y0 / center_norm
        pca_angle = np.arctan2(y_pca - y0, x_pca - x0)
        shift = 2 * np.pi * np.round((np.mean(unwrapped_angles) - pca_angle) / (2 * np.pi))
        s_pca = radius * ((pca_angle + shift) - unwrapped_angles[0])
        if flip_applied:
            s_pca = -s_pca
    else:
        s_pca = 0.0
    arc_from_pca = arc - s_pca

    design_z = np.column_stack([np.ones_like(arc_from_pca), arc_from_pca])
    (pca_dz, tan_lambda), *_ = np.linalg.lstsq(design_z, z, rcond=None)
    pca_eta = np.arcsinh(tan_lambda)

    return np.array([sign * abs_pca_c, pca_eta, pca_phi, pca_dxy, pca_dz])


def evaluate(tracks, cutoff, q_scale, r_meas=1e-6):
    y_true = np.zeros((len(tracks), 5))
    y_pred = np.full((len(tracks), 5), np.nan)
    for i, track in enumerate(tracks):
        y_true[i] = track["targets"]
        xs, ys, zs, rs = common.hits_above_cutoff(track, cutoff)
        if len(xs) < 3:
            continue
        try:
            y_pred[i] = kf_fit_helix_xyz(np.column_stack([xs, ys, zs]), q_scale, r_meas)
        except Exception:
            pass
    return y_true, y_pred


def main():
    clean = common.load_clean_hits()
    tracks = common.build_track_table(clean)
    train_idx, val_idx = common.get_or_make_split(len(tracks))

    # --- calibrate q_scale on a train subsample, at the outer-tracker-only cutoff ---
    rng = np.random.RandomState(11)
    calib_idx = rng.choice(train_idx, size=2000, replace=False)
    calib_tracks = [tracks[i] for i in calib_idx]
    calib_cutoff = 19.499369487691943

    print("Calibrating q_scale (process noise) on 2000 train tracks, outer-tracker-only cutoff...")
    best_q, best_corr = None, -np.inf
    for q_scale in np.logspace(-6, 4, 21):
        y_true, y_pred = evaluate(calib_tracks, calib_cutoff, q_scale)
        finite = np.isfinite(y_pred[:, 3])
        if finite.sum() < 10:
            continue
        corr = np.corrcoef(y_true[finite, 3], y_pred[finite, 3])[0, 1]
        print(f"  q_scale={q_scale:.2e}  r={corr:.4f}  (n={finite.sum()})")
        if corr > best_corr:
            best_corr, best_q = corr, q_scale
    print(f"Best q_scale={best_q:.4e} (calibration r={best_corr:.4f})\n")

    # --- full sweep on val split with the calibrated q_scale ---
    cutoffs = common.load_cutoffs()
    val_tracks = [tracks[i] for i in val_idx]
    rows = []
    y_pred_by_cutoff = {}
    y_true_saved = None
    for cutoff in cutoffs:
        y_true, y_pred = evaluate(val_tracks, cutoff, best_q)
        y_true_saved = y_true
        y_pred_by_cutoff[f"cutoff_{cutoff:.4f}"] = y_pred
        finite = np.isfinite(y_pred[:, 3])
        corr = np.corrcoef(y_true[finite, 3], y_pred[finite, 3])[0, 1] if finite.sum() >= 3 else np.nan
        metrics = common.resolution_metrics(y_true, y_pred)
        rows.append(
            {
                "cutoff_cm": cutoff,
                "n_val": len(val_tracks),
                "n_fit_failed": int((~finite).sum()),
                "frac_fit_failed": float((~finite).sum() / len(val_tracks)),
                "pearson_r_dxy": corr,
                **{f"{name}_{stat}": metrics[name][stat] for name in metrics for stat in metrics[name]},
            }
        )
        print(f"cutoff={cutoff:7.2f}cm  r_dxy={corr:.3f}  median_abs={metrics['pca_dxy']['median_abs']*1e4:.2f}um  failed={(~finite).sum()}/{len(val_tracks)}")

    df = pd.DataFrame(rows)
    out_path = os.path.join(OUT_DIR, "kalman_circle_fit_results.csv")
    df.to_csv(out_path, index=False)
    print(f"\nWrote {out_path}")

    pred_path = os.path.join(OUT_DIR, "kalman_circle_fit_predictions.npz")
    np.savez(pred_path, y_true=y_true_saved, cutoffs=np.array(cutoffs), q_scale=best_q, **y_pred_by_cutoff)
    print(f"Wrote {pred_path}")


if __name__ == "__main__":
    main()
