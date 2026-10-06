"""Data pipeline for the full-acceptance (no eta cut) dataset.

Same canonical recipe as pipeline.py but for filtered_particles_noEta.csv:
  - tracks with >=3 OT hits are fittable (|eta| < 2.8 in practice);
  - FastFit is computed on the fly (no cache exists for this file) with the
    exact fit_helix_xyz_pca_linearized from the canonical script;
  - canonical phi rotation, residual targets, seeded split, standardization
    all identical.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pipeline import (
    DataBundle, HIT_COLS, TARGET_COLS, build_hit_groups,
    compute_first_valid_hit_angles, rotate_hit_xy_features, rotate_phi_column,
    wrap_angle_np,
)

PCA_C_TO_R_INV = 0.003 * 3.811


# ---------------------------------------------------------------------------
# FastFit (verbatim port of fit_helix_xyz_pca_linearized + helpers)
# ---------------------------------------------------------------------------

def _infer_pca_c_sign(xy_hits, x_center, y_center):
    center = np.array([x_center, y_center], dtype=float)
    cross_values = []
    for hit_idx in range(len(xy_hits) - 1):
        tangent = xy_hits[hit_idx + 1] - xy_hits[hit_idx]
        radius_vector = xy_hits[hit_idx] - center
        cross_values.append(tangent[0] * radius_vector[1] - tangent[1] * radius_vector[0])
    mean_cross = np.mean(cross_values)
    if np.isclose(mean_cross, 0.0):
        return 1.0
    return np.sign(mean_cross)


def _signed_arc_lengths(x_values, y_values, x_center, y_center, radius):
    raw_angles = np.arctan2(y_values - y_center, x_values - x_center)
    unwrapped = np.unwrap(raw_angles)
    arc_lengths = radius * (unwrapped - unwrapped[0])
    flip = False
    if len(arc_lengths) > 1 and np.mean(np.diff(arc_lengths)) < 0.0:
        arc_lengths *= -1.0
        flip = True
    return arc_lengths, unwrapped, flip


def _estimate_s_pca(x_center, y_center, radius, unwrapped_angles, flip):
    center_norm = np.hypot(x_center, y_center)
    if np.isclose(center_norm, 0.0):
        return 0.0
    x_pca = x_center - radius * x_center / center_norm
    y_pca = y_center - radius * y_center / center_norm
    pca_angle_raw = np.arctan2(y_pca - y_center, x_pca - x_center)
    angle_shift = 2.0 * np.pi * np.round((np.mean(unwrapped_angles) - pca_angle_raw) / (2.0 * np.pi))
    s_pca = radius * (pca_angle_raw + angle_shift - unwrapped_angles[0])
    if flip:
        s_pca *= -1.0
    return s_pca


def fit_helix_xyz_pca_linearized(xyz_hits):
    x_values = xyz_hits[:, 0]
    y_values = xyz_hits[:, 1]
    z_values = xyz_hits[:, 2]
    n = len(x_values)

    design_xy = np.column_stack([x_values, y_values, np.ones_like(x_values)])
    target_xy = -(x_values ** 2 + y_values ** 2)
    coeffs_xy, *_ = np.linalg.lstsq(design_xy, target_xy, rcond=None)
    a_coef, b_coef, c_coef = coeffs_xy
    x_center = -0.5 * a_coef
    y_center = -0.5 * b_coef
    radius_sq = x_center ** 2 + y_center ** 2 - c_coef
    if radius_sq <= 0.0:
        raise ValueError("Degenerate linearized fit: non-positive radius^2.")

    radius = np.sqrt(radius_sq)
    abs_pca_c = 1.0 / (PCA_C_TO_R_INV * radius)
    pca_phi_geom = wrap_angle_np(np.array([np.arctan2(x_center, -y_center)]))[0]
    pca_dxy_geom = radius - np.hypot(x_center, y_center)

    sign = _infer_pca_c_sign(xyz_hits[:, :2], x_center, y_center)
    if sign < 0.0:
        pca_phi = wrap_angle_np(np.array([pca_phi_geom + np.pi]))[0]
        pca_dxy = -pca_dxy_geom
    else:
        pca_phi = pca_phi_geom
        pca_dxy = pca_dxy_geom

    arc_lengths, unwrapped, flip = _signed_arc_lengths(x_values, y_values, x_center, y_center, radius)
    s_pca = _estimate_s_pca(x_center, y_center, radius, unwrapped, flip)
    arc_from_pca = arc_lengths - s_pca

    design_z = np.column_stack([np.ones_like(arc_from_pca), arc_from_pca])
    coeffs_z, *_ = np.linalg.lstsq(design_z, z_values, rcond=None)
    pca_dz, tan_lambda = coeffs_z
    pca_eta = np.arcsinh(tan_lambda)

    return np.array([sign * abs_pca_c, pca_eta, pca_phi, pca_dxy, pca_dz], dtype=np.float32)


def compute_fastfit_for_rows(x_raw: np.ndarray, y_truth: np.ndarray, hit_groups, sentinel_value=-999.0):
    """Returns (fast_fit [N,5], failures list of row indices)."""
    fast = np.zeros_like(y_truth, dtype=np.float32)
    failures = []
    for row_idx in range(x_raw.shape[0]):
        row = x_raw[row_idx]
        xyz_hits = []
        for cols in hit_groups:
            if row[cols["mask"]] <= 0.5:
                continue
            x_value, y_value, z_value = row[cols["x"]], row[cols["y"]], row[cols["z"]]
            if x_value == sentinel_value or y_value == sentinel_value or z_value == sentinel_value:
                continue
            xyz_hits.append((x_value, y_value, z_value))
        if len(xyz_hits) < 3:
            fast[row_idx] = y_truth[row_idx]
            failures.append(row_idx)
            continue
        try:
            fast[row_idx] = fit_helix_xyz_pca_linearized(np.asarray(xyz_hits, dtype=float))
        except Exception:
            fast[row_idx] = y_truth[row_idx]
            failures.append(row_idx)
    return fast, failures


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def prepare_full_arrays(csv_path: Path, cache_path: Path | None = None,
                        min_hits: int = 3) -> dict:
    """Load the no-eta-cut CSV, keep fittable rows, canonicalize, compute FastFit.

    Returns dict with raw (unsplit, unstandardized) arrays in the fittable
    row order: x_full [N,35], residual [N,5], rotation_angles [N],
    fast_fit [N,5] (canonical), y_truth [N,5] (canonical), plus metadata.
    """
    df = pd.read_csv(csv_path)
    n_total = len(df)
    x_raw_all = df[HIT_COLS].to_numpy(dtype=np.float32)
    y_truth_all = df[TARGET_COLS].to_numpy(dtype=np.float32)

    hit_groups = build_hit_groups()
    masks = np.stack([x_raw_all[:, g["mask"]] for g in hit_groups], axis=1)
    n_hits = (masks > 0.5).sum(axis=1)
    usable = n_hits >= min_hits

    x_raw = x_raw_all[usable]
    y_truth_raw = y_truth_all[usable]
    n_hits_used = n_hits[usable]
    n_used = int(usable.sum())

    if cache_path is not None and cache_path.exists():
        with np.load(cache_path) as cached:
            fast_fit_raw = cached["fast_fit_raw"]
            failures = list(cached["failures"])
        assert fast_fit_raw.shape == y_truth_raw.shape, "cache/CSV mismatch"
    else:
        fast_fit_raw, failures = compute_fastfit_for_rows(x_raw, y_truth_raw, hit_groups)
        if cache_path is not None:
            np.savez_compressed(cache_path, fast_fit_raw=fast_fit_raw,
                                failures=np.array(failures, dtype=np.int64),
                                n_used=np.array([n_used]))

    x_proc = x_raw.copy()
    x_proc[x_proc == -999.0] = 0.0

    rotation_angles, _ = compute_first_valid_hit_angles(x_proc, hit_groups)
    x_proc = rotate_hit_xy_features(x_proc, hit_groups, rotation_angles)
    y_truth = rotate_phi_column(y_truth_raw, rotation_angles)
    fast_fit = rotate_phi_column(fast_fit_raw, rotation_angles)

    residual = y_truth - fast_fit
    residual[:, 2] = wrap_angle_np(residual[:, 2])
    x_full = np.concatenate([x_proc, fast_fit], axis=1)

    return {
        "x_full": x_full,
        "residual": residual,
        "rotation_angles": rotation_angles,
        "fast_fit": fast_fit,
        "y_truth": y_truth,
        "y_truth_raw": y_truth_raw,   # unrotated, physical frame
        "fast_fit_raw": fast_fit_raw,
        "n_hits": n_hits_used,
        "abs_eta": np.abs(y_truth_raw[:, 1]),
        "pt_gev": np.abs(1.0 / y_truth_raw[:, 0]),
        "n_total": n_total,
        "n_used": n_used,
        "n_fastfit_failures": len(failures),
    }


def bundle_from_arrays(arrays: dict, train_idx: np.ndarray, val_idx: np.ndarray) -> DataBundle:
    """Build a DataBundle (standardized with train stats) from raw arrays + split."""
    x_full = arrays["x_full"]
    residual = arrays["residual"]
    rot = arrays["rotation_angles"]
    fast = arrays["fast_fit"]

    x_train, x_val = x_full[train_idx], x_full[val_idx]
    y_train, y_val = residual[train_idx], residual[val_idx]

    x_mean = x_train.mean(axis=0)
    x_std = x_train.std(axis=0)
    x_std[x_std < 1e-8] = 1.0
    x_train = (x_train - x_mean) / x_std
    x_val = (x_val - x_mean) / x_std

    y_mean = y_train.mean(axis=0)
    y_std = y_train.std(axis=0)
    y_std[y_std < 1e-8] = 1.0
    y_train = (y_train - y_mean) / y_std
    y_val = (y_val - y_mean) / y_std

    import torch
    return DataBundle(
        x_train=torch.tensor(x_train, dtype=torch.float32),
        x_val=torch.tensor(x_val, dtype=torch.float32),
        y_train=torch.tensor(y_train, dtype=torch.float32),
        y_val=torch.tensor(y_val, dtype=torch.float32),
        rot_train=torch.tensor(rot[train_idx], dtype=torch.float32),
        rot_val=torch.tensor(rot[val_idx], dtype=torch.float32),
        fast_train=torch.tensor(fast[train_idx], dtype=torch.float32),
        fast_val=torch.tensor(fast[val_idx], dtype=torch.float32),
        x_mean=x_mean, x_std=x_std, y_mean=y_mean, y_std=y_std,
        val_idx=val_idx, train_idx=train_idx,
        n_rows=len(train_idx) + len(val_idx), n_fastfit_failures=arrays["n_fastfit_failures"],
    )


def load_full_data(csv_path: Path, val_fraction: float = 0.2, seed: int = 42,
                   min_hits: int = 3, cache_path: Path | None = None) -> tuple[DataBundle, dict]:
    """Convenience wrapper: full fittable set with the canonical seeded split."""
    arrays = prepare_full_arrays(csv_path, cache_path=cache_path, min_hits=min_hits)
    n_rows = arrays["n_used"]
    n_val = int(n_rows * val_fraction)
    rng = np.random.default_rng(seed=seed)
    indices = rng.permutation(n_rows)
    val_idx = indices[:n_val]
    train_idx = indices[n_val:]
    bundle = bundle_from_arrays(arrays, train_idx, val_idx)
    info = {
        "n_total": arrays["n_total"], "n_used": arrays["n_used"],
        "n_excluded_lowhits": arrays["n_total"] - arrays["n_used"],
        "n_fastfit_failures": arrays["n_fastfit_failures"],
    }
    return bundle, info
