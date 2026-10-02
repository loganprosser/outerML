"""Benchmark simple circle-based d0 estimators using outer hits only.

Every learned feature is derived from one or more circle/helix fits. No event
identifier or truth quantity is included. Evaluation uses completely unseen
events and Pearson correlation is the primary metric.
"""

from __future__ import annotations

import csv

import joblib
import numpy as np
from scipy.optimize import least_squares
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import common
from helix_fit import PCA_C_TO_KAPPA, FitError, algebraic_seed, sequential_outer_ekf_fit

CUTOFF = 19.499369487691943
DXY = 3


def state_to_circle(state: np.ndarray) -> tuple[np.ndarray, float]:
    curvature, _, phi, d0, _ = state
    kappa = PCA_C_TO_KAPPA * curvature
    radius = abs(1.0 / kappa)
    pca = np.array([-d0 * np.sin(phi), d0 * np.cos(phi)])
    center = pca + np.array([np.sin(phi), -np.cos(phi)]) / kappa
    return center, radius


def circle_to_state(center: np.ndarray, radius: float, sign: float, seed: np.ndarray) -> np.ndarray:
    phi_geometry = common.wrap_angle(np.arctan2(center[0], -center[1]))
    d_geometry = radius - np.linalg.norm(center)
    phi = phi_geometry if sign > 0 else common.wrap_angle(phi_geometry + np.pi)
    d0 = d_geometry if sign > 0 else -d_geometry
    output = seed.copy()
    output[0] = sign / (PCA_C_TO_KAPPA * radius)
    output[2] = phi
    output[3] = d0
    return output


def orthogonal_circle_fit(hits: np.ndarray, seed: np.ndarray) -> np.ndarray:
    """Minimize true radial distances rather than Kasa's algebraic residual."""
    initial_center, initial_radius = state_to_circle(seed)

    def residual(center):
        distances = np.linalg.norm(hits[:, :2] - center, axis=1)
        return distances - distances.mean()

    result = least_squares(
        residual,
        initial_center,
        x_scale=max(initial_radius, 1.0),
        max_nfev=60,
        ftol=1e-11,
        xtol=1e-11,
        gtol=1e-11,
    )
    radius = float(np.mean(np.linalg.norm(hits[:, :2] - result.x, axis=1)))
    if not result.success or not np.isfinite(radius) or radius <= 0:
        raise FitError("orthogonal circle fit failed")
    return circle_to_state(result.x, radius, np.sign(seed[0]), seed)


def summaries(states: list[np.ndarray], reference_phi: float) -> list[float]:
    if not states:
        return [np.nan] * 18
    values = np.asarray(states)
    output = []
    for column in (0, 3):
        vector = values[:, column]
        output.extend(
            [
                np.mean(vector), np.median(vector), np.std(vector),
                np.min(vector), np.max(vector),
                np.percentile(vector, 25), np.percentile(vector, 75),
            ]
        )
    phi_delta = common.wrap_angle(values[:, 2] - reference_phi)
    output.extend([np.mean(phi_delta), np.std(phi_delta), np.min(phi_delta), np.max(phi_delta)])
    return output


def circle_features(hits: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    seed = algebraic_seed(hits)
    try:
        orthogonal = orthogonal_circle_fit(hits, seed)
    except (FitError, ValueError, np.linalg.LinAlgError, FloatingPointError):
        orthogonal = np.full(5, np.nan)

    leave_one_out = []
    if len(hits) >= 4:
        for omitted in range(len(hits)):
            try:
                leave_one_out.append(algebraic_seed(np.delete(hits, omitted, axis=0)))
            except (FitError, ValueError, np.linalg.LinAlgError, FloatingPointError):
                pass
    triplets = []
    for start in range(max(0, len(hits) - 2)):
        try:
            triplets.append(algebraic_seed(hits[start : start + 3]))
        except (FitError, ValueError, np.linalg.LinAlgError, FloatingPointError):
            pass

    center, radius = state_to_circle(seed)
    radial_residual = np.linalg.norm(hits[:, :2] - center, axis=1) - radius
    basic = np.concatenate(
        [
            seed,
            orthogonal[[0, 2, 3]],
            [
                len(hits),
                hits[0, 3],
                hits[-1, 3],
                np.mean(np.abs(radial_residual)),
                np.std(radial_residual),
                np.max(np.abs(radial_residual)),
            ],
        ]
    )
    ensemble = np.concatenate(
        [
            basic,
            summaries(leave_one_out, seed[2]),
            summaries(triplets, seed[2]),
        ]
    )
    return basic, ensemble, orthogonal


def main() -> None:
    data = common.load_tracks()
    with np.load(common.DATA_DIR / "train_val_split.npz") as split:
        train_idx, val_idx = split["train_idx"], split["val_idx"]
    basic = np.full((len(data["truth"]), 14), np.nan, dtype=np.float64)
    ensemble = np.full((len(data["truth"]), 50), np.nan, dtype=np.float64)
    orthogonal_dxy = np.full(len(data["truth"]), np.nan)
    kasa_dxy = np.full(len(data["truth"]), np.nan)
    kalman = np.full((len(data["truth"]), 15), np.nan, dtype=np.float64)

    for index in range(len(data["truth"])):
        hits = common.track_hits(data, index, CUTOFF)
        try:
            basic[index], ensemble[index], orthogonal = circle_features(hits)
            kasa_dxy[index] = basic[index, DXY]
            orthogonal_dxy[index] = orthogonal[DXY]
            kalman[index, 0:5] = sequential_outer_ekf_fit(hits, sigma_rphi_cm=0.005)
            kalman[index, 5:10] = sequential_outer_ekf_fit(hits, sigma_rphi_cm=0.050)
            kalman[index, 10:15] = sequential_outer_ekf_fit(
                hits, sigma_rphi_cm=0.015, process_noise_scale=3.0
            )
        except (FitError, ValueError, np.linalg.LinAlgError, FloatingPointError):
            continue

    target = data["truth"][:, DXY]
    np.savez_compressed(
        common.DATA_DIR / "outer_only_circle_features.npz",
        basic=basic,
        ensemble=ensemble,
        kalman=kalman,
    )
    models = {
        "ridge_global_circle": (
            basic[:, :5],
            make_pipeline(SimpleImputer(), StandardScaler(), Ridge(alpha=10.0)),
        ),
        "hist_global_circle": (
            basic[:, :5],
            HistGradientBoostingRegressor(max_iter=180, max_leaf_nodes=31, learning_rate=0.08, random_state=42),
        ),
        "hist_circle_ensemble": (
            ensemble,
            HistGradientBoostingRegressor(max_iter=220, max_leaf_nodes=31, learning_rate=0.06, l2_regularization=1e-8, random_state=42),
        ),
        "extra_trees_circle_ensemble": (
            ensemble,
            make_pipeline(
                SimpleImputer(),
                ExtraTreesRegressor(n_estimators=350, min_samples_leaf=3, max_features=0.8, n_jobs=-1, random_state=42),
            ),
        ),
        "hist_circle_ensemble_plus_kf": (
            np.column_stack([ensemble, kalman]),
            HistGradientBoostingRegressor(max_iter=220, max_leaf_nodes=31, learning_rate=0.06, l2_regularization=1e-8, random_state=42),
        ),
        "extra_trees_circle_ensemble_plus_kf": (
            np.column_stack([ensemble, kalman]),
            make_pipeline(
                SimpleImputer(),
                ExtraTreesRegressor(n_estimators=350, min_samples_leaf=3, max_features=0.8, n_jobs=-1, random_state=42),
            ),
        ),
    }
    prediction_data = {
        "truth_dxy": target[val_idx],
        "kasa_circle": kasa_dxy[val_idx],
        "orthogonal_circle": orthogonal_dxy[val_idx],
    }
    rows = []

    for name, prediction in (("kasa_circle", kasa_dxy[val_idx]), ("orthogonal_circle", orthogonal_dxy[val_idx])):
        correlation = common.pearson(target[val_idx], prediction)
        rows.append({"method": name, "pearson_r": correlation, "r_squared_signal": correlation**2, "n_validation": len(val_idx)})

    model_dir = common.BASE / "models"
    model_dir.mkdir(exist_ok=True)
    for name, (features, model) in models.items():
        model.fit(features[train_idx], target[train_idx])
        prediction = model.predict(features[val_idx])
        correlation = common.pearson(target[val_idx], prediction)
        rows.append({"method": name, "pearson_r": correlation, "r_squared_signal": correlation**2, "n_validation": len(val_idx)})
        prediction_data[name] = prediction
        joblib.dump(model, model_dir / f"outer_only_{name}.joblib", compress=3)

    # Existing raw-hit + global-circle method, evaluated on the identical split.
    learned_path = common.RESULTS_DIR / "learned_dxy_predictions.npz"
    if learned_path.exists():
        with np.load(learned_path) as learned:
            prediction = learned[f"learned__cutoff_{CUTOFF:.4f}"]
        correlation = common.pearson(target[val_idx], prediction)
        rows.append({"method": "raw_hits_plus_circle", "pearson_r": correlation, "r_squared_signal": correlation**2, "n_validation": len(val_idx)})
        prediction_data["raw_hits_plus_circle"] = prediction

    # Cluster bootstrap whole events, preserving within-event dependence.
    validation_events = data["ids"][val_idx, 0]
    unique_events = np.unique(validation_events)
    event_rows = [np.flatnonzero(validation_events == event) for event in unique_events]
    rng = np.random.default_rng(20260909)
    bootstrap_indices = [
        np.concatenate([event_rows[item] for item in rng.integers(0, len(event_rows), len(event_rows))])
        for _ in range(2000)
    ]
    for row in rows:
        prediction = prediction_data[row["method"]]
        samples = [common.pearson(target[val_idx][indices], prediction[indices]) for indices in bootstrap_indices]
        row["event_bootstrap_r_low"] = float(np.nanpercentile(samples, 2.5))
        row["event_bootstrap_r_high"] = float(np.nanpercentile(samples, 97.5))

    rows.sort(key=lambda row: row["pearson_r"], reverse=True)
    reference = prediction_data["raw_hits_plus_circle"]
    best = prediction_data[rows[0]["method"]]
    delta_samples = [
        common.pearson(target[val_idx][indices], best[indices])
        - common.pearson(target[val_idx][indices], reference[indices])
        for indices in bootstrap_indices
    ]
    delta_interval = np.nanpercentile(delta_samples, [2.5, 50, 97.5])
    output_path = common.RESULTS_DIR / "outer_only_circle_method_benchmark.csv"
    with output_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(common.RESULTS_DIR / "outer_only_circle_method_predictions.npz", **prediction_data)
    for row in rows:
        print(
            f"{row['method']:32s} r={row['pearson_r']: .4f}  r^2={row['r_squared_signal']: .3f}  "
            f"95% CI=[{row['event_bootstrap_r_low']:.3f}, {row['event_bootstrap_r_high']:.3f}]"
        )
    print(
        f"best-minus-raw+circle delta r: median={delta_interval[1]:.4f}, "
        f"95% event-bootstrap CI=[{delta_interval[0]:.4f}, {delta_interval[2]:.4f}]"
    )


if __name__ == "__main__":
    main()
