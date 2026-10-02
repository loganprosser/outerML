"""High-pT outer-only d0 models based on circle ensembles and event context."""

from __future__ import annotations

import csv

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

import common

PT_THRESHOLD_GEV = 130.0


def leave_one_out_vertex_features(ids: np.ndarray, circle: np.ndarray) -> np.ndarray:
    """Estimate a prompt vertex from other outer-only circles in each event."""
    output = np.full((len(ids), 4), np.nan)
    for event in np.unique(ids[:, 0]):
        members = np.flatnonzero(ids[:, 0] == event)
        for index in members:
            others = members[members != index]
            valid = np.isfinite(circle[others]).all(axis=1)
            others = others[valid]
            if len(others) < 2:
                continue
            phi = circle[others, 2]
            design = np.column_stack([-np.sin(phi), np.cos(phi)])
            observed_d0 = circle[others, 3]
            fitted_pt = np.clip(1.0 / np.abs(circle[others, 0]), 2.0, 200.0)
            weights = (fitted_pt / 50.0) ** 2
            normal = design.T @ (weights[:, None] * design) + 1e-12 * np.eye(2)
            vertex = np.linalg.solve(normal, design.T @ (weights * observed_d0))
            candidate_phi = circle[index, 2]
            candidate_d0 = -vertex[0] * np.sin(candidate_phi) + vertex[1] * np.cos(candidate_phi)
            output[index] = [vertex[0], vertex[1], candidate_d0, len(others)]
    return output


def extra_trees():
    return make_pipeline(
        SimpleImputer(),
        ExtraTreesRegressor(
            n_estimators=500,
            min_samples_leaf=3,
            max_features=0.8,
            n_jobs=-1,
            random_state=42,
        ),
    )


def main() -> None:
    data = common.load_tracks()
    with np.load(common.DATA_DIR / "train_val_split.npz") as split:
        train_idx, val_idx = split["train_idx"], split["val_idx"]
    with np.load(common.DATA_DIR / "outer_only_circle_features.npz") as saved:
        ensemble = saved["ensemble"]
    circle = ensemble[:, :5]
    vertex = leave_one_out_vertex_features(data["ids"], circle)
    combined = np.column_stack([ensemble, vertex])
    target = data["truth"][:, 3]
    fitted_pt = 1.0 / np.abs(circle[:, 0])
    true_pt = 1.0 / np.abs(data["truth"][:, 0])
    high_train = train_idx[fitted_pt[train_idx] >= PT_THRESHOLD_GEV]
    high_validation = val_idx[true_pt[val_idx] >= PT_THRESHOLD_GEV]

    methods = {
        "extra_trees_all_pt": (ensemble, train_idx, extra_trees()),
        "extra_trees_high_pt": (ensemble, high_train, extra_trees()),
        "extra_trees_high_pt_plus_vertex": (combined, high_train, extra_trees()),
        "hist_high_pt": (
            ensemble,
            high_train,
            HistGradientBoostingRegressor(max_iter=250, max_leaf_nodes=31, learning_rate=0.06, random_state=42),
        ),
        "random_forest_high_pt": (
            ensemble,
            high_train,
            make_pipeline(
                SimpleImputer(),
                RandomForestRegressor(n_estimators=400, min_samples_leaf=3, max_features=0.8, n_jobs=-1, random_state=42),
            ),
        ),
    }
    rows, predictions = [], {"truth_dxy": target[high_validation]}
    model_dir = common.BASE / "models"
    for name, (features, training, model) in methods.items():
        model.fit(features[training], target[training])
        prediction = model.predict(features[high_validation])
        correlation = common.pearson(target[high_validation], prediction)
        rows.append(
            {
                "method": name,
                "pearson_r": correlation,
                "r_squared_signal": correlation**2,
                "n_train": len(training),
                "n_validation": len(high_validation),
                "true_pt_threshold_gev": PT_THRESHOLD_GEV,
            }
        )
        predictions[name] = prediction
        joblib.dump(model, model_dir / f"{name}.joblib", compress=3)
        print(f"{name:38s} r={correlation:.4f}, r^2={correlation**2:.3f}, n={len(high_validation)}")

    # Non-learned comparisons on the same high-pT tracks.
    for name, prediction in (
        ("kasa_circle", circle[high_validation, 3]),
        ("leave_one_out_event_vertex", vertex[high_validation, 2]),
    ):
        correlation = common.pearson(target[high_validation], prediction)
        rows.append(
            {
                "method": name,
                "pearson_r": correlation,
                "r_squared_signal": correlation**2,
                "n_train": 0,
                "n_validation": len(high_validation),
                "true_pt_threshold_gev": PT_THRESHOLD_GEV,
            }
        )
        predictions[name] = prediction
        print(f"{name:38s} r={correlation:.4f}, r^2={correlation**2:.3f}, n={len(high_validation)}")

    # Cluster-bootstrap high-pT candidates by event.
    high_events = data["ids"][high_validation, 0]
    unique_events = np.unique(high_events)
    event_rows = [np.flatnonzero(high_events == event) for event in unique_events]
    rng = np.random.default_rng(20260909)
    bootstrap_indices = [
        np.concatenate([event_rows[item] for item in rng.integers(0, len(event_rows), len(event_rows))])
        for _ in range(2000)
    ]
    for row in rows:
        prediction = predictions[row["method"]]
        samples = [common.pearson(target[high_validation][indices], prediction[indices]) for indices in bootstrap_indices]
        row["event_bootstrap_r_low"] = float(np.nanpercentile(samples, 2.5))
        row["event_bootstrap_r_high"] = float(np.nanpercentile(samples, 97.5))

    rows.sort(key=lambda row: row["pearson_r"], reverse=True)
    with (common.RESULTS_DIR / "high_pt_outer_dxy_benchmark.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(common.RESULTS_DIR / "high_pt_outer_dxy_predictions.npz", **predictions)



if __name__ == "__main__":
    main()
