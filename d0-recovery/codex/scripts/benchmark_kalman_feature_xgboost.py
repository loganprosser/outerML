"""Add Kalman-inspired sequential features to the best outer-only XGBoost.

The baseline and every candidate use the same pseudo-Huber XGBoost settings,
training events, validation events, and all-distinct-layer triplet features.
Candidates add either final EKF states, progressive circle-update diagnostics,
or both.  No truth or event-level feature is supplied to any model.
"""

from __future__ import annotations

import csv
from itertools import combinations

import joblib
import numpy as np
from xgboost import XGBRegressor

import common
from benchmark_outer_circle_methods import state_to_circle, summaries
from helix_fit import FitError, algebraic_seed, predict_at_radius

CUTOFF = 19.499369487691943
MODEL_NAMES = (
    "baseline_all_triplets",
    "all_triplets_plus_ekf_states",
    "all_triplets_plus_progressive_updates",
    "all_triplets_plus_all_kalman_features",
)


def xgboost_model() -> XGBRegressor:
    """Return an exact copy of the established best model configuration."""
    return XGBRegressor(
        objective="reg:pseudohubererror",
        n_estimators=700,
        learning_rate=0.035,
        max_depth=5,
        min_child_weight=12,
        subsample=0.82,
        colsample_bytree=0.85,
        reg_lambda=4.0,
        reg_alpha=0.02,
        tree_method="hist",
        n_jobs=8,
        random_state=42,
    )


def safe_state(hits: np.ndarray) -> np.ndarray:
    try:
        return algebraic_seed(hits)
    except (FitError, ValueError, np.linalg.LinAlgError, FloatingPointError):
        return np.full(5, np.nan)


def state_delta(high: np.ndarray, low: np.ndarray) -> np.ndarray:
    delta = high - low
    delta[2] = common.wrap_angle(delta[2])
    return delta


def directional_update_features(sequence: np.ndarray, inward: bool) -> np.ndarray:
    """Summarize circle states and innovations as hits are incorporated."""
    count = len(sequence)
    if count < 3:
        return np.full(44, np.nan)

    states: list[np.ndarray] = []
    innovations: list[np.ndarray] = []
    radial_innovations: list[float] = []
    sizes = range(3, count + 1)
    for size in sizes:
        subset = sequence[-size:] if inward else sequence[:size]
        subset = subset[np.argsort(subset[:, 3])]
        state = safe_state(subset)
        states.append(state)
        if size == 3 or not np.isfinite(states[-2]).all():
            continue

        new_hit = sequence[count - size] if inward else sequence[size - 1]
        previous = states[-2]
        try:
            predicted = predict_at_radius(previous, float(new_hit[3]))
            measured = np.array([np.arctan2(new_hit[1], new_hit[0]), new_hit[2]])
            innovation = measured - predicted
            innovation[0] = common.wrap_angle(innovation[0])
            innovations.append(innovation)
        except (FitError, ValueError, np.linalg.LinAlgError, FloatingPointError):
            pass
        try:
            center, radius = state_to_circle(previous)
            radial_innovations.append(float(np.linalg.norm(new_hit[:2] - center) - radius))
        except (FitError, ValueError, np.linalg.LinAlgError, FloatingPointError):
            pass

    values = np.asarray(states)
    finite_rows = np.isfinite(values).all(axis=1)
    valid_states = values[finite_rows]
    if len(valid_states) == 0:
        return np.full(44, np.nan)
    deltas = np.asarray(
        [state_delta(values[index], values[index - 1]) for index in range(1, len(values))
         if np.isfinite(values[index]).all() and np.isfinite(values[index - 1]).all()]
    )

    output: list[float] = []
    output.extend(valid_states[0])
    output.extend(valid_states[-1])
    output.extend(np.mean(valid_states, axis=0))
    output.extend(np.std(valid_states, axis=0))
    if len(deltas):
        output.extend(np.mean(deltas, axis=0))
        output.extend(np.std(deltas, axis=0))
        output.extend(np.max(np.abs(deltas), axis=0))
    else:
        output.extend([np.nan] * 15)
    if innovations:
        innovation_values = np.asarray(innovations)
        for column in range(2):
            output.extend(
                [np.mean(innovation_values[:, column]), np.std(innovation_values[:, column]),
                 np.max(np.abs(innovation_values[:, column]))]
            )
    else:
        output.extend([np.nan] * 6)
    if radial_innovations:
        radial_values = np.asarray(radial_innovations)
        output.extend([np.mean(radial_values), np.std(radial_values), np.max(np.abs(radial_values))])
    else:
        output.extend([np.nan] * 3)
    return np.asarray(output)


def one_per_layer(hits: np.ndarray, use_upper: bool) -> np.ndarray:
    chosen = []
    for layer in np.unique(hits[:, 5]):
        candidates = hits[hits[:, 5] == layer]
        chosen.append(candidates[np.argmax(candidates[:, 3]) if use_upper else np.argmin(candidates[:, 3])])
    return np.asarray(chosen)[np.argsort(np.asarray(chosen)[:, 3])]


def progressive_features(hits: np.ndarray) -> np.ndarray:
    """Forward/backward update summaries for all, lower, and upper hit views."""
    ordered = hits[np.argsort(hits[:, 3])]
    views = (ordered, one_per_layer(ordered, False), one_per_layer(ordered, True))
    return np.concatenate(
        [directional_update_features(view, inward) for view in views for inward in (False, True)]
    )


def build_features(data: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cache = common.DATA_DIR / "outer_only_kalman_xgboost_features.npz"
    if cache.exists():
        with np.load(cache) as saved:
            return saved["baseline"], saved["ekf"], saved["progressive"]

    with np.load(common.DATA_DIR / "outer_only_circle_features.npz") as saved:
        original = saved["ensemble"].copy()
        ekf = saved["kalman"].copy()
    added = np.full((len(data["truth"]), 18), np.nan)
    progressive = np.full((len(data["truth"]), 264), np.nan)
    for track_index in range(len(data["truth"])):
        hits = common.track_hits(data, track_index, CUTOFF)
        if len(hits) < 3:
            continue
        reference = safe_state(hits)
        states = []
        for indices in combinations(range(len(hits)), 3):
            subset = hits[list(indices)]
            if len(np.unique(subset[:, 5])) < 3:
                continue
            state = safe_state(subset)
            if np.isfinite(state).all():
                states.append(state)
        added[track_index] = summaries(states, reference[2])
        progressive[track_index] = progressive_features(hits)
        if (track_index + 1) % 5000 == 0:
            print(f"built sequential features for {track_index + 1:,} tracks")
    baseline = np.column_stack([original, added])
    np.savez_compressed(cache, baseline=baseline, ekf=ekf, progressive=progressive)
    return baseline, ekf, progressive


def main() -> None:
    data = common.load_tracks()
    with np.load(common.DATA_DIR / "train_val_split.npz") as split:
        train_idx, val_idx = split["train_idx"], split["val_idx"]
    baseline, ekf, progressive = build_features(data)
    feature_sets = {
        MODEL_NAMES[0]: baseline,
        MODEL_NAMES[1]: np.column_stack([baseline, ekf]),
        MODEL_NAMES[2]: np.column_stack([baseline, progressive]),
        MODEL_NAMES[3]: np.column_stack([baseline, ekf, progressive]),
    }
    target = data["truth"][:, 3] * 1e4
    validation_truth = target[val_idx]
    validation_pt = 1.0 / np.abs(data["truth"][val_idx, 0])
    predictions = {"truth_dxy_um": validation_truth, "true_pt_gev": validation_pt}
    rows = []
    for name, features in feature_sets.items():
        model = xgboost_model()
        model.fit(features[train_idx], target[train_idx])
        prediction = model.predict(features[val_idx])
        predictions[name] = prediction
        for population, selected in (
            ("all", np.ones(len(val_idx), dtype=bool)),
            ("pt_ge_130", validation_pt >= 130.0),
        ):
            correlation = common.pearson(validation_truth[selected], prediction[selected])
            rows.append(
                {"method": name, "population": population, "pearson_r": correlation,
                 "r_squared_signal": correlation**2, "n": int(selected.sum())}
            )
        joblib.dump(model, common.BASE / "models" / f"{name}.joblib", compress=3)
        print(f"{name}: all r={rows[-2]['pearson_r']:.4f}, high-pT r={rows[-1]['pearson_r']:.4f}")

    validation_events = data["ids"][val_idx, 0]
    event_groups = [np.flatnonzero(validation_events == event) for event in np.unique(validation_events)]
    rng = np.random.default_rng(20260911)
    bootstrap = [
        np.concatenate([event_groups[item] for item in rng.integers(0, len(event_groups), len(event_groups))])
        for _ in range(1000)
    ]
    baseline_prediction = predictions[MODEL_NAMES[0]]
    for name in MODEL_NAMES[1:]:
        candidate = predictions[name]
        deltas = np.asarray([
            common.pearson(validation_truth[index], candidate[index])
            - common.pearson(validation_truth[index], baseline_prediction[index])
            for index in bootstrap
        ])
        print(
            f"{name} minus baseline: delta r={common.pearson(validation_truth, candidate) - common.pearson(validation_truth, baseline_prediction):+.4f}, "
            f"95% event-bootstrap CI=[{np.percentile(deltas, 2.5):+.4f}, {np.percentile(deltas, 97.5):+.4f}]"
        )

    with (common.RESULTS_DIR / "kalman_feature_xgboost_benchmark.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(common.RESULTS_DIR / "kalman_feature_xgboost_predictions.npz", **predictions)


if __name__ == "__main__":
    main()
