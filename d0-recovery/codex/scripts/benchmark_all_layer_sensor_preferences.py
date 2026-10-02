"""Optimize upper/lower sensor preference while retaining every outer layer."""

from __future__ import annotations

import csv
import json

import numpy as np
import pandas as pd

import common
from helix_fit import FitError, algebraic_seed

RAW = common.BASE.parent / "recovering-d0" / "full_hits_output" / "full_hits_long.csv"
N_LAYERS = 6
PT_EDGES = np.arange(0.0, 201.0, 25.0)


def build_side_arrays(data):
    columns = [
        "event", "sim_idx", "hit_index", "hit_type", "layer", "is_lower", "is_upper",
        "x", "y", "z", "r",
    ]
    raw = pd.read_csv(RAW, usecols=columns)
    raw = raw[raw.hit_type.eq(4)].copy()
    raw["side"] = np.where(raw.is_lower.eq(1), 0, 1)
    raw = (
        raw.sort_values(["event", "sim_idx", "layer", "side", "hit_index"])
        .drop_duplicates(["event", "sim_idx", "layer", "side"], keep="first")
    )
    track_lookup = {tuple(key): index for index, key in enumerate(data["ids"].tolist())}
    lower = np.full((len(data["truth"]), N_LAYERS, 6), np.nan)
    upper = np.full_like(lower, np.nan)
    for row in raw.itertuples(index=False):
        track = track_lookup.get((int(row.event), int(row.sim_idx)))
        layer = int(row.layer) - 1
        if track is None or not 0 <= layer < N_LAYERS:
            continue
        target = lower if int(row.side) == 0 else upper
        target[track, layer] = [row.x, row.y, row.z, row.r, row.hit_type, row.layer]
    return lower, upper


def selected_hits(lower, upper, track: int, mask: int):
    hits = []
    for layer in range(N_LAYERS):
        prefer_upper = bool(mask & (1 << layer))
        preferred = upper[track, layer] if prefer_upper else lower[track, layer]
        fallback = lower[track, layer] if prefer_upper else upper[track, layer]
        if np.isfinite(preferred[0]):
            hits.append(preferred)
        elif np.isfinite(fallback[0]):
            hits.append(fallback)
    return np.asarray(hits)


def fast_d0(hits):
    """Transverse Kasa result only, used for the 64-rule training search."""
    if len(hits) < 3:
        return np.nan
    x, y = hits[:, 0], hits[:, 1]
    design = np.column_stack([x, y, np.ones_like(x)])
    coefficients, _, rank, _ = np.linalg.lstsq(design, -(x * x + y * y), rcond=None)
    if rank < 3:
        return np.nan
    a, b, constant = coefficients
    center = np.array([-0.5 * a, -0.5 * b])
    radius_squared = float(center @ center - constant)
    if not np.isfinite(radius_squared) or radius_squared <= 0:
        return np.nan
    radius = np.sqrt(radius_squared)
    tangent = np.diff(hits[:, :2], axis=0)
    radial = hits[:-1, :2] - center
    cross = tangent[:, 0] * radial[:, 1] - tangent[:, 1] * radial[:, 0]
    sign = 1.0 if np.isclose(np.mean(cross), 0.0) else float(np.sign(np.mean(cross)))
    return sign * (radius - np.linalg.norm(center))


def predict_d0(lower, upper, indices, mask):
    output = np.full(len(indices), np.nan)
    for position, track in enumerate(indices):
        output[position] = fast_d0(selected_hits(lower, upper, int(track), mask))
    return output


def predict_state(lower, upper, indices, mask):
    output = np.full((len(indices), 5), np.nan)
    for position, track in enumerate(indices):
        try:
            output[position] = algebraic_seed(selected_hits(lower, upper, int(track), mask))
        except (FitError, ValueError, np.linalg.LinAlgError, FloatingPointError):
            pass
    return output


def pull(actual, predicted):
    valid = np.isfinite(actual) & np.isfinite(predicted)
    actual, predicted = actual[valid], predicted[valid]
    sigma = np.std(actual, ddof=1)
    return float(np.sqrt(np.mean(((predicted - actual) / sigma) ** 2))) if len(actual) > 1 and sigma > 0 else np.nan


def main():
    data = common.load_tracks()
    with np.load(common.DATA_DIR / "train_val_split.npz") as split:
        train_idx, val_idx = split["train_idx"], split["val_idx"]
    lower, upper = build_side_arrays(data)
    train_truth = data["truth"][train_idx, 3]

    scores = []
    for mask in range(1 << N_LAYERS):
        prediction = predict_d0(lower, upper, train_idx, mask)
        score = common.pearson(train_truth, prediction)
        scores.append(score)
        print(f"mask={mask:02d} train r={score:.5f}")
    best_mask = int(np.nanargmax(scores))

    methods = {
        "lower_preferred_all_layers": 0,
        "upper_preferred_all_layers": (1 << N_LAYERS) - 1,
        "training_optimal_all_layers": best_mask,
    }
    truth = data["truth"][val_idx]
    true_pt = 1.0 / np.abs(truth[:, 0])
    saved = {"truth": truth, "true_pt": true_pt}
    rows = []
    for method, mask in methods.items():
        prediction = predict_state(lower, upper, val_idx, mask)
        saved[method] = prediction
        for bin_index, (low, high) in enumerate(zip(PT_EDGES[:-1], PT_EDGES[1:])):
            selected = (true_pt >= low) & (true_pt < high if bin_index < len(PT_EDGES) - 2 else true_pt <= high)
            actual, fitted = truth[selected, 3], prediction[selected, 3]
            valid = np.isfinite(actual) & np.isfinite(fitted)
            rows.append({
                "method": method, "pt_bin_GeV": f"{low:.0f}-{high:.0f}",
                "pearson_r": common.pearson(actual, fitted), "pull": pull(actual, fitted),
                "n_validation": int(valid.sum()),
            })
        actual, fitted = truth[:, 3], prediction[:, 3]
        valid = np.isfinite(actual) & np.isfinite(fitted)
        rows.append({
            "method": method, "pt_bin_GeV": "all",
            "pearson_r": common.pearson(actual, fitted), "pull": pull(actual, fitted),
            "n_validation": int(valid.sum()),
        })

    preferences = ["upper" if best_mask & (1 << layer) else "lower" for layer in range(N_LAYERS)]
    metadata = {
        "baseline": "lower preferred in every layer; upper fallback",
        "search": "all 64 fixed upper/lower preference patterns; opposite-side fallback",
        "best_mask": best_mask,
        "best_preferences_layers_1_to_6": preferences,
        "best_training_pearson_r": float(scores[best_mask]),
        "all_training_scores": [float(value) for value in scores],
    }
    with (common.RESULTS_DIR / "all_layer_sensor_preference_benchmark.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (common.RESULTS_DIR / "all_layer_sensor_preference_rule.json").open("w") as handle:
        json.dump(metadata, handle, indent=2)
    np.savez_compressed(common.RESULTS_DIR / "all_layer_sensor_preference_predictions.npz", **saved)

    print("Best layer preferences:", preferences)
    for row in rows:
        if row["pt_bin_GeV"] == "all":
            print(f"{row['method']:36s} r={row['pearson_r']:.5f} pull={row['pull']:.2f} n={row['n_validation']}")


if __name__ == "__main__":
    main()
