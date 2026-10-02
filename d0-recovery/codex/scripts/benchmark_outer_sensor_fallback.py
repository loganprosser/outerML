"""Benchmark upper/lower outer-module sensor preference and fallback.

Each nominal outer layer contributes exactly one measurement.  Two policies
are compared: prefer the lower sensor and fall back to upper, or prefer upper
and fall back to lower.  Both all-layer and first-two-plus-farthest Kasa fits
are evaluated on the unchanged validation events.
"""

from __future__ import annotations

import csv

import numpy as np
import pandas as pd

import common
from helix_fit import FitError, algebraic_seed

RAW = common.BASE.parent / "recovering-d0" / "full_hits_output" / "full_hits_long.csv"
PT_EDGES = np.arange(0.0, 201.0, 25.0)


def choose_one_per_layer(raw: pd.DataFrame, preferred: str) -> pd.DataFrame:
    flag = "is_upper" if preferred == "upper" else "is_lower"
    selected = raw.assign(_preferred=raw[flag].eq(1))
    return (
        selected.sort_values(
            ["event", "sim_idx", "layer", "_preferred", "hit_index"],
            ascending=[True, True, True, False, True],
        )
        .drop_duplicates(["event", "sim_idx", "layer"], keep="first")
        .drop(columns="_preferred")
    )


def fit(hits: np.ndarray, optimized: bool) -> np.ndarray:
    hits = hits[np.argsort(hits[:, 3])]
    if optimized and len(hits) >= 3:
        hits = hits[[0, 1, -1]]
    try:
        return algebraic_seed(hits)
    except (FitError, ValueError, np.linalg.LinAlgError, FloatingPointError):
        return np.full(5, np.nan)


def pull(actual: np.ndarray, predicted: np.ndarray) -> float:
    valid = np.isfinite(actual) & np.isfinite(predicted)
    actual, predicted = actual[valid], predicted[valid]
    sigma = np.std(actual, ddof=1)
    return float(np.sqrt(np.mean(((predicted - actual) / sigma) ** 2))) if len(actual) > 1 and sigma > 0 else np.nan


def main() -> None:
    data = common.load_tracks()
    with np.load(common.DATA_DIR / "train_val_split.npz") as split:
        validation = split["val_idx"]
    validation_ids = data["ids"][validation]
    validation_keys = set(map(tuple, validation_ids.tolist()))
    truth = data["truth"][validation]
    true_pt = 1.0 / np.abs(truth[:, 0])

    columns = [
        "event", "sim_idx", "hit_index", "hit_type", "layer", "is_lower", "is_upper",
        "x", "y", "z", "r",
    ]
    raw = pd.read_csv(RAW, usecols=columns)
    raw = raw[raw.hit_type.eq(4)].copy()
    keys = list(zip(raw.event.to_numpy(), raw.sim_idx.to_numpy()))
    raw = raw[[key in validation_keys for key in keys]]

    predictions = {"truth": truth, "true_pt": true_pt}
    rows = []
    for preferred in ("lower", "upper"):
        selected = choose_one_per_layer(raw, preferred)
        groups = {
            key: group[["x", "y", "z", "r", "hit_type", "layer"]].to_numpy(float)
            for key, group in selected.groupby(["event", "sim_idx"], sort=False)
        }
        for optimized in (False, True):
            method = f"{preferred}_preferred__" + ("first_2_plus_farthest" if optimized else "all_layers")
            prediction = np.full((len(validation), 5), np.nan)
            for output_index, key in enumerate(map(tuple, validation_ids.tolist())):
                hits = groups.get(key, np.empty((0, 6)))
                prediction[output_index] = fit(hits, optimized)
            predictions[method] = prediction
            for bin_index, (low, high) in enumerate(zip(PT_EDGES[:-1], PT_EDGES[1:])):
                chosen = (true_pt >= low) & (true_pt < high if bin_index < len(PT_EDGES) - 2 else true_pt <= high)
                actual, predicted = truth[chosen, 3], prediction[chosen, 3]
                rows.append({
                    "method": method,
                    "pt_bin_GeV": f"{low:.0f}-{high:.0f}",
                    "pearson_r": common.pearson(actual, predicted),
                    "pull": pull(actual, predicted),
                    "n_validation": int((np.isfinite(actual) & np.isfinite(predicted)).sum()),
                })
            actual, predicted = truth[:, 3], prediction[:, 3]
            rows.append({
                "method": method, "pt_bin_GeV": "all",
                "pearson_r": common.pearson(actual, predicted), "pull": pull(actual, predicted),
                "n_validation": int((np.isfinite(actual) & np.isfinite(predicted)).sum()),
            })

    with (common.RESULTS_DIR / "outer_sensor_fallback_benchmark.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(common.RESULTS_DIR / "outer_sensor_fallback_predictions.npz", **predictions)
    for row in rows:
        if row["pt_bin_GeV"] == "all":
            print(f"{row['method']:46s} r={row['pearson_r']:.4f} pull={row['pull']:.2f} n={row['n_validation']}")


if __name__ == "__main__":
    main()
