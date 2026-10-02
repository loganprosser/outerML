"""Outer-only benchmark for true seed-then-subsequent-hit EKF variants."""

from __future__ import annotations

import csv

import numpy as np

import common
from helix_fit import FitError, algebraic_seed, sequential_outer_ekf_fit

CUTOFF = 19.499369487691943


def main() -> None:
    data = common.load_tracks()
    with np.load(common.DATA_DIR / "train_val_split.npz") as split:
        validation = split["val_idx"]
    truth = data["truth"][validation, 3]
    configurations = {
        "circle_all_outer_hits": None,
        "sequential_ekf_50um": (0.005, 0.0),
        "sequential_ekf_150um": (0.015, 0.0),
        "sequential_ekf_500um": (0.050, 0.0),
        "sequential_ekf_process_q1": (0.015, 1.0),
        "sequential_ekf_process_q3": (0.015, 3.0),
    }
    predictions = {"truth_dxy": truth}
    rows = []
    for name, configuration in configurations.items():
        predicted = np.full(len(validation), np.nan)
        for output_index, track_index in enumerate(validation):
            hits = common.track_hits(data, int(track_index), CUTOFF)
            try:
                state = (
                    algebraic_seed(hits)
                    if configuration is None
                    else sequential_outer_ekf_fit(
                        hits,
                        sigma_rphi_cm=configuration[0],
                        process_noise_scale=configuration[1],
                    )
                )
                predicted[output_index] = state[3]
            except (FitError, ValueError, np.linalg.LinAlgError, FloatingPointError):
                pass
        correlation = common.pearson(truth, predicted)
        rows.append(
            {
                "method": name,
                "pearson_r": correlation,
                "r_squared_signal": correlation**2,
                "n_valid": int(np.isfinite(predicted).sum()),
            }
        )
        predictions[name] = predicted
        print(f"{name:30s} r={correlation: .4f}, r^2={correlation**2:.3f}, n={np.isfinite(predicted).sum()}")
    with (common.RESULTS_DIR / "outer_only_kalman_benchmark.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(common.RESULTS_DIR / "outer_only_kalman_predictions.npz", **predictions)


if __name__ == "__main__":
    main()

