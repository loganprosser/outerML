"""Fit the validation tracks at every radial cutoff and save metrics/predictions."""

from __future__ import annotations

import argparse
import csv

import numpy as np

import common
from helix_fit import FitError, algebraic_seed, iterated_ekf_fit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="Only fit the first N validation tracks (smoke tests).")
    parser.add_argument("--passes", type=int, default=3)
    args = parser.parse_args()

    common.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    data = common.load_tracks()
    with np.load(common.DATA_DIR / "train_val_split.npz") as split:
        validation = split["val_idx"]
    if args.limit:
        validation = validation[: args.limit]
    truth = data["truth"][validation]
    cutoffs = common.load_cutoffs()
    methods = ("algebraic_circle", "iterated_ekf")
    predictions: dict[str, np.ndarray] = {"truth": truth, "cutoffs": np.asarray(cutoffs)}
    rows = []

    for cutoff in cutoffs:
        hits_used = np.array([len(common.track_hits(data, int(i), cutoff)) for i in validation])
        for method in methods:
            fitted = np.full_like(truth, np.nan)
            for output_index, track_index in enumerate(validation):
                hits = common.track_hits(data, int(track_index), cutoff)
                if len(hits) < 3:
                    continue
                try:
                    seed = algebraic_seed(hits)
                    fitted[output_index] = (
                        seed
                        if method == "algebraic_circle"
                        else iterated_ekf_fit(hits, seed, passes=args.passes)
                    )
                except (FitError, ValueError, np.linalg.LinAlgError, FloatingPointError):
                    continue
            valid = np.isfinite(fitted).all(axis=1)
            row = {
                "method": method,
                "cutoff_cm": cutoff,
                "n_tracks": len(validation),
                "n_valid": int(valid.sum()),
                "failure_fraction": float(1.0 - valid.mean()),
                "mean_hits_used": float(hits_used.mean()),
                **common.summarize(truth, fitted),
            }
            rows.append(row)
            predictions[f"{method}__cutoff_{cutoff:.4f}"] = fitted
            print(
                f"{method:17s} cutoff={cutoff:6.2f} cm  valid={valid.sum():4d}/{len(valid)}  "
                f"dxy med={row['pca_dxy_median_abs'] * 1e4:7.2f} um  "
                f"r={row['pca_dxy_pearson_r']: .3f}"
            )

    metrics_path = common.RESULTS_DIR / "fit_metrics.csv"
    with metrics_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(common.RESULTS_DIR / "fit_predictions.npz", **predictions)
    print(f"Wrote {metrics_path}")


if __name__ == "__main__":
    main()
