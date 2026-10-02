"""Learn a d0 correction on top of the deterministic helix geometry.

The model gets fixed radial hit slots plus the algebraic fit's five outputs.
Training and validation contain disjoint simulated events.
"""

from __future__ import annotations

import csv

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

import common
from helix_fit import FitError, algebraic_seed

MAX_HITS = 16
DXY_INDEX = 3


def make_features(data: dict[str, np.ndarray], cutoff: float) -> tuple[np.ndarray, np.ndarray]:
    n_tracks = len(data["truth"])
    # Per hit: x, y, z, r, occupancy. Then the five algebraic parameters,
    # fit-valid flag, and hit count.
    features = np.zeros((n_tracks, MAX_HITS * 5 + 7), dtype=np.float32)
    fits = np.full((n_tracks, 5), np.nan)
    for track_index in range(n_tracks):
        hits = common.track_hits(data, track_index, cutoff)
        if len(hits) > MAX_HITS:
            raise ValueError(f"track {track_index} has {len(hits)} hits; increase MAX_HITS")
        for slot, hit in enumerate(hits):
            start = slot * 5
            features[track_index, start : start + 4] = hit[:4]
            features[track_index, start + 4] = 1.0
        try:
            fits[track_index] = algebraic_seed(hits)
        except (FitError, ValueError, np.linalg.LinAlgError, FloatingPointError):
            pass
        valid = np.isfinite(fits[track_index]).all()
        features[track_index, MAX_HITS * 5 : MAX_HITS * 5 + 5] = fits[track_index] if valid else 0.0
        features[track_index, -2] = float(valid)
        features[track_index, -1] = len(hits)
    return features, fits


def main() -> None:
    common.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    model_dir = common.BASE / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    data = common.load_tracks()
    with np.load(common.DATA_DIR / "train_val_split.npz") as split:
        train_idx, val_idx = split["train_idx"], split["val_idx"]
    target = data["truth"][:, DXY_INDEX]
    predictions = {"truth_dxy": target[val_idx], "cutoffs": np.asarray(common.load_cutoffs())}
    rows = []

    train_events = set(data["ids"][train_idx, 0])
    validation_events = set(data["ids"][val_idx, 0])
    if train_events & validation_events:
        raise RuntimeError("event leakage: train and validation events overlap")

    for cutoff in common.load_cutoffs():
        features, geometric_fits = make_features(data, cutoff)
        model = HistGradientBoostingRegressor(
            learning_rate=0.08,
            max_iter=180,
            max_leaf_nodes=31,
            l2_regularization=1e-8,
            random_state=42,
        )
        model.fit(features[train_idx], target[train_idx])
        learned = model.predict(features[val_idx])
        geometric = geometric_fits[val_idx, DXY_INDEX]
        predictions[f"learned__cutoff_{cutoff:.4f}"] = learned
        predictions[f"geometric__cutoff_{cutoff:.4f}"] = geometric

        learned_summary = common.summarize(
            data["truth"][val_idx],
            np.column_stack(
                [
                    np.full(len(val_idx), np.nan),
                    np.full(len(val_idx), np.nan),
                    np.full(len(val_idx), np.nan),
                    learned,
                    np.full(len(val_idx), np.nan),
                ]
            ),
        )
        row = {
            "cutoff_cm": cutoff,
            "n_train_tracks": len(train_idx),
            "n_validation_tracks": len(val_idx),
            "n_train_events": len(train_events),
            "n_validation_events": len(validation_events),
            "geometric_pearson_r": common.pearson(target[val_idx], geometric),
            "learned_pearson_r": common.pearson(target[val_idx], learned),
            "geometric_median_abs_cm": float(np.nanmedian(np.abs(geometric - target[val_idx]))),
            "learned_median_abs_cm": learned_summary["pca_dxy_median_abs"],
            "learned_p68_abs_cm": learned_summary["pca_dxy_p68_abs"],
        }
        rows.append(row)
        joblib.dump(model, model_dir / f"dxy_calibrator_cutoff_{cutoff:.4f}.joblib", compress=3)
        print(
            f"cutoff={cutoff:6.2f} cm  geometric r={row['geometric_pearson_r']: .3f}  "
            f"learned r={row['learned_pearson_r']: .3f}  "
            f"learned med={row['learned_median_abs_cm'] * 1e4:5.2f} um"
        )

    with (common.RESULTS_DIR / "learned_dxy_metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(common.RESULTS_DIR / "learned_dxy_predictions.npz", **predictions)


if __name__ == "__main__":
    main()

