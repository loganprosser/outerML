"""Train a Kasa-conditioned d0 mean head and calibrated variance head."""

from __future__ import annotations

import argparse
import csv

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

import common


def mean_head(seed: int = 42) -> HistGradientBoostingRegressor:
    # Kept identical to the established learned-d0 central estimator.
    return HistGradientBoostingRegressor(
        learning_rate=0.08,
        max_iter=180,
        max_leaf_nodes=31,
        l2_regularization=1e-8,
        random_state=seed,
    )


def variance_head(seed: int = 142) -> HistGradientBoostingRegressor:
    # Gamma deviance with its log link keeps the conditional variance positive.
    return HistGradientBoostingRegressor(
        loss="gamma",
        learning_rate=0.06,
        max_iter=180,
        max_leaf_nodes=15,
        min_samples_leaf=35,
        l2_regularization=1e-5,
        random_state=seed,
    )


def grouped_oof_mean(features, target, groups, folds: int) -> np.ndarray:
    prediction = np.full(len(target), np.nan)
    splitter = GroupKFold(n_splits=folds)
    for fold, (fit_index, held_index) in enumerate(splitter.split(features, target, groups)):
        model = mean_head(42 + fold)
        model.fit(features[fit_index], target[fit_index])
        prediction[held_index] = model.predict(features[held_index])
    if not np.isfinite(prediction).all():
        raise RuntimeError("cross-fitted mean predictions are incomplete")
    return prediction


def metric_row(cutoff, truth, mean, sigma, kasa, calibration, n_train):
    residual = mean - truth
    pull = residual / sigma
    finite_kasa = np.isfinite(kasa)
    lower_quartile, upper_quartile = np.quantile(sigma, [0.25, 0.75])
    return {
        "cutoff_cm": cutoff,
        "n_train_tracks": n_train,
        "n_validation_tracks": len(truth),
        "n_valid_kasa": int(finite_kasa.sum()),
        "kasa_pearson_r": common.pearson(truth, kasa),
        "mean_head_pearson_r": common.pearson(truth, mean),
        "median_abs_error_um": float(np.median(np.abs(residual)) * common.UM_PER_CM),
        "median_predicted_sigma_um": float(np.median(sigma) * common.UM_PER_CM),
        "variance_calibration_factor": calibration,
        "pull_mean": float(np.mean(pull)),
        "pull_std": float(np.std(pull, ddof=1)),
        "pull_rms": float(np.sqrt(np.mean(pull**2))),
        "coverage_1sigma": float(np.mean(np.abs(pull) <= 1.0)),
        "coverage_2sigma": float(np.mean(np.abs(pull) <= 2.0)),
        "sigma_abs_error_pearson_r": common.pearson(sigma, np.abs(residual)),
        "low_sigma_quartile_median_abs_error_um": float(
            np.median(np.abs(residual)[sigma <= lower_quartile]) * common.UM_PER_CM
        ),
        "high_sigma_quartile_median_abs_error_um": float(
            np.median(np.abs(residual)[sigma >= upper_quartile]) * common.UM_PER_CM
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, default=3, help="event-grouped folds for residual targets")
    parser.add_argument("--limit", type=int, help="smoke-test track limit; uses no saved production claims")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    common.prepare_output_dirs()
    data = common.load_tracks()
    train_idx, val_idx = common.load_split()
    if args.limit:
        # Preserve both sides of the frozen split for a fast code-path check.
        train_idx = train_idx[: args.limit]
        val_idx = val_idx[: max(200, args.limit // 4)]
    target = data["truth"][:, common.DXY_INDEX]
    groups = data["ids"][:, 0]
    if set(groups[train_idx]) & set(groups[val_idx]):
        raise RuntimeError("event leakage: train and validation events overlap")

    cutoffs = common.load_cutoffs()
    rows = []
    saved: dict[str, np.ndarray] = {
        "cutoffs_cm": np.asarray(cutoffs),
        "validation_idx": val_idx,
        "truth_dxy_cm": target[val_idx],
    }
    calibration_split = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=2718)

    for cutoff in cutoffs:
        features, kasa = common.make_features(data, cutoff)
        train_features = features[train_idx]
        train_target = target[train_idx]
        train_groups = groups[train_idx]

        # The variance head sees residuals from models that never trained on
        # the corresponding event.
        oof_mean = grouped_oof_mean(train_features, train_target, train_groups, args.folds)
        squared_error = np.maximum((oof_mean - train_target) ** 2, (0.02 / common.UM_PER_CM) ** 2)
        variance_fit, scale_calibration = next(
            calibration_split.split(train_features, squared_error, train_groups)
        )
        scale_model = variance_head()
        scale_model.fit(train_features[variance_fit], squared_error[variance_fit])
        raw_calibration_sigma = np.sqrt(
            np.maximum(scale_model.predict(train_features[scale_calibration]), 1e-20)
        )
        calibration = float(
            np.sqrt(np.mean(((oof_mean[scale_calibration] - train_target[scale_calibration]) / raw_calibration_sigma) ** 2))
        )

        central_model = mean_head()
        central_model.fit(train_features, train_target)
        validation_features = features[val_idx]
        mean = central_model.predict(validation_features)
        raw_variance = np.maximum(scale_model.predict(validation_features), 1e-20)
        sigma = np.sqrt(raw_variance) * calibration
        row = metric_row(
            cutoff, target[val_idx], mean, sigma, kasa[val_idx], calibration, len(train_idx)
        )
        rows.append(row)

        key = f"cutoff_{cutoff:.4f}"
        saved[f"mean__{key}"] = mean
        saved[f"sigma__{key}"] = sigma
        saved[f"kasa__{key}"] = kasa[val_idx]
        joblib.dump(
            {
                "mean_head": central_model,
                "variance_head": scale_model,
                "sigma_calibration": calibration,
                "cutoff_cm": cutoff,
                "feature_definition": "ordered retained hits plus five-parameter Kasa fit",
            },
            common.MODELS_DIR / f"dxy_heads_cutoff_{cutoff:.4f}.joblib",
            compress=3,
        )
        print(
            f"cutoff={cutoff:6.2f} cm  r={row['mean_head_pearson_r']:.3f}  "
            f"sigma50={row['median_predicted_sigma_um']:.2f} um  "
            f"pull mean={row['pull_mean']:+.2f} rms={row['pull_rms']:.2f}  "
            f"coverage={100 * row['coverage_1sigma']:.1f}%/{100 * row['coverage_2sigma']:.1f}%"
        )

    metrics_path = common.RESULTS_DIR / "dxy_variance_head_metrics.csv"
    with metrics_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(common.RESULTS_DIR / "dxy_variance_head_predictions.npz", **saved)
    print(f"Wrote {metrics_path}")


if __name__ == "__main__":
    main()
