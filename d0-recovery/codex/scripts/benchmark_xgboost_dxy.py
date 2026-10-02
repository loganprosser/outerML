"""XGBoost checks on the fixed outer-only circle-derived feature table."""

from __future__ import annotations

import csv

import joblib
import numpy as np
from xgboost import XGBRegressor

import common


def main() -> None:
    data = common.load_tracks()
    with np.load(common.DATA_DIR / "train_val_split.npz") as split:
        train_idx, val_idx = split["train_idx"], split["val_idx"]
    with np.load(common.DATA_DIR / "outer_only_circle_features.npz") as saved:
        features = saved["ensemble"]
    target_um = data["truth"][:, 3] * 1e4
    true_pt = 1.0 / np.abs(data["truth"][val_idx, 0])
    configurations = {
        "xgboost_squared_error": "reg:squarederror",
        "xgboost_pseudo_huber": "reg:pseudohubererror",
        "xgboost_absolute_error": "reg:absoluteerror",
    }
    rows = []
    predictions = {"truth_dxy_um": target_um[val_idx], "true_pt": true_pt}
    model_dir = common.BASE / "models"
    for name, objective in configurations.items():
        model = XGBRegressor(
            objective=objective,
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
        model.fit(features[train_idx], target_um[train_idx])
        prediction = model.predict(features[val_idx])
        predictions[name] = prediction
        for population, selected in (
            ("all", np.ones(len(val_idx), dtype=bool)),
            ("pt_ge_130", true_pt >= 130.0),
        ):
            correlation = common.pearson(target_um[val_idx][selected], prediction[selected])
            rows.append(
                {
                    "method": name,
                    "population": population,
                    "pearson_r": correlation,
                    "r_squared_signal": correlation**2,
                    "n": int(selected.sum()),
                }
            )
        joblib.dump(model, model_dir / f"{name}.joblib", compress=3)
        print(
            f"{name:28s} all r={rows[-2]['pearson_r']:.4f}, "
            f"high-pT r={rows[-1]['pearson_r']:.4f}"
        )
    with (common.RESULTS_DIR / "xgboost_outer_dxy_benchmark.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(common.RESULTS_DIR / "xgboost_outer_dxy_predictions.npz", **predictions)


if __name__ == "__main__":
    main()

