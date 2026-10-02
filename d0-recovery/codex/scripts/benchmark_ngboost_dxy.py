"""NGBoost distributional regression for outer-only, circle-derived d0."""

from __future__ import annotations

import csv

import joblib
import numpy as np
from ngboost import NGBRegressor
from ngboost.distns import Laplace, Normal
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeRegressor

import common


def main() -> None:
    data = common.load_tracks()
    with np.load(common.DATA_DIR / "train_val_split.npz") as split:
        train_idx, val_idx = split["train_idx"], split["val_idx"]
    with np.load(common.DATA_DIR / "outer_only_circle_features.npz") as saved:
        features = saved["ensemble"]

    imputer = SimpleImputer(strategy="median")
    train_features = imputer.fit_transform(features[train_idx])
    validation_features = imputer.transform(features[val_idx])
    # Micrometers make the distributional scale numerically natural.
    target_um = data["truth"][:, 3] * 1e4
    true_pt = 1.0 / np.abs(data["truth"][val_idx, 0])
    high_pt = true_pt >= 130.0
    base = DecisionTreeRegressor(max_depth=3, min_samples_leaf=20, random_state=42)
    configurations = {
        "ngboost_normal": Normal,
        "ngboost_laplace": Laplace,
    }
    rows = []
    predictions = {"truth_dxy_um": target_um[val_idx], "true_pt": true_pt}
    model_dir = common.BASE / "models"

    for name, distribution in configurations.items():
        model = NGBRegressor(
            Dist=distribution,
            Base=base,
            natural_gradient=True,
            n_estimators=450,
            learning_rate=0.03,
            minibatch_frac=0.8,
            col_sample=0.85,
            verbose=False,
            random_state=42,
            validation_fraction=0.12,
            early_stopping_rounds=35,
        )
        model.fit(train_features, target_um[train_idx])
        predictive = model.pred_dist(validation_features)
        mean = model.predict(validation_features)
        scale = np.asarray(predictive.scale)
        predictions[f"{name}_mean"] = mean
        predictions[f"{name}_scale"] = scale

        for population, selected in (("all", np.ones(len(val_idx), dtype=bool)), ("pt_ge_130", high_pt)):
            correlation = common.pearson(target_um[val_idx][selected], mean[selected])
            rows.append(
                {
                    "method": name,
                    "population": population,
                    "coverage": 1.0,
                    "pearson_r": correlation,
                    "r_squared_signal": correlation**2,
                    "n": int(selected.sum()),
                }
            )

        # Uncertainty selection is evaluated inclusively. Coverage means the
        # fraction with the smallest predicted distributional scale retained.
        order = np.argsort(scale)
        for coverage in (0.25, 0.50, 0.75):
            retained = order[: round(coverage * len(order))]
            correlation = common.pearson(target_um[val_idx][retained], mean[retained])
            rows.append(
                {
                    "method": name,
                    "population": "lowest_predicted_uncertainty",
                    "coverage": coverage,
                    "pearson_r": correlation,
                    "r_squared_signal": correlation**2,
                    "n": len(retained),
                }
            )
        joblib.dump({"imputer": imputer, "model": model}, model_dir / f"{name}.joblib", compress=3)
        print(
            f"{name}: all r={rows[-5]['pearson_r']:.4f}, "
            f"high-pT r={rows[-4]['pearson_r']:.4f}, "
            f"median scale={np.median(scale):.3f} um"
        )

    output = common.RESULTS_DIR / "ngboost_outer_dxy_benchmark.csv"
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(common.RESULTS_DIR / "ngboost_outer_dxy_predictions.npz", **predictions)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()

