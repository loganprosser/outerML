"""Test all distinct-layer outer-hit triplet circles with robust XGBoost."""

from __future__ import annotations

import csv
from itertools import combinations

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from xgboost import XGBRegressor

import common
from benchmark_outer_circle_methods import summaries
from helix_fit import FitError, algebraic_seed

CUTOFF = 19.499369487691943


def main() -> None:
    data = common.load_tracks()
    with np.load(common.DATA_DIR / "train_val_split.npz") as split:
        train_idx, val_idx = split["train_idx"], split["val_idx"]
    with np.load(common.DATA_DIR / "outer_only_circle_features.npz") as saved:
        original = saved["ensemble"]
    added = np.full((len(data["truth"]), 18), np.nan)
    for track_index in range(len(data["truth"])):
        hits = common.track_hits(data, track_index, CUTOFF)
        if len(hits) < 3:
            continue
        reference = algebraic_seed(hits)
        states = []
        for indices in combinations(range(len(hits)), 3):
            subset = hits[list(indices)]
            # Column 5 is detector layer. Near-duplicate overlap measurements
            # from one layer must not masquerade as independent geometry.
            if len(np.unique(subset[:, 5])) < 3:
                continue
            try:
                states.append(algebraic_seed(subset))
            except (FitError, ValueError, np.linalg.LinAlgError, FloatingPointError):
                pass
        added[track_index] = summaries(states, reference[2])
    features = np.column_stack([original, added])
    target_um = data["truth"][:, 3] * 1e4
    pt_validation = 1.0 / np.abs(data["truth"][val_idx, 0])
    models = {
        "xgboost_all_distinct_triplets": XGBRegressor(
            objective="reg:pseudohubererror", n_estimators=700, learning_rate=0.035,
            max_depth=5, min_child_weight=12, subsample=0.82, colsample_bytree=0.85,
            reg_lambda=4.0, reg_alpha=0.02, tree_method="hist", n_jobs=8, random_state=42,
        ),
        "extra_trees_all_distinct_triplets": make_pipeline(
            SimpleImputer(),
            ExtraTreesRegressor(n_estimators=500, min_samples_leaf=3, max_features=0.8, n_jobs=-1, random_state=42),
        ),
    }
    rows = []
    predictions = {"truth_dxy_um": target_um[val_idx]}
    for name, model in models.items():
        model.fit(features[train_idx], target_um[train_idx])
        prediction = model.predict(features[val_idx])
        predictions[name] = prediction
        for population, selected in (("all", np.ones(len(val_idx), bool)), ("pt_ge_130", pt_validation >= 130)):
            correlation = common.pearson(target_um[val_idx][selected], prediction[selected])
            rows.append({"method": name, "population": population, "pearson_r": correlation, "r_squared_signal": correlation**2, "n": int(selected.sum())})
        joblib.dump(model, common.BASE / "models" / f"{name}.joblib", compress=3)
        print(f"{name}: all r={rows[-2]['pearson_r']:.4f}, high-pT r={rows[-1]['pearson_r']:.4f}")
    with (common.RESULTS_DIR / "all_triplets_outer_dxy_benchmark.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(common.RESULTS_DIR / "all_triplets_outer_dxy_predictions.npz", **predictions)


if __name__ == "__main__":
    main()

