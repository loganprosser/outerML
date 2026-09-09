"""Null baseline + classical ML regressors across the same radius-cutoff
sweep as baseline_circle_fit.py, on the exact same val split, so every
number in this file is directly comparable to the circle-fit numbers.

Methods: null (predict train-set mean target, ignores input entirely),
linear regression, ridge, random forest, histogram gradient boosting.
No NN here (see mlp_sweep.py for that) — these are all "already-installed,
standard, boring" sklearn models, deliberately not exotic.
"""
import os

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.multioutput import MultiOutputRegressor

import common

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
SEED = 42


def sanitize(X):
    """Sentinel -999 for missing hits confuses distance/linear-scale models;
    the mask channel already flags 'missing', so zero the value channels."""
    X = X.copy()
    for slot in range(X.shape[1] // 5):
        base = slot * 5
        mask = X[:, base + 4] < 0.5
        X[mask, base : base + 4] = 0.0
    return X


def build_models():
    return {
        "null_mean": DummyRegressor(strategy="mean"),
        "linear": LinearRegression(),
        "ridge": Ridge(alpha=1.0, random_state=SEED),
        "random_forest": RandomForestRegressor(
            n_estimators=200, max_depth=12, n_jobs=-1, random_state=SEED
        ),
        "hist_gbm": MultiOutputRegressor(
            HistGradientBoostingRegressor(max_depth=6, random_state=SEED)
        ),
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    clean = common.load_clean_hits()
    cutoffs = common.load_cutoffs()
    tracks = common.build_track_table(clean)
    train_idx, val_idx = common.get_or_make_split(len(tracks))

    rows = []
    predictions = {}
    for cutoff in cutoffs:
        X, y, n_hits = common.make_feature_matrix(tracks, cutoff)
        X = sanitize(X)
        X_train, y_train = X[train_idx], y[train_idx]
        X_val, y_val = X[val_idx], y[val_idx]

        for method_name, model in build_models().items():
            model.fit(X_train, y_train)
            y_pred = model.predict(X_val)
            predictions[f"{method_name}__cutoff_{cutoff:.4f}"] = y_pred
            metrics = common.resolution_metrics(y_val, y_pred)
            rows.append(
                {
                    "method": method_name,
                    "cutoff_cm": cutoff,
                    "n_val_tracks": len(val_idx),
                    "mean_n_hits_used": float(n_hits[val_idx].mean()),
                    **{f"{name}_{stat}": metrics[name][stat] for name in metrics for stat in metrics[name]},
                }
            )
            print(
                f"{method_name:14s} cutoff={cutoff:7.2f}cm  "
                f"dxy_median_abs={metrics['pca_dxy']['median_abs']:.5f}  "
                f"dxy_rms={metrics['pca_dxy']['rms']:.5f}"
            )

    df = pd.DataFrame(rows)
    out_path = os.path.join(OUT_DIR, "ml_sweep_results.csv")
    df.to_csv(out_path, index=False)
    print(f"\nWrote {out_path}")

    _, y_all, _ = common.make_feature_matrix(tracks, cutoffs[0])
    pred_path = os.path.join(OUT_DIR, "ml_sweep_predictions.npz")
    np.savez(pred_path, y_true=y_all[val_idx], cutoffs=np.array(cutoffs), **predictions)
    print(f"Wrote {pred_path}")


if __name__ == "__main__":
    main()
