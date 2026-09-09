"""Close the ML-vs-circle-fit correlation gap found in correlation_analysis.py:
plain regressors on raw (x,y,z) never learned the curvature-fitting relation
(r~0 everywhere) even where the circle fit proves signal exists (r=0.413 at
cutoff=0). Two things to try, both reusing the circle fit's own algebraic
work instead of asking a generic model to rediscover geometry from scratch:

1. "boosted": circle fit's own predicted 5 targets appended as input
   features alongside the raw hit slots. A model should trivially match
   circle-fit correlation (it can just copy that feature) and may beat it
   by correcting for effects the simple Kasa fit doesn't model.
2. "residual": predict (true - circle_fit) directly from raw hit features
   only (not given the circle fit's prediction) — tests whether there's
   learnable signal *beyond* the circle fit anywhere.
"""
import os

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import common

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
SEED = 42
DXY_IDX = 3


def sanitize(X):
    X = X.copy()
    for slot in range(X.shape[1] // 5):
        base = slot * 5
        mask = X[:, base + 4] < 0.5
        X[mask, base : base + 4] = 0.0
    return X


def build_models():
    return {
        "ridge_boosted": make_pipeline(StandardScaler(), Ridge(alpha=1.0, random_state=SEED)),
        "random_forest_boosted": RandomForestRegressor(n_estimators=300, max_depth=14, n_jobs=-1, random_state=SEED),
        "hist_gbm_boosted": MultiOutputRegressor(HistGradientBoostingRegressor(max_depth=6, random_state=SEED)),
    }


def pearson_safe(y_true, y_pred):
    finite = np.isfinite(y_pred)
    n = int(finite.sum())
    if n < 3 or np.std(y_pred[finite]) == 0:
        return np.nan, n
    r, _ = stats.pearsonr(y_true[finite], y_pred[finite])
    return r, n


def main():
    clean = common.load_clean_hits()
    cutoffs = common.load_cutoffs()
    tracks = common.build_track_table(clean)
    train_idx, val_idx = common.get_or_make_split(len(tracks))

    circle = np.load(os.path.join(OUT_DIR, "baseline_circle_fit_predictions.npz"))

    rows = []
    predictions = {}
    residual_predictions = {}
    y_true_saved = None
    for cutoff in cutoffs:
        X, y, n_hits = common.make_feature_matrix(tracks, cutoff)
        X = sanitize(X)

        # circle fit's own prediction for every track (train+val), as extra features
        circle_pred_full = np.full((len(tracks), 5), np.nan)
        circle_pred_full[val_idx] = circle[f"cutoff_{cutoff:.4f}"]
        # circle fit was only ever run on the val split; refit on train tracks here for boosted-feature use
        for i in train_idx:
            xs, ys, zs, rs = common.hits_above_cutoff(tracks[i], cutoff)
            if len(xs) < 3:
                continue
            try:
                import baseline_circle_fit as bcf

                circle_pred_full[i] = bcf.fit_helix_xyz(np.column_stack([xs, ys, zs]))
            except Exception:
                pass
        circle_valid = np.isfinite(circle_pred_full).all(axis=1).astype(np.float64).reshape(-1, 1)
        circle_pred_filled = np.nan_to_num(circle_pred_full, nan=0.0)

        X_boosted = np.hstack([X, circle_pred_filled, circle_valid])
        residual_target = y[:, DXY_IDX] - circle_pred_filled[:, DXY_IDX]

        y_true_saved = y[val_idx]
        for name, model in build_models().items():
            model.fit(X_boosted[train_idx], y[train_idx])
            y_pred = model.predict(X_boosted[val_idx])
            r, n = pearson_safe(y[val_idx][:, DXY_IDX], y_pred[:, DXY_IDX])
            predictions[f"{name}__cutoff_{cutoff:.4f}"] = y_pred
            rows.append({"approach": "boosted", "method": name, "cutoff_cm": cutoff, "pearson_r": r, "n_valid": n})
            print(f"[boosted]  {name:22s} cutoff={cutoff:7.2f}cm  r={r:.3f}  n={n}")

        # residual approach: predict (true - circle_fit) from RAW features only (single-target, dxy)
        resid_model = HistGradientBoostingRegressor(max_depth=6, random_state=SEED)
        resid_model.fit(X[train_idx], residual_target[train_idx])
        resid_pred = resid_model.predict(X[val_idx])
        combined_pred = circle_pred_filled[val_idx, DXY_IDX] + resid_pred
        valid_val = circle_valid[val_idx, 0] > 0.5
        combined_pred_masked = np.where(valid_val, combined_pred, np.nan)
        residual_predictions[f"cutoff_{cutoff:.4f}"] = combined_pred_masked
        r_resid, n_resid = pearson_safe(y[val_idx][valid_val, DXY_IDX], combined_pred[valid_val])
        rows.append({"approach": "residual_hist_gbm", "method": "residual_hist_gbm", "cutoff_cm": cutoff, "pearson_r": r_resid, "n_valid": int(valid_val.sum())})
        print(f"[residual] hist_gbm               cutoff={cutoff:7.2f}cm  r={r_resid:.3f}  n={int(valid_val.sum())}")

    df = pd.DataFrame(rows)
    out_path = os.path.join(OUT_DIR, "ml_circlefit_boosted_results.csv")
    df.to_csv(out_path, index=False)

    pred_path = os.path.join(OUT_DIR, "ml_circlefit_boosted_predictions.npz")
    np.savez(pred_path, y_true=y_true_saved, cutoffs=np.array(cutoffs), **predictions)
    print(f"Wrote {pred_path}")

    resid_pred_path = os.path.join(OUT_DIR, "residual_hist_gbm_predictions.npz")
    np.savez(resid_pred_path, y_true_dxy=y_true_saved[:, DXY_IDX], cutoffs=np.array(cutoffs), **residual_predictions)
    print(f"Wrote {resid_pred_path}")
    print(f"\nWrote {out_path}")
    print(df.pivot_table(index="cutoff_cm", columns="method", values="pearson_r").round(3).to_string())


if __name__ == "__main__":
    main()
