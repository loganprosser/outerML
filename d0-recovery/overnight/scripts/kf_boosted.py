"""Best-effort d0 from outer-tracker-only hits: feed gradient boosting BOTH
the Kasa fit's and the tuned Kalman filter's predicted params as input
features (alongside raw hits), so it can exploit whichever base estimator
is more informative per-track, plus correct residual bias in either.
"""
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor

import baseline_circle_fit as bcf
import common
from kalman_circle_fit import kf_fit_helix_xyz

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
SEED = 42
DXY_IDX = 3
Q_SCALE = 3.1622776601683795e-06  # calibrated in kalman_circle_fit.py


def sanitize(X):
    X = X.copy()
    for slot in range(X.shape[1] // 5):
        base = slot * 5
        mask = X[:, base + 4] < 0.5
        X[mask, base : base + 4] = 0.0
    return X


def fit_both(track, cutoff):
    xs, ys, zs, rs = common.hits_above_cutoff(track, cutoff)
    if len(xs) < 3:
        return np.full(5, np.nan), np.full(5, np.nan)
    xyz = np.column_stack([xs, ys, zs])
    try:
        kasa = bcf.fit_helix_xyz(xyz)
    except Exception:
        kasa = np.full(5, np.nan)
    try:
        kf = kf_fit_helix_xyz(xyz, q_scale=Q_SCALE)
    except Exception:
        kf = np.full(5, np.nan)
    return kasa, kf


def main():
    clean = common.load_clean_hits()
    tracks = common.build_track_table(clean)
    train_idx, val_idx = common.get_or_make_split(len(tracks))
    cutoffs = common.load_cutoffs()

    rows = []
    for cutoff in cutoffs:
        X, y, n_hits = common.make_feature_matrix(tracks, cutoff)
        X = sanitize(X)

        kasa_preds = np.full((len(tracks), 5), np.nan)
        kf_preds = np.full((len(tracks), 5), np.nan)
        for i, track in enumerate(tracks):
            kasa_preds[i], kf_preds[i] = fit_both(track, cutoff)

        kasa_valid = np.isfinite(kasa_preds).all(axis=1).astype(np.float64).reshape(-1, 1)
        kf_valid = np.isfinite(kf_preds).all(axis=1).astype(np.float64).reshape(-1, 1)
        kasa_filled = np.nan_to_num(kasa_preds, nan=0.0)
        kf_filled = np.nan_to_num(kf_preds, nan=0.0)

        X_combo = np.hstack([X, kasa_filled, kasa_valid, kf_filled, kf_valid])

        model = MultiOutputRegressor(HistGradientBoostingRegressor(max_depth=6, random_state=SEED))
        model.fit(X_combo[train_idx], y[train_idx])
        y_pred = model.predict(X_combo[val_idx])

        y_val = y[val_idx]
        finite = np.isfinite(y_pred[:, DXY_IDX])
        corr = np.corrcoef(y_val[finite, DXY_IDX], y_pred[finite, DXY_IDX])[0, 1] if finite.sum() >= 3 else np.nan
        metrics = common.resolution_metrics(y_val, y_pred)

        rows.append(
            {
                "cutoff_cm": cutoff,
                "pearson_r_dxy": corr,
                **{f"{name}_{stat}": metrics[name][stat] for name in metrics for stat in metrics[name]},
            }
        )
        print(f"cutoff={cutoff:7.2f}cm  r_dxy={corr:.3f}  median_abs={metrics['pca_dxy']['median_abs']*1e4:.2f}um")

    df = pd.DataFrame(rows)
    out_path = os.path.join(OUT_DIR, "kf_boosted_results.csv")
    df.to_csv(out_path, index=False)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
