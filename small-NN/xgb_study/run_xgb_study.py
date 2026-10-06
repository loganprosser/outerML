"""XGBoost residual-correction study on the full-acceptance set.

Questions:
  1. How small can an XGBoost residual corrector be?  -> size sweep over
     (n_estimators, max_depth), the two size knobs, with the established
     pseudo-Huber hyperparameters otherwise held fixed.
  2. How does scale change performance?              -> the sweep IS this:
     d0 RMSE (overall + per band) vs model size (trees, depth, params).
  3. Does an NN+XGBoost hybrid beat plain NN or plain XGBoost?
     A. "boost the leftover": XGBoost predicts (residual - NN residual)
        from the same 35 features + the NN's own prediction and sigma.
     B. "calibrator": XGBoost predicts the full residual from features +
        NN prediction + NN sigma (can learn to use or ignore the NN).

Same task, data, split, and metrics as the NN study (run_full_study.py):
35 rotated features, physical residual targets (phi wrapped), shared 80/20
holdout, per-band all-5-target RMSE/MAE vs FastFit/zero baselines.

Runs under the codex venv (xgboost, no torch): ../codex/.venv/bin/python.
"""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
BANDS = {"barrel": (0.0, 0.9), "transition": (0.9, 2.2), "endcap": (2.2, 2.8)}
TARGETS = ["pca_c", "pca_eta", "pca_phi", "pca_dxy", "pca_dz"]

# size knobs to sweep; everything else = established best config
DEPTH_GRID = [2, 3, 4, 5, 6, 8]
TREES_GRID = [25, 50, 100, 200, 350, 500, 700]
# anchors: the established config (700@5) plus a small-candidate replication


def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


def make_model(n_estimators, max_depth, seed=42):
    return XGBRegressor(
        objective="reg:pseudohubererror",
        n_estimators=n_estimators,
        learning_rate=0.035,
        max_depth=max_depth,
        min_child_weight=12,
        subsample=0.82,
        colsample_bytree=0.85,
        reg_lambda=4.0,
        reg_alpha=0.02,
        tree_method="hist",
        n_jobs=8,
        random_state=seed,
    )


def load_data():
    d = np.load(HERE / "data.npz")
    return d, d["train_idx"], d["val_idx"]


def per_band_table(err, abs_eta, pt_gev):
    rows = []
    for band, (lo, hi) in {"overall": (0.0, 4.0), **BANDS}.items():
        m = (abs_eta >= lo) & (abs_eta < hi)
        if not m.sum():
            continue
        row = {"band": band, "n": int(m.sum())}
        for i, t in enumerate(TARGETS):
            row[f"{t}_rmse"] = float(np.sqrt(np.mean(err[m, i] ** 2)))
            row[f"{t}_mae"] = float(np.mean(np.abs(err[m, i])))
        rows.append(row)
    return rows


def evaluate(pred_phys, truth_raw, fast_raw, rot, idx, abs_eta, pt):
    """pred_phys: [n,5] predictions in the RAW (unrotated) frame."""
    err = pred_phys - truth_raw[idx]
    err[:, 2] = wrap(err[:, 2])
    return err, per_band_table(err, abs_eta[idx], pt[idx])


def residuals_to_phys(resid_pred, fast_fit_raw, rot, idx):
    """FastFit + predicted residual (rotated-frame targets) -> raw frame.

    For phi: fast_fit_raw phi + rotated-frame residual = raw-frame phi,
    because the rotated fastfit phi differs from raw phi by exactly -rot,
    and the residual target was formed in the rotated frame. (No extra
    rotation added here — that would double-rotate.)
    """
    pred = fast_fit_raw[idx] + resid_pred
    pred[:, 2] = wrap(pred[:, 2])
    return pred


def run_one(name, x_tr, y_tr, x_va, data, va, n_estimators, max_depth, seed=42,
            base_resid_va=None):
    """Train 5 boosters (one per target), evaluate on the shared val pool.

    Targets are scaled to unit variance (train stats) so the pseudo-Huber
    delta=1 sits at a consistent point for every target; predictions are
    scaled back before evaluation. If base_resid_va is given (hybrid A),
    the booster predicts the leftover residual and the total prediction is
    base_resid + leftover.
    """
    scale = y_tr.std(axis=0)
    scale[scale < 1e-12] = 1.0
    t0 = time.time()
    models = []
    for k in range(5):
        m = make_model(n_estimators, max_depth, seed=seed + k)
        m.fit(x_tr, y_tr[:, k] / scale[k])
        models.append(m)
    train_time = time.time() - t0

    resid_pred = np.column_stack([m.predict(x_va) for m in models]) * scale
    if base_resid_va is not None:
        resid_pred = resid_pred + base_resid_va
        resid_pred[:, 2] = wrap(resid_pred[:, 2])
    d = data
    pred_phys = residuals_to_phys(resid_pred, d["fast_fit_raw"],
                                  d["rotation_angles"], va)
    err, band_table = evaluate(pred_phys, d["y_truth_raw"], d["fast_fit_raw"],
                               d["rotation_angles"], va, d["abs_eta"], d["pt_gev"])
    n_trees = n_estimators * 5
    leaves = 0
    for m in models:
        df = m.get_booster().trees_to_dataframe()
        leaves += int((df["Feature"] == "Leaf").sum())
    out = {
        "name": name, "n_estimators": n_estimators, "max_depth": max_depth,
        "n_boosters": 5, "n_trees": n_trees, "n_leaves": leaves,
        "train_seconds": train_time, "band_table": band_table,
    }
    print(f"[done] {name}: d0 overall={float(np.sqrt(np.mean(err[:, 3]**2)))*1e4:.1f}um "
          f"({train_time:.0f}s, {n_trees} trees, {leaves} leaves)", flush=True)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(out, indent=2))
    return out


def main():
    data, tr, va = load_data()
    d = data
    X, y = d["x"], d["residual"]

    # ---- 1. size sweep: (depth, trees) grid, established config otherwise ----
    for depth, trees in itertools.product(DEPTH_GRID, TREES_GRID):
        name = f"sweep_d{depth}_t{trees}"
        if (RESULTS / f"{name}.json").exists():
            print(f"[skip] {name}", flush=True)
            continue
        run_one(name, X[tr], y[tr], X[va], data, va, trees, depth)
    print("sweep complete", flush=True)

    # ---- 2. hybrids (built on the established 700@5 size for a first pass) ----
    nn_pred_rot, nn_sigma, nn_resid = d["nn_pred_rot"], d["nn_sigma"], d["nn_resid"]
    # features + NN prediction (rotated-frame phi) + NN sigma: 45 columns
    X_nn = np.column_stack([X, nn_pred_rot, nn_sigma])
    # hybrid A: boost the leftover — target = residual - nn_resid
    y_left = y - nn_resid
    y_left[:, 2] = wrap(y_left[:, 2])
    if not (RESULTS / "hybridA_700_5.json").exists():
        run_one("hybridA_700_5", X_nn[tr], y_left[tr], X_nn[va], data, va, 700, 5,
                base_resid_va=nn_resid[va])
    # hybrid B: calibrator — full residual target, NN outputs as features
    if not (RESULTS / "hybridB_700_5.json").exists():
        run_one("hybridB_700_5", X_nn[tr], y[tr], X_nn[va], data, va, 700, 5)
    print("hybrids complete", flush=True)

    # ---- 3. plain NN reference at the same split (from the exported predictions) ----
    if not (RESULTS / "nn_reference.json").exists():
        err = d["nn_pred"][va] - d["y_truth_raw"][va]
        err[:, 2] = wrap(err[:, 2])
        out = {"name": "nn_reference_256x128",
               "band_table": per_band_table(err, d["abs_eta"][va], d["pt_gev"][va]),
               "n_params": 43402}
        (RESULTS / "nn_reference.json").write_text(json.dumps(out, indent=2))
        print("[done] nn_reference", flush=True)

    # ---- 4. baselines ----
    if not (RESULTS / "baselines.json").exists():
        err = d["fast_fit_raw"][va] - d["y_truth_raw"][va]
        err[:, 2] = wrap(err[:, 2])
        out = {"name": "fastfit",
               "band_table": per_band_table(err, d["abs_eta"][va], d["pt_gev"][va])}
        err0 = err.copy()
        err0[:, 3] = -d["y_truth_raw"][va][:, 3]
        err0[:, 4] = -d["y_truth_raw"][va][:, 4]
        out["zero_band_table"] = per_band_table(err0, d["abs_eta"][va], d["pt_gev"][va])
        (RESULTS / "baselines.json").write_text(json.dumps(out, indent=2))
        print("[done] baselines", flush=True)


if __name__ == "__main__":
    main()


if __name__ == "__main__":
    main()
