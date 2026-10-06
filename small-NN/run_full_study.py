"""Global-vs-specialist study on the full-acceptance dataset.

Questions:
  1. All-5-target performance of the winning architectures from the barrel
     study (256/128, 256/256 hetero; plus the canonical 512/512/256 for
     reference), trained on the FULL fittable set (|eta| up to 2.8, all pT,
     3-6 hits).
  2. Single global NN vs eta-band specialists (barrel 0-0.9 / transition
     0.9-2.2 / endcap 2.2-2.8): does splitting help, and where?
  3. Per-target metrics for all 5 track parameters, per eta band, with
     FastFit and zero-predictor baselines.

Recipe identical to the barrel study (750 epochs, batch 256, Adam 1e-3 +
cosine, seed 42, canonical phi rotation, residual targets).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pipeline import (
    TARGET_COLS, TrainConfig, count_macs, count_params,
    evaluate_all_targets, evaluate_d0, load_data, predict_physical,
    reconstruct_truth_phys, resolution_vs_eta, save_run, train_model,
)
from pipeline_full import bundle_from_arrays, prepare_full_arrays

HERE = Path(__file__).resolve().parent
RUNS_DIR = HERE / "runs_full"
CSV = HERE / "data" / "filtered_particles_noEta.csv"
CACHE = HERE / "data" / "fastfit_cache_noeta.npz"

ARCHS = [
    ("hetero", [256, 128]),
    ("hetero", [256, 256]),
    ("hetero", [512, 512, 256]),
]
BANDS = {
    "barrel": (0.0, 0.9),
    "transition": (0.9, 2.2),
    "endcap": (2.2, 2.8),
}
EPOCHS = 750


def per_band_table(err_by_target: np.ndarray, abs_eta: np.ndarray, pt_gev: np.ndarray,
                   target_names=TARGET_COLS):
    """err_by_target: [N,5] full-frame errors in physical units.
    Returns DataFrame of RMSE per target per eta band (+ overall)."""
    rows = []
    bands = {"overall": (0.0, 4.0), **BANDS}
    for band, (lo, hi) in bands.items():
        m = (abs_eta >= lo) & (abs_eta < hi)
        if m.sum() == 0:
            continue
        row = {"band": band, "n": int(m.sum())}
        for i, t in enumerate(target_names):
            row[f"{t}_rmse"] = float(np.sqrt(np.mean(err_by_target[m, i] ** 2)))
            row[f"{t}_mae"] = float(np.mean(np.abs(err_by_target[m, i])))
        rows.append(row)
    return pd.DataFrame(rows)


def eval_model_full(model, bundle, arrays, val_mask):
    """Evaluate a trained model on the full validation slice.

    Returns (metrics dict, errors array [Nval,5] in physical full frame).
    """
    device = next(model.parameters()).device
    model.eval()
    pred, sigma = predict_physical(model, bundle, device)
    truth = reconstruct_truth_phys(bundle)

    # full-frame errors (recover phi rotation)
    err = (pred - truth).numpy()
    err[:, 2] = np.arctan2(np.sin(err[:, 2]), np.cos(err[:, 2]))

    # undo canonical phi rotation for BOTH pred and truth to compare in raw frame
    # (errors are rotation-invariant for non-phi targets; phi error is already wrapped)
    metrics = evaluate_d0(pred, truth)
    metrics.update(evaluate_all_targets(pred, truth))
    return metrics, err


def run_config(name, arrays, train_idx, val_idx, device, loss_type, hidden, epochs=EPOCHS):
    run_dir = RUNS_DIR / name
    if (run_dir / "metrics.json").exists():
        print(f"[skip] {name}", flush=True)
        return json.loads((run_dir / "metrics.json").read_text())

    bundle = bundle_from_arrays(arrays, train_idx, val_idx)
    cfg = TrainConfig(hidden_layers=hidden, loss_type=loss_type, epochs=epochs)
    t0 = time.time()
    model, best_state, info = train_model(bundle, cfg, device, log_every=250)
    final_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(final_state)
    model.to(device)
    metrics, err = eval_model_full(model, bundle, arrays, None)

    # per-band, per-target tables
    abs_eta_val = arrays["abs_eta"][val_idx]
    pt_val = arrays["pt_gev"][val_idx]
    metrics["band_table"] = per_band_table(err, abs_eta_val, pt_val).to_dict("records")
    metrics["n_params"] = count_params(model)
    metrics["n_macs"] = count_macs(model)
    metrics["n_train"] = len(train_idx)
    metrics["n_val"] = len(val_idx)
    metrics["best_epoch"] = info["best_epoch"]
    metrics["train_seconds"] = time.time() - t0

    # d0 resolution vs eta (for the global model, over its whole val domain)
    truth = reconstruct_truth_phys(bundle)
    err_um = err[:, 3] * 1e4
    res = resolution_vs_eta(abs_eta_val, pt_val, err_um,
                            eta_edges=np.arange(0.0, 2.801, 0.2))
    run_dir.mkdir(parents=True, exist_ok=True)
    res.to_csv(run_dir / "d0_resolution_vs_eta.csv", index=False)

    run_dir.mkdir(parents=True, exist_ok=True)
    save_run(run_dir, cfg, final_state, best_state, info,
             {"n_params": metrics["n_params"], "n_macs": metrics["n_macs"]})
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    d0_bands = {r["band"]: r for r in metrics["band_table"]}
    band_str = " ".join(f"{b}={d0_bands[b]['pca_dxy_rmse']*1e4:.1f}um"
                        for b in ("overall", *BANDS) if b in d0_bands)
    print(f"[done] {name}: params={metrics['n_params']:,} d0RMSE {band_str} "
          f"({metrics['train_seconds']:.0f}s)", flush=True)
    return metrics


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"device: {device}", flush=True)
    arrays = prepare_full_arrays(CSV, cache_path=CACHE)
    n = arrays["n_used"]
    print(f"fittable tracks: {n:,} (of {arrays['n_total']:,})", flush=True)

    # SHARED split: one 80/20 holdout over the whole fittable set. Every model
    # (global and specialist) trains only on its band's members INSIDE the
    # train pool and is evaluated on its band's members INSIDE the val pool,
    # so global-vs-specialist numbers are directly comparable per band.
    rng = np.random.default_rng(42)
    perm = rng.permutation(n)
    n_val = int(n * 0.2)
    val_pool = np.sort(perm[:n_val])
    train_pool = np.sort(perm[n_val:])
    abs_eta = arrays["abs_eta"]

    # ---- global models ----
    for loss_type, hidden in ARCHS:
        name = f"global_{loss_type}_{'x'.join(str(h) for h in hidden)}"
        run_config(name, arrays, train_pool, val_pool, device, loss_type, hidden)

    # ---- eta-band specialists (train: band members in train_pool; val: band members in val_pool) ----
    for band, (lo, hi) in BANDS.items():
        band_all = (abs_eta >= lo) & (abs_eta < hi)
        train_idx = train_pool[band_all[train_pool]]
        val_idx = val_pool[band_all[val_pool]]
        print(f"[split] {band}: train={len(train_idx):,} val={len(val_idx):,}", flush=True)
        for loss_type, hidden in ARCHS:
            name = f"{band}_{loss_type}_{'x'.join(str(h) for h in hidden)}"
            run_config(name, arrays, train_idx, val_idx, device, loss_type, hidden)

    # ---- baselines on the global val slice ----
    base_dir = RUNS_DIR / "baselines"
    if not (base_dir / "metrics.json").exists():
        base_dir.mkdir(parents=True, exist_ok=True)
        from pipeline import CM_TO_UM, D0_INDEX
        y_raw_val = arrays["y_truth_raw"][val_pool]
        fast_raw_val = arrays["fast_fit_raw"][val_pool]
        err_fast = fast_raw_val - y_raw_val
        err_fast[:, 2] = np.arctan2(np.sin(err_fast[:, 2]), np.cos(err_fast[:, 2]))
        band_table = per_band_table(err_fast, arrays["abs_eta"][val_pool],
                                    arrays["pt_gev"][val_pool])
        zero_err = err_fast.copy()
        zero_err[:, 3] = -y_raw_val[:, 3]     # d0 -> 0 prediction
        zero_err[:, 4] = -y_raw_val[:, 4]     # also zero-predict dz for reference
        zero_band = per_band_table(zero_err, arrays["abs_eta"][val_pool],
                                   arrays["pt_gev"][val_pool])
        d0_fast = err_fast[:, 3] * CM_TO_UM
        d0_true = y_raw_val[:, 3] * CM_TO_UM
        r_fast = float(np.corrcoef(fast_raw_val[:, 3], y_raw_val[:, 3])[0, 1])
        out = {
            "fastfit": {
                "d0_rmse_um": float(np.sqrt(np.mean(d0_fast ** 2))),
                "d0_mae_um": float(np.mean(np.abs(d0_fast))),
                "d0_r": r_fast,
                "band_table": band_table.to_dict("records"),
            },
            "zero": {
                "d0_rmse_um": float(np.sqrt(np.mean((zero_err[:, 3] * CM_TO_UM) ** 2))),
                "d0_mae_um": float(np.mean(np.abs(zero_err[:, 3])) * CM_TO_UM),
                "band_table": zero_band.to_dict("records"),
            },
        }
        (base_dir / "metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        res = resolution_vs_eta(arrays["abs_eta"][val_pool],
                                arrays["pt_gev"][val_pool], d0_fast,
                                eta_edges=np.arange(0.0, 2.801, 0.2))
        res.to_csv(base_dir / "fastfit_d0_resolution_vs_eta.csv", index=False)
        print(f"[base] fastfit d0 RMSE={out['fastfit']['d0_rmse_um']:.1f}um r={r_fast:.3f}", flush=True)

    print("full-set study complete", flush=True)


if __name__ == "__main__":
    main()
