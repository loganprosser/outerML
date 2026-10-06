"""Size x loss sweep: train the model grid and evaluate everything.

Grid spans ~400 to 415k parameters. Same recipe as the canonical run
(Adam 1e-3, cosine to 1e-5, 750 epochs, batch 256, seed 42) so size is the
only changed variable. Each run saves best-val state, final state, val
predictions, per-target metrics, and d0 resolution-vs-eta tables.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pipeline import (
    CM_TO_UM, D0_INDEX, PT_EDGES, TARGET_COLS, TrainConfig, count_macs,
    count_params, evaluate_all_targets, evaluate_d0, load_data,
    predict_physical, reconstruct_truth_phys, resolution_vs_eta, save_run,
    train_model,
)

HERE = Path(__file__).resolve().parent
RUNS_DIR = HERE / "runs"

# (hidden_layers) — spans 378 -> 414,986 params for the hetero variant
ARCH_GRID = [
    [8],
    [16],
    [32],
    [32, 32],
    [64],
    [64, 64],
    [128],
    [128, 64],
    [128, 128],
    [256, 128],
    [256, 256],
    [512, 512, 256],   # canonical reference architecture
]
LOSSES = ("hetero", "homo")
EPOCHS = 750


def run_one(cfg: TrainConfig, data, truth, pt_gev, abs_eta, device, log_every=250):
    run_dir = RUNS_DIR / cfg.name
    if (run_dir / "metrics.json").exists():
        print(f"[skip] {cfg.name}", flush=True)
        return
    t0 = time.time()
    run_dir.mkdir(parents=True, exist_ok=True)
    model, best_state, info = train_model(data, cfg, device, log_every=log_every)

    n_params = count_params(model)
    n_macs = count_macs(model)

    # evaluate BOTH final and best-val states; the canonical reference uses final
    results = {}
    final_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    states = {"final": final_state, "best_val": best_state}
    preds_to_save = {}
    for state_tag, state in states.items():
        model.load_state_dict(state)
        model.to(device)
        pred, sigma = predict_physical(model, data, device)
        m = evaluate_d0(pred, truth)
        m.update(evaluate_all_targets(pred, truth))
        m["n_params"] = n_params
        m["n_macs"] = n_macs
        m["bytes_fp32"] = n_params * 4
        m["bytes_fp16"] = n_params * 2
        m["bytes_int8"] = n_params  # + scales; negligible for MLP
        m["best_val_loss"] = info["best_val_loss"]
        m["best_epoch"] = info["best_epoch"]
        m["train_seconds"] = time.time() - t0
        results[state_tag] = m
        preds_to_save[state_tag] = pred.numpy().astype(np.float32)
        if cfg.loss_type == "hetero":
            preds_to_save[f"sigma_{state_tag}"] = sigma.numpy().astype(np.float32)

    # d0 resolution vs eta for the final model (the headline metric)
    pred_final = torch.tensor(preds_to_save["final"])
    err_um = (pred_final[:, D0_INDEX] - truth[:, D0_INDEX]).numpy() * CM_TO_UM
    res_df = resolution_vs_eta(abs_eta, pt_gev, err_um)
    res_df.to_csv(run_dir / "d0_resolution_vs_eta.csv", index=False)

    np.savez_compressed(run_dir / "val_predictions.npz", **preds_to_save)

    save_run(run_dir, cfg, final_state, best_state, info,
             {"n_params": n_params, "n_macs": n_macs})
    (run_dir / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    m = results["final"]
    print(f"[done] {cfg.name}: params={n_params:,} macs={n_macs:,} "
          f"SD={m['d0_sd_um']:.2f}um MAE={m['d0_mae_um']:.2f}um r={m['d0_r']:.3f} "
          f"({time.time()-t0:.0f}s, best_ep={info['best_epoch']})", flush=True)


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"device: {device}", flush=True)
    data = load_data(HERE / "data/filtered_particles.csv", HERE / "data/fastfit_cache.npz")
    truth = reconstruct_truth_phys(data)

    df = pd.read_csv(HERE / "data/filtered_particles.csv")
    raw = df[["pca_c", "pca_eta", "pca_phi", "pca_dxy", "pca_dz"]].to_numpy(dtype=np.float32)
    pt_gev = np.abs(1.0 / raw[data.val_idx, 0])
    abs_eta = np.abs(raw[data.val_idx, 1])

    RUNS_DIR.mkdir(exist_ok=True)
    for loss_type in LOSSES:
        for hidden in ARCH_GRID:
            cfg = TrainConfig(hidden_layers=hidden, loss_type=loss_type, epochs=EPOCHS)
            run_one(cfg, data, truth, pt_gev, abs_eta, device)

    # baselines on the same val sample: fastfit itself, and zero-predictor
    base_dir = RUNS_DIR / "baselines"
    base_dir.mkdir(exist_ok=True)
    fast_pred = data.fast_val.clone()
    fast_pred[:, 2] = torch.atan2(torch.sin(fast_pred[:, 2] + data.rot_val),
                                  torch.cos(fast_pred[:, 2] + data.rot_val))
    m_fast = evaluate_d0(fast_pred, truth)
    m_fast.update(evaluate_all_targets(fast_pred, truth))
    err_fast = (fast_pred[:, D0_INDEX] - truth[:, D0_INDEX]).numpy() * CM_TO_UM
    resolution_vs_eta(abs_eta, pt_gev, err_fast).to_csv(
        base_dir / "fastfit_d0_resolution_vs_eta.csv", index=False)
    zero_pred = truth.clone()
    zero_pred[:, D0_INDEX] = 0.0
    m_zero = evaluate_d0(zero_pred, truth)
    (base_dir / "metrics.json").write_text(
        json.dumps({"fastfit": m_fast, "zero": m_zero}, indent=2), encoding="utf-8")
    print(f"[base] fastfit SD={m_fast['d0_sd_um']:.2f} MAE={m_fast['d0_mae_um']:.2f} "
          f"r={m_fast['d0_r']:.3f} | zero SD={m_zero['d0_sd_um']:.2f}", flush=True)
    print("sweep complete", flush=True)


if __name__ == "__main__":
    main()
