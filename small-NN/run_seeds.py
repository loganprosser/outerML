"""Multi-seed repeats to quantify run-to-run noise for the key claims.

Heteroscedastic only (the family with the headline claims), six
architectures covering the failure floor, the unstable middle, the
champion (256/128), and the canonical size. 3 seeds each.
Results go to runs_seeds/<name>_s<seed>/.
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
    reconstruct_truth_phys, save_run, train_model,
)

HERE = Path(__file__).resolve().parent
RUNS_SEEDS_DIR = HERE / "runs_seeds"
SEEDS = (1337, 2024, 777)   # seed 42 results already exist in runs/

ARCHS = [
    [32, 32],
    [64, 64],
    [128, 128],
    [256, 128],
    [256, 256],
    [512, 512, 256],
]


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"device: {device}", flush=True)
    data = load_data(HERE / "data/filtered_particles.csv", HERE / "data/fastfit_cache.npz")
    truth = reconstruct_truth_phys(data)

    RUNS_SEEDS_DIR.mkdir(exist_ok=True)
    for hidden in ARCHS:
        for seed in SEEDS:
            cfg = TrainConfig(hidden_layers=hidden, loss_type="hetero",
                              epochs=750, seed=seed)
            name = f"{cfg.name}_s{seed}"
            run_dir = RUNS_SEEDS_DIR / name
            if (run_dir / "metrics.json").exists():
                print(f"[skip] {name}", flush=True)
                continue
            t0 = time.time()
            run_dir.mkdir(parents=True, exist_ok=True)
            model, best_state, info = train_model(data, cfg, device, log_every=0)
            n_params = count_params(model)
            final_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            results = {}
            for state_tag, state in (("final", final_state), ("best_val", best_state)):
                model.load_state_dict(state)
                model.to(device)
                pred, sigma = predict_physical(model, data, device)
                m = evaluate_d0(pred, truth)
                m.update(evaluate_all_targets(pred, truth))
                m["n_params"] = n_params
                m["n_macs"] = count_macs(model)
                m["best_val_loss"] = info["best_val_loss"]
                m["best_epoch"] = info["best_epoch"]
                m["seed"] = seed
                results[state_tag] = m
            save_run(run_dir, cfg, final_state, best_state, info,
                     {"n_params": n_params, "n_macs": count_macs(model), "seed": seed})
            (run_dir / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
            m = results["final"]
            print(f"[done] {name}: SD={m['d0_sd_um']:.2f} r={m['d0_r']:.3f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    print("seed sweep complete", flush=True)


if __name__ == "__main__":
    main()
