"""Seed robustness of eta-band specialists on the full-acceptance set.

The global-model seed study showed seed 42 was lucky (barrel 8.5um at seed
42 vs 82-84um at seeds 1337/2024). The seed-42 specialist numbers might be
equally unrepresentative, so rerun the 256x128 specialists with two more
seeds on the SAME shared split.
"""

from __future__ import annotations

import json
import time

import numpy as np
import torch

from pipeline import TrainConfig, train_model
from pipeline_full import bundle_from_arrays, prepare_full_arrays
from run_full_study import BANDS, CACHE, CSV, RUNS_DIR, eval_model_full, per_band_table

SEEDS = (1337, 2024)
ARCH = ("hetero", [256, 128])


def run_seeded(band, seed, arrays, train_pool, val_pool, device):
    lo, hi = BANDS[band]
    name = f"{band}_hetero_256x128_seed{seed}"
    run_dir = RUNS_DIR / name
    if (run_dir / "metrics.json").exists():
        print(f"[skip] {name}", flush=True)
        return
    abs_eta = arrays["abs_eta"]
    band_all = (abs_eta >= lo) & (abs_eta < hi)
    train_idx = train_pool[band_all[train_pool]]
    val_idx = val_pool[band_all[val_pool]]
    bundle = bundle_from_arrays(arrays, train_idx, val_idx)
    cfg = TrainConfig(hidden_layers=ARCH[1], loss_type=ARCH[0], seed=seed)
    t0 = time.time()
    model, best_state, info = train_model(bundle, cfg, device, log_every=500)
    final_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(final_state)
    model.to(device)
    metrics, err = eval_model_full(model, bundle, arrays, None)
    metrics["band_table"] = per_band_table(
        err, arrays["abs_eta"][val_idx], arrays["pt_gev"][val_idx]).to_dict("records")
    metrics["n_train"], metrics["n_val"] = len(train_idx), len(val_idx)
    metrics["seed"] = seed
    metrics["train_seconds"] = time.time() - t0
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    d0 = {r["band"]: r["pca_dxy_rmse"] * 1e4 for r in metrics["band_table"]}
    b = band if band in d0 else "overall"
    print(f"[done] {name}: d0 {b}={d0[b]:.1f}um ({metrics['train_seconds']:.0f}s)", flush=True)


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    arrays = prepare_full_arrays(CSV, cache_path=CACHE)
    n = arrays["n_used"]
    rng = np.random.default_rng(42)          # SAME split as the main study
    perm = rng.permutation(n)
    n_val = int(n * 0.2)
    val_pool = np.sort(perm[:n_val])
    train_pool = np.sort(perm[n_val:])
    for band in BANDS:
        for seed in SEEDS:
            run_seeded(band, seed, arrays, train_pool, val_pool, device)
    print("specialist seed study complete", flush=True)


if __name__ == "__main__":
    main()
