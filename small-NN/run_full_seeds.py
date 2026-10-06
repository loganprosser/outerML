"""Seed robustness of global models on the full-acceptance set.

The barrel study found 512x512x256 seed-unstable; on the full set even
256x256 looks suspicious (transition d0 61.5um vs 14.4um for 256x128 at
seed 42). Rerun the two candidate global archs with extra seeds on the
SAME shared split so we can tell architecture-inherent gaps from seed luck.

Run AFTER run_full_study.py completes (it shares the same runs_full/ dir
but writes seed-suffixed names).
"""

from __future__ import annotations

import json
import time

import numpy as np
import torch

from pipeline import TrainConfig, train_model
from pipeline_full import bundle_from_arrays, prepare_full_arrays
from run_full_study import (ARCHS, CACHE, CSV, RUNS_DIR, eval_model_full,
                            per_band_table, run_config)

SEEDS = (1337, 2024)
GLOBAL_ARCHS = [("hetero", [256, 128]), ("hetero", [256, 256])]


def run_seeded(loss_type, hidden, seed, arrays, train_pool, val_pool, device):
    arch = "x".join(str(h) for h in hidden)
    name = f"global_{loss_type}_{arch}_seed{seed}"
    run_dir = RUNS_DIR / name
    if (run_dir / "metrics.json").exists():
        print(f"[skip] {name}", flush=True)
        return
    from pipeline_full import bundle_from_arrays
    bundle = bundle_from_arrays(arrays, train_pool, val_pool)
    cfg = TrainConfig(hidden_layers=hidden, loss_type=loss_type, seed=seed)
    t0 = time.time()
    model, best_state, info = train_model(bundle, cfg, device, log_every=500)
    final_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(final_state)
    model.to(device)
    metrics, err = eval_model_full(model, bundle, arrays, None)
    abs_eta_val = arrays["abs_eta"][val_pool]
    pt_val = arrays["pt_gev"][val_pool]
    metrics["band_table"] = per_band_table(err, abs_eta_val, pt_val).to_dict("records")
    metrics["n_train"] = len(train_pool)
    metrics["n_val"] = len(val_pool)
    metrics["seed"] = seed
    metrics["train_seconds"] = time.time() - t0
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    d0 = {r["band"]: r["pca_dxy_rmse"] * 1e4 for r in metrics["band_table"]}
    print(f"[done] {name}: d0 overall={d0['overall']:.1f}um "
          f"barrel={d0['barrel']:.1f}um trans={d0['transition']:.1f}um "
          f"endcap={d0['endcap']:.1f}um ({metrics['train_seconds']:.0f}s)", flush=True)


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    arrays = prepare_full_arrays(CSV, cache_path=CACHE)
    n = arrays["n_used"]
    rng = np.random.default_rng(42)          # SAME split as the main study
    perm = rng.permutation(n)
    n_val = int(n * 0.2)
    val_pool = np.sort(perm[:n_val])
    train_pool = np.sort(perm[n_val:])
    for loss_type, hidden in GLOBAL_ARCHS:
        for seed in SEEDS:
            run_seeded(loss_type, hidden, seed, arrays, train_pool, val_pool, device)
    print("seed study complete", flush=True)


if __name__ == "__main__":
    main()
