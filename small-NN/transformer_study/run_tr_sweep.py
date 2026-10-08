"""Part 5 sweep: transformer scaling x loss, with seed repeats on the frontier.

Stage 1 — scaling ladder, 2 seeds (42, 1337), hetero:
    d_model x depth: 16x2, 32x2, 64x2, 64x4, 128x2
Stage 2 — loss ablation at the frontier size (64x4 unless stage 1 says
    otherwise): mean-only (MSE) vs hetero, 2 seeds each
Stage 3 — extra seeds (2024, 7777) on the winning loss
Stage 4 — ablations at the frontier size, seed 42:
    no positional embedding / mean-pooling / no attention masking

Run with the torch venv: ../../SimToRecoDL/venv/bin/python run_tr_sweep.py
Each run caches to runs_tr/<name>/metrics.json; re-running skips finished ones.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from tr_common import (TRConfig, load_bundle, train_transformer,
                       tr_count_macs, tr_count_params, evaluate_run)

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs_tr"

LADDER = [  # (d_model, n_layers)
    (16, 2),
    (32, 2),
    (64, 2),
    (64, 4),
    (128, 2),
]
STAGE1_SEEDS = [42, 1337]
STAGE2_SEEDS = [42, 1337]
STAGE3_SEEDS = [2024, 7777]


def cfg_name(cfg: TRConfig) -> str:
    parts = [f"d{cfg.d_model}", f"L{cfg.n_layers}"]
    parts.append("hetero" if cfg.hetero else "mean")
    if cfg.pooling != "cls":
        parts.append("meanpool")
    if not cfg.use_pos:
        parts.append("nopos")
    if not cfg.use_mask:
        parts.append("nomask")
    parts.append(f"s{cfg.seed}")
    return "_".join(parts)


def run_one(bundle, device, **kw):
    cfg = TRConfig(**kw)
    name = cfg_name(cfg)
    run_dir = RUNS / name
    if (run_dir / "metrics.json").exists():
        print(f"[skip] {name}", flush=True)
        return json.loads((run_dir / "metrics.json").read_text())
    t0 = time.time()
    model, best_state, info = train_transformer(bundle, cfg, device)
    final_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(final_state)
    metrics = evaluate_run(model, bundle, device)
    metrics.update({
        "name": name, "config": cfg.__dict__,
        "n_params": tr_count_params(model),
        "n_macs": tr_count_macs(cfg.d_model, cfg.n_layers, cfg.ff_mult),
        "best_epoch": info["best_epoch"],
        "best_val_loss": info["best_val_loss"],
        "train_seconds": time.time() - t0,
    })
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"final_state": final_state, "best_state": best_state},
               run_dir / "state.pt")
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"[done] {name}: params={metrics['n_params']:,} "
          f"d0rmse={metrics['d0_rmse_um']:.2f} med={metrics['d0_med_um']:.2f} "
          f"p99={metrics['d0_p99_um']:.1f} r={metrics['d0_r']:.3f} "
          f"({metrics['train_seconds']:.0f}s)", flush=True)
    return metrics


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"device: {device}", flush=True)
    bundle = load_bundle()
    print(f"train {bundle.x_train.shape[0]:,}  val {bundle.x_val.shape[0]:,}", flush=True)

    # ---- stage 1: scaling ladder (hetero) ----
    for d_model, n_layers in LADDER:
        for seed in STAGE1_SEEDS:
            run_one(bundle, device, d_model=d_model, n_layers=n_layers,
                    name="placeholder", seed=seed, hetero=True)

    # ---- stage 2: loss ablation at 64x4 ----
    for seed in STAGE2_SEEDS:
        run_one(bundle, device, d_model=64, n_layers=4, name="placeholder",
                seed=seed, hetero=False)

    # ---- stage 3: extra seeds on both losses ----
    for seed in STAGE3_SEEDS:
        run_one(bundle, device, d_model=64, n_layers=4, name="placeholder",
                seed=seed, hetero=True)
        run_one(bundle, device, d_model=64, n_layers=4, name="placeholder",
                seed=seed, hetero=False)

    # ---- stage 4: ablations (hetero, seed 42) ----
    run_one(bundle, device, d_model=64, n_layers=4, name="placeholder",
            seed=42, hetero=True, use_pos=False)
    run_one(bundle, device, d_model=64, n_layers=4, name="placeholder",
            seed=42, hetero=True, pooling="mean")
    run_one(bundle, device, d_model=64, n_layers=4, name="placeholder",
            seed=42, hetero=True, use_mask=False)

    print("sweep complete", flush=True)


if __name__ == "__main__":
    main()
