"""Recipe-fairness check for the transformer: LR / warmup / weight decay.

The canonical recipe (Adam 1e-3, cosine, no warmup, 750 epochs) was tuned for
MLPs.  Transformers often need lower LR + warmup.  This script retries the
frontier config (64x4 hetero, seed 42) under three friendlier recipes:

  A. lr 3e-4, 50-epoch linear warmup then cosine
  B. lr 1e-3, 50-epoch warmup (isolate the warmup effect)
  C. lr 3e-4, warmup, weight decay 1e-2 (AdamW-style regularization)

Run with torch venv AFTER run_tr_sweep.py:
  ../../SimToRecoDL/venv/bin/python run_tr_recipe.py
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline import (hetero_gaussian_nll_with_phi, set_seed,  # noqa: E402
                      wrapped_mse_with_phi)
from tr_common import (TRConfig, build_model, load_bundle,  # noqa: E402
                       evaluate_run, tr_count_params, tr_count_macs)

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs_tr"

RECIPES = {
    "warm3e4": dict(lr=3e-4, warmup=50, wd=0.0),
    "warm1e3": dict(lr=1e-3, warmup=50, wd=0.0),
    "warm3e4wd": dict(lr=3e-4, warmup=50, wd=1e-2),
}


def train_with_recipe(bundle, cfg: TRConfig, device, lr, warmup, wd,
                      log_every=250):
    set_seed(cfg.seed)
    model = build_model(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    # linear warmup to lr, then cosine to eta_min
    warmup_sched = torch.optim.lr_scheduler.LinearLR(
        opt, start_factor=1e-3, end_factor=1.0, total_iters=warmup)
    cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=cfg.epochs - warmup, eta_min=cfg.eta_min)
    sched = torch.optim.lr_scheduler.SequentialLR(
        opt, [warmup_sched, cosine_sched], milestones=[warmup])

    x_train = bundle.x_train.to(device)
    m_train = bundle.m_train.to(device)
    y_train = bundle.y_train.to(device)
    x_val = bundle.x_val.to(device)
    m_val = bundle.m_val.to(device)
    y_val = bundle.y_val.to(device)
    n_train = x_train.shape[0]

    def compute_loss(xb, mb, yb):
        out = model(xb, mb)
        if cfg.hetero:
            mu, logvar = out
            return hetero_gaussian_nll_with_phi(yb, mu, logvar), mu
        return wrapped_mse_with_phi(yb, out), out

    best_val, best_epoch, best_state = math.inf, 0, None
    gen = torch.Generator(device=device).manual_seed(cfg.seed)
    for epoch in range(cfg.epochs):
        model.train()
        perm = torch.randperm(n_train, generator=gen, device=device)
        tot = 0.0
        for s in range(0, n_train, cfg.batch_size):
            idx = perm[s:s + cfg.batch_size]
            opt.zero_grad()
            loss, _ = compute_loss(x_train[idx], m_train[idx], y_train[idx])
            loss.backward()
            opt.step()
            tot += loss.item() * idx.numel()
        sched.step()
        model.eval()
        with torch.no_grad():
            vtot = 0.0
            for s in range(0, x_val.shape[0], cfg.batch_size):
                loss, _ = compute_loss(x_val[s:s + cfg.batch_size],
                                       m_val[s:s + cfg.batch_size],
                                       y_val[s:s + cfg.batch_size])
                vtot += loss.item() * x_val[s:s + cfg.batch_size].shape[0]
            val_loss = vtot / x_val.shape[0]
        if val_loss < best_val:
            best_val, best_epoch = val_loss, epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if log_every and (epoch + 1) % log_every == 0:
            print(f"  ep {epoch+1}/{cfg.epochs} train {tot/n_train:.5f} val {val_loss:.5f}", flush=True)
    return model, best_state, {"best_val_loss": best_val, "best_epoch": best_epoch}


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"device: {device}", flush=True)
    bundle = load_bundle()

    # recipe variants on BOTH frontier configs: hetero 64x4 s42 (the sweep's
    # frontier for hetero) and mean-only 64x4 s7777 (best corrected RMSE).
    VARIANTS = [
        ("d64_L4_hetero_s42_{tag}", dict(d_model=64, n_layers=4, hetero=True, seed=42)),
        ("d64_L4_mean_s7777_{tag}", dict(d_model=64, n_layers=4, hetero=False, seed=7777)),
    ]
    for name_tpl, cfgkw in VARIANTS:
        for tag, rec in RECIPES.items():
            name = name_tpl.format(tag=tag)
            run_dir = RUNS / name
            if (run_dir / "metrics.json").exists():
                print(f"[skip] {name}", flush=True)
                continue
            cfg = TRConfig(name=name, **cfgkw)
            t0 = time.time()
            model, best_state, info = train_with_recipe(
                bundle, cfg, device, rec["lr"], rec["warmup"], rec["wd"])
            final_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(final_state)
            metrics = evaluate_run(model, bundle, device)
            metrics.update({
                "name": name, "config": cfg.__dict__,
                "recipe": rec,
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
            print(f"[done] {name}: d0rmse={metrics['d0_rmse_um']:.2f} "
                  f"med={metrics['d0_med_um']:.2f} p99={metrics['d0_p99_um']:.1f} "
                  f"r={metrics['d0_r']:.3f} ({metrics['train_seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
