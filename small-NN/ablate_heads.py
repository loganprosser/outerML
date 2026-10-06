"""Head-ablation: does the NN need the c/eta/phi heads to do d0 well?

Trains 256x128 hetero nets with a SUBSET of residual targets:
  - d0 only        (1 target)
  - d0 + dz        (2 targets)
Reference: the full 5-target 256x128 from run_full_study.py at the same
seeds (42, 1337, 2024) on the SAME shared split.

A 5-target net trained with the standard recipe might be helping d0 through
shared-backbone features learned from the other targets (multi-task
regularization), or the extra heads might just be diluting capacity. This
directly measures which.

If a subset net matches or beats the 5-head net's d0 at every seed, the
deployment story simplifies: a tiny d0-only (or d0+dz) net + the splice.

Run under the torch venv: ../../SimToRecoDL/venv/bin/python ablate_heads.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from pipeline import D0_INDEX, TrainConfig, count_params, set_seed
from pipeline_full import bundle_from_arrays, prepare_full_arrays
from run_full_study import CSV, CACHE, RUNS_DIR, per_band_table

HERE = Path(__file__).resolve().parent
OUT = HERE / "runs_full" / "ablation"
SEEDS = (42, 1337, 2024)

ALL_TARGETS = ["pca_c", "pca_eta", "pca_phi", "pca_dxy", "pca_dz"]
# target subsets: name -> column indices into TARGET_COLS order
SUBSETS = {
    "d0": [D0_INDEX],
    "d0dz": [D0_INDEX, 4],        # pca_dxy, pca_dz
}

EPOCHS = 750


def train_subset(bundle, cfg: TrainConfig, device, log_every: int = 250):
    """train_model's recipe (Adam 1e-3 + cosine, batch 256, same seeding)
    minus the phi wrapping — subsets never contain the phi column."""
    import math

    set_seed(cfg.seed)
    # build the same HeteroTrackNet the pipeline uses, sized to the subset
    from pipeline import HeteroTrackNet
    model = HeteroTrackNet(bundle.x_train.shape[1], cfg.hidden_layers,
                           output_dim=bundle.y_train.shape[1]).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.epochs, eta_min=cfg.eta_min)

    x_train = bundle.x_train.to(device)
    y_train = bundle.y_train.to(device)
    x_val = bundle.x_val.to(device)
    y_val = bundle.y_val.to(device)
    n_train = x_train.shape[0]

    def nll(xb, yb):
        mu, logvar = model(xb)
        logvar = torch.clamp(logvar, min=-10.0, max=10.0)
        return 0.5 * (logvar + (yb - mu) ** 2 * torch.exp(-logvar)).mean()

    best_val, best_state, best_epoch = math.inf, None, 0
    gen = torch.Generator(device=device).manual_seed(cfg.seed)
    for epoch in range(cfg.epochs):
        model.train()
        perm = torch.randperm(n_train, generator=gen, device=device)
        for start in range(0, n_train, cfg.batch_size):
            idx = perm[start:start + cfg.batch_size]
            optimizer.zero_grad()
            loss = nll(x_train[idx], y_train[idx])
            loss.backward()
            optimizer.step()
        scheduler.step()
        model.eval()
        with torch.no_grad():
            val_loss = nll(x_val, y_val).item()
        if val_loss < best_val:
            best_val, best_epoch = val_loss, epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if log_every and (epoch + 1) % log_every == 0:
            print(f"  [{cfg.name}] epoch {epoch+1}/{cfg.epochs} val {val_loss:.5f}", flush=True)

    model.load_state_dict({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
    model.to(device)
    return model, best_state, {"best_val_loss": best_val, "best_epoch": best_epoch}


def subset_bundle(arrays, train_pool, val_pool, cols):
    """Build a DataBundle restricted to the chosen target columns.

    Copies arrays, slices residual + fast_fit + truth to the subset, and
    reuses bundle_from_arrays so standardization stats match the recipe.
    phi is NOT in any subset, so no phi wrapping appears anywhere here.
    """
    sub = {
        "x_full": arrays["x_full"],
        "residual": arrays["residual"][:, cols],
        "fast_fit": arrays["fast_fit"][:, cols],
        "rotation_angles": arrays["rotation_angles"],
        "n_fastfit_failures": arrays["n_fastfit_failures"],
    }
    return bundle_from_arrays(sub, train_pool, val_pool)


def eval_subset(model, bundle, arrays, val_pool, cols):
    """Evaluate a subset model. Returns (metrics, err [Nval, k] physical).

    Mirrors eval_model_full/predict_physical but with k targets and no phi.
    sigma gating stats (25um threshold, as in part 2) are computed for d0.
    """
    device = next(model.parameters()).device
    model.eval()
    x_val = bundle.x_val
    preds, sigmas = [], []
    with torch.no_grad():
        for start in range(0, x_val.shape[0], 4096):
            xb = x_val[start:start + 4096].to(device)
            mu, logvar = model(xb)
            preds.append(mu.cpu())
            sigmas.append(torch.exp(0.5 * logvar).cpu())
    mu = torch.cat(preds)
    sigma = torch.cat(sigmas)
    y_mean_t = torch.tensor(bundle.y_mean, dtype=torch.float32)
    y_std_t = torch.tensor(bundle.y_std, dtype=torch.float32)
    resid_phys = mu * y_std_t + y_mean_t          # physical residual
    sigma_phys = sigma * y_std_t
    pred_phys = bundle.fast_val + resid_phys      # fastfit + residual
    truth = arrays["y_truth_raw"][:, cols][val_pool]

    err = (pred_phys - truth).numpy()
    names = [ALL_TARGETS[c] for c in cols]
    metrics = {}
    for i, nm in enumerate(names):
        metrics[f"{nm}_rmse"] = float(np.sqrt(np.mean(err[:, i] ** 2)))
        metrics[f"{nm}_mae"] = float(np.mean(np.abs(err[:, i])))

    # d0 sigma-gate stats (threshold from part 2)
    d0_pos = names.index("pca_dxy")
    s_d0 = sigma_phys[:, d0_pos].numpy() * 1e4      # um
    keep = s_d0 <= 25.0
    metrics["gate_flag_pct"] = float(100 * (~keep).mean())
    metrics["d0_rmse_gated_um"] = float(np.sqrt(np.mean(err[keep, d0_pos] ** 2)) * 1e4)

    # per-band d0 (and dz if present) RMSE
    abs_eta_val = arrays["abs_eta"][val_pool]
    band_rows = []
    for band, (lo, hi) in {"overall": (0.0, 4.0), "barrel": (0.0, 0.9),
                           "transition": (0.9, 2.2), "endcap": (2.2, 2.8)}.items():
        m = (abs_eta_val >= lo) & (abs_eta_val < hi)
        if not m.sum():
            continue
        row = {"band": band, "n": int(m.sum())}
        for i, nm in enumerate(names):
            row[f"{nm}_rmse"] = float(np.sqrt(np.mean(err[m, i] ** 2)))
            row[f"{nm}_mae"] = float(np.mean(np.abs(err[m, i])))
        row["d0_rmse_gated_um"] = float(
            np.sqrt(np.mean(err[m & keep, d0_pos] ** 2)) * 1e4)
        band_rows.append(row)
    metrics["band_table"] = band_rows
    return metrics, err


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    arrays = prepare_full_arrays(CSV, cache_path=CACHE)
    n = arrays["n_used"]
    rng = np.random.default_rng(42)          # SAME split as the main study
    perm = rng.permutation(n)
    val_pool = np.sort(perm[:int(n * 0.2)])
    train_pool = np.sort(perm[int(n * 0.2):])

    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    for sub_name, cols in SUBSETS.items():
        for seed in SEEDS:
            name = f"ablate_{sub_name}_seed{seed}"
            out_path = OUT / f"{name}.json"
            if out_path.exists():
                print(f"[skip] {name}", flush=True)
                results.append(json.loads(out_path.read_text()))
                continue
            bundle = subset_bundle(arrays, train_pool, val_pool, cols)
            cfg = TrainConfig(hidden_layers=[256, 128], loss_type="hetero",
                              epochs=EPOCHS, seed=seed)
            t0 = time.time()
            model, best_state, info = train_subset(bundle, cfg, device)
            metrics, err = eval_subset(model, bundle, arrays, val_pool, cols)
            metrics["n_params"] = count_params(model)
            metrics["subset"] = sub_name
            metrics["cols"] = cols
            metrics["seed"] = seed
            metrics["train_seconds"] = time.time() - t0
            out_path.write_text(json.dumps(metrics, indent=2))
            results.append(metrics)
            d0 = {r["band"]: r["pca_dxy_rmse"] * 1e4 for r in metrics["band_table"]}
            print(f"[done] {name}: d0 ovr={d0['overall']:.1f} bar={d0['barrel']:.1f} "
                  f"trn={d0['transition']:.1f} end={d0['endcap']:.1f} "
                  f"gated={metrics['d0_rmse_gated_um']:.1f} "
                  f"({metrics['train_seconds']:.0f}s, {metrics['n_params']} params)", flush=True)

    print("\n=== summary (d0 RMSE um, per seed) ===")
    print(f"{'model':22s} {'seed':>6s} {'overall':>8s} {'barrel':>8s} {'trans':>8s} "
          f"{'endcap':>8s} {'gated':>7s}")
    for m in results:
        d0 = {r["band"]: r["pca_dxy_rmse"] * 1e4 for r in m["band_table"]}
        print(f"ablate_{m['subset']:<16s} {m['seed']:>6d} {d0['overall']:>8.1f} "
              f"{d0['barrel']:>8.1f} {d0['transition']:>8.1f} {d0['endcap']:>8.1f} "
              f"{m['d0_rmse_gated_um']:>7.1f}")
    print("\n5-head reference (from runs_full):")
    for s in SEEDS:
        p = RUNS_DIR / f"global_hetero_256x128{'_seed' + str(s) if s != 42 else ''}/metrics.json"
        m = json.loads(p.read_text())
        d0 = {r["band"]: r["pca_dxy_rmse"] * 1e4 for r in m["band_table"]}
        gate_p = RUNS_DIR / f"global_hetero_256x128{'_seed' + str(s) if s != 42 else ''}_gate.json"
        g = json.loads(gate_p.read_text())["overall"]["rmse_gated"] if gate_p.exists() else float("nan")
        print(f"global 5-head           {s:>6d} {d0['overall']:>8.1f} "
              f"{d0['barrel']:>8.1f} {d0['transition']:>8.1f} {d0['endcap']:>8.1f} {g:>7.1f}")


if __name__ == "__main__":
    main()
