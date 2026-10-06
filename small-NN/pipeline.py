"""Shared data pipeline, models, training and evaluation for the small-NN FPGA study.

Faithfully replicates the canonical recipe from SimToRecoDL/train_fastfit_residual_auto.py:
  - canonical phi rotation (first-valid-hit angle), sentinel -999 -> 0
  - residual targets (truth - fastfit, phi wrapped), fastfit from the cached Kasa fit
  - seeded split: rng(42).permutation(n)[:int(n*0.2)] = val (identical to eta-vs-param)
  - standardization of x and y with train-split stats
  - Adam lr=1e-3 + CosineAnnealingLR(T_max=epochs, eta_min=1e-5), batch 256, seed 42
  - hetero: HeteroTrackNet (mu + logvar heads, hetero_gaussian_nll_with_phi)
  - homo:  single-head MLP, wrapped MSE
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
TARGET_COLS = ["pca_c", "pca_eta", "pca_phi", "pca_dxy", "pca_dz"]
FAST_FIT_COLS = ["fast_pca_c", "fast_pca_eta", "fast_pca_phi", "fast_pca_dxy", "fast_pca_dz"]
PHI_INDEX = TARGET_COLS.index("pca_phi")
D0_INDEX = TARGET_COLS.index("pca_dxy")
CM_TO_UM = 10_000.0
HIT_COLS = [f"hit_{i}_{f}" for i in range(1, 7) for f in ("x", "y", "z", "r", "mask")]

# --- constants from eta-vs-param resolution methodology ---
ETA_EDGES = np.arange(0.0, 0.901, 0.1)
PT_EDGES = (0.0, 30.0, 65.0, 100.0, 135.0, np.inf)
PT_LABELS = ("0-30", "30-65", "65-100", "100-135", ">=135")
BOOTSTRAPS = 1000
MIN_TRACKS = 20
BOOTSTRAP_SEED = 42


def wrap_angle_np(values):
    return np.arctan2(np.sin(values), np.cos(values))


def wrap_angle_torch(values):
    return torch.atan2(torch.sin(values), torch.cos(values))


def angle_diff(pred, target):
    return torch.atan2(torch.sin(pred - target), torch.cos(pred - target))


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_hit_groups():
    groups = []
    for layer in range(1, 7):
        base = (layer - 1) * 5
        groups.append({"x": base, "y": base + 1, "z": base + 2, "r": base + 3, "mask": base + 4})
    return groups


def compute_first_valid_hit_angles(x: np.ndarray, hit_groups):
    angles = np.zeros(x.shape[0], dtype=np.float32)
    assigned = np.zeros(x.shape[0], dtype=bool)
    for cols in hit_groups:
        x_vals = x[:, cols["x"]]
        y_vals = x[:, cols["y"]]
        valid = x[:, cols["mask"]] > 0.5
        use = valid & ~assigned
        angles[use] = np.arctan2(y_vals[use], x_vals[use])
        assigned[use] = True
    return angles, assigned


def rotate_hit_xy_features(x: np.ndarray, hit_groups, rotation_angles: np.ndarray):
    x_rot = x.copy()
    cos_a = np.cos(rotation_angles)
    sin_a = np.sin(rotation_angles)
    for cols in hit_groups:
        x_old = x[:, cols["x"]].copy()
        y_old = x[:, cols["y"]].copy()
        x_rot[:, cols["x"]] = cos_a * x_old + sin_a * y_old
        x_rot[:, cols["y"]] = -sin_a * x_old + cos_a * y_old
    return x_rot


def rotate_phi_column(values: np.ndarray, rotation_angles: np.ndarray):
    out = values.copy()
    out[:, PHI_INDEX] = wrap_angle_np(out[:, PHI_INDEX] - rotation_angles)
    return out


# ---------------------------------------------------------------------------
# Data bundle
# ---------------------------------------------------------------------------

@dataclass
class DataBundle:
    x_train: torch.Tensor
    x_val: torch.Tensor
    y_train: torch.Tensor           # normalized residual targets
    y_val: torch.Tensor
    rot_train: torch.Tensor         # rotation angles (rad)
    rot_val: torch.Tensor
    fast_train: torch.Tensor        # canonical-rotated fastfit (physical units)
    fast_val: torch.Tensor
    x_mean: np.ndarray
    x_std: np.ndarray
    y_mean: np.ndarray
    y_std: np.ndarray
    val_idx: np.ndarray
    train_idx: np.ndarray
    n_rows: int
    n_fastfit_failures: int


def load_data(csv_path: Path, cache_path: Path, val_fraction: float = 0.2, seed: int = 42) -> DataBundle:
    df = pd.read_csv(csv_path)
    x_raw = df[HIT_COLS].to_numpy(dtype=np.float32)
    y_truth_raw = df[TARGET_COLS].to_numpy(dtype=np.float32)

    with np.load(cache_path) as cached:
        fast_fit_raw = cached["fast_fit_raw"].astype(np.float32)
        n_fastfit_failures = int(cached["n_fastfit_failures"][0])
    assert fast_fit_raw.shape == y_truth_raw.shape

    x_proc = x_raw.copy()
    x_proc[x_proc == -999.0] = 0.0

    hit_groups = build_hit_groups()
    rotation_angles, _ = compute_first_valid_hit_angles(x_proc, hit_groups)
    x_proc = rotate_hit_xy_features(x_proc, hit_groups, rotation_angles)
    y_truth = rotate_phi_column(y_truth_raw, rotation_angles)
    fast_fit = rotate_phi_column(fast_fit_raw, rotation_angles)

    # residual targets (phi wrapped)
    residual = y_truth - fast_fit
    residual[:, PHI_INDEX] = wrap_angle_np(residual[:, PHI_INDEX])
    x_full = np.concatenate([x_proc, fast_fit], axis=1)

    n_rows = len(x_full)
    n_val = int(n_rows * val_fraction)
    rng = np.random.default_rng(seed=seed)
    indices = rng.permutation(n_rows)
    val_idx = indices[:n_val]
    train_idx = indices[n_val:]

    x_train, x_val = x_full[train_idx], x_full[val_idx]
    y_train, y_val = residual[train_idx], residual[val_idx]

    x_mean = x_train.mean(axis=0)
    x_std = x_train.std(axis=0)
    x_std[x_std < 1e-8] = 1.0
    x_train = (x_train - x_mean) / x_std
    x_val = (x_val - x_mean) / x_std

    y_mean = y_train.mean(axis=0)
    y_std = y_train.std(axis=0)
    y_std[y_std < 1e-8] = 1.0
    y_train = (y_train - y_mean) / y_std
    y_val = (y_val - y_mean) / y_std

    return DataBundle(
        x_train=torch.tensor(x_train, dtype=torch.float32),
        x_val=torch.tensor(x_val, dtype=torch.float32),
        y_train=torch.tensor(y_train, dtype=torch.float32),
        y_val=torch.tensor(y_val, dtype=torch.float32),
        rot_train=torch.tensor(rotation_angles[train_idx], dtype=torch.float32),
        rot_val=torch.tensor(rotation_angles[val_idx], dtype=torch.float32),
        fast_train=torch.tensor(fast_fit[train_idx], dtype=torch.float32),
        fast_val=torch.tensor(fast_fit[val_idx], dtype=torch.float32),
        x_mean=x_mean, x_std=x_std, y_mean=y_mean, y_std=y_std,
        val_idx=val_idx, train_idx=train_idx,
        n_rows=n_rows, n_fastfit_failures=n_fastfit_failures,
    )


# ---------------------------------------------------------------------------
# Models (identical naming to SimToRecoDL/model.py so canonical checkpoints load)
# ---------------------------------------------------------------------------

class HeteroTrackNet(nn.Module):
    def __init__(self, input_dim, hidden_layers=None, output_dim=5, activation=nn.ReLU):
        super().__init__()
        if hidden_layers is None:
            hidden_layers = [64, 64]
        layers = []
        prev = input_dim
        for h in hidden_layers:
            layers.append(nn.Linear(prev, h))
            layers.append(activation())
            prev = h
        self.backbone = nn.Sequential(*layers)
        self.mu_head = nn.Linear(prev, output_dim)
        self.logvar_head = nn.Linear(prev, output_dim)

    def forward(self, x):
        features = self.backbone(x)
        return self.mu_head(features), self.logvar_head(features)


class HomoTrackNet(nn.Module):
    """Single-head MLP: mean-only prediction (homoscedastic)."""

    def __init__(self, input_dim, hidden_layers=None, output_dim=5, activation=nn.ReLU):
        super().__init__()
        if hidden_layers is None:
            hidden_layers = [64, 64]
        layers = []
        prev = input_dim
        for h in hidden_layers:
            layers.append(nn.Linear(prev, h))
            layers.append(activation())
            prev = h
        layers.append(nn.Linear(prev, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def count_macs(model: nn.Module, input_dim: int = 35) -> int:
    """MACs per inference for MLPs (Linear layers only)."""
    total = 0
    for m in model.modules():
        if isinstance(m, nn.Linear):
            total += m.in_features * m.out_features
    return total


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------

def hetero_gaussian_nll_with_phi(y, mu, logvar, phi_index=PHI_INDEX,
                                 min_logvar=-10.0, max_logvar=10.0):
    logvar = torch.clamp(logvar, min=min_logvar, max=max_logvar)
    diff = y - mu
    diff = diff.clone()
    diff[:, phi_index] = angle_diff(mu[:, phi_index], y[:, phi_index])
    sq_error = diff ** 2
    loss = 0.5 * (logvar + sq_error * torch.exp(-logvar))
    return loss.mean()


def wrapped_mse_with_phi(y, pred, phi_index=PHI_INDEX):
    diff = y - pred
    diff = diff.clone()
    diff[:, phi_index] = angle_diff(pred[:, phi_index], y[:, phi_index])
    return (diff ** 2).mean()


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

@dataclass
class TrainConfig:
    hidden_layers: list[int]
    loss_type: str                  # "hetero" | "homo"
    epochs: int = 750
    batch_size: int = 256
    lr: float = 1e-3
    eta_min: float = 1e-5
    seed: int = 42

    @property
    def name(self) -> str:
        arch = "x".join(str(h) for h in self.hidden_layers)
        return f"{self.loss_type}_{arch}"


def train_model(data: DataBundle, cfg: TrainConfig, device, log_every: int = 100):
    set_seed(cfg.seed)
    input_dim = data.x_train.shape[1]
    if cfg.loss_type == "hetero":
        model = HeteroTrackNet(input_dim, cfg.hidden_layers).to(device)
    elif cfg.loss_type == "homo":
        model = HomoTrackNet(input_dim, cfg.hidden_layers).to(device)
    else:
        raise ValueError(cfg.loss_type)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.epochs, eta_min=cfg.eta_min)

    x_train = data.x_train.to(device)
    y_train = data.y_train.to(device)
    x_val = data.x_val.to(device)
    y_val = data.y_val.to(device)
    n_train = x_train.shape[0]

    def compute_loss(xb, yb):
        if cfg.loss_type == "hetero":
            mu, logvar = model(xb)
            return hetero_gaussian_nll_with_phi(yb, mu, logvar), mu
        pred = model(xb)
        return wrapped_mse_with_phi(yb, pred), pred

    best_val = math.inf
    best_epoch = 0
    best_state = None
    history = []
    gen = torch.Generator(device=device).manual_seed(cfg.seed)
    for epoch in range(cfg.epochs):
        model.train()
        perm = torch.randperm(n_train, generator=gen, device=device)
        train_loss_sum = 0.0
        for start in range(0, n_train, cfg.batch_size):
            idx = perm[start:start + cfg.batch_size]
            xb, yb = x_train[idx], y_train[idx]
            optimizer.zero_grad()
            loss, _ = compute_loss(xb, yb)
            loss.backward()
            optimizer.step()
            train_loss_sum += loss.item() * xb.size(0)
        train_loss = train_loss_sum / n_train
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_loss = 0.0
            for start in range(0, x_val.shape[0], cfg.batch_size):
                xb = x_val[start:start + cfg.batch_size]
                yb = y_val[start:start + cfg.batch_size]
                loss, _ = compute_loss(xb, yb)
                val_loss += loss.item() * xb.size(0)
            val_loss /= x_val.shape[0]

        history.append({"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss})
        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if log_every and (epoch + 1) % log_every == 0:
            print(f"  [{cfg.name}] epoch {epoch+1}/{cfg.epochs} train {train_loss:.5f} val {val_loss:.5f}", flush=True)

    return model, best_state, {"best_val_loss": best_val, "best_epoch": best_epoch, "history": history}


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def predict_physical(model, data: DataBundle, device, batch_size: int = 4096):
    """Return (pred_phys, logvar_phys, y_std_t-based sigma) on the val split.

    pred_phys: [N,5] full track params (fastfit + predicted residual, phi recovered).
    sigma_phys: [N,5] predicted std in physical units (hetero only; zeros for homo).
    """
    model.eval()
    preds, sigmas = [], []
    x_val = data.x_val
    with torch.no_grad():
        for start in range(0, x_val.shape[0], batch_size):
            xb = x_val[start:start + batch_size].to(device)
            out = model(xb)
            if isinstance(out, tuple):
                mu, logvar = out
                sigma = torch.exp(0.5 * logvar)
            else:
                mu, sigma = out, torch.zeros_like(out)
            preds.append(mu.cpu())
            sigmas.append(sigma.cpu())
    mu = torch.cat(preds)
    sigma = torch.cat(sigmas)
    y_mean_t = torch.tensor(data.y_mean, dtype=torch.float32)
    y_std_t = torch.tensor(data.y_std, dtype=torch.float32)
    resid_phys = mu * y_std_t + y_mean_t
    sigma_phys = sigma * y_std_t
    fast = data.fast_val
    pred_phys = fast + resid_phys
    pred_phys[:, PHI_INDEX] = wrap_angle_torch(pred_phys[:, PHI_INDEX])
    pred_phys[:, PHI_INDEX] = wrap_angle_torch(pred_phys[:, PHI_INDEX] + data.rot_val)
    return pred_phys, sigma_phys


def evaluate_d0(pred_phys: torch.Tensor, truth_phys: torch.Tensor):
    """d0 metrics in micrometers."""
    err = (pred_phys[:, D0_INDEX] - truth_phys[:, D0_INDEX]).numpy() * CM_TO_UM
    true = truth_phys[:, D0_INDEX].numpy() * CM_TO_UM
    pred = pred_phys[:, D0_INDEX].numpy() * CM_TO_UM
    r = float(np.corrcoef(pred, true)[0, 1]) if np.std(pred) > 0 else 0.0
    return {
        "d0_rmse_um": float(np.sqrt(np.mean(err ** 2))),
        "d0_sd_um": float(np.std(err, ddof=1)),
        "d0_mae_um": float(np.mean(np.abs(err))),
        "d0_r": r,
    }


def evaluate_all_targets(pred_phys: torch.Tensor, truth_phys: torch.Tensor):
    """Per-target MAE/RMSE in physical units (phi error wrapped)."""
    diff = (pred_phys - truth_phys).numpy()
    diff[:, PHI_INDEX] = wrap_angle_np(diff[:, PHI_INDEX])
    out = {}
    for i, name in enumerate(TARGET_COLS):
        out[f"{name}_mae"] = float(np.mean(np.abs(diff[:, i])))
        out[f"{name}_rmse"] = float(np.sqrt(np.mean(diff[:, i] ** 2)))
    return out


def reconstruct_truth_phys(data: DataBundle) -> torch.Tensor:
    """Ground-truth full track params on the val split (phi recovered)."""
    y_mean_t = torch.tensor(data.y_mean, dtype=torch.float32)
    y_std_t = torch.tensor(data.y_std, dtype=torch.float32)
    resid = data.y_val * y_std_t + y_mean_t
    truth = data.fast_val + resid
    truth[:, PHI_INDEX] = wrap_angle_torch(truth[:, PHI_INDEX])
    truth[:, PHI_INDEX] = wrap_angle_torch(truth[:, PHI_INDEX] + data.rot_val)
    return truth


def resolution_vs_eta(abs_eta, pt_gev, err_um, eta_edges=ETA_EDGES, pt_edges=PT_EDGES):
    """Sample SD of signed d0 residual in (|eta|, pT) bins with bootstrap 16/84%."""
    abs_eta = np.asarray(abs_eta)
    pt_gev = np.asarray(pt_gev)
    err_um = np.asarray(err_um)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    rows = []
    for pt_i in range(len(pt_edges) - 1):
        pt_mask = (pt_gev >= pt_edges[pt_i]) & (pt_gev < pt_edges[pt_i + 1])
        for e_i in range(len(eta_edges) - 1):
            mask = pt_mask & (abs_eta >= eta_edges[e_i]) & (abs_eta < eta_edges[e_i + 1])
            n = int(mask.sum())
            if n < MIN_TRACKS:
                continue
            errs = err_um[mask]
            sigma = float(np.std(errs, ddof=1))
            boot = rng.integers(0, n, (BOOTSTRAPS, n))
            boot_sigma = np.std(errs[boot], ddof=1, axis=1)
            lo, hi = np.quantile(boot_sigma, [0.16, 0.84])
            rows.append({
                "pt_low_gev": pt_edges[pt_i], "pt_high_gev": pt_edges[pt_i + 1],
                "pt_label": PT_LABELS[pt_i],
                "abs_eta_low": eta_edges[e_i], "abs_eta_high": eta_edges[e_i + 1],
                "n_tracks": n, "sigma_um": sigma,
                "bootstrap_16_um": float(lo), "bootstrap_84_um": float(hi),
            })
    return pd.DataFrame(rows)


def save_run(run_dir: Path, cfg: TrainConfig, final_state, best_state, train_info, extra_meta):
    run_dir.mkdir(parents=True, exist_ok=True)
    for tag, state in (("final", final_state), ("best_val", best_state)):
        torch.save({
            "model_state_dict": state,
            "hidden_layers": cfg.hidden_layers,
            "loss_type": cfg.loss_type,
            "input_dim": 35,
            "state_tag": tag,
            **extra_meta,
        }, run_dir / f"{tag}.pt")
    meta = {
        "hidden_layers": cfg.hidden_layers,
        "loss_type": cfg.loss_type,
        "epochs": cfg.epochs,
        "batch_size": cfg.batch_size,
        "lr": cfg.lr,
        "eta_min": cfg.eta_min,
        "seed": cfg.seed,
        "best_val_loss": train_info["best_val_loss"],
        "best_epoch": train_info["best_epoch"],
        **{k: v for k, v in extra_meta.items()},
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (run_dir / "history.json").write_text(json.dumps(train_info["history"]), encoding="utf-8")
