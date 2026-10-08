"""Shared data/model/training code for the transformer study (part 5).

Tokenization: the canonical 35 features become 8 tokens --
  token 0: learned CLS
  token 1: FastFit params (c, eta, phi_rot, d0, dz)
  tokens 2-7: hit slots (x, y, z, r, mask) in radius-bin order
Attention keys are masked for missing hits (raw 0/1 mask), so the model only
attends to hits that exist.  Everything else (standardization, split, loss,
optimizer, schedule, epochs) is the canonical recipe from pipeline.py so the
MLP-vs-transformer comparison is architecture-only.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline import (  # noqa: E402
    PHI_INDEX, hetero_gaussian_nll_with_phi, set_seed, wrapped_mse_with_phi,
    wrap_angle_np, wrap_angle_torch,
)
from pipeline_full import prepare_full_arrays  # noqa: E402

HERE = Path(__file__).resolve().parent
CSV = HERE.parent / "data" / "filtered_particles_noEta.csv"
FFCACHE = HERE.parent / "data" / "fastfit_cache_noeta.npz"
CACHE = HERE / "tr_cache.npz"
XGB_REF = HERE.parent / "xgb_study" / "data.npz"
N_TOKENS = 8          # CLS + fastfit + 6 hit slots
N_HIT_TOKENS = 6


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

@dataclass
class TRBundle:
    x_train: torch.Tensor        # standardized [Ntr,35]
    x_val: torch.Tensor
    m_train: torch.Tensor        # raw hit masks [Ntr,6] (0/1)
    m_val: torch.Tensor
    y_train: torch.Tensor        # standardized residuals [Ntr,5]
    y_val: torch.Tensor
    fast_train: torch.Tensor     # rotated-frame fastfit [Ntr,5]
    fast_val: torch.Tensor
    rot_train: torch.Tensor
    rot_val: torch.Tensor
    y_mean: np.ndarray
    y_std: np.ndarray
    # numpy aux on the val split (physical frames)
    abs_eta_val: np.ndarray
    pt_val: np.ndarray
    truth_phys_val: torch.Tensor   # canonical rotated frame, phi recovered
    truth_raw_val: np.ndarray      # unrotated
    fast_raw_val: np.ndarray
    n_hits_val: np.ndarray
    train_idx: np.ndarray
    val_idx: np.ndarray


def build_cache():
    """Prepare the full-set arrays once and cache them (with the raw masks)."""
    arrays = prepare_full_arrays(CSV, cache_path=FFCACHE)
    n = arrays["n_used"]
    x_full = arrays["x_full"]
    masks_raw = x_full[:, 4:30:5].astype(np.float32).copy()  # 6 hit masks (0/1)
    rng = np.random.default_rng(42)
    perm = rng.permutation(n)
    n_val = int(n * 0.2)
    val_idx = np.sort(perm[:n_val])
    train_idx = np.sort(perm[n_val:])

    # parity with the part-3 XGB export (same split, same ordering)
    if XGB_REF.exists():
        with np.load(XGB_REF) as ref:
            assert np.array_equal(ref["val_idx"], val_idx), "val split mismatch vs xgb_study"
            assert np.array_equal(ref["train_idx"], train_idx), "train split mismatch"

    np.savez_compressed(
        CACHE,
        x_full=x_full, masks_raw=masks_raw,
        residual=arrays["residual"], fast_fit=arrays["fast_fit"],
        rotation_angles=arrays["rotation_angles"],
        y_truth_raw=arrays["y_truth_raw"], fast_fit_raw=arrays["fast_fit_raw"],
        abs_eta=arrays["abs_eta"], pt_gev=arrays["pt_gev"], n_hits=arrays["n_hits"],
        train_idx=train_idx, val_idx=val_idx,
    )
    print(f"cache written: {CACHE} (n={n:,})")


def load_bundle() -> TRBundle:
    if not CACHE.exists():
        build_cache()
    with np.load(CACHE) as d:
        x_full = d["x_full"]; masks = d["masks_raw"]; resid = d["residual"]
        fast = d["fast_fit"]; rot = d["rotation_angles"]
        tr, va = d["train_idx"], d["val_idx"]
        abs_eta = d["abs_eta"]; pt = d["pt_gev"]; n_hits = d["n_hits"]
        y_raw = d["y_truth_raw"]; f_raw = d["fast_fit_raw"]

    x_tr, x_va = x_full[tr], x_full[va]
    x_mean, x_std = x_tr.mean(0), x_tr.std(0)
    x_std[x_std < 1e-8] = 1.0
    y_tr, y_va = resid[tr], resid[va]
    y_mean, y_std = y_tr.mean(0), y_tr.std(0)
    y_std[y_std < 1e-8] = 1.0

    # canonical rotated-frame truth with phi recovered (for evaluation).
    # resid[va] is already PHYSICAL (cm/rad) — de-standardization would
    # double-scale it (bug found 2025-06: metrics were scored against a
    # truth compressed by ~y_std, inflating every error metric).
    resid_phys_val = resid[va].astype(np.float32)
    truth_phys = torch.tensor(fast[va] + resid_phys_val, dtype=torch.float32)
    truth_phys[:, PHI_INDEX] = wrap_angle_torch(truth_phys[:, PHI_INDEX])
    truth_phys[:, PHI_INDEX] = wrap_angle_torch(truth_phys[:, PHI_INDEX] + torch.tensor(rot[va], dtype=torch.float32))

    return TRBundle(
        x_train=torch.tensor((x_tr - x_mean) / x_std, dtype=torch.float32),
        x_val=torch.tensor((x_va - x_mean) / x_std, dtype=torch.float32),
        m_train=torch.tensor(masks[tr], dtype=torch.float32),
        m_val=torch.tensor(masks[va], dtype=torch.float32),
        y_train=torch.tensor((y_tr - y_mean) / y_std, dtype=torch.float32),
        y_val=torch.tensor((y_va - y_mean) / y_std, dtype=torch.float32),
        fast_train=torch.tensor(fast[tr], dtype=torch.float32),
        fast_val=torch.tensor(fast[va], dtype=torch.float32),
        rot_train=torch.tensor(rot[tr], dtype=torch.float32),
        rot_val=torch.tensor(rot[va], dtype=torch.float32),
        y_mean=y_mean, y_std=y_std,
        abs_eta_val=abs_eta[va], pt_val=pt[va],
        truth_phys_val=truth_phys,
        truth_raw_val=y_raw[va], fast_raw_val=f_raw[va],
        n_hits_val=n_hits[va],
        train_idx=tr, val_idx=va,
    )


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class TrackTransformer(nn.Module):
    """8-token pre-norm transformer encoder over the canonical 35 features."""

    def __init__(self, d_model=64, n_layers=4, nhead=4, ff_mult=4,
                 pooling="cls", use_pos=True, use_mask=True,
                 output_dim=5, hetero=True):
        super().__init__()
        assert d_model % nhead == 0
        self.hit_proj = nn.Linear(5, d_model)
        self.ff_proj = nn.Linear(5, d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls, std=0.02)
        self.use_pos = use_pos
        if use_pos:
            self.pos_emb = nn.Parameter(torch.zeros(1, N_TOKENS, d_model))
            nn.init.normal_(self.pos_emb, std=0.02)
        self.use_mask = use_mask
        layer = nn.TransformerEncoderLayer(
            d_model, nhead, d_model * ff_mult, dropout=0.0,
            activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(
            layer, n_layers, norm=nn.LayerNorm(d_model))
        self.pooling = pooling
        self.mu_head = nn.Linear(d_model, output_dim)
        self.hetero = hetero
        if hetero:
            self.logvar_head = nn.Linear(d_model, output_dim)

    def forward(self, x, mask_raw):
        # x: [B,35] standardized; mask_raw: [B,6] raw 0/1
        B = x.shape[0]
        hits = x[:, :30].reshape(B, N_HIT_TOKENS, 5)
        ff = x[:, 30:35].unsqueeze(1)
        tokens = torch.cat([
            self.cls.expand(B, 1, -1),
            self.ff_proj(ff),
            self.hit_proj(hits),
        ], dim=1)                                    # [B,8,d]
        if self.use_pos:
            tokens = tokens + self.pos_emb
        pad = torch.cat([
            torch.zeros(B, 2, dtype=torch.bool, device=x.device),
            mask_raw <= 0.5,
        ], dim=1)                                     # True = invalid token
        out = self.encoder(tokens, src_key_padding_mask=pad if self.use_mask else None)
        if self.pooling == "cls":
            feat = out[:, 0]
        else:                                         # mean over valid tokens
            valid = (~pad).unsqueeze(-1).to(out.dtype)
            feat = (out * valid).sum(1) / valid.sum(1).clamp(min=1.0)
        mu = self.mu_head(feat)
        if self.hetero:
            return mu, self.logvar_head(feat)
        return mu


def tr_count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def tr_count_macs(d_model: int, n_layers: int, ff_mult: int = 4,
                  n_tokens: int = N_TOKENS) -> int:
    """MACs per inference (Linear + attention matmuls, per token)."""
    macs = 5 * d_model * N_HIT_TOKENS + 5 * d_model   # projections
    per_tok = 4 * d_model * d_model                   # qkvo
    per_tok += 2 * n_tokens * d_model                 # scores + combine
    per_tok += 2 * d_model * ff_mult * d_model        # FFN
    macs += n_layers * n_tokens * per_tok
    macs += 2 * 5 * d_model                           # mu (+logvar) heads
    return macs


# ---------------------------------------------------------------------------
# Training (mirrors pipeline.train_model exactly, + mask batching)
# ---------------------------------------------------------------------------

@dataclass
class TRConfig:
    name: str
    d_model: int = 64
    n_layers: int = 4
    nhead: int = 4
    ff_mult: int = 4
    pooling: str = "cls"
    use_pos: bool = True
    use_mask: bool = True
    hetero: bool = True
    epochs: int = 750
    batch_size: int = 256
    lr: float = 1e-3
    eta_min: float = 1e-5
    seed: int = 42


def build_model(cfg: TRConfig) -> TrackTransformer:
    return TrackTransformer(cfg.d_model, cfg.n_layers, cfg.nhead, cfg.ff_mult,
                            cfg.pooling, cfg.use_pos, cfg.use_mask,
                            hetero=cfg.hetero)


def train_transformer(bundle: TRBundle, cfg: TRConfig, device, log_every=250):
    set_seed(cfg.seed)
    model = build_model(cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs,
                                                       eta_min=cfg.eta_min)
    x_train = bundle.x_train.to(device)
    m_train = bundle.m_train.to(device)
    y_train = bundle.y_train.to(device)
    x_val = bundle.x_val.to(device)
    m_val = bundle.m_val.to(device)
    y_val = bundle.y_val.to(device)
    n_train = x_train.shape[0]

    def compute_loss(xb, mb, yb):
        if cfg.hetero:
            mu, logvar = model(xb, mb)
            return hetero_gaussian_nll_with_phi(yb, mu, logvar), mu
        pred = model(xb, mb)
        return wrapped_mse_with_phi(yb, pred), pred

    best_val, best_epoch, best_state, history = math.inf, 0, None, []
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
        train_loss = tot / n_train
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

        history.append({"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss})
        if val_loss < best_val:
            best_val, best_epoch = val_loss, epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if log_every and (epoch + 1) % log_every == 0:
            print(f"  [{cfg.name}] ep {epoch+1}/{cfg.epochs} train {train_loss:.5f} val {val_loss:.5f}", flush=True)

    return model, best_state, {"best_val_loss": best_val, "best_epoch": best_epoch, "history": history}


# ---------------------------------------------------------------------------
# Prediction / evaluation
# ---------------------------------------------------------------------------

def predict_split(model, bundle: TRBundle, device, split="val", batch_size=8192):
    """Returns (pred_phys, sigma_phys, mu_scaled, logvar_scaled) on a split.

    pred_phys: fastfit + predicted residual, phi recovered (canonical frame).
    """
    model.eval()
    x = bundle.x_train if split == "train" else bundle.x_val
    m = bundle.m_train if split == "train" else bundle.m_val
    fast = bundle.fast_train if split == "train" else bundle.fast_val
    rot = bundle.rot_train if split == "train" else bundle.rot_val
    mus, sigmas = [], []
    with torch.no_grad():
        for s in range(0, x.shape[0], batch_size):
            xb = x[s:s + batch_size].to(device)
            mb = m[s:s + batch_size].to(device)
            out = model(xb, mb)
            if isinstance(out, tuple):
                mu, logvar = out
                sig = torch.exp(0.5 * logvar)
            else:
                mu, logvar = out, torch.zeros_like(out)
                sig = logvar
            mus.append(mu.cpu())
            sigmas.append(sig.cpu())
    mu = torch.cat(mus)
    sigma = torch.cat(sigmas)
    logvar = 2 * torch.log(sigma.clamp(min=1e-12))
    y_mean_t = torch.tensor(bundle.y_mean, dtype=torch.float32)
    y_std_t = torch.tensor(bundle.y_std, dtype=torch.float32)
    resid_phys = mu * y_std_t + y_mean_t
    sigma_phys = sigma * y_std_t
    pred_phys = fast + resid_phys
    pred_phys[:, PHI_INDEX] = wrap_angle_torch(pred_phys[:, PHI_INDEX])
    pred_phys[:, PHI_INDEX] = wrap_angle_torch(pred_phys[:, PHI_INDEX] + rot)
    return pred_phys, sigma_phys, mu, logvar


def evaluate_run(model, bundle: TRBundle, device):
    """Metrics dict matching runs_full conventions + med/p99 + sigma quality."""
    from scipy import stats as sps

    pred, sigma, _, _ = predict_split(model, bundle, device, "val")
    truth = bundle.truth_phys_val
    diff = (pred - truth).numpy()
    diff[:, PHI_INDEX] = wrap_angle_np(diff[:, PHI_INDEX])

    d0_err_um = diff[:, 3] * 1e4
    out = {
        "d0_rmse_um": float(np.sqrt(np.mean(d0_err_um ** 2))),
        "d0_sd_um": float(np.std(d0_err_um, ddof=1)),
        "d0_mae_um": float(np.mean(np.abs(d0_err_um))),
        "d0_med_um": float(np.median(np.abs(d0_err_um))),
        "d0_p99_um": float(np.quantile(np.abs(d0_err_um), 0.99)),
        "d0_r": float(np.corrcoef(pred[:, 3].numpy(), truth[:, 3].numpy())[0, 1]),
    }
    # all targets (natural units, as in evaluate_all_targets)
    names = ["pca_c", "pca_eta", "pca_phi", "pca_dxy", "pca_dz"]
    for i, nm in enumerate(names):
        out[f"{nm}_mae"] = float(np.mean(np.abs(diff[:, i])))
        out[f"{nm}_rmse"] = float(np.sqrt(np.mean(diff[:, i] ** 2)))
        out[f"{nm}_med"] = float(np.median(np.abs(diff[:, i])))
        out[f"{nm}_p99"] = float(np.quantile(np.abs(diff[:, i]), 0.99))
    # per-band d0 table
    bands = {"overall": (0.0, 4.0), "barrel": (0.0, 0.9),
             "transition": (0.9, 2.2), "endcap": (2.2, 2.8)}
    ae = bundle.abs_eta_val
    bt = []
    for b, (lo, hi) in bands.items():
        msk = (ae >= lo) & (ae < hi)
        if msk.sum() == 0:
            continue
        e = d0_err_um[msk]
        row = {"band": b, "n": int(msk.sum()),
               "pca_dxy_rmse": float(np.sqrt(np.mean(e ** 2))) / 1e4,
               "pca_dxy_mae": float(np.mean(np.abs(e))) / 1e4,
               "d0_med_um": float(np.median(np.abs(e))),
               "d0_p99_um": float(np.quantile(np.abs(e), 0.99))}
        bt.append(row)
    out["band_table"] = bt
    # sigma quality (d0): spearman + the part-2 style gate
    sig_d0 = sigma[:, 3].numpy() * 1e4
    if np.std(sig_d0) > 0:
        out["sigma_d0_spearman"] = float(sps.spearmanr(sig_d0, np.abs(d0_err_um)).statistic)
        flag = sig_d0 > 25.0
        out["gate25_flag_pct"] = float(100 * flag.mean())
        out["gate25_kept_rmse_um"] = float(np.sqrt(np.mean(d0_err_um[~flag] ** 2)))
        out["gate25_kept_med_um"] = float(np.median(np.abs(d0_err_um[~flag])))
        out["gate25_flagged_med_um"] = float(np.median(np.abs(d0_err_um[flag]))) if flag.any() else None
    else:
        out["sigma_d0_spearman"] = None
    return out
