"""Two-stage heteroscedastic transformer: frozen mean-only backbone + sigma head.

Motivation (part 1): NLL training trades mean accuracy for variance
calibration.  Design: train the backbone MEAN-ONLY (MSE), freeze it, then fit
a small sigma head on the frozen features with hetero NLL.  The mean is never
sacrificed; sigma learns |err| structure post-hoc.

Stage A (this script): train mean-only 64x4 (seed 42) if not already done by
run_tr_sweep.py; freeze; fit sigma head (2-layer MLP on pooled features) with
NLL for 100 epochs; evaluate full metrics incl. sigma quality.

Run: ../../SimToRecoDL/venv/bin/python run_two_stage.py
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline import hetero_gaussian_nll_with_phi, set_seed  # noqa: E402
from tr_common import (TRConfig, build_model, load_bundle,  # noqa: E402
                       predict_split, evaluate_run, tr_count_params)

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs_tr"


def get_mean_model(bundle, device, d_model=64, n_layers=4, seed=42):
    """Load the BEST mean-only backbone from the sweep (incl. recipe variants)."""
    best_name, best_rmse = None, float("inf")
    for mfile in RUNS.glob("*/metrics.json"):
        m = json.loads(mfile.read_text())
        c = m.get("config", {})
        if not c or c.get("hetero", True):
            continue
        if m["d0_rmse_um"] < best_rmse:
            best_name, best_rmse = m["name"], m["d0_rmse_um"]
    if best_name is None:
        raise SystemExit("no mean-only run found; run run_tr_sweep.py first")
    print(f"best mean-only backbone: {best_name} (d0rmse={best_rmse:.2f})", flush=True)
    meta = json.loads((RUNS / best_name / "metrics.json").read_text())
    cfg = TRConfig(**meta["config"])
    ckpt = torch.load(RUNS / best_name / "state.pt", map_location=device)
    model = build_model(cfg).to(device)
    model.load_state_dict(ckpt["final_state"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, best_name


def pooled_features(model, bundle, device, split="train", batch_size=8192):
    """Run the frozen backbone, return pooled CLS features + mu."""
    x = bundle.x_train if split == "train" else bundle.x_val
    m = bundle.m_train if split == "train" else bundle.m_val
    feats, mus = [], []
    with torch.no_grad():
        for s in range(0, x.shape[0], batch_size):
            xb = x[s:s + batch_size].to(device)
            mb = m[s:s + batch_size].to(device)
            # manual forward to grab pooled features
            B = xb.shape[0]
            hits = xb[:, :30].reshape(B, 6, 5)
            ff = xb[:, 30:35].unsqueeze(1)
            tokens = torch.cat([model.cls.expand(B, 1, -1),
                                model.ff_proj(ff),
                                model.hit_proj(hits)], dim=1)
            if model.use_pos:
                tokens = tokens + model.pos_emb
            pad = torch.cat([torch.zeros(B, 2, dtype=torch.bool, device=xb.device),
                             mb <= 0.5], dim=1)
            out = model.encoder(tokens, src_key_padding_mask=pad)
            feat = out[:, 0]
            feats.append(feat.cpu())
            mus.append(model.mu_head(feat).cpu())
    return torch.cat(feats), torch.cat(mus)


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"device: {device}", flush=True)
    bundle = load_bundle()

    run_dir = RUNS / "two_stage_d64L4_bestmean"
    if (run_dir / "metrics.json").exists():
        print("[skip] two-stage already done", flush=True)
        return
    # ensure the mean-only backbone exists first
    backbone, bb_name = get_mean_model(bundle, device)

    # ---- stage A (done): frozen mean-only backbone ----
    print("backbone frozen; extracting features", flush=True)
    f_tr, mu_tr = pooled_features(backbone, bundle, device, "train")
    f_va, mu_va = pooled_features(backbone, bundle, device, "val")

    print(f"backbone {bb_name} frozen", flush=True)

    # ---- stage B: sigma head on frozen features ----
    set_seed(42)
    d = f_tr.shape[1]
    head = nn.Sequential(nn.Linear(d, 64), nn.ReLU(),
                         nn.Linear(64, 64), nn.ReLU(),
                         nn.Linear(64, 5)).to(device)
    print(f"sigma head params: {sum(p.numel() for p in head.parameters()):,}", flush=True)

    # targets: the backbone's own errors on the TRAIN split (standardized frame)
    # sigma should predict the spread of y - mu (mu fixed by frozen backbone)
    y_tr = bundle.y_train
    y_va = bundle.y_val

    opt = torch.optim.Adam(head.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=100, eta_min=1e-5)
    f_tr_d = f_tr.to(device)
    mu_tr_d = mu_tr.to(device)
    y_tr_d = y_tr.to(device)
    f_va_d = f_va.to(device)
    mu_va_d = mu_va.to(device)
    y_va_d = y_va.to(device)
    n = f_tr_d.shape[0]
    gen = torch.Generator(device=device).manual_seed(42)
    bs = 4096
    t0 = time.time()
    best_val, best_state = math.inf, None
    for epoch in range(100):
        head.train()
        perm = torch.randperm(n, generator=gen, device=device)
        for s in range(0, n, bs):
            idx = perm[s:s + bs]
            logvar = head(f_tr_d[idx])
            # NLL of y around the FROZEN mu (mu from pooled mus)
            loss = hetero_gaussian_nll_with_phi(y_tr_d[idx], mu_tr_d[idx], logvar)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        head.eval()
        with torch.no_grad():
            lv = head(f_va_d)
            vloss = hetero_gaussian_nll_with_phi(y_va_d, mu_va_d, lv).item()
        if vloss < best_val:
            best_val = vloss
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
        if (epoch + 1) % 25 == 0:
            print(f"  [sigma-head] ep {epoch+1}/100 val NLL {vloss:.5f} (best {best_val:.5f})", flush=True)
    # the head diverges late (same late-NLL instability as the joint models);
    # evaluate with the BEST-state weights, not the final epoch
    head.load_state_dict(best_state)

    # ---- assemble a TwoStageModel and evaluate with the standard evaluator ----
    class TwoStageModel(nn.Module):
        def __init__(self, backbone, head):
            super().__init__()
            self.backbone = backbone
            self.head = head

        def forward(self, x, mask_raw):
            mu = self.backbone(x, mask_raw)
            # recompute pooled features for the head
            B = x.shape[0]
            hits = x[:, :30].reshape(B, 6, 5)
            ff = x[:, 30:35].unsqueeze(1)
            tokens = torch.cat([self.backbone.cls.expand(B, 1, -1),
                                self.backbone.ff_proj(ff),
                                self.backbone.hit_proj(hits)], dim=1)
            if self.backbone.use_pos:
                tokens = tokens + self.backbone.pos_emb
            pad = torch.cat([torch.zeros(B, 2, dtype=torch.bool, device=x.device),
                             mask_raw <= 0.5], dim=1)
            out = self.backbone.encoder(tokens, src_key_padding_mask=pad)
            logvar = self.head(out[:, 0])
            return mu, logvar

    model = TwoStageModel(backbone, head).to(device)
    metrics = evaluate_run(model, bundle, device)
    metrics["name"] = "two_stage_d64L4_bestmean"
    metrics["backbone_run"] = bb_name
    metrics["n_params"] = tr_count_params(backbone) + sum(p.numel() for p in head.parameters())
    metrics["backbone_params"] = tr_count_params(backbone)
    metrics["sigma_head_params"] = sum(p.numel() for p in head.parameters())
    metrics["train_seconds"] = time.time() - t0
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"backbone_state": backbone.state_dict(),
                "head_state": head.state_dict()}, run_dir / "state.pt")
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"[done] two-stage: d0rmse={metrics['d0_rmse_um']:.2f} "
          f"med={metrics['d0_med_um']:.2f} spearman={metrics['sigma_d0_spearman']}", flush=True)


if __name__ == "__main__":
    main()
