"""Quantization study on selected trained models.

Engine-free INT8 emulation (macOS torch has no quantized kernels):
  - INT8 static PTQ: per-output-channel symmetric INT8 weights, per-tensor
    asymmetric UINT8 activations calibrated on training data. Numerically
    identical to real INT8 inference (round + clamp + rescale in fp32).
  - INT8 QAT: the same fake-quant ops in the forward pass with a
    straight-through estimator, fine-tuned from the FP32 weights.
  - FP16: plain .half() evaluation.

Accuracy only — FPGA resource/latency implications come from parameter /
MAC / byte counts, which are exact regardless of the emulation.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from pipeline import (
    D0_INDEX, HomoTrackNet, HeteroTrackNet, count_macs, count_params,
    evaluate_all_targets, evaluate_d0, hetero_gaussian_nll_with_phi,
    load_data, predict_physical, reconstruct_truth_phys, wrapped_mse_with_phi,
)

HERE = Path(__file__).resolve().parent
RUNS_DIR = HERE / "runs"
OUT_DIR = HERE / "quantize"

SELECTED = [
    ("hetero", [8]),
    ("hetero", [32, 32]),
    ("hetero", [64, 64]),
    ("hetero", [128, 128]),
    ("hetero", [256, 128]),
    ("hetero", [512, 512, 256]),
    ("homo", [8]),
    ("homo", [32, 32]),
    ("homo", [64, 64]),
    ("homo", [128, 128]),
    ("homo", [512, 512, 256]),
]


# ---------------------------------------------------------------------------
# Fake-quant primitives
# ---------------------------------------------------------------------------

def fake_quant_weight_perchannel(w: torch.Tensor, qint8=True):
    """Symmetric per-output-channel (per-row for Linear) INT8 fake quant."""
    amax = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
    scale = amax / 127.0
    q = torch.clamp(torch.round(w / scale), -127, 127)
    return q * scale


def fake_quant_act_per_tensor(a: torch.Tensor):
    """Asymmetric per-tensor UINT8 fake quant using tensor min/max."""
    amin = a.min().item()
    amax = a.max().item()
    amax = max(amax, amin + 1e-8)
    scale = (amax - amin) / 255.0
    zp = round(-amin / scale)
    zp = min(255, max(0, zp))
    q = torch.clamp(torch.round(a / scale) + zp, 0, 255)
    return (q - zp) * scale, scale, zp


class FQLinear(nn.Module):
    """Linear with INT8 fake-quantized weight and input activation.

    act_range: (min, max) from calibration; if None, uses per-batch dynamic
    range (dynamic PTQ emulation). bias stays fp32 (standard INT8 practice).
    """

    def __init__(self, linear: nn.Linear, act_range=None):
        super().__init__()
        self.linear = linear
        self.register_buffer("act_min", torch.tensor(act_range[0] if act_range else 0.0))
        self.register_buffer("act_max", torch.tensor(act_range[1] if act_range else 1.0))
        self.fake_quant_weight = True

    def set_act_range(self, amin, amax):
        self.act_min.fill_(amin)
        self.act_max.fill_(amax)

    def forward(self, x):
        w = self.linear.weight
        if self.fake_quant_weight:
            wq = fake_quant_weight_perchannel(w)
            if self.training:
                # straight-through estimator: identity gradient, quantized value
                w = w + (wq - w).detach()
            else:
                w = wq
        # static activation fake-quant with calibrated range
        amin = self.act_min.item()
        amax = max(self.act_max.item(), amin + 1e-8)
        scale = (amax - amin) / 255.0
        zp = min(255, max(0, round(-amin / scale)))
        q = torch.clamp(torch.round(x / scale) + zp, 0, 255)
        xq = (q - zp) * scale
        if self.training:
            # straight-through estimator for QAT
            xq = x + (xq - x).detach()
        return torch.nn.functional.linear(xq, w, self.linear.bias)


def fake_quant_dynamic(x: torch.Tensor):
    """Dynamic per-tensor UINT8 fake quant of the current tensor."""
    amin = x.min().item()
    amax = x.max().item()
    amax = max(amax, amin + 1e-8)
    scale = (amax - amin) / 255.0
    zp = min(255, max(0, round(-amin / scale)))
    q = torch.clamp(torch.round(x / scale) + zp, 0, 255)
    return (q - zp) * scale


def wrap_fake_quant(model: nn.Module, act_ranges=None):
    """Replace every nn.Linear with an FQLinear. act_ranges keyed by module name."""
    act_ranges = act_ranges or {}
    model = copy.deepcopy(model)

    def _wrap(mod, prefix=""):
        for name, child in mod.named_children():
            full = f"{prefix}{name}"
            if isinstance(child, nn.Linear):
                setattr(mod, name, FQLinear(child, act_ranges.get(full)))
            else:
                _wrap(child, prefix=f"{full}.")

    _wrap(model)
    return model


def calibrate_act_ranges(model_fp: nn.Module, data, batch_size: int = 4096):
    """Record per-Linear input activation min/max over the training split."""
    hooks = []
    ranges = {}

    def make_hook(name):
        def hook(mod, inp, out):
            a = inp[0].detach()
            lo, hi = ranges.get(name, (float("inf"), float("-inf")))
            ranges[name] = (min(lo, a.min().item()), max(hi, a.max().item()))
        return hook

    for name, mod in model_fp.named_modules():
        if isinstance(mod, nn.Linear):
            hooks.append(mod.register_forward_hook(make_hook(name)))
    with torch.no_grad():
        for start in range(0, data.x_train.shape[0], batch_size):
            model_fp(data.x_train[start:start + batch_size])
    for h in hooks:
        h.remove()
    return ranges


# ---------------------------------------------------------------------------
# Eval helpers
# ---------------------------------------------------------------------------

def build_model(loss_type, hidden_layers, input_dim=35):
    if loss_type == "hetero":
        return HeteroTrackNet(input_dim, hidden_layers)
    return HomoTrackNet(input_dim, hidden_layers)


def load_final(loss_type, hidden_layers):
    name = f"{loss_type}_{'x'.join(str(h) for h in hidden_layers)}"
    ck = torch.load(RUNS_DIR / name / "final.pt", map_location="cpu", weights_only=False)
    model = build_model(loss_type, hidden_layers)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    return model


def eval_model(model, data, truth):
    pred, sigma = predict_physical(model, data, "cpu")
    m = evaluate_d0(pred, truth)
    m.update(evaluate_all_targets(pred, truth))
    return m


def predict_half(model_half, data, batch_size: int = 4096):
    """predict_physical for a .half() model (inputs cast, output float)."""
    model_half.eval()
    y_mean_t = torch.tensor(data.y_mean, dtype=torch.float32)
    y_std_t = torch.tensor(data.y_std, dtype=torch.float32)
    preds = []
    with torch.no_grad():
        for start in range(0, data.x_val.shape[0], batch_size):
            xb = data.x_val[start:start + batch_size].half()
            out = model_half(xb)
            mu = out[0] if isinstance(out, tuple) else out
            preds.append(mu.float().cpu())
    mu = torch.cat(preds)
    resid_phys = mu * y_std_t + y_mean_t
    pred_phys = data.fast_val + resid_phys
    pred_phys[:, 2] = torch.atan2(torch.sin(pred_phys[:, 2]), torch.cos(pred_phys[:, 2]))
    pred_phys[:, 2] = torch.atan2(torch.sin(pred_phys[:, 2] + data.rot_val), torch.cos(pred_phys[:, 2] + data.rot_val))
    return pred_phys


def qat_finetune(model_fp, data, loss_type, epochs=150, lr=5e-4, seed=42):
    """INT8 QAT: fake-quant forward with STE, fine-tune from FP32 weights."""
    torch.manual_seed(seed)
    ranges = calibrate_act_ranges(copy.deepcopy(model_fp), data)
    model = wrap_fake_quant(model_fp, ranges)
    model.train()
    x_train = data.x_train
    y_train = data.y_train
    n = x_train.shape[0]
    gen = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    for epoch in range(epochs):
        perm = torch.randperm(n, generator=gen)
        for start in range(0, n, 256):
            idx = perm[start:start + 256]
            xb, yb = x_train[idx], y_train[idx]
            optimizer.zero_grad()
            out = model(xb)
            if loss_type == "hetero":
                mu, logvar = out
                loss = hetero_gaussian_nll_with_phi(yb, mu, logvar)
            else:
                loss = wrapped_mse_with_phi(yb, out)
            loss.backward()
            optimizer.step()
        scheduler.step()
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    data = load_data(HERE / "data/filtered_particles.csv", HERE / "data/fastfit_cache.npz")
    truth = reconstruct_truth_phys(data)
    OUT_DIR.mkdir(exist_ok=True)

    results = {}
    if (OUT_DIR / "results.json").exists():
        results = json.loads((OUT_DIR / "results.json").read_text())

    for loss_type, hidden in SELECTED:
        name = f"{loss_type}_{'x'.join(str(h) for h in hidden)}"
        if name in results:
            print(f"[skip] {name}", flush=True)
            continue
        model_fp = load_final(loss_type, hidden)
        n_params = count_params(model_fp)
        entry = {"n_params": n_params, "n_macs": count_macs(model_fp), "hidden_layers": hidden, "loss_type": loss_type}

        entry["fp32"] = eval_model(copy.deepcopy(model_fp), data, truth)

        # FP16
        m16 = copy.deepcopy(model_fp).half()
        pred = predict_half(m16, data)
        m = evaluate_d0(pred, truth)
        m.update(evaluate_all_targets(pred, truth))
        entry["fp16"] = m

        # INT8 static PTQ
        ranges = calibrate_act_ranges(copy.deepcopy(model_fp), data)
        qm = wrap_fake_quant(model_fp, ranges)
        qm.eval()
        entry["int8_ptq"] = eval_model(qm, data, truth)

        # INT8 QAT fine-tune (150 epochs)
        qat = qat_finetune(model_fp, data, loss_type)
        entry["int8_qat"] = eval_model(qat, data, truth)

        # Weight-only integer formats (activations stay FP16/FP32):
        # per-output-channel symmetric. INT8, INT12, INT16.
        for nbits in (8, 12, 16):
            mw = copy.deepcopy(model_fp).eval()
            for mod in mw.modules():
                if isinstance(mod, torch.nn.Linear):
                    w = mod.weight.data
                    amax = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
                    scale = amax / (2 ** (nbits - 1) - 1)
                    q = torch.clamp(torch.round(w / scale), -(2 ** (nbits - 1) - 1), 2 ** (nbits - 1) - 1)
                    mod.weight.data = q * scale
            entry[f"w_int{nbits}"] = eval_model(mw, data, truth)

        results[name] = entry
        (OUT_DIR / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        row = f"[done] {name}: params={n_params:,}"
        for tag in ("fp32", "fp16", "int8_ptq", "int8_qat", "w_int8", "w_int12", "w_int16"):
            mm = entry[tag]
            row += f" | {tag} SD={mm['d0_sd_um']:.2f} r={mm['d0_r']:.3f}"
        print(row, flush=True)

    print("quantization study complete", flush=True)


if __name__ == "__main__":
    main()
