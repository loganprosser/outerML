"""Export prepared full-set arrays + global-NN predictions for the XGBoost study.

Run with the TORCH venv (../../SimToRecoDL/venv/bin/python). The XGBoost study
itself runs under the codex venv (no torch there).

Exports to xgb_study/data.npz:
  x              [N,35] raw (unstandardized) features: rotated hits + fastfit
  residual       [N,5]  physical residual targets (truth - fastfit, phi wrapped)
  residual_raw   [N,5]  truth - fastfit in the RAW frame (phi unwrapped diff)
  fast_fit       [N,5]  rotated-frame fastfit
  y_truth_raw    [N,5]  unrotated truth (for per-band metrics)
  fast_fit_raw   [N,5]  unrotated fastfit
  rotation_angles[N]
  nn_pred        [N,5]  global 256x128 NN full predictions (rotated frame)
  nn_sigma       [N,5]  NN predicted stds (physical, rotated frame)
  nn_resid       [N,5]  NN predicted residual in the ROTATED frame (pred - fastfit, phi wrapped)
  train_idx, val_idx   shared split (rng(42), 20% val) — same as the NN study
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from pipeline import (HeteroTrackNet, PHI_INDEX, predict_physical,
                      reconstruct_truth_phys, wrap_angle_np, wrap_angle_torch)
from pipeline_full import bundle_from_arrays, prepare_full_arrays

HERE = Path(__file__).resolve().parent
OUT = HERE / "xgb_study" / "data.npz"


def predict_train(model, bundle, device, batch_size: int = 4096):
    """predict_physical, but on the TRAIN split (for hybrid training data)."""
    model.eval()
    preds, sigmas = [], []
    with torch.no_grad():
        for start in range(0, bundle.x_train.shape[0], batch_size):
            xb = bundle.x_train[start:start + batch_size].to(device)
            mu, logvar = model(xb)
            preds.append(mu.cpu())
            sigmas.append(torch.exp(0.5 * logvar).cpu())
    mu = torch.cat(preds)
    sigma = torch.cat(sigmas)
    y_mean_t = torch.tensor(bundle.y_mean, dtype=torch.float32)
    y_std_t = torch.tensor(bundle.y_std, dtype=torch.float32)
    resid_phys = mu * y_std_t + y_mean_t
    sigma_phys = sigma * y_std_t
    pred_phys = bundle.fast_train + resid_phys
    pred_phys[:, PHI_INDEX] = wrap_angle_torch(pred_phys[:, PHI_INDEX])
    pred_phys[:, PHI_INDEX] = wrap_angle_torch(pred_phys[:, PHI_INDEX] + bundle.rot_train)
    return pred_phys, sigma_phys


def main():
    arrays = prepare_full_arrays(Path("data/filtered_particles_noEta.csv"),
                                 cache_path=Path("data/fastfit_cache_noeta.npz"))
    n = arrays["n_used"]
    perm = np.random.default_rng(42).permutation(n)
    val_pool = np.sort(perm[:int(n * 0.2)])
    train_pool = np.sort(perm[int(n * 0.2):])

    bundle = bundle_from_arrays(arrays, train_pool, val_pool)
    truth_val = reconstruct_truth_phys(bundle).numpy()

    ckpt = torch.load(Path("runs_full/global_hetero_256x128/final.pt"),
                      map_location="cpu")
    model = HeteroTrackNet(35, ckpt["hidden_layers"])
    model.load_state_dict(ckpt["model_state_dict"])
    device = torch.device("cpu")
    model.to(device)

    pred_val, sigma_val = predict_physical(model, bundle, device)
    pred_train, sigma_train = predict_train(model, bundle, device)

    # NN predicted residual in the ROTATED frame = the model's own output
    # (mu * y_std + y_mean), phi wrapped — same target space the model was
    # trained in. (pred - fast_val mixes frames: predict_physical already
    # un-rotates phi.)
    def resid_phys_train(model, bundle, device, batch_size=4096):
        model.eval()
        mus = []
        with torch.no_grad():
            for start in range(0, bundle.x_train.shape[0], batch_size):
                xb = bundle.x_train[start:start + batch_size].to(device)
                mu, _ = model(xb)
                mus.append(mu.cpu())
        mu = torch.cat(mus)
        y_mean_t = torch.tensor(bundle.y_mean, dtype=torch.float32)
        y_std_t = torch.tensor(bundle.y_std, dtype=torch.float32)
        return mu * y_std_t + y_mean_t

    def resid_phys_val(model, bundle, device, batch_size=4096):
        model.eval()
        mus = []
        with torch.no_grad():
            for start in range(0, bundle.x_val.shape[0], batch_size):
                xb = bundle.x_val[start:start + batch_size].to(device)
                mu, _ = model(xb)
                mus.append(mu.cpu())
        mu = torch.cat(mus)
        y_mean_t = torch.tensor(bundle.y_mean, dtype=torch.float32)
        y_std_t = torch.tensor(bundle.y_std, dtype=torch.float32)
        return mu * y_std_t + y_mean_t

    nn_resid_train = resid_phys_train(model, bundle, device).numpy()
    nn_resid_val = resid_phys_val(model, bundle, device).numpy()

    nn_pred = np.zeros((n, 5), dtype=np.float32)          # raw frame (phi un-rotated)
    nn_pred_rot = np.zeros((n, 5), dtype=np.float32)      # rotated-frame phi (feature-safe)
    nn_sigma = np.zeros((n, 5), dtype=np.float32)
    nn_resid = np.zeros((n, 5), dtype=np.float32)
    for pred, sigma, rres, idx in ((pred_train, sigma_train, nn_resid_train, train_pool),
                                   (pred_val, sigma_val, nn_resid_val, val_pool)):
        nn_pred[idx] = pred.numpy()
        # the logvar head can overflow (exp(10) * y_std); clamp to a sane
        # large uncertainty so values stay representable for XGBoost
        nn_sigma[idx] = np.minimum(sigma.numpy(), 1e6)
        nn_resid[idx] = rres
        rot = arrays["rotation_angles"][idx]
        nn_pred_rot[idx] = pred.numpy()
        nn_pred_rot[idx, PHI_INDEX] = wrap_angle_np(pred.numpy()[:, PHI_INDEX] - rot)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT,
        x=arrays["x_full"].astype(np.float32),
        residual=arrays["residual"].astype(np.float32),
        y_truth_raw=arrays["y_truth_raw"].astype(np.float32),
        fast_fit_raw=arrays["fast_fit_raw"].astype(np.float32),
        rotation_angles=arrays["rotation_angles"].astype(np.float32),
        n_hits=arrays["n_hits"],
        abs_eta=arrays["abs_eta"].astype(np.float32),
        pt_gev=arrays["pt_gev"].astype(np.float32),
        nn_pred=nn_pred, nn_pred_rot=nn_pred_rot, nn_sigma=nn_sigma,
        nn_resid=nn_resid,
        train_idx=train_pool, val_idx=val_pool,
    )
    print(f"exported {n:,} tracks -> {OUT}")


if __name__ == "__main__":
    main()
