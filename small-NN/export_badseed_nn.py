"""Retrain global 256x128 at bad seeds and export their predictions for the
XGBoost hybrid study (does hybrid A rescue a bad-seed NN?).

Run with the torch venv. Writes xgb_study/data_nn_seed{1337,2024}.npz with
nn_pred_rot / nn_sigma / nn_resid on the shared split (same layout as data.npz).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from pipeline import (HeteroTrackNet, PHI_INDEX, TrainConfig, train_model,
                      wrap_angle_np, wrap_angle_torch)
from pipeline_full import bundle_from_arrays, prepare_full_arrays

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "xgb_study"
SEEDS = (1337, 2024)


def resid_phys(model, x_t, y_mean, y_std, device, batch_size=4096):
    model.eval()
    mus = []
    with torch.no_grad():
        for start in range(0, x_t.shape[0], batch_size):
            mu, _ = model(x_t[start:start + batch_size].to(device))
            mus.append(mu.cpu())
    mu = torch.cat(mus)
    return mu * torch.tensor(y_std) + torch.tensor(y_mean)


def main():
    arrays = prepare_full_arrays(Path("data/filtered_particles_noEta.csv"),
                                 cache_path=Path("data/fastfit_cache_noeta.npz"))
    n = arrays["n_used"]
    perm = np.random.default_rng(42).permutation(n)
    val_pool = np.sort(perm[:int(n * 0.2)])
    train_pool = np.sort(perm[int(n * 0.2):])
    bundle = bundle_from_arrays(arrays, train_pool, val_pool)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    for seed in SEEDS:
        out_path = OUT_DIR / f"data_nn_seed{seed}.npz"
        if out_path.exists():
            print(f"[skip] seed {seed}")
            continue
        cfg = TrainConfig(hidden_layers=[256, 128], loss_type="hetero", seed=seed)
        model, _, _ = train_model(bundle, cfg, device, log_every=500)
        model.load_state_dict({k: v.detach().cpu().clone()
                               for k, v in model.state_dict().items()})
        model.to(device)

        y_mean, y_std = bundle.y_mean, bundle.y_std
        rres_tr = resid_phys(model, bundle.x_train, y_mean, y_std, device).numpy()
        rres_va = resid_phys(model, bundle.x_val, y_mean, y_std, device).numpy()

        # sigma in physical units (both splits)
        def sigma_phys(x_t):
            model.eval()
            sig = []
            with torch.no_grad():
                for start in range(0, x_t.shape[0], 4096):
                    _, logvar = model(x_t[start:start + 4096].to(device))
                    sig.append(torch.exp(0.5 * logvar).cpu())
            return torch.cat(sig) * torch.tensor(y_std)

        sig_tr = sigma_phys(bundle.x_train).numpy()
        sig_va = sigma_phys(bundle.x_val).numpy()

        # raw-frame prediction phi (for reference): fast + resid, un-rotate
        pred_va = bundle.fast_val.numpy() + rres_va
        pred_va[:, PHI_INDEX] = wrap_angle_np(
            wrap_angle_torch(torch.tensor(pred_va[:, PHI_INDEX])).numpy()
            + bundle.rot_val.numpy())
        pred_tr = bundle.fast_train.numpy() + rres_tr
        pred_tr[:, PHI_INDEX] = wrap_angle_np(
            wrap_angle_torch(torch.tensor(pred_tr[:, PHI_INDEX])).numpy()
            + bundle.rot_train.numpy())

        nn_pred_rot = np.zeros((n, 5), dtype=np.float32)
        nn_sigma = np.zeros((n, 5), dtype=np.float32)
        nn_resid = np.zeros((n, 5), dtype=np.float32)
        nn_pred = np.zeros((n, 5), dtype=np.float32)
        for idx, rres, sig, pred in ((train_pool, rres_tr, sig_tr, pred_tr),
                                     (val_pool, rres_va, sig_va, pred_va)):
            nn_resid[idx] = rres
            nn_sigma[idx] = np.minimum(sig, 1e6)
            nn_pred[idx] = pred
            nn_pred_rot[idx] = pred
            rot = arrays["rotation_angles"][idx]
            nn_pred_rot[idx, PHI_INDEX] = wrap_angle_np(pred[:, PHI_INDEX] - rot)

        np.savez_compressed(out_path,
                            nn_pred=nn_pred, nn_pred_rot=nn_pred_rot,
                            nn_sigma=nn_sigma, nn_resid=nn_resid)
        print(f"[done] seed {seed} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
