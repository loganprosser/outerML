"""Where do the nll_direct z0 tails come from, and does a sigma gate (fall back to FastFit z0) fix them?"""
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train import COLS, HeteroTrackNet, load  # noqa: E402

arrays, _, val_pool, bundle = load("direct")
truth = arrays["y_truth_raw"][val_pool][:, COLS] * 1e4
ff_z0 = arrays["fast_fit_raw"][val_pool][:, 4] * 1e4
n_hits = arrays["n_hits"][val_pool]
abs_eta = arrays["abs_eta"][val_pool]
ff_err = ff_z0 - truth[:, 1]


def stats(e):
    a = np.abs(e)
    return f"RMSE {np.sqrt(np.mean(e**2)):6.0f}  med {np.median(a):6.1f}  p99 {np.percentile(a, 99):6.0f}  >2mm {(a > 2000).sum():4d}"


print(f"FastFit z0           {stats(ff_err)}")
for seed in (42, 1337, 2024):
    model = HeteroTrackNet(35, [64, 64], output_dim=2)
    model.load_state_dict(torch.load(HERE / f"results/nll_direct_64x64_seed{seed}.pt"))
    with torch.no_grad():
        mu, logvar = model.eval()(bundle.x_val)
    y_mean, y_std = torch.tensor(bundle.y_mean), torch.tensor(bundle.y_std)
    pred = ((bundle.fast_val + mu * y_std + y_mean).numpy()) * 1e4
    sig_z0 = (torch.exp(0.5 * logvar[:, 1]) * y_std[1]).numpy() * 1e4
    nn_err = pred[:, 1] - truth[:, 1]
    print(f"\nseed {seed} NN z0       {stats(nn_err)}")
    big = np.abs(nn_err) > 2000
    print(f"  tracks >2mm: FastFit also >2mm on {np.mean(np.abs(ff_err[big]) > 2000):.0%}; "
          f"n_hits {np.bincount(n_hits[big], minlength=7)[3:].tolist()} (3..6 hits); "
          f"|eta| median {np.median(abs_eta[big]):.2f}")
    print(f"  all tracks n_hits share {np.round(np.bincount(n_hits, minlength=7)[3:] / len(n_hits), 3).tolist()}")
    print(f"  spearman(sigma_z0, |err|) = {np.corrcoef(np.argsort(np.argsort(sig_z0)), np.argsort(np.argsort(np.abs(nn_err))))[0, 1]:.2f}")
    for pct in (1, 2, 5, 10):
        thr = np.percentile(sig_z0, 100 - pct)
        z = np.where(sig_z0 > thr, ff_z0, pred[:, 1])
        print(f"  gate top {pct:2d}% sigma -> FastFit (thr {thr:6.0f} um): {stats(z - truth[:, 1])}")
