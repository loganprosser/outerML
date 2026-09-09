"""Small torch MLP across the same radius-cutoff sweep, same feature/split
contract as ml_sweep.py, so it's directly comparable. One more "try
everything" method — kept deliberately basic (fixed architecture/epochs,
plain MSE), not a tuned model.
"""
import os

import numpy as np
import pandas as pd
import torch
from torch import nn

import common

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
SEED = 42
EPOCHS = 80
BATCH_SIZE = 256


def sanitize(X):
    X = X.copy()
    for slot in range(X.shape[1] // 5):
        base = slot * 5
        mask = X[:, base + 4] < 0.5
        X[mask, base : base + 4] = 0.0
    return X


class SimpleMLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden=(128, 128, 64)):
        super().__init__()
        layers = []
        prev = in_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        layers.append(nn.Linear(prev, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def train_one_cutoff(X_train, y_train, X_val, y_val, device):
    x_mean, x_std = X_train.mean(0), X_train.std(0) + 1e-8
    y_mean, y_std = y_train.mean(0), y_train.std(0) + 1e-8

    Xtr = torch.tensor((X_train - x_mean) / x_std, dtype=torch.float32, device=device)
    Ytr = torch.tensor((y_train - y_mean) / y_std, dtype=torch.float32, device=device)
    Xva = torch.tensor((X_val - x_mean) / x_std, dtype=torch.float32, device=device)

    model = SimpleMLP(X_train.shape[1], y_train.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    n = Xtr.shape[0]

    for epoch in range(EPOCHS):
        perm = torch.randperm(n, device=device)
        for start in range(0, n, BATCH_SIZE):
            idx = perm[start : start + BATCH_SIZE]
            opt.zero_grad()
            pred = model(Xtr[idx])
            loss = nn.functional.mse_loss(pred, Ytr[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()

    model.eval()
    with torch.no_grad():
        pred_norm = model(Xva).cpu().numpy()
    return pred_norm * y_std.reshape(1, -1) + y_mean.reshape(1, -1)


def main():
    torch.manual_seed(SEED)
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    clean = common.load_clean_hits()
    cutoffs = common.load_cutoffs()
    tracks = common.build_track_table(clean)
    train_idx, val_idx = common.get_or_make_split(len(tracks))

    rows = []
    predictions = {}
    y_true_saved = None
    for cutoff in cutoffs:
        X, y, n_hits = common.make_feature_matrix(tracks, cutoff)
        X = sanitize(X)
        y_pred = train_one_cutoff(X[train_idx], y[train_idx], X[val_idx], y[val_idx], device)
        predictions[f"cutoff_{cutoff:.4f}"] = y_pred
        y_true_saved = y[val_idx]
        metrics = common.resolution_metrics(y[val_idx], y_pred)
        rows.append(
            {
                "method": "mlp_128_128_64",
                "cutoff_cm": cutoff,
                "n_val_tracks": len(val_idx),
                "mean_n_hits_used": float(n_hits[val_idx].mean()),
                **{f"{name}_{stat}": metrics[name][stat] for name in metrics for stat in metrics[name]},
            }
        )
        print(
            f"mlp cutoff={cutoff:7.2f}cm  "
            f"dxy_median_abs={metrics['pca_dxy']['median_abs']:.5f}  "
            f"dxy_rms={metrics['pca_dxy']['rms']:.5f}"
        )

    df = pd.DataFrame(rows)
    out_path = os.path.join(OUT_DIR, "mlp_sweep_results.csv")
    df.to_csv(out_path, index=False)
    print(f"\nWrote {out_path}")

    pred_path = os.path.join(OUT_DIR, "mlp_sweep_predictions.npz")
    np.savez(pred_path, y_true=y_true_saved, cutoffs=np.array(cutoffs), **predictions)
    print(f"Wrote {pred_path}")


if __name__ == "__main__":
    main()
