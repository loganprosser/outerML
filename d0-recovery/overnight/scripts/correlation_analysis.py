"""Per-track correlation between predicted and true pca_dxy, vs cutoff.

Resolution-vs-null (the earlier framing) is confounded on this sample: true
dxy has almost no population variance, so "beat the mean" is a bar nothing
clears regardless of real signal. Correlation between predicted and true
dxy doesn't have that problem — it only asks "does the fit track the right
track's value," independent of how narrow the population is.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE, "results")
PLOTS_DIR = os.path.join(BASE, "plots")
DXY_IDX = 3  # target_cols = [pca_c, pca_eta, pca_phi, pca_dxy, pca_dz]


def correlation_row(method, cutoff, y_true_dxy, y_pred_dxy):
    finite = np.isfinite(y_pred_dxy)
    n = int(finite.sum())
    if n < 3:
        return {"method": method, "cutoff_cm": cutoff, "n_valid": n, "pearson_r": np.nan, "spearman_r": np.nan}
    pearson_r, _ = stats.pearsonr(y_true_dxy[finite], y_pred_dxy[finite])
    spearman_r, _ = stats.spearmanr(y_true_dxy[finite], y_pred_dxy[finite])
    return {"method": method, "cutoff_cm": cutoff, "n_valid": n, "pearson_r": pearson_r, "spearman_r": spearman_r}


def main():
    os.makedirs(PLOTS_DIR, exist_ok=True)
    rows = []

    circle = np.load(os.path.join(RESULTS_DIR, "baseline_circle_fit_predictions.npz"))
    cutoffs = circle["cutoffs"]
    y_true_circle = circle["y_true"][:, DXY_IDX]
    for cutoff in cutoffs:
        y_pred = circle[f"cutoff_{cutoff:.4f}"][:, DXY_IDX]
        rows.append(correlation_row("circle_fit", cutoff, y_true_circle, y_pred))

    ml = np.load(os.path.join(RESULTS_DIR, "ml_sweep_predictions.npz"))
    y_true_ml = ml["y_true"][:, DXY_IDX]
    method_names = sorted({k.split("__cutoff_")[0] for k in ml.files if "__cutoff_" in k})
    for method in method_names:
        for cutoff in cutoffs:
            key = f"{method}__cutoff_{cutoff:.4f}"
            if key not in ml.files:
                continue
            y_pred = ml[key][:, DXY_IDX]
            rows.append(correlation_row(method, cutoff, y_true_ml, y_pred))

    mlp = np.load(os.path.join(RESULTS_DIR, "mlp_sweep_predictions.npz"))
    y_true_mlp = mlp["y_true"][:, DXY_IDX]
    for cutoff in cutoffs:
        key = f"cutoff_{cutoff:.4f}"
        if key not in mlp.files:
            continue
        y_pred = mlp[key][:, DXY_IDX]
        rows.append(correlation_row("mlp_128_128_64", cutoff, y_true_mlp, y_pred))

    df = pd.DataFrame(rows)
    out_path = os.path.join(RESULTS_DIR, "dxy_correlation_vs_cutoff.csv")
    df.to_csv(out_path, index=False)
    print(df.pivot(index="cutoff_cm", columns="method", values="pearson_r").round(3).to_string())
    print(f"\nWrote {out_path}")

    fig, ax = plt.subplots(figsize=(8, 5))
    for method, group in df.groupby("method"):
        g = group.sort_values("cutoff_cm")
        ax.plot(g["cutoff_cm"], g["pearson_r"], marker="o", label=method)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xlabel("radius cutoff (cm) — hits below this radius excluded")
    ax.set_ylabel("Pearson r(predicted dxy, true dxy)")
    ax.set_title("Per-track dxy correlation vs radius cutoff")
    ax.axvline(19.5, color="gray", linestyle="--", linewidth=1)
    ax.legend(fontsize=8)
    fig.tight_layout()
    corr_plot_path = os.path.join(PLOTS_DIR, "dxy_correlation_vs_cutoff.png")
    fig.savefig(corr_plot_path, dpi=150)
    print(f"Wrote {corr_plot_path}")

    # scatter panels for the circle fit at representative cutoffs
    show_cutoffs = [c for c in cutoffs if round(c, 2) in {0.0, 19.5, 44.39, 60.34, 77.35, 97.15}]
    fig2, axes = plt.subplots(2, 3, figsize=(13, 8))
    for ax, cutoff in zip(axes.flat, show_cutoffs):
        y_pred = circle[f"cutoff_{cutoff:.4f}"][:, DXY_IDX]
        finite = np.isfinite(y_pred)
        ax.scatter(y_true_circle[finite] * 1e4, y_pred[finite] * 1e4, s=4, alpha=0.25)
        lims = [-40, 40]
        ax.plot(lims, lims, color="crimson", linewidth=1)
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        r = df[(df.method == "circle_fit") & (np.isclose(df.cutoff_cm, cutoff))]["pearson_r"].iloc[0]
        ax.set_title(f"cutoff={cutoff:.1f}cm, r={r:.3f}, n={int(finite.sum())}", fontsize=9)
        ax.set_xlabel("true dxy (um)", fontsize=8)
        ax.set_ylabel("fitted dxy (um)", fontsize=8)
    fig2.suptitle("Circle fit: predicted vs true dxy (should collapse to the diagonal if recoverable)")
    fig2.tight_layout()
    scatter_path = os.path.join(PLOTS_DIR, "dxy_scatter_by_cutoff.png")
    fig2.savefig(scatter_path, dpi=150)
    print(f"Wrote {scatter_path}")


if __name__ == "__main__":
    main()
