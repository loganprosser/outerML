"""Scatter panels for the BOOSTED model (not just the weak plain circle
fit) — this is the one that actually shows meaningful recoverability.
Also stamps the real outer-tracker radius extent explicitly everywhere,
since "cutoff in cm" alone doesn't make clear what detector region survives.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE, "results")
PLOTS_DIR = os.path.join(BASE, "plots")
DATA_DIR = os.path.join(BASE, "data")
DXY_IDX = 3

with open(os.path.join(DATA_DIR, "radius_cutoffs.json")) as f:
    LAYER_INFO = json.load(f)["layer_means_cm"]
INNER_LAYERS = sorted(r["r"] for r in LAYER_INFO if r["hit_type"] == 0)
OUTER_LAYERS = sorted(r["r"] for r in LAYER_INFO if r["hit_type"] == 4)
INNER_RANGE = (2.7, 16.0)   # observed hitType 0 hit r min/max, cm
OUTER_RANGE = (21.6, 110.3)  # observed hitType 4 hit r min/max, cm


def detector_label(cutoff):
    if cutoff < INNER_LAYERS[0]:
        return "all hits (inner+outer)"
    if cutoff < OUTER_LAYERS[0]:
        n_inner_dropped = sum(1 for l in INNER_LAYERS if l < cutoff)
        return f"outer-tracker-only (dropped {n_inner_dropped}/4 inner layers)"
    n_outer_dropped = sum(1 for l in OUTER_LAYERS if l < cutoff)
    return f"outer-tracker, dropped innermost {n_outer_dropped}/6 outer layers"


def main():
    circle = np.load(os.path.join(RESULTS_DIR, "baseline_circle_fit_predictions.npz"))
    boosted = np.load(os.path.join(RESULTS_DIR, "ml_circlefit_boosted_predictions.npz"))
    corr_df = pd.read_csv(os.path.join(RESULTS_DIR, "ml_circlefit_boosted_results.csv"))
    circle_corr_df = pd.read_csv(os.path.join(RESULTS_DIR, "dxy_correlation_vs_cutoff.csv"))

    cutoffs = boosted["cutoffs"]
    y_true_boosted = boosted["y_true"][:, DXY_IDX]
    y_true_circle = circle["y_true"][:, DXY_IDX]

    show_cutoffs = [c for c in cutoffs if round(c, 2) in {0.0, 19.5, 44.39, 60.34, 77.35, 97.15}]

    fig, axes = plt.subplots(2, len(show_cutoffs), figsize=(3.1 * len(show_cutoffs), 6.4))
    for col, cutoff in enumerate(show_cutoffs):
        label = detector_label(cutoff)

        # top row: plain circle fit
        ax = axes[0, col]
        y_pred_c = circle[f"cutoff_{cutoff:.4f}"][:, DXY_IDX]
        finite_c = np.isfinite(y_pred_c)
        r_c = circle_corr_df[(circle_corr_df.method == "circle_fit") & np.isclose(circle_corr_df.cutoff_cm, cutoff)]["pearson_r"].iloc[0]
        ax.scatter(y_true_circle[finite_c] * 1e4, y_pred_c[finite_c] * 1e4, s=4, alpha=0.25, color="tab:blue")
        ax.plot([-40, 40], [-40, 40], color="crimson", linewidth=1)
        ax.set_xlim(-40, 40)
        ax.set_ylim(-40, 40)
        ax.set_title(f"circle fit, r={r_c:.3f}\ncutoff={cutoff:.1f}cm, n={finite_c.sum()}", fontsize=8)
        if col == 0:
            ax.set_ylabel("plain circle fit\nfitted dxy (um)", fontsize=8)

        # bottom row: boosted hist_gbm
        ax2 = axes[1, col]
        y_pred_b = boosted[f"hist_gbm_boosted__cutoff_{cutoff:.4f}"][:, DXY_IDX]
        finite_b = np.isfinite(y_pred_b)
        r_b = corr_df[(corr_df.method == "hist_gbm_boosted") & np.isclose(corr_df.cutoff_cm, cutoff)]["pearson_r"].iloc[0]
        ax2.scatter(y_true_boosted[finite_b] * 1e4, y_pred_b[finite_b] * 1e4, s=4, alpha=0.25, color="tab:red")
        ax2.plot([-40, 40], [-40, 40], color="crimson", linewidth=1)
        ax2.set_xlim(-40, 40)
        ax2.set_ylim(-40, 40)
        ax2.set_title(f"boosted ML, r={r_b:.3f}\n{label}", fontsize=8)
        ax2.set_xlabel("true dxy (um)", fontsize=8)
        if col == 0:
            ax2.set_ylabel("hist_gbm_boosted\nfitted dxy (um)", fontsize=8)

    fig.suptitle(
        f"Predicted vs true dxy: plain circle fit vs boosted ML\n"
        f"inner tracker r={INNER_RANGE[0]}-{INNER_RANGE[1]}cm (4 layers) | "
        f"outer tracker r={OUTER_RANGE[0]}-{OUTER_RANGE[1]}cm (6 layers)",
        fontsize=10,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out_path = os.path.join(PLOTS_DIR, "boosted_vs_plain_scatter.png")
    fig.savefig(out_path, dpi=150)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
