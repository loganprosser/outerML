"""The boosted model's raw scatter looks visually 'flat' vs the y=x diagonal
even at high Pearson r — that's shrinkage, not fake correlation. Under heavy
per-track noise (real multiple scattering, not sensor noise), the
MSE-optimal point estimate shrinks toward the population mean rather than
matching the true value's full dynamic range 1:1 (same principle as a
Wiener filter / James-Stein estimator: when noise variance is large
relative to signal variance, the optimal gain is < 1). Pearson r is
invariant to that rescaling — it measures whether relative ranking tracks,
not whether the slope is 1. Binning by true-dxy quantile and plotting the
bin MEAN removes the visual illusion: if there's real signal, bin means
should still trend monotonically with true dxy, even though individual
points don't hug the diagonal.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE, "results")
PLOTS_DIR = os.path.join(BASE, "plots")
DXY_IDX = 3
N_BINS = 12


def binned_trend(y_true, y_pred, n_bins=N_BINS):
    finite = np.isfinite(y_pred)
    yt, yp = y_true[finite], y_pred[finite]
    edges = np.quantile(yt, np.linspace(0, 1, n_bins + 1))
    edges[-1] += 1e-9
    bin_idx = np.digitize(yt, edges) - 1
    bin_idx = np.clip(bin_idx, 0, n_bins - 1)
    true_means, pred_means, pred_sems = [], [], []
    for b in range(n_bins):
        sel = bin_idx == b
        if sel.sum() == 0:
            continue
        true_means.append(yt[sel].mean())
        pred_means.append(yp[sel].mean())
        pred_sems.append(yp[sel].std(ddof=1) / np.sqrt(sel.sum()))
    return np.array(true_means), np.array(pred_means), np.array(pred_sems)


def main():
    circle = np.load(os.path.join(RESULTS_DIR, "baseline_circle_fit_predictions.npz"))
    boosted = np.load(os.path.join(RESULTS_DIR, "ml_circlefit_boosted_predictions.npz"))
    corr_df = pd.read_csv(os.path.join(RESULTS_DIR, "ml_circlefit_boosted_results.csv"))
    circle_corr_df = pd.read_csv(os.path.join(RESULTS_DIR, "dxy_correlation_vs_cutoff.csv"))

    y_true_circle = circle["y_true"][:, DXY_IDX]
    y_true_boosted = boosted["y_true"][:, DXY_IDX]
    cutoffs = boosted["cutoffs"]
    show_cutoffs = [c for c in cutoffs if round(c, 2) in {0.0, 19.5, 44.39, 60.34, 77.35}]

    fig, axes = plt.subplots(1, len(show_cutoffs), figsize=(3.4 * len(show_cutoffs), 4), sharey=False)
    for ax, cutoff in zip(axes, show_cutoffs):
        y_pred_c = circle[f"cutoff_{cutoff:.4f}"][:, DXY_IDX]
        tc, pc, sc = binned_trend(y_true_circle, y_pred_c)
        r_c = circle_corr_df[(circle_corr_df.method == "circle_fit") & np.isclose(circle_corr_df.cutoff_cm, cutoff)]["pearson_r"].iloc[0]
        ax.errorbar(tc * 1e4, pc * 1e4, yerr=sc * 1e4, marker="o", label=f"circle fit (r={r_c:.2f})", color="tab:blue")

        y_pred_b = boosted[f"hist_gbm_boosted__cutoff_{cutoff:.4f}"][:, DXY_IDX]
        tb, pb, sb = binned_trend(y_true_boosted, y_pred_b)
        r_b = corr_df[(corr_df.method == "hist_gbm_boosted") & np.isclose(corr_df.cutoff_cm, cutoff)]["pearson_r"].iloc[0]
        ax.errorbar(tb * 1e4, pb * 1e4, yerr=sb * 1e4, marker="s", label=f"boosted ML (r={r_b:.2f})", color="tab:red")

        xlims = [-25, 25]
        y_span = max(np.nanmax(np.abs(pc)), np.nanmax(np.abs(pb)), 5) * 1.3
        ax.plot(xlims, xlims, color="gray", linewidth=1, linestyle="--", label="perfect (slope=1)")
        ax.set_xlim(xlims)
        ax.set_ylim(-y_span, y_span)
        ax.axhline(0, color="black", linewidth=0.5)
        ax.set_title(f"cutoff={cutoff:.1f}cm", fontsize=9)
        ax.set_xlabel("mean true dxy per bin (um)", fontsize=8)
        ax.legend(fontsize=6)
        ax.set_ylabel("mean predicted dxy per bin (um)", fontsize=8)

    fig.suptitle(
        f"Binned trend (12 quantile bins of true dxy) — removes the shrinkage\n"
        f"illusion in the raw scatter; a real monotonic trend here means real signal",
        fontsize=10,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    out_path = os.path.join(PLOTS_DIR, "binned_trend_dxy.png")
    fig.savefig(out_path, dpi=150)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
