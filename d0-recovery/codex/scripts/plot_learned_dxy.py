"""Plots comparing raw geometric and learned-calibrated d0 predictions."""

from __future__ import annotations

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import common


def main() -> None:
    with (common.RESULTS_DIR / "learned_dxy_metrics.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    cutoffs = np.array([float(row["cutoff_cm"]) for row in rows])
    geometric_r = np.array([float(row["geometric_pearson_r"]) for row in rows])
    learned_r = np.array([float(row["learned_pearson_r"]) for row in rows])
    geometric_error = np.array([float(row["geometric_median_abs_cm"]) for row in rows]) * 1e4
    learned_error = np.array([float(row["learned_median_abs_cm"]) for row in rows]) * 1e4

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(cutoffs, geometric_r, marker="o", label="raw circle fit", color="tab:blue")
    ax.plot(cutoffs, learned_r, marker="s", linewidth=2.5, label="learned calibration", color="tab:red")
    ax.axvline(19.499, color="0.35", linestyle="--", label="outer tracker only")
    ax.axvline(77.351, color="crimson", linestyle=":", label="<3-layer wall")
    ax.axhline(0, color="black", linewidth=0.7)
    ax.set(xlabel="minimum retained hit radius (cm)", ylabel="Pearson r(predicted d0, true d0)", title="Learned d0 recovery on completely held-out events")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(common.PLOTS_DIR / "learned_dxy_correlation_vs_cutoff.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(cutoffs, geometric_error, marker="o", label="raw circle fit", color="tab:blue")
    ax.plot(cutoffs, learned_error, marker="s", linewidth=2.5, label="learned calibration", color="tab:red")
    ax.axvline(19.499, color="0.35", linestyle="--", label="outer tracker only")
    ax.axvline(77.351, color="crimson", linestyle=":", label="<3-layer wall")
    ax.axvspan(77.351, cutoffs.max() + 2, color="crimson", alpha=0.06)
    ax.set_yscale("log")
    ax.set(xlabel="minimum retained hit radius (cm)", ylabel="median |d0 error| (micrometers)", title="Learned d0 error on completely held-out events")
    ax.grid(alpha=0.2)
    ax.text(79, learned_error[-1] * 1.25, "prior-like output;\nnot recovery", color="crimson", fontsize=8)
    ax.legend()
    fig.tight_layout()
    fig.savefig(common.PLOTS_DIR / "learned_dxy_resolution_vs_cutoff.png", dpi=170)
    plt.close(fig)

    with np.load(common.RESULTS_DIR / "learned_dxy_predictions.npz") as saved:
        truth = saved["truth_dxy"] * 1e4
        shown = [0.0, 19.499, 44.394, 60.337]
        fig, axes = plt.subplots(2, len(shown), figsize=(13, 7))
        for column, requested in enumerate(shown):
            cutoff = float(cutoffs[np.argmin(np.abs(cutoffs - requested))])
            for row_index, method in enumerate(("geometric", "learned")):
                ax = axes[row_index, column]
                predicted = saved[f"{method}__cutoff_{cutoff:.4f}"] * 1e4
                valid = np.isfinite(predicted)
                ax.scatter(truth[valid], predicted[valid], s=4, alpha=0.18, color=("tab:blue" if method == "geometric" else "tab:red"))
                correlation = common.pearson(truth, predicted)
                ax.set(xlim=(-40, 40), ylim=(-80, 80), xlabel="true d0 (um)")
                if column == 0:
                    ax.set_ylabel(f"{method} d0 (um)")
                ax.set_title(f"{method}, cutoff={cutoff:.1f}, r={correlation:.3f}", fontsize=9)
                ax.grid(alpha=0.15)
        fig.suptitle("Raw geometry versus learned d0 calibration")
        fig.tight_layout()
        fig.savefig(common.PLOTS_DIR / "learned_dxy_scatter_by_cutoff.png", dpi=170)
        plt.close(fig)

        # Circle-only correlation view. Relative RMSE uses the population
        # standard deviation of true d0 in the same valid subset.
        fig, axes = plt.subplots(1, len(shown), figsize=(13, 3.9), sharex=True, sharey=True)
        for ax, requested in zip(axes, shown):
            cutoff = float(cutoffs[np.argmin(np.abs(cutoffs - requested))])
            predicted = saved[f"geometric__cutoff_{cutoff:.4f}"] * 1e4
            valid = np.isfinite(truth) & np.isfinite(predicted)
            actual = truth[valid]
            fitted = predicted[valid]
            correlation = common.pearson(actual, fitted)
            sigma_actual = np.std(actual, ddof=1)
            pull_rms = (
                np.sqrt(np.mean(((fitted - actual) / sigma_actual) ** 2))
                if len(actual) > 1 and sigma_actual > 0
                else np.nan
            )
            ax.scatter(actual, fitted, s=4, alpha=0.18, color="tab:blue")
            ax.plot([-40, 40], [-40, 40], color="black", linestyle="--", linewidth=0.8)
            ax.set(xlim=(-40, 40), ylim=(-80, 80), xlabel="true d0 (um)")
            ax.set_title(
                f"cutoff={cutoff:.1f} cm\nPearson r={correlation:.3f}   "
                f"relative RMSE={pull_rms:.2f}",
                fontsize=9,
            )
            ax.grid(alpha=0.15)
        axes[0].set_ylabel("circle-fit d0 (um)")
        fig.suptitle("d0 correlation with radius cutoff")
        fig.text(
            0.5, 0.01,
            "Pearson r = cov(d0 fit, d0 actual) / [sigma(d0 fit) sigma(d0 actual)]"
            "     |     relative RMSE = RMSE(fit - truth) / SD(true d0)",
            ha="center", fontsize=9,
        )
        fig.tight_layout(rect=(0, 0.05, 1, 0.94))
        fig.savefig(common.PLOTS_DIR / "circle_fit_dxy_scatter_by_cutoff.png", dpi=170)
        plt.close(fig)

        # Compact circle-only cutoff curves using the same definitions printed
        # under the scatter panels above.
        circle_correlations = []
        circle_pull_rms = []
        circle_valid_counts = []
        for cutoff in cutoffs:
            predicted = saved[f"geometric__cutoff_{cutoff:.4f}"] * 1e4
            valid = np.isfinite(truth) & np.isfinite(predicted)
            actual = truth[valid]
            fitted = predicted[valid]
            circle_correlations.append(common.pearson(actual, fitted))
            sigma_actual = np.std(actual, ddof=1)
            circle_pull_rms.append(
                np.sqrt(np.mean(((fitted - actual) / sigma_actual) ** 2))
                if len(actual) > 1 and sigma_actual > 0
                else np.nan
            )
            circle_valid_counts.append(int(valid.sum()))

        fig, ax = plt.subplots(figsize=(8.5, 5.2))
        ax.plot(cutoffs, circle_correlations, marker="o", linewidth=2.2, color="tab:blue")
        ax.axvline(19.499, color="0.35", linestyle="--", label="outer tracker only")
        ax.axvline(77.351, color="crimson", linestyle=":", label="<3-layer wall")
        ax.axhline(0, color="black", linewidth=0.7)
        ax.set(
            xlabel="minimum retained hit radius cutoff (cm)",
            ylabel="Pearson r(circle-fit d0, true d0)",
            title="Pearson r vs radius cutoff",
        )
        ax.grid(alpha=0.2)
        ax.legend()
        for cutoff, value, count in zip(cutoffs, circle_correlations, circle_valid_counts):
            if cutoff >= 77.351 and np.isfinite(value):
                ax.annotate(f"n={count}", (cutoff, value), xytext=(5, 7), textcoords="offset points", fontsize=8)
        fig.tight_layout()
        fig.savefig(common.PLOTS_DIR / "circle_fit_dxy_pearson_vs_cutoff.png", dpi=170)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8.5, 5.2))
        ax.plot(cutoffs, circle_pull_rms, marker="o", linewidth=2.2, color="tab:orange")
        ax.axvline(19.499, color="0.35", linestyle="--", label="outer tracker only")
        ax.axvline(77.351, color="crimson", linestyle=":", label="<3-layer wall")
        ax.set(
            xlabel="minimum retained hit radius cutoff (cm)",
            ylabel="relative RMSE",
            title="d0 relative RMSE vs radius cutoff",
        )
        ax.text(
            0.5, -0.16,
            "relative RMSE = RMSE(fit - truth) / SD(true d0)",
            transform=ax.transAxes, ha="center", fontsize=9,
        )
        ax.grid(alpha=0.2)
        ax.legend()
        for cutoff, value, count in zip(cutoffs, circle_pull_rms, circle_valid_counts):
            if cutoff >= 77.351 and np.isfinite(value):
                ax.annotate(f"n={count}", (cutoff, value), xytext=(5, 7), textcoords="offset points", fontsize=8)
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        fig.savefig(common.PLOTS_DIR / "circle_fit_dxy_relative_rmse_vs_cutoff.png", dpi=170)
        fig.savefig(common.PLOTS_DIR / "circle_fit_dxy_resolution_vs_cutoff.png", dpi=170)
        plt.close(fig)

        fig, axes = plt.subplots(1, len(shown), figsize=(13, 3.7), sharex=True)
        for ax, requested in zip(axes, shown):
            cutoff = float(cutoffs[np.argmin(np.abs(cutoffs - requested))])
            predicted = saved[f"learned__cutoff_{cutoff:.4f}"] * 1e4
            edges = np.quantile(truth, np.linspace(0, 1, 13))
            edges[-1] += 1e-9
            groups = np.clip(np.digitize(truth, edges) - 1, 0, 11)
            true_means, predicted_means, sems = [], [], []
            for group in range(12):
                selected = groups == group
                true_means.append(np.mean(truth[selected]))
                predicted_means.append(np.mean(predicted[selected]))
                sems.append(np.std(predicted[selected], ddof=1) / np.sqrt(selected.sum()))
            ax.errorbar(true_means, predicted_means, yerr=sems, marker="s", color="tab:red")
            ax.axhline(0, color="black", linewidth=0.7)
            ax.set(xlabel="mean true d0 (um)", ylabel="mean learned d0 (um)", title=f"cutoff={cutoff:.1f} cm")
            ax.grid(alpha=0.2)
        fig.suptitle("Learned d0 trend in 12 truth-quantile bins (held-out events)")
        fig.tight_layout()
        fig.savefig(common.PLOTS_DIR / "learned_dxy_binned_trend.png", dpi=170)
        plt.close(fig)
    print("Wrote learned-d0 plots")


if __name__ == "__main__":
    main()
