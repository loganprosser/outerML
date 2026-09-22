"""Plot held-out pull distributions and calibration as hits move outward."""

from __future__ import annotations

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import common


def normal_density(x: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * x**2) / np.sqrt(2.0 * np.pi)


def main() -> None:
    common.prepare_output_dirs()
    with (common.RESULTS_DIR / "dxy_variance_head_metrics.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    cutoffs = np.asarray([float(row["cutoff_cm"]) for row in rows])
    with np.load(common.RESULTS_DIR / "dxy_variance_head_predictions.npz") as saved:
        truth = saved["truth_dxy_cm"]
        requested = [0.0, 19.499, 44.394, 60.337, 77.351, 97.155]
        fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.3), sharex=True, sharey=True)
        x = np.linspace(-5.0, 5.0, 400)
        for ax, wanted in zip(axes.flat, requested):
            cutoff = float(cutoffs[np.argmin(np.abs(cutoffs - wanted))])
            key = f"cutoff_{cutoff:.4f}"
            pull = (saved[f"mean__{key}"] - truth) / saved[f"sigma__{key}"]
            ax.hist(pull, bins=np.linspace(-5, 5, 51), density=True, alpha=0.72, color="tab:purple")
            ax.plot(x, normal_density(x), color="black", linestyle="--", linewidth=1.2, label="N(0,1)")
            ax.set_title(
                f"cutoff = {cutoff:.1f} cm\nmean={np.mean(pull):+.2f}, RMS={np.sqrt(np.mean(pull**2)):.2f}",
                fontsize=9,
            )
            ax.set_xlabel("d0 pull")
            ax.set_ylabel("density")
            ax.grid(alpha=0.15)
        axes.flat[0].legend(fontsize=8)
        fig.suptitle("Held-out d0 pull distributions from the Kasa-conditioned variance head")
        fig.tight_layout()
        fig.savefig(common.PLOTS_DIR / "dxy_pull_distributions_by_radius.png", dpi=180)
        plt.close(fig)

    pull_mean = np.asarray([float(row["pull_mean"]) for row in rows])
    pull_rms = np.asarray([float(row["pull_rms"]) for row in rows])
    coverage_1 = np.asarray([float(row["coverage_1sigma"]) for row in rows])
    coverage_2 = np.asarray([float(row["coverage_2sigma"]) for row in rows])
    sigma = np.asarray([float(row["median_predicted_sigma_um"]) for row in rows])
    correlation = np.asarray([float(row["mean_head_pearson_r"]) for row in rows])

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0), sharex=True)
    axes[0, 0].plot(cutoffs, pull_mean, marker="o", color="tab:blue", label="pull mean")
    axes[0, 0].axhline(0, color="black", linestyle="--", linewidth=1)
    axes[0, 0].set_ylabel("pull mean")
    axes[0, 0].set_title("Bias calibration")

    axes[0, 1].plot(cutoffs, pull_rms, marker="o", color="tab:purple", label="pull RMS")
    axes[0, 1].axhline(1, color="black", linestyle="--", linewidth=1, label="ideal")
    axes[0, 1].set_ylabel("pull RMS")
    axes[0, 1].set_title("Scale calibration")
    axes[0, 1].legend(fontsize=8)

    axes[1, 0].plot(cutoffs, 100 * coverage_1, marker="o", label="|pull| <= 1")
    axes[1, 0].plot(cutoffs, 100 * coverage_2, marker="s", label="|pull| <= 2")
    axes[1, 0].axhline(68.27, color="tab:blue", linestyle="--", linewidth=1)
    axes[1, 0].axhline(95.45, color="tab:orange", linestyle="--", linewidth=1)
    axes[1, 0].set(xlabel="minimum retained hit radius (cm)", ylabel="empirical coverage (%)")
    axes[1, 0].set_title("Interval coverage")
    axes[1, 0].legend(fontsize=8)

    color = "tab:red"
    axes[1, 1].plot(cutoffs, sigma, marker="o", color=color, label="median predicted sigma")
    axes[1, 1].set(xlabel="minimum retained hit radius (cm)", ylabel="median predicted sigma(d0) (um)")
    axes[1, 1].set_title("Uncertainty and retained prediction signal")
    twin = axes[1, 1].twinx()
    twin.plot(cutoffs, correlation, marker="s", color="tab:green", label="mean-head Pearson r")
    twin.set_ylabel("Pearson r", color="tab:green")
    lines = axes[1, 1].get_lines() + twin.get_lines()
    axes[1, 1].legend(lines, [line.get_label() for line in lines], fontsize=8, loc="best")

    for ax in axes.flat:
        ax.axvline(19.499, color="0.4", linestyle=":", linewidth=1)
        ax.axvline(77.351, color="crimson", linestyle=":", linewidth=1)
        ax.grid(alpha=0.18)
    fig.suptitle("Kasa-conditioned d0 variance head as inner measurements are removed")
    fig.tight_layout()
    fig.savefig(common.PLOTS_DIR / "dxy_variance_head_pulls_vs_radius.png", dpi=180)
    plt.close(fig)
    print(f"Wrote plots to {common.PLOTS_DIR}")


if __name__ == "__main__":
    main()

