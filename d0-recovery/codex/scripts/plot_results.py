"""Create cutoff plots for d0 and all five fitted track parameters."""

from __future__ import annotations

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import common


def load_metrics():
    with (common.RESULTS_DIR / "fit_metrics.csv").open() as handle:
        return list(csv.DictReader(handle))


def series(rows, method, key):
    selected = sorted((row for row in rows if row["method"] == method), key=lambda row: float(row["cutoff_cm"]))
    return np.array([float(row["cutoff_cm"]) for row in selected]), np.array([float(row[key]) for row in selected])


def decorate(ax, ylabel, title=None):
    ax.axvline(19.499, color="0.35", linestyle="--", linewidth=1, label="outer tracker only")
    ax.axvline(77.351, color="crimson", linestyle=":", linewidth=1, label="<3-layer wall")
    ax.set_xlabel("minimum retained hit radius (cm)")
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    ax.grid(alpha=0.2)


def main() -> None:
    common.PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    rows = load_metrics()
    methods = ("algebraic_circle", "iterated_ekf")
    colors = {"algebraic_circle": "tab:blue", "iterated_ekf": "tab:orange"}

    fig, ax = plt.subplots(figsize=(8, 5))
    for method in methods:
        x, y = series(rows, method, "pca_dxy_median_abs")
        ax.plot(x, y * 1e4, marker="o", linewidth=2, label=method.replace("_", " "), color=colors[method])
    decorate(ax, "median |d0 error| (micrometers)", "Impact-parameter resolution vs retained radius")
    ax.set_yscale("log")
    ax.legend()
    fig.tight_layout()
    fig.savefig(common.PLOTS_DIR / "dxy_resolution_vs_cutoff.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for method in methods:
        x, y = series(rows, method, "pca_dxy_pearson_r")
        ax.plot(x, y, marker="o", linewidth=2, label=method.replace("_", " "), color=colors[method])
    decorate(ax, "Pearson r(predicted d0, true d0)", "Per-track d0 recoverability")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.legend()
    fig.tight_layout()
    fig.savefig(common.PLOTS_DIR / "dxy_correlation_vs_cutoff.png", dpi=170)
    plt.close(fig)

    units = {"pca_c": "1/GeV", "pca_eta": "", "pca_phi": "rad", "pca_dxy": "um", "pca_dz": "cm"}
    scales = {"pca_c": 1, "pca_eta": 1, "pca_phi": 1, "pca_dxy": 1e4, "pca_dz": 1}
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for ax, target in zip(axes.flat, common.TARGETS):
        for method in methods:
            x, y = series(rows, method, f"{target}_median_abs")
            ax.plot(x, y * scales[target], marker="o", label=method.replace("_", " "), color=colors[method])
        decorate(ax, f"median |error| ({units[target]})", target)
        ax.set_yscale("log")
    failure_ax = axes.flat[-1]
    for method in methods:
        x, y = series(rows, method, "failure_fraction")
        failure_ax.plot(x, y * 100, marker="o", label=method.replace("_", " "), color=colors[method])
    decorate(failure_ax, "fit failures (%)", "geometric fit availability")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2)
    fig.suptitle("Five-parameter helix fit as inner measurements are removed", y=0.98)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(common.PLOTS_DIR / "five_parameter_resolution_vs_cutoff.png", dpi=170)
    plt.close(fig)

    with np.load(common.RESULTS_DIR / "fit_predictions.npz") as saved:
        truth = saved["truth"][:, 3] * 1e4
        cutoffs = saved["cutoffs"]
        wanted = [0.0, 19.499, 44.394, 60.337, 77.351, 97.155]
        fig, axes = plt.subplots(2, 3, figsize=(12, 8))
        for ax, requested in zip(axes.flat, wanted):
            cutoff = float(cutoffs[np.argmin(np.abs(cutoffs - requested))])
            predicted = saved[f"iterated_ekf__cutoff_{cutoff:.4f}"][:, 3] * 1e4
            valid = np.isfinite(predicted)
            correlation = common.pearson(truth, predicted)
            ax.scatter(truth[valid], predicted[valid], s=4, alpha=0.2, color="tab:orange")
            ax.plot([-40, 40], [-40, 40], color="crimson", linewidth=1)
            ax.set(xlim=(-40, 40), ylim=(-80, 80), xlabel="true d0 (um)", ylabel="EKF d0 (um)")
            ax.set_title(f"cutoff={cutoff:.1f} cm, r={correlation:.3f}, n={valid.sum()}", fontsize=9)
        fig.suptitle("Iterated-EKF impact parameter: prediction vs truth")
        fig.tight_layout()
        fig.savefig(common.PLOTS_DIR / "dxy_scatter_by_cutoff.png", dpi=170)
        plt.close(fig)

        # Quantile-binned means reveal weak monotonic signal that is hard to
        # see in the point cloud when the prompt truth range is very narrow.
        shown = [0.0, 19.499, 44.394, 60.337]
        fig, axes = plt.subplots(1, len(shown), figsize=(13, 3.7), sharex=True)
        for ax, requested in zip(axes, shown):
            cutoff = float(cutoffs[np.argmin(np.abs(cutoffs - requested))])
            predicted = saved[f"iterated_ekf__cutoff_{cutoff:.4f}"][:, 3] * 1e4
            valid = np.isfinite(predicted)
            quantiles = np.quantile(truth[valid], np.linspace(0, 1, 13))
            quantiles[-1] += 1e-9
            groups = np.clip(np.digitize(truth[valid], quantiles) - 1, 0, 11)
            true_means, fitted_means, errors = [], [], []
            for group in range(12):
                selected = groups == group
                true_means.append(np.mean(truth[valid][selected]))
                fitted_means.append(np.mean(predicted[valid][selected]))
                errors.append(np.std(predicted[valid][selected], ddof=1) / np.sqrt(selected.sum()))
            ax.errorbar(true_means, fitted_means, yerr=errors, marker="o", color="tab:orange")
            ax.axhline(0, color="black", linewidth=0.7)
            ax.set_title(f"cutoff={cutoff:.1f} cm")
            ax.set_xlabel("mean true d0 (um)")
            ax.set_ylabel("mean fitted d0 (um)")
            ax.grid(alpha=0.2)
        fig.suptitle("Iterated-EKF d0 trend in 12 true-d0 quantile bins")
        fig.tight_layout()
        fig.savefig(common.PLOTS_DIR / "dxy_binned_trend.png", dpi=170)
        plt.close(fig)
    print(f"Wrote plots to {common.PLOTS_DIR}")


if __name__ == "__main__":
    main()
