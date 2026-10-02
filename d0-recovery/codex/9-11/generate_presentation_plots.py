"""Generate presentation-ready cutoff scatter plots under 9-11/plots.

All plots use the fixed held-out validation events already saved in results/.
The geometric panels show the current algebraic Kasa helix fit. The learned
panels are available only for d0 because that is the only calibrated target.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE / "scripts"))

import common  # noqa: E402


OUT = HERE / "plots"
TARGETS = common.TARGETS
LABELS = {
    "pca_c": r"signed inverse $p_T$ $q/p_T$ (1/GeV)",
    "pca_eta": r"$\eta$",
    "pca_phi": r"$\phi_0$ (rad)",
    "pca_dxy": r"$d_0$ ($\mu$m)",
    "pca_dz": r"$z_0$ (cm)",
}
SCALES = {"pca_c": 1.0, "pca_eta": 1.0, "pca_phi": 1.0, "pca_dxy": 1e4, "pca_dz": 1.0}


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    good = np.isfinite(x) & np.isfinite(y)
    if good.sum() < 3:
        return float("nan")
    return float(np.corrcoef(x[good], y[good])[0, 1])


def align_phi(truth: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    """Put periodic predictions on the branch nearest their truth value."""
    return truth + common.wrap_angle(predicted - truth)


def robust_limits(x: np.ndarray, y: np.ndarray, log: bool = False) -> tuple[float, float]:
    values = np.concatenate([x[np.isfinite(x)], y[np.isfinite(y)]])
    if log:
        values = values[values > 0]
    low, high = np.quantile(values, [0.003, 0.997])
    if log:
        return max(low / 1.25, np.finfo(float).tiny), high * 1.25
    padding = 0.06 * max(high - low, 1e-12)
    return low - padding, high + padding


def panel(ax, truth, predicted, xlabel, ylabel, cutoff, color="tab:blue", log=False):
    good = np.isfinite(truth) & np.isfinite(predicted)
    x, y = truth[good], predicted[good]
    if log:
        positive = (x > 0) & (y > 0)
        x, y = x[positive], y[positive]
    ax.scatter(x, y, s=3, alpha=0.16, linewidths=0, color=color, rasterized=True)
    if len(x):
        low, high = robust_limits(x, y, log=log)
        ax.plot([low, high], [low, high], color="crimson", linewidth=0.9)
        ax.set_xlim(low, high)
        ax.set_ylim(low, high)
    if log:
        ax.set_xscale("log")
        ax.set_yscale("log")
    ax.set_title(f"min r = {cutoff:.1f} cm\nPearson r = {pearson(x, y):.3f}, n = {len(x):,}", fontsize=8)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.15)


def cutoff_grid(truth, predictions, cutoffs, xlabel, ylabel, title, path, color="tab:blue", log=False):
    fig, axes = plt.subplots(2, 5, figsize=(17, 7.2))
    for ax, cutoff, predicted in zip(axes.flat, cutoffs, predictions):
        panel(ax, truth, predicted, xlabel, ylabel, float(cutoff), color=color, log=log)
    fig.suptitle(title, fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open() as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    for folder in (OUT / "d0", OUT / "pt", OUT / "all"):
        folder.mkdir(parents=True, exist_ok=True)

    with np.load(BASE / "results" / "fit_predictions.npz") as saved:
        truth = saved["truth"].copy()
        cutoffs = saved["cutoffs"].copy()
        kasa = [saved[f"algebraic_circle__cutoff_{c:.4f}"].copy() for c in cutoffs]

    with np.load(BASE / "results" / "learned_dxy_predictions.npz") as saved:
        learned_truth_d0 = saved["truth_dxy"].copy() * 1e4
        learned_d0 = [saved[f"learned__cutoff_{c:.4f}"].copy() * 1e4 for c in cutoffs]

    cutoff_grid(
        learned_truth_d0,
        learned_d0,
        cutoffs,
        r"simulated $d_0$ ($\mu$m)",
        r"learned predicted $d_0$ ($\mu$m)",
        r"Learned $d_0$: prediction versus simulation as inner hits are removed",
        OUT / "d0" / "learned_dxy_scatter_by_cutoff.png",
        color="tab:red",
    )

    kasa_d0 = [item[:, 3] * 1e4 for item in kasa]
    cutoff_grid(
        truth[:, 3] * 1e4,
        kasa_d0,
        cutoffs,
        r"simulated $d_0$ ($\mu$m)",
        r"Kasa predicted $d_0$ ($\mu$m)",
        r"Raw Kasa $d_0$: prediction versus simulation as inner hits are removed",
        OUT / "d0" / "kasa_dxy_scatter_by_cutoff.png",
    )

    truth_pt = 1.0 / np.abs(truth[:, 0])
    kasa_pt = [1.0 / np.abs(item[:, 0]) for item in kasa]
    cutoff_grid(
        truth_pt,
        kasa_pt,
        cutoffs,
        r"simulated $p_T$ (GeV)",
        r"Kasa predicted $p_T$ (GeV)",
        r"Kasa $p_T$: prediction versus simulation as inner hits are removed",
        OUT / "pt" / "pt_scatter_by_cutoff.png",
        color="tab:green",
        log=True,
    )

    # One full ten-cutoff scatter figure per native helix parameter.
    for column, target in enumerate(TARGETS):
        target_truth = truth[:, column] * SCALES[target]
        target_predictions = []
        for item in kasa:
            predicted = item[:, column].copy()
            if target == "pca_phi":
                predicted = align_phi(truth[:, column], predicted)
            target_predictions.append(predicted * SCALES[target])
        cutoff_grid(
            target_truth,
            target_predictions,
            cutoffs,
            f"simulated {LABELS[target]}",
            f"Kasa predicted {LABELS[target]}",
            f"Kasa {target}: prediction versus simulation as inner hits are removed",
            OUT / "all" / f"{target}_scatter_by_cutoff.png",
        )

    # A compact overview suitable for one slide: all parameters at five key radii.
    requested = [0.0, 19.4994, 44.3939, 60.3366, 77.3509]
    indices = [int(np.argmin(np.abs(cutoffs - value))) for value in requested]
    fig, axes = plt.subplots(5, 5, figsize=(17, 16))
    for row, (target, scale) in enumerate(zip(TARGETS, (1, 1, 1, 1e4, 1))):
        target_truth = truth[:, row] * scale
        for column, index in enumerate(indices):
            predicted = kasa[index][:, row].copy()
            if target == "pca_phi":
                predicted = align_phi(truth[:, row], predicted)
            panel(
                axes[row, column],
                target_truth,
                predicted * scale,
                f"sim {target}",
                f"Kasa {target}",
                float(cutoffs[index]),
            )
    fig.suptitle("All five Kasa helix parameters at representative radial cutoffs", fontsize=16)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(OUT / "all" / "all_parameters_scatter_by_cutoff.png", dpi=180)
    plt.close(fig)

    # Correlation summary and machine-readable table.
    summary_rows = []
    for cutoff, prediction in zip(cutoffs, kasa):
        row = {"cutoff_cm": float(cutoff)}
        for column, target in enumerate(TARGETS):
            candidate = prediction[:, column]
            if target == "pca_phi":
                candidate = align_phi(truth[:, column], candidate)
            row[f"kasa_{target}_r"] = pearson(truth[:, column], candidate)
        row["kasa_pt_r"] = pearson(truth_pt, 1.0 / np.abs(prediction[:, 0]))
        learned_prediction = learned_d0[int(np.argmin(np.abs(cutoffs - cutoff)))]
        row["learned_dxy_r"] = pearson(learned_truth_d0, learned_prediction)
        summary_rows.append(row)

    with (OUT / "current_correlations.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    fig, axes = plt.subplots(2, 1, figsize=(9, 9), sharex=True)
    for target in TARGETS:
        axes[0].plot(cutoffs, [row[f"kasa_{target}_r"] for row in summary_rows], marker="o", label=target)
    axes[0].plot(cutoffs, [row["kasa_pt_r"] for row in summary_rows], marker="o", linestyle="--", label="derived pT")
    axes[0].set_ylabel("Pearson r")
    axes[0].set_title("Raw Kasa parameter correlation")
    axes[0].legend(ncol=3, fontsize=8)
    axes[1].plot(cutoffs, [row["kasa_pca_dxy_r"] for row in summary_rows], marker="o", label="raw Kasa d0")
    axes[1].plot(cutoffs, [row["learned_dxy_r"] for row in summary_rows], marker="s", label="learned d0", color="tab:red")
    axes[1].set_ylabel("Pearson r")
    axes[1].set_xlabel("minimum retained hit radius (cm)")
    axes[1].set_title("d0 correlation")
    axes[1].legend()
    for ax in axes:
        ax.axvline(19.4994, color="0.35", linestyle="--", linewidth=1, label="outer only")
        ax.axvline(77.3509, color="crimson", linestyle=":", linewidth=1)
        ax.axhline(0, color="black", linewidth=0.7)
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / "all" / "correlation_by_cutoff.png", dpi=180)
    plt.close(fig)

    outer = summary_rows[int(np.argmin(np.abs(cutoffs - 19.4994)))]
    lines = [
        "# Current Pearson correlations",
        "",
        "All values use the held-out validation events. `r` is the Pearson correlation",
        "between the per-track prediction and simulation truth; it is not radius.",
        "",
        "## Outer-only cutoff (19.4994 cm)",
        "",
        "| Quantity | Method | Pearson r |",
        "|---|---|---:|",
        f"| d0 | raw Kasa | {outer['kasa_pca_dxy_r']:.4f} |",
        f"| d0 | learned calibration | **{outer['learned_dxy_r']:.4f}** |",
        f"| pT | derived from Kasa q/pT | {outer['kasa_pt_r']:.4f} |",
        f"| q/pT (`pca_c`) | raw Kasa | {outer['kasa_pca_c_r']:.4f} |",
        f"| eta | raw Kasa | {outer['kasa_pca_eta_r']:.4f} |",
        f"| phi0 | raw Kasa | {outer['kasa_pca_phi_r']:.4f} |",
        f"| z0 (`pca_dz`) | raw Kasa | {outer['kasa_pca_dz_r']:.4f} |",
        "",
        "The learned model currently calibrates only d0. All other entries are direct",
        "outputs of the unweighted Kasa circle plus z-versus-arc fit.",
    ]
    (HERE / "CURRENT_R.md").write_text("\n".join(lines) + "\n")
    print(f"Wrote presentation plots to {OUT}")


if __name__ == "__main__":
    main()
