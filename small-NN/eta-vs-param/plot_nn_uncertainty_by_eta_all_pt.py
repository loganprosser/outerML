"""Separate NN predicted/empirical d0 sigma plots using all validation tracks.

Run from outerML:
  MPLCONFIGDIR=/private/tmp/mplconfig codex/.venv/bin/python small-NN/eta-vs-param/plot_nn_uncertainty_by_eta_all_pt.py
"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from paired_nn_tracks import load_nn_uncertainty_sample
from plot_nn_uncertainty_error_correlation import PT_EDGES, COLORS, MARKERS

HERE = Path(__file__).resolve().parent
PLOTS = HERE / "plots"
ETA_EDGES = np.arange(0, 0.901, 0.1)
BOOTSTRAPS = 1000
MIN_TRACKS = 20


def label(lo, hi):
    return rf"$p_T\geq{lo:g}$ GeV" if np.isinf(hi) else rf"$p_T={lo:g}$–{hi:g} GeV"


def summarize(pt, eta, residual, sigma):
    rng = np.random.default_rng(42)
    rows = []
    for group, (plo, phi) in enumerate(zip(PT_EDGES[:-1], PT_EDGES[1:])):
        in_pt = (pt >= plo) & (pt < phi)
        for elo, ehi in zip(ETA_EDGES[:-1], ETA_EDGES[1:]):
            selected = in_pt & (eta >= elo) & (eta < ehi)
            n = int(selected.sum())
            if n < MIN_TRACKS:
                continue
            errors = residual[selected]
            predicted = sigma[selected]
            pred_scale = float(np.sqrt(np.mean(predicted**2)))
            measured_scale = float(np.std(errors, ddof=1))
            indices = rng.integers(0, n, (BOOTSTRAPS, n))
            pred_boot = np.sqrt(np.mean(predicted[indices]**2, axis=1))
            measured_boot = np.std(errors[indices], axis=1, ddof=1)
            rows.append(dict(group=group, eta=(elo + ehi) / 2, n=n,
                             predicted=pred_scale, measured=measured_scale,
                             pred_ci=np.quantile(pred_boot, (0.16, 0.84)),
                             measured_ci=np.quantile(measured_boot, (0.16, 0.84))))
    return rows


def plot_vs_eta(rows, kind, output):
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    for group, (lo, hi) in enumerate(zip(PT_EDGES[:-1], PT_EDGES[1:])):
        subset = [r for r in rows if r["group"] == group]
        x = np.array([r["eta"] for r in subset])
        y = np.array([r[kind] for r in subset])
        limits = np.array([r["pred_ci" if kind == "predicted" else "measured_ci"]
                           for r in subset])
        ax.errorbar(x, y, yerr=np.vstack((y - limits[:, 0], limits[:, 1] - y)),
                    fmt=MARKERS[group] + "-", color=COLORS[group], linewidth=1.8,
                    markersize=5, capsize=2.3, label=f"{label(lo, hi)} · N={sum(r['n'] for r in subset)}")
    ax.set_yscale("log")
    ax.set_xlim(0, 1)
    ax.set_ylim(0.7, 1000)
    ax.set_xticks(np.arange(0, 1.01, 0.1))
    ax.set_xlabel(r"True $|\eta|$")
    if kind == "predicted":
        ax.set_ylabel(r"NN predicted $\sqrt{\langle\sigma_{d_0}^2\rangle}$ [$\mu$m]")
        ax.set_title(r"NN predicted $d_0$ sigma — all tracks by true $p_T$")
    else:
        ax.set_ylabel(r"Measured NN residual SD $\hat\sigma_{d_0}$ [$\mu$m]")
        ax.set_title(r"NN measured $d_0$ resolution — all tracks by true $p_T$")
    ax.grid(True, which="major", linestyle=":", color="0.68")
    ax.grid(True, which="minor", axis="y", linestyle=":", color="0.84")
    ax.axvline(0.9, color="0.55", linestyle="--", linewidth=0.8)
    ax.axvspan(0.9, 1.0, color="0.95", zorder=0)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="0.88", fontsize=8)
    fig.savefig(output, dpi=240)
    plt.close(fig)


def plot_parity(rows, output):
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    ax.plot([0.8, 100], [0.8, 100], "k--", linewidth=1.2,
            label="Predicted = measured")
    for group, (lo, hi) in enumerate(zip(PT_EDGES[:-1], PT_EDGES[1:])):
        subset = [r for r in rows if r["group"] == group]
        x = np.array([r["predicted"] for r in subset])
        y = np.array([r["measured"] for r in subset])
        limits = np.array([r["measured_ci"] for r in subset])
        ax.errorbar(x, y, yerr=np.vstack((y - limits[:, 0], limits[:, 1] - y)),
                    fmt=MARKERS[group], linestyle="none", color=COLORS[group], markersize=5,
                    capsize=1.8, alpha=0.88, label=label(lo, hi))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.8, 100)
    ax.set_ylim(0.8, 100)
    ax.set_xlabel(r"NN predicted $\sqrt{\langle\sigma_{d_0}^2\rangle}$ [$\mu$m]")
    ax.set_ylabel(r"Measured NN residual SD $\hat\sigma_{d_0}$ [$\mu$m]")
    ax.set_title(r"NN predicted versus measured $d_0$ sigma · all 4,502 test tracks")
    ax.grid(True, which="major", linestyle=":", color="0.68")
    ax.grid(True, which="minor", linestyle=":", color="0.84")
    ax.legend(loc="upper left", frameon=False, fontsize=8.5)
    ax.text(0.98, 0.05, "Each point is one pT–eta bin (≥20 tracks)",
            ha="right", va="bottom", transform=ax.transAxes, fontsize=8.5, color="0.35")
    fig.savefig(output, dpi=240)
    plt.close(fig)


def write_plot_csv(rows, kind, output):
    fields = ("pt_low_gev", "pt_high_gev", "abs_eta_low", "abs_eta_high",
              "n_tracks", "sigma_um", "bootstrap_16_um", "bootstrap_84_um")
    interval_key = "pred_ci" if kind == "predicted" else "measured_ci"
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            lo, hi = PT_EDGES[row["group"]:row["group"] + 2]
            ci = row[interval_key]
            writer.writerow({"pt_low_gev": lo,
                             "pt_high_gev": "inf" if np.isinf(hi) else hi,
                             "abs_eta_low": f"{row['eta'] - 0.05:.1f}",
                             "abs_eta_high": f"{row['eta'] + 0.05:.1f}",
                             "n_tracks": row["n"], "sigma_um": row[kind],
                             "bootstrap_16_um": ci[0], "bootstrap_84_um": ci[1]})


def main():
    pt, eta, residual, sigma = load_nn_uncertainty_sample()
    if len(pt) != 4502:
        raise ValueError("Unexpected held-out NN sample size")
    rows = summarize(pt, eta, residual, sigma)
    if sum(r["n"] for r in rows) != len(pt):
        raise ValueError("The five pT groups and eta bins do not cover every test track")
    PLOTS.mkdir(exist_ok=True)
    predicted_path = PLOTS / "nn_predicted_sigma_vs_eta_all_pt.png"
    measured_path = PLOTS / "nn_measured_residual_sigma_vs_eta_all_pt.png"
    parity_path = PLOTS / "nn_predicted_vs_measured_sigma_parity_all_pt.png"
    counts_path = HERE / "nn_all_pt_eta_bin_counts.csv"
    plot_vs_eta(rows, "predicted", predicted_path)
    plot_vs_eta(rows, "measured", measured_path)
    plot_parity(rows, parity_path)
    predicted_csv = HERE / "nn_predicted_sigma_vs_eta_all_pt.csv"
    measured_csv = HERE / "nn_measured_residual_sigma_vs_eta_all_pt.csv"
    write_plot_csv(rows, "predicted", predicted_csv)
    write_plot_csv(rows, "measured", measured_csv)
    count_columns = ("n_pt_0_30", "n_pt_30_65", "n_pt_65_100",
                     "n_pt_100_135", "n_pt_ge_135")
    by_group = {group: [r for r in rows if r["group"] == group]
                for group in range(len(count_columns))}
    if any(len(group_rows) != len(ETA_EDGES) - 1 for group_rows in by_group.values()):
        raise ValueError("A pT group is missing an eta bin")
    with counts_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("abs_eta_low", "abs_eta_high", *count_columns))
        writer.writeheader()
        for index, (lo, hi) in enumerate(zip(ETA_EDGES[:-1], ETA_EDGES[1:])):
            writer.writerow({"abs_eta_low": f"{lo:.1f}", "abs_eta_high": f"{hi:.1f}",
                             **{column: by_group[group][index]["n"]
                                for group, column in enumerate(count_columns)}})
    print(predicted_path)
    print(measured_path)
    print(parity_path)
    print(predicted_csv)
    print(measured_csv)
    print(counts_path)
    print(f"{len(rows)} bins; {sum(r['n'] for r in rows)} test tracks")


if __name__ == "__main__":
    main()
