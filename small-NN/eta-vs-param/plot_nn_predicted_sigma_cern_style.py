"""NN predicted d0 sigma for the 1, 10, 100 GeV ±5% CERN-style windows."""

from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from paired_nn_tracks import load_nn_uncertainty_sample
from plot_nn_cern_style import ETA_EDGES, CENTERS_GEV, RELATIVE_HALF_WIDTH, BOOTSTRAPS

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "plots/nn_predicted_sigma_vs_eta_fixed_pt.png"
CSV_OUTPUT = HERE / "nn_predicted_sigma_vs_eta_fixed_pt.csv"


def main():
    pt, eta, _, sigma = load_nn_uncertainty_sample()
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    rng = np.random.default_rng(42)
    rows = []
    for elo, ehi in zip(ETA_EDGES[:-1], ETA_EDGES[1:]):
        rows.append({"pt_center_gev": 1, "pt_low_gev": 0.95, "pt_high_gev": 1.05,
                     "abs_eta_low": f"{elo:.1f}", "abs_eta_high": f"{ehi:.1f}",
                     "n_tracks": 0, "sigma_um": "", "bootstrap_16_um": "",
                     "bootstrap_84_um": ""})
    for center, color in ((10, "#1947e5"), (100, "#db2525")):
        selected = np.abs(pt - center) <= center * RELATIVE_HALF_WIDTH
        xs, widths, lows, highs, counts = [], [], [], [], []
        for elo, ehi in zip(ETA_EDGES[:-1], ETA_EDGES[1:]):
            values = sigma[selected & (eta >= elo) & (eta < ehi)]
            n = len(values)
            xs.append((elo + ehi) / 2)
            counts.append(n)
            widths.append(np.sqrt(np.mean(values**2)) if n else np.nan)
            if n >= 10:
                indices = rng.integers(0, n, (BOOTSTRAPS, n))
                boot = np.sqrt(np.mean(values[indices]**2, axis=1))
                interval = np.quantile(boot, (0.16, 0.84))
                lows.append(interval[0])
                highs.append(interval[1])
            else:
                lows.append(np.nan)
                highs.append(np.nan)
            rows.append({"pt_center_gev": center,
                         "pt_low_gev": center * (1 - RELATIVE_HALF_WIDTH),
                         "pt_high_gev": center * (1 + RELATIVE_HALF_WIDTH),
                         "abs_eta_low": f"{elo:.1f}", "abs_eta_high": f"{ehi:.1f}",
                         "n_tracks": n,
                         "sigma_um": widths[-1] if n else "",
                         "bootstrap_16_um": lows[-1] if n >= 10 else "",
                         "bootstrap_84_um": highs[-1] if n >= 10 else ""})
        x, y = np.asarray(xs), np.asarray(widths)
        if center == 10:
            ax.plot(x, y, "s--", color=color, markerfacecolor="white",
                    markersize=4.5, linewidth=1.4,
                    label=rf"$p_T \approx 10$ GeV (±5%, $N={selected.sum()}$; sparse)")
        else:
            lower, upper = np.asarray(lows), np.asarray(highs)
            valid = np.isfinite(y)
            ax.errorbar(x[valid], y[valid],
                        yerr=np.vstack((y[valid] - lower[valid], upper[valid] - y[valid])),
                        fmt="s-", color=color, markersize=4.5, linewidth=1.6,
                        capsize=2.5,
                        label=rf"$p_T \approx 100$ GeV (±5%, $N={selected.sum()}$)")
        print(f"{center} GeV ±5%: {selected.sum()} tracks; eta counts: {counts}")

    ax.set_yscale("log")
    ax.set_xlim(0, 4)
    ax.set_ylim(1, 5000)
    ax.set_xticks(np.arange(0, 4.1, 0.5))
    ax.set_xlabel(r"True $|\eta|$")
    ax.set_ylabel(r"NN predicted $\sqrt{\langle\sigma_{d_0}^2\rangle}$ [$\mu$m]")
    ax.set_title(r"Predicted transverse impact parameter sigma — nearly constant $p_T$")
    ax.grid(True, which="major", linestyle=":", color="0.68")
    ax.grid(True, which="minor", axis="y", linestyle=":", color="0.84")
    ax.axvline(0.9, color="0.55", linestyle="--", linewidth=0.8)
    ax.text(1.1, 4, r"No tracks beyond $|\eta|=0.9$ in this sample",
            color="0.4", fontsize=9)
    ax.text(1.1, 7, "10 GeV: 2–5 tracks/bin; no error bars",
            color="#1947e5", fontsize=8.5)
    handles, labels = ax.get_legend_handles_labels()
    unavailable = Line2D([], [], linestyle="none", marker="none")
    ax.legend([unavailable, *handles],
              [r"$p_T\approx1$ GeV: unavailable (no tracks within ±5%)", *labels],
              loc="upper left", frameon=False, fontsize=9)
    OUTPUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUTPUT, dpi=240)
    plt.close(fig)
    with CSV_OUTPUT.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(OUTPUT)
    print(CSV_OUTPUT)
    print(f"1 GeV ±5%: {(np.abs(pt - 1) <= RELATIVE_HALF_WIDTH).sum()} tracks")


if __name__ == "__main__":
    main()
