"""Plot the high-pT outer-only d0 benchmark."""

from __future__ import annotations

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import common


def main() -> None:
    with (common.RESULTS_DIR / "high_pt_outer_dxy_benchmark.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    rows.sort(key=lambda row: float(row["pearson_r"]))
    values = [float(row["pearson_r"]) for row in rows]
    labels = [row["method"].replace("_", " ") for row in rows]
    errors = [
        [value - float(row["event_bootstrap_r_low"]) for row, value in zip(rows, values)],
        [float(row["event_bootstrap_r_high"]) - value for row, value in zip(rows, values)],
    ]
    colors = ["tab:green" if "vertex" in row["method"] else ("tab:red" if "extra_trees" in row["method"] else "tab:blue") for row in rows]
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    bars = ax.barh(labels, values, color=colors, xerr=errors, capsize=3)
    ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set(xlabel="Pearson r(predicted d0, true d0)", title="High-pT (>130 GeV), outer-detector-only d0")
    ax.set_xlim(0.65, 0.88)
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(common.PLOTS_DIR / "high_pt_outer_dxy_benchmark.png", dpi=170)
    print("Wrote high-pT outer-only d0 benchmark plot")


if __name__ == "__main__":
    main()

