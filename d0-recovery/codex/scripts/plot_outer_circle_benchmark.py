"""Plot the outer-only circle-method benchmark, ranked by correlation."""

from __future__ import annotations

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import common


def main() -> None:
    with (common.RESULTS_DIR / "outer_only_circle_method_benchmark.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    rows.sort(key=lambda row: float(row["pearson_r"]))
    labels = [row["method"].replace("_", " ") for row in rows]
    values = [float(row["pearson_r"]) for row in rows]
    errors = [
        [value - float(row["event_bootstrap_r_low"]) for row, value in zip(rows, values)],
        [float(row["event_bootstrap_r_high"]) - value for row, value in zip(rows, values)],
    ]
    colors = ["tab:red" if "ensemble" in row["method"] else "tab:blue" for row in rows]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    bars = ax.barh(labels, values, color=colors, xerr=errors, capsize=3)
    ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set(xlabel="Pearson r(predicted d0, true d0)", title="Outer-detector-only d0: simple circle-based methods")
    ax.set_xlim(min(-0.05, min(values) - 0.05), max(values) + 0.08)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(common.PLOTS_DIR / "outer_only_circle_method_benchmark.png", dpi=170)
    print("Wrote outer-only circle benchmark plot")


if __name__ == "__main__":
    main()
