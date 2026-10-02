"""Plot NGBoost correlation and uncertainty-selection tradeoffs."""

from __future__ import annotations

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import common


def main() -> None:
    with (common.RESULTS_DIR / "ngboost_outer_dxy_benchmark.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    fig, ax = plt.subplots(figsize=(8, 5))
    for method, color in (("ngboost_normal", "tab:purple"), ("ngboost_laplace", "tab:green")):
        selected = [row for row in rows if row["method"] == method and row["population"] == "lowest_predicted_uncertainty"]
        baseline = next(row for row in rows if row["method"] == method and row["population"] == "all")
        selected.append(baseline)
        selected.sort(key=lambda row: float(row["coverage"]))
        ax.plot(
            [100 * float(row["coverage"]) for row in selected],
            [float(row["pearson_r"]) for row in selected],
            marker="o",
            linewidth=2,
            color=color,
            label=method.replace("_", " "),
        )
    ax.axhline(0.590, color="tab:red", linestyle="--", label="Extra Trees circle ensemble")
    ax.set(
        xlabel="tracks retained by NGBoost uncertainty (%)",
        ylabel="Pearson r(predicted d0, true d0)",
        title="Outer-only NGBoost: correlation versus retained-track coverage",
    )
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(common.PLOTS_DIR / "ngboost_dxy_correlation_vs_coverage.png", dpi=170)
    print("Wrote NGBoost coverage plot")


if __name__ == "__main__":
    main()

