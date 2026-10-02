"""Summary plot of the new outer-only d0 method search."""

from __future__ import annotations

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import common


def rows(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def value(table, method, population=None):
    return float(next(row for row in table if row["method"] == method and (population is None or row.get("population") == population))["pearson_r"])


def main() -> None:
    circle = rows(common.RESULTS_DIR / "outer_only_circle_method_benchmark.csv")
    ngboost = rows(common.RESULTS_DIR / "ngboost_outer_dxy_benchmark.csv")
    xgboost = rows(common.RESULTS_DIR / "xgboost_outer_dxy_benchmark.csv")
    triplets = rows(common.RESULTS_DIR / "all_triplets_outer_dxy_benchmark.csv")
    methods = [
        ("Kasa circle", value(circle, "kasa_circle")),
        ("histogram boost, global circle", value(circle, "hist_global_circle")),
        ("NGBoost Normal", value(ngboost, "ngboost_normal", "all")),
        ("Extra Trees, subset circles", value(circle, "extra_trees_circle_ensemble")),
        ("robust XGBoost, subset circles", value(xgboost, "xgboost_pseudo_huber", "all")),
        ("robust XGBoost, all triplet circles", value(triplets, "xgboost_all_distinct_triplets", "all")),
    ]
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    bars = ax.barh([name for name, _ in methods], [score for _, score in methods], color=["tab:blue"] + ["tab:red"] * 5)
    ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set(xlabel="Pearson r(predicted d0, true d0)", title="Outer-only d0: progression of circle-based methods")
    ax.set_xlim(0, 0.66)
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(common.PLOTS_DIR / "novel_outer_dxy_method_summary.png", dpi=170)
    print("Wrote novel-method summary plot")


if __name__ == "__main__":
    main()

