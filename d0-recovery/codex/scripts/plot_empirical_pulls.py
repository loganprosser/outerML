"""Replace scalar 'pull' charts with held-out standardized-residual histograms.

These fits have no per-track covariance. A disjoint calibration subset of the
validation events supplies a residual SD for each method/selection; the other
events supply the distributions. This is an empirical scale check, not a
detector-resolution pull.
"""

from __future__ import annotations

import csv
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "outerml-empirical-pulls-mpl"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import common


PT_EDGES = (0, 50, 100, 150, 200)
PULL_EDGES = np.linspace(-5, 5, 61)
COLORS = ("#327e9a", "#c7833c", "#8b5e9e")


def calibration_masks() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = common.load_tracks()
    with np.load(common.DATA_DIR / "train_val_split.npz") as split:
        validation = split["val_idx"]
    event = data["ids"][validation, 0]
    unique = np.unique(event)
    rng = np.random.default_rng(20260925)
    rng.shuffle(unique)
    calibration = np.isin(event, unique[: round(0.4 * len(unique))])
    return calibration, ~calibration, 1.0 / np.abs(data["truth"][validation, 0])


def read_predictions() -> dict[str, dict[str, np.ndarray]]:
    results = common.RESULTS_DIR
    sources: dict[str, dict[str, np.ndarray]] = {}
    for name in (
        "fit_predictions", "all_triplets_outer_dxy_predictions",
        "kalman_feature_xgboost_predictions", "all_layer_sensor_preference_predictions",
        "outer_lower_radius_fallback_predictions", "hit_feeding_predictions",
    ):
        with np.load(results / f"{name}.npz") as saved:
            sources[name] = {key: saved[key].copy() for key in saved.files}
    return sources


def standard_normal(x: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * x * x) / np.sqrt(2 * np.pi)


def make_figure(
    filename: str,
    title: str,
    panels: list[tuple[str, np.ndarray, list[tuple[str, np.ndarray, np.ndarray]]]],
    calibration: np.ndarray,
    evaluation: np.ndarray,
    metric_rows: list[dict],
) -> None:
    ncols = 2 if len(panels) > 1 else 1
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.4 * ncols, 3.8 * nrows), squeeze=False, constrained_layout=True)
    for ax, (panel_name, selected, methods) in zip(axes.flat, panels):
        x_grid = np.linspace(-5, 5, 401)
        ax.plot(x_grid, standard_normal(x_grid), color="black", linestyle="--", linewidth=1.7, label="N(0, 1)")
        for method_index, (method_name, truth, predicted) in enumerate(methods):
            valid = selected & np.isfinite(truth) & np.isfinite(predicted)
            cal = valid & calibration
            test = valid & evaluation
            residual_cal = predicted[cal] - truth[cal]
            residual_test = predicted[test] - truth[test]
            if len(residual_cal) < 20 or len(residual_test) < 20:
                continue
            sigma = float(np.std(residual_cal, ddof=1))
            if sigma <= 0 or not np.isfinite(sigma):
                continue
            pulls = residual_test / sigma
            density = np.histogram(pulls, bins=PULL_EDGES)[0] / (len(pulls) * np.diff(PULL_EDGES))
            ax.stairs(density, PULL_EDGES, color=COLORS[method_index], linewidth=1.9,
                      label=f"{method_name} (n={len(pulls):,})")
            metric_rows.append({
                "figure": filename, "panel": panel_name, "method": method_name,
                "n_calibration": len(residual_cal), "n_evaluation": len(residual_test),
                "sigma_calibration_um": sigma,
                "pull_mean": float(np.mean(pulls)),
                "pull_rms": float(np.sqrt(np.mean(pulls**2))),
                "coverage_1sigma": float(np.mean(np.abs(pulls) <= 1)),
                "coverage_2sigma": float(np.mean(np.abs(pulls) <= 2)),
                "fraction_outside_plot": float(np.mean(np.abs(pulls) > 5)),
            })
        ax.set(title=panel_name, xlabel="u = (fit − truth) / s_cal",
               ylabel="Probability density", xlim=(-5, 5))
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, fontsize=8)
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    fig.suptitle(title, fontsize=14)
    fig.savefig(common.PLOTS_DIR / filename, dpi=180)
    plt.close(fig)


def pt_panels(pt: np.ndarray, methods: list[tuple[str, np.ndarray, np.ndarray]]) -> list:
    return [
        (f"{low}–{high} GeV true pT", (pt >= low) & (pt < high if high < 200 else pt <= high), methods)
        for low, high in zip(PT_EDGES[:-1], PT_EDGES[1:])
    ]


def main() -> None:
    calibration, evaluation, pt = calibration_masks()
    sources = read_predictions()
    metric_rows: list[dict] = []

    fit = sources["fit_predictions"]
    truth = fit["truth"][:, 3] * 1e4
    for source_name, truth_key in (
        ("all_triplets_outer_dxy_predictions", "truth_dxy_um"),
        ("kalman_feature_xgboost_predictions", "truth_dxy_um"),
        ("outer_lower_radius_fallback_predictions", "truth_d0_um"),
        ("all_layer_sensor_preference_predictions", "truth"),
        ("hit_feeding_predictions", "truth"),
    ):
        source_truth = sources[source_name][truth_key]
        if source_truth.ndim == 2:
            source_truth = source_truth[:, 3] * 1e4
        if not np.array_equal(source_truth, truth):
            raise ValueError(f"{source_name} is not aligned with fit_predictions")
    full = fit["algebraic_circle__cutoff_0.0000"][:, 3] * 1e4
    outer = fit["algebraic_circle__cutoff_19.4994"][:, 3] * 1e4
    both = [("full detector", truth, full), ("outer only", truth, outer)]
    make_figure("circle_fit_dxy_pull_vs_energy.png", "Empirical pull plots for circle-fit d₀ by true pT",
                pt_panels(pt, both), calibration, evaluation, metric_rows)
    make_figure("circle_fit_dxy_pull_vs_energy_gaussian.png", "Circle-fit d₀ standardized errors, all pT",
                [("All pT", np.ones(len(pt), dtype=bool), both)], calibration, evaluation, metric_rows)

    shown = (0.0, 19.4994, 44.3939, 60.3366)
    cutoff_panels = []
    for cutoff in shown:
        key = f"algebraic_circle__cutoff_{cutoff:.4f}"
        cutoff_panels.append((f"r ≥ {cutoff:.1f} cm", np.ones(len(pt), dtype=bool),
                              [("Kasa", truth, fit[key][:, 3] * 1e4)]))
    make_figure("circle_fit_dxy_pull_vs_cutoff.png", "Empirical pull plots for circle-fit d₀ by radius cutoff",
                cutoff_panels, calibration, evaluation, metric_rows)

    best = sources["all_triplets_outer_dxy_predictions"]
    make_figure("best_outer_only_dxy_pull_by_energy.png", "Outer XGBoost d₀ standardized errors by pT",
                pt_panels(pt, [("XGBoost", best["truth_dxy_um"], best["xgboost_all_distinct_triplets"])]),
                calibration, evaluation, metric_rows)

    hybrid = sources["kalman_feature_xgboost_predictions"]
    hybrid_methods = [("triplets", hybrid["truth_dxy_um"], hybrid["baseline_all_triplets"]),
                      ("+ Kalman", hybrid["truth_dxy_um"], hybrid["all_triplets_plus_all_kalman_features"])]
    make_figure("kalman_feature_xgboost_pull_by_energy.png", "XGBoost d₀ standardized errors by pT",
                pt_panels(pt, hybrid_methods), calibration, evaluation, metric_rows)

    sensor = sources["all_layer_sensor_preference_predictions"]
    sensor_truth = sensor["truth"][:, 3] * 1e4
    sensor_methods = [("lower preferred", sensor_truth, sensor["lower_preferred_all_layers"][:, 3] * 1e4),
                      ("trained preference", sensor_truth, sensor["training_optimal_all_layers"][:, 3] * 1e4)]
    make_figure("all_layer_sensor_preference_dxy_pull_by_energy.png", "Sensor-choice d₀ standardized errors by pT",
                pt_panels(pt, sensor_methods), calibration, evaluation, metric_rows)

    feeding = sources["hit_feeding_predictions"]
    feeding_truth = feeding["truth"][:, 3] * 1e4
    feeding_methods = [("all outer hits", feeding_truth, feeding["outer_only__all_available"][:, 3] * 1e4),
                       ("selected triplet", feeding_truth, feeding["outer_only__first_2_plus_farthest"][:, 3] * 1e4)]
    make_figure("outer_only_optimal_hit_dxy_pull_by_energy.png", "Hit-selection d₀ standardized errors by pT",
                pt_panels(pt, feeding_methods), calibration, evaluation, metric_rows)

    fallback = sources["outer_lower_radius_fallback_predictions"]
    fallback_truth = fallback["truth_d0_um"]
    fallback_panels = []
    for cutoff in (19.4994, 60.3366, 77.3509, 97.1550):
        fallback_panels.append((
            f"preferred r ≥ {cutoff:.1f} cm", np.ones(len(pt), dtype=bool),
            [("strict", fallback_truth, fallback[f"strict__cutoff_{cutoff:.4f}"]),
             ("fallback", fallback_truth, fallback[f"fallback__cutoff_{cutoff:.4f}"])],
        ))
    make_figure("outer_lower_radius_fallback_dxy_pull_vs_cutoff.png", "Fallback d₀ standardized errors by cutoff",
                fallback_panels, calibration, evaluation, metric_rows)

    with (common.RESULTS_DIR / "empirical_pull_metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metric_rows[0]))
        writer.writeheader()
        writer.writerows(metric_rows)
    print(f"Wrote {len(metric_rows)} held-out distributions in eight figures")


if __name__ == "__main__":
    main()
