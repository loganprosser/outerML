#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export UV_CACHE_DIR="${TMPDIR:-/tmp}/outerml-uv-cache"
export MPLCONFIGDIR="${TMPDIR:-/tmp}/outerml-matplotlib"
uv run python scripts/prepare_dataset.py
uv run python scripts/run_sweep.py
uv run python scripts/plot_results.py
uv run python scripts/train_dxy_calibrator.py
uv run python scripts/plot_learned_dxy.py
uv run python scripts/benchmark_outer_circle_methods.py
uv run python scripts/plot_outer_circle_benchmark.py
uv run python scripts/benchmark_outer_kalman.py
uv run python scripts/plot_outer_diagnostics.py
uv run python scripts/benchmark_high_pt_dxy.py
uv run python scripts/plot_high_pt_dxy.py
uv run python scripts/benchmark_ngboost_dxy.py
uv run python scripts/plot_ngboost_dxy.py
uv run python scripts/benchmark_xgboost_dxy.py
uv run python scripts/benchmark_all_triplets_dxy.py
uv run python scripts/benchmark_kalman_feature_xgboost.py
uv run python scripts/plot_kalman_feature_xgboost.py
uv run python scripts/plot_novel_method_summary.py
uv run python scripts/benchmark_hit_feeding.py
uv run python scripts/plot_hit_feeding.py
uv run python scripts/plot_circle_dxy_vs_energy.py
uv run python scripts/plot_optimal_outer_hit_gain.py
uv run python scripts/benchmark_outer_sensor_fallback.py
uv run python scripts/plot_outer_lower_radius_fallback.py
uv run python scripts/benchmark_all_layer_sensor_preferences.py
uv run python scripts/plot_all_layer_sensor_preferences.py
uv run python scripts/plot_best_outer_dxy_vs_energy.py
uv run python scripts/plot_empirical_pulls.py
