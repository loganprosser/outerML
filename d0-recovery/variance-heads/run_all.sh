#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
PYTHON="${PYTHON:-../codex/.venv/bin/python}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/outerml-variance-heads-matplotlib}"
mkdir -p "$MPLCONFIGDIR"

"$PYTHON" scripts/train_variance_heads.py
"$PYTHON" scripts/plot_pull_distributions.py
