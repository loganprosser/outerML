#!/bin/zsh
# v2: queue with re-evaluation inserted after the sweep finishes.
# The sweep process started BEFORE the truth-reconstruction fix in
# tr_common.load_bundle, so its last runs write metrics against the wrong
# truth.  reeval_all.py rewrites every metrics.json from the saved
# checkpoints with the corrected evaluation.
# Usage:  nohup ./run_after_sweep.sh > queue.log 2>&1 &

set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
TORCH=/Users/logan/Documents/dev/classe/trackDL/SimToRecoDL/venv/bin/python
CODEX=/Users/logan/Documents/dev/classe/trackDL/outerML/d0-recovery/codex/.venv/bin/python

# 1. wait for the sweep to finish
echo "[queue] waiting for run_tr_sweep.py ..."
while pgrep -f run_tr_sweep.py > /dev/null; do sleep 60; done
echo "[queue] sweep finished at $(date)"

# 2. re-evaluate ALL runs against the corrected truth
echo "[queue] starting reeval_all.py at $(date)"
$TORCH reeval_all.py
echo "[queue] reeval done at $(date)"

# 3. recipe-fairness variants (torch)
echo "[queue] starting run_tr_recipe.py at $(date)"
$TORCH run_tr_recipe.py
echo "[queue] recipe done at $(date)"

# 4. two-stage sigma head on frozen mean backbone (torch)
echo "[queue] starting run_two_stage.py at $(date)"
$TORCH run_two_stage.py
echo "[queue] two-stage done at $(date)"

# 5. export best transformer for XGB (torch)
echo "[queue] starting export_tr_for_xgb.py at $(date)"
$TORCH export_tr_for_xgb.py
echo "[queue] export done at $(date)"

# 6. XGB comparison (codex)
echo "[queue] starting xgb_tr_eval.py at $(date)"
$CODEX xgb_tr_eval.py
echo "[queue] xgb done at $(date)"

# 7. tables + plots (codex)
echo "[queue] starting make_tr_tables.py at $(date)"
$CODEX make_tr_tables.py
echo "[queue] tables done at $(date)"

echo "[queue] ALL DONE at $(date)"
