"""Phase 2 of PLAN.md: fpga-config/train.py (same recipe, batched on one GPU), pointed at next-tests/data (features.py columns)
and the input sets of features.SETS. Writes next-tests/runs/{hidden}/{target}_{set}_lr{lr}_seed{seed}.{npz,json}.

Run from outerML, one call per GPU:
  python hls4ml/next-tests/train_views.py --hidden 16 16 --targets d0 --sets d0_A d0_B ... --device cuda:0 --steps 300000
"""
import importlib.util
from pathlib import Path

import features

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("fc_train", HERE.parent / "fpga-config" / "train.py")
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)
T.HERE, T.N_COL, T.SETS = HERE, features.N_COL, features.SETS

if __name__ == "__main__":
    T.main()
