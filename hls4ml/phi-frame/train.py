"""The fpga-config nets (its train.py and quantize.py, unchanged) with FastFit's phi input in three forms, per base input set
(ff_cl: FastFit + 4 inner-hit fits, the d0 / z0 / phi / eta pick; ff_local: FastFit + per-hit offsets, the pT pick):
  {base}          phi in the nets' frame, innermost hit at phi = 0 (as now)
  {base}_global   phi in the global frame (data.py column 63): no rotation
  {base}_nophi    no phi input
Same data, targets, learning rates, seeds, steps and fixed point as fpga-config; --quantize then adds the holdout-calibrated
fixed-point predictions (fixq) that the deck reports. FC_CODE points at a copy of fpga-config's train.py / quantize.py (default ../fpga-config).

Run from outerML (lnx4555: --device cuda):
  python hls4ml/phi-frame/train.py --hidden 8 8 --device cuda
  python hls4ml/phi-frame/train.py --hidden 16 16 --device cuda --targets d0 --sets ff_cl ff_cl_global ff_cl_nophi
  python hls4ml/phi-frame/train.py --quantize
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("FC_DATA", str(HERE / ("data" + os.environ.get("PF_TAG", ""))))  # run_reco.sh: data_reco/
os.environ.setdefault("FC_RUNS", str(HERE / "runs"))  # run3.sh: runs10/
sys.path.insert(0, os.environ.get("FC_CODE", str(HERE.parent / "fpga-config")))
import train  # noqa: E402

if os.environ.get("PHI_SEEDS"):  # run3.sh: 10 fresh seeds instead of fpga-config's 3
    train.SEEDS = tuple(int(s) for s in os.environ["PHI_SEEDS"].split(","))

GLOBAL = 63  # X column of FastFit's phi in the global frame (data.py)
train.N_COL = 64
for base in ("ff_cl", "ff_local"):
    cols = train.SETS[base]
    train.SETS[f"{base}_global"] = [GLOBAL if c == 2 else c for c in cols]
    train.SETS[f"{base}_nophi"] = [c for c in cols if c != 2]
ARMS = [f"{b}{s}" for b in ("ff_cl", "ff_local") for s in ("", "_global", "_nophi")]

if __name__ == "__main__":
    if "--quantize" in sys.argv:
        sys.argv.remove("--quantize")
        import quantize
        quantize.DATA = {k: dict(v) for k, v in quantize.DATA.items()}  # read before Linux forks the pool (shared npz handles)
        quantize.main()
    else:
        if "--sets" not in sys.argv:
            sys.argv += ["--sets", *ARMS]
        train.main()
