"""fpga-config/train.py on the G-based reco datasets (swap.py): 81 input columns and this study's input sets. 'ff' is now the G fit.
  ff_local_cl     : G + per-hit offsets from the FastFit helix + inner-hit fits (the truth-hit study's best)
  ff_local_cl_eq  : + per-hit error ellipse size (which coordinate is coarse) and the W, G chi2/ndf
  ff_all          : + FastFit and W relative to G
Same arguments as train.py. Run from outerML on lnx4555:
  FC_DATA=data_recog FC_RUNS=runs_recog FC_CLIP_WIDTHS=75 ../venv/bin/python hls4ml/reco/reco-study/train_g.py --hidden 16 16 --device cuda
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "fpga-config"))
import train as T  # noqa: E402

T.N_COL = 81
LOCAL, FFO, WO, E, Q = list(range(35, 59)), list(range(63, 68)), list(range(68, 73)), list(range(73, 79)), [79, 80]
T.SETS |= {"ff_local_cl_eq": T.FF + LOCAL + T.CL + E + Q, "ff_all": T.FF + LOCAL + T.CL + FFO + WO + E + Q}
STUDY_SETS = ("ff", "ff_local_cl", "ff_local_cl_eq", "ff_all")

if __name__ == "__main__":
    if "--sets" not in sys.argv:
        sys.argv += ["--sets", *STUDY_SETS]
    T.main()
