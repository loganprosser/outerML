"""fpga-config/train.py on data_recowf (W base, + W-anchored residuals and inner fits; wfeat.py): 109 columns and the input sets of the
feature study. Columns: 0-4 W; 35-58 old FastFit-anchored residuals; 59-62 old FastFit-anchored inner fits; 63-67 FastFit - W;
73-78 per-hit log10 long error axis; 79 W chi2/ndf (80 = G chi2/ndf, not used by the eligible sets); 81-104 residuals from W; 105-108 inner fits from W.
  A = W | B = A + E + W chi2 | C = B + res | D = B + inner | E2 = B + res + inner | F = E2 + FastFit - W | O = B + old residuals + old inner fits
  references (use G: not eligible): ff_local_cl_eq, ff_all of reco-study/train_g.py
Run from outerML:  FC_DATA=data_recowf FC_RUNS=runs_recowf FC_CLIP_WIDTHS=75 ../venv/bin/python hls4ml/reco/reco-wnets/train_wf.py --hidden 8 8 --device cuda
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reco-study"))
import train_g  # noqa: E402  (fpga-config/train.py as T, with its 81 columns and ff_local_cl_eq, ff_all)

T = train_g.T
T.N_COL = 109
FF, E, Q = T.FF, list(range(73, 79)), [79]
RES, INN, FFO, OLD = list(range(81, 105)), list(range(105, 109)), list(range(63, 68)), list(range(35, 63))
B = FF + E + Q
NEW = {"A": FF, "B": B, "C": B + RES, "D": B + INN, "E2": B + RES + INN, "F": B + RES + INN + FFO, "O": B + OLD}
ELIGIBLE = tuple(NEW)
REFS = ("ff_local_cl_eq", "ff_all")
T.SETS |= NEW
STUDY_SETS = ELIGIBLE + REFS

if __name__ == "__main__":
    if "--sets" not in sys.argv:
        sys.argv += ["--sets", *STUDY_SETS]
    T.main()
