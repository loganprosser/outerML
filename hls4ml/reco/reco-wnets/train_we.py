"""train_wf.py with data_recowe (140 columns = data_recowf + wfeat_err.py's 31) and the error-aware input sets. train.py unchanged.
Columns: 0-108 as train_wf.py; 109-112 weighted inner fits; 113-124 pulls; 125-139 W error matrix (5 log10 sigma + 10 correlations).
  D_w = B + weighted inner fits | E2_w = B + residuals + weighted inner fits | C_p = B + pulls | B_cov = B + W error matrix
  ALL = E2 + weighted inner fits + pulls + W error matrix
Seeds: default 42, 1337, 2024; env FC_SEEDS (comma separated) for others (1001..1007 give the other 7 of the 10).
Run from outerML: FC_DATA=data_recowe FC_RUNS=runs_recowe FC_CLIP_WIDTHS=75 PYTHONPATH=small-NN:small-NN/z0d0_64x64:hls4ml/reco/reco-wnets ../venv/bin/python hls4ml/reco/reco-wnets/train_we.py --hidden 8 8 --device cuda
"""
import os
import sys

import train_wf as TW

T = TW.T
T.N_COL = 140
INW, PUL, COV = list(range(109, 113)), list(range(113, 125)), list(range(125, 140))
B, RES, INN = TW.B, TW.RES, TW.INN
NEW = {"D_w": B + INW, "E2_w": B + RES + INW, "C_p": B + PUL, "B_cov": B + COV, "ALL": B + RES + INN + INW + PUL + COV}
T.SETS |= NEW
if "FC_SEEDS" in os.environ:
    T.SEEDS = tuple(int(s) for s in os.environ["FC_SEEDS"].split(","))

if __name__ == "__main__":
    sys.argv += ["--sets", *NEW]
    T.main()
