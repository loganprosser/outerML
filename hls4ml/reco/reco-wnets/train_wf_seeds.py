"""train_wf.py with other seeds (env FC_SEEDS, comma separated; default 1001..1007) on the eligible input sets only, so that with the first
3 seeds (42, 1337, 2024) there are 10 per (set, size, target, lr). train.py is unchanged (its SEEDS global is replaced).
Run from outerML:  FC_DATA=data_recowf FC_RUNS=runs_recowf FC_CLIP_WIDTHS=75 ../venv/bin/python hls4ml/reco/reco-wnets/train_wf_seeds.py --hidden 8 8 --device cuda
"""
import os
import sys

import train_wf as TW

TW.T.SEEDS = tuple(int(s) for s in os.environ.get("FC_SEEDS", "1001,1002,1003,1004,1005,1006,1007").split(","))

if __name__ == "__main__":
    sys.argv += ["--sets", *TW.ELIGIBLE]
    TW.T.main()
