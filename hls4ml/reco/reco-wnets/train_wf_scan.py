"""train_wf.py for the size scan: sets A, B, C, E2, F with 10 seeds (42, 1337, 2024, 1001-1007); train.py unchanged (SEEDS global replaced).
Run from outerML:  FC_DATA=data_recowf FC_RUNS=runs_recowf FC_CLIP_WIDTHS=75 ../venv/bin/python hls4ml/reco/reco-wnets/train_wf_scan.py --hidden 64 64 --device cuda
"""
import sys

import train_wf as TW

TW.T.SEEDS = (42, 1337, 2024) + tuple(range(1001, 1008))
SCAN_SETS = ("A", "B", "C", "E2", "F")

if __name__ == "__main__":
    sys.argv += ["--sets", *SCAN_SETS]
    TW.T.main()
