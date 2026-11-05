"""How large a net does it take to recover the track parameters from the reco hits without the weighted fit? fpga-config/train.py on
the FastFit-based reco datasets (data_recofit): inputs FastFit + per-hit offsets from the FastFit helix + inner-hit fits + per-hit
error-ellipse size (which coordinate is coarse); none of the W / G fit outputs. One input set, all five targets, sizes 16x16..256x256.
Run from outerML on lnx4555:
  FC_DATA=data_recofit FC_RUNS=runs_recoscan FC_CLIP_WIDTHS=75 ../venv/bin/python hls4ml/reco/reco-study/scan.py --hidden 64 64 --device cuda
"""
import sys

import train_g

T = train_g.T
T.SETS["ff_local_cl_e"] = T.FF + train_g.LOCAL + T.CL + train_g.E

if __name__ == "__main__":
    sys.argv += ["--sets", "ff_local_cl_e"]
    T.main()
