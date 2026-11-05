"""fpga-config/bdt.py on the G-based reco datasets: same targets (corrections to G), inputs from train_g.py, fixed point as conifer.
Run from outerML (FC_DATA, FC_CLIP_WIDTHS as for train_g.py):
  FC_DATA=data_recog FC_CLIP_WIDTHS=75 ../venv/bin/python hls4ml/reco/reco-study/bdt_g.py --nthread 40
"""
import train_g  # noqa: F401
import bdt

bdt.BDT_SETS = ("ff", "ff_local_cl_eq", "ff_all")

if __name__ == "__main__":
    bdt.main()
