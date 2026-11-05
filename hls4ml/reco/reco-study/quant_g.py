"""fpga-config/quantize.py for the runs of train_g.py (same environment variables). Run from outerML:
  FC_DATA=data_recog FC_RUNS=runs_recog ../venv/bin/python hls4ml/reco/reco-study/quant_g.py "16x16/*.json"
"""
import train_g  # noqa: F401  (81 columns and the study's input sets, before quantize imports train)
import quantize

if __name__ == "__main__":
    quantize.main()
