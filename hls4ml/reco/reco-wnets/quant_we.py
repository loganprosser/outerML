"""fpga-config/quantize.py for the runs of train_we.py (140 columns). Run from outerML:
  FC_DATA=data_recowe FC_RUNS=runs_recowe ../venv/bin/python hls4ml/reco/reco-wnets/quant_we.py "8x8/*.json"
"""
import train_we  # noqa: F401  (140 columns and the input sets, before quantize imports train)
import quantize

if __name__ == "__main__":
    quantize.main()
