"""fpga-config/quantize.py for the runs of train_wf.py. Run from outerML:
  FC_DATA=data_recowf FC_RUNS=runs_recowf ../venv/bin/python hls4ml/reco/reco-wnets/quant_wf.py "8x8/*.json"
"""
import train_wf  # noqa: F401  (109 columns and the study's input sets, before quantize imports train)
import quantize

if __name__ == "__main__":
    quantize.main()
