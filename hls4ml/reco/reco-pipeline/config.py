"""Reco-hit pipeline configuration: samples, selections, where outputs go. Every stage imports this; nothing else is configured by env vars."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"  # on lnx4555: claude_autorun/outerML/hls4ml/reco/reco-pipeline/out
STEP = 20  # events per uproot chunk (ttbar PU200 events are ~240k clusters each)
NTUPLES = Path("/data2/segmentlinking/CMSSW_12_2_0_pre2")

SAMPLES = {
    # the sample of every study so far: SimToRecoDL/rootToCSV.py without the |eta| cut
    "muongun": dict(path=NTUPLES / "trackingNtuple_10mu_pt_0p5_50.root",
                    select=lambda d, e, t: abs(d["sim_pdgId"][e][t]) == 13 and d["sim_q"][e][t] != 0 and d["sim_pt"][e][t] >= 1.9),
    # every in-time charged tracking particle the L1 track trigger is meant to find
    "ttbar_pu200": dict(path=NTUPLES / "trackingNtuple_ttbar_PU200.root",
                        select=lambda d, e, t: d["sim_q"][e][t] != 0 and d["sim_pt"][e][t] >= 2.0 and abs(d["sim_eta"][e][t]) < 2.4
                        and d["sim_bunchCrossing"][e][t] == 0),
}
