"""Alignment control + CRLB summary. (1) the 'stated' fits here reproduce best_vs_sim_reco.npz's 'R2 chosen' per track on the same 12,126 test tracks (same truth);
(2) crlb_summary.json: 1 sigma of the Cramer-Rao floors per group. usage (run.sh): final_checks.py"""
import json
import numpy as np
import crlb
import evalhm as E
import evaluate as EV
import hmfit as HF

R = np.load(HF.HERE.parent / "best_vs_sim_reco.npz")
for split in ("test_disp", "test_prompt"):
    Er, d = E.errors("stated", split)
    for c in ("pt", "eta", "d0", "z0"):
        assert np.allclose(R[f"{split}|truth|{c}"], d[c]), (split, c)
    worst = max(np.abs(Er["R2 chosen"][t] - R[f"{split}|R2 chosen|{t}"]).max() for t in EV.TARGETS)
    print(f"{split}: truth identical; max |error here - best_vs_sim_reco 'R2 chosen'| over 5 parameters, all tracks: {worst:.3g}")
json.dump(crlb.summary(["stated", "cls", "cls+fpga"]), open(HF.HERE / "crlb_summary.json", "w"), indent=1)
