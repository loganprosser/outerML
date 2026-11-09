"""The deck's sim-hit nets on the displaced muon test tracks (best_vs_sim.sim_errors) -> sim_errors.npz for limits.py.
Run on the Mac (the sim-hit runs live only there):  python hls4ml/reco/reco-limits/sim_errors.py"""
from pathlib import Path

import numpy as np

import best_vs_sim as B

MP = B.load("deck_plots", B.HERE.parent / "hits-deck" / "make_plots.py")
d = dict(np.load(B.FC / "data" / "test_disp.npz"))
S = B.sim_errors(MP, MP.module("fc_train", MP.FC / "train.py"), d, "disp")
np.savez_compressed(Path(__file__).resolve().parent / "sim_errors.npz", **S, **{f"truth_{c}": d[c] for c in ("pt", "eta", "d0", "z0", "c_t")})
print({t: round(MP.s68(S[t]), 4) for t in S})
