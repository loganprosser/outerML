"""kf-next/lowpt: print a summary of a MuSim output file (uproot)"""
import sys
from collections import Counter

import numpy as np
import uproot

f = uproot.open(sys.argv[1])
h, t = f["simhits"].arrays(library="np"), f["simtracks"].arrays(library="np")
print("simhits", len(h["evt"]), "simtracks", len(t["evt"]))
print("subdet,isLower:", sorted(Counter(zip(h["subdet"].tolist(), h["isLower"].tolist())).items()))
print("pdg:", Counter(h["pdg"].tolist()), "process:", Counter(h["process"].tolist()))
p = np.sqrt(h["px"] ** 2 + h["py"] ** 2 + h["pz"] ** 2)
print("max | |p| - pabs |:", np.abs(p - h["pabs"]).max())
for i in range(8):
    print({k: round(float(h[k][i]), 4) for k in ("evt", "tpIdx", "trackId", "subdet", "layer", "isLower", "ex", "ey", "ez", "pabs", "eloss", "bz", "bx", "by")})
for i in range(4):
    print({k: round(float(t[k][i]), 4) for k in t})
print("Bz range", h["bz"].min(), h["bz"].max(), "b0z", t["b0z"][:3])
