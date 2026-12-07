"""kf-next/lowpt: the reproduction and matching checks quoted in report.md, written to checks.log.  Run: bash run.sh checks.py > checks.log"""
import pickle
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
HOL = HERE.parents[1] / "kf-holistic"
G17 = HERE.parents[1] / "l1-vs-offline" / "gun17" / "fits"
r = None
for n in "AB":
    h = np.load(HOL / f"hol_{n}_final.npz")
    r = list(map(str, h["rows"])).index("P2 pre-kink 0.08 at 8cm")
    for pre in ("mat", "mat2", "rep"):
        z = np.load(HERE / f"{pre}_{n}.npz")
        print(f"{pre}_{n} row '{z['rows'][0]}' vs kf-holistic final: max |difference| per parameter", np.nanmax(np.abs(z["res"][:, :, 0] - h["res"][:, :, r]).reshape(-1, 5), 0))
# stub detId == the muon's lower-sensor simhit detId, all test muons
import uproot
for n in "AB":
    s = uproot.open(HERE / f"musim_{n}.root")["simhits"].arrays(["evt", "tpIdx", "detId", "isLower", "pdg", "process"], library="np")
    m = (np.abs(s["pdg"]) == 13) & (s["process"] == 0) & (s["isLower"] == 1)
    ids = {}
    for e, t, d in zip(s["evt"][m].tolist(), s["tpIdx"][m].tolist(), s["detId"][m].tolist()):
        ids.setdefault(e * 1000 + t, set()).add(d)
    tot = hit = 0
    for j in pickle.load(open(G17 / f"jobs_{n}.pkl", "rb")):
        for c in j["off"]:
            for st in j["off"][c]["stubs"]:
                tot += 1
                hit += st["detId"] in ids.get(j["evt"] * 1000 + j["tp"], ())
    print(f"{n}: stubs of the official tracks whose detId is a lower-sensor simhit detId of the same muon: {hit} of {tot}")
# field-predicted turn vs Geant4 and the muon count of summ.py
import truth as TR
for n in "AB":
    h, t = TR.load(n)
    i, j, kb, kd, dphi, dphi_exp = TR.segments(h)
    lo = (np.abs(dphi_exp) > 1e-3) & (h["subdet"][i] >= 4)
    print(f"{n}: median actual / field-predicted turn on OT segments with |prediction| > 1 mrad: {np.median(dphi[lo] / dphi_exp[lo]):.5f} ({lo.sum()} segments)")
