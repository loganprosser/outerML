"""Build the per-module constant table (modtab.pkl) from the gun17 jobs and check it: window contains every stub bend, shift is a per-module constant,
x axis consistent, geometry covariance == offline rechit covariance.  Writes modtab.pkl + build_tables.log content to stdout."""
import pickle
import sys
from pathlib import Path

import numpy as np

import common as K

G17 = Path("/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/l1-vs-offline/gun17/fits")
HERE = Path(__file__).resolve().parent
jobs = pickle.load(open(G17 / "jobs_A.pkl", "rb")) + pickle.load(open(G17 / "jobs_B.pkl", "rb"))
T = K.build_module_table(jobs)
print("modules", len(T), "barrel", sum(t["barrel"] for t in T.values()))
print("shift: max over modules of the largest |stub - module median| [cm]:", max(t["shift_sd"] for t in T.values()), " x-axis spread max", max(t["xspread"] for t in T.values()))
sh = np.array([[np.linalg.norm(t["shift"]) * 1e4, t["barrel"], t["ps"]] for t in T.values()])
for b in (1, 0):
    for ps in (1, 0):
        m = (sh[:, 1] == b) & (sh[:, 2] == ps)
        print(f"  barrel={b} ps={ps}: n {m.sum()}, |Lorentz shift| um: median {np.median(sh[m, 0]):.1f}, min {sh[m, 0].min():.1f}, max {sh[m, 0].max():.1f}")
nout = nst = 0
dC, dB = [], []
nz = 0
for j in jobs:
    for c in (0, 1):
        for d in j["off"].get(c, {"stubs": []})["stubs"]:
            t = T[d["detId"]]
            nst += 1
            b = int(round(2 * d["bendFE"]))
            if abs(b) > t["w"]:
                nout += 1
            ps = bool(t["ps"])
            su, sv = K.PITCH[ps] / np.sqrt(12), K.LEN[ps] / np.sqrt(12)
            Cg = su * su * np.outer(t["x"], t["x"]) + sv * sv * np.outer(t["v"], t["v"])
            dC.append(np.abs(Cg - d["Crh"]).max() / np.abs(d["Crh"]).max())
            if t["w"] >= 0:
                cen, g = K.degrade_info(ps, t["w"], b) if abs(b) <= t["w"] else (b, 1)
                dB.append((cen - b, g))
print("stubs", nst, "bend outside the decoded window:", nout)
print("geometry covariance vs matched offline rechit covariance: max rel diff", max(dC), " 99.9 pct", np.percentile(dC, 99.9))
dB = np.array(dB)
print("degrade: fraction of stubs whose code differs from the raw bend", (dB[:, 0] != 0).mean(), " rms error [half-strips]", np.sqrt((dB[:, 0] ** 2).mean()), " mean group size", dB[:, 1].mean())
bad = sorted(((t["shift_sd"], k) for k, t in T.items()), reverse=True)
print("modules with deviation > 5 um:", sum(b[0] > 5e-4 for b in bad), "of", len(T), "; > 20 um:", sum(b[0] > 2e-3 for b in bad))
pickle.dump(T, open(HERE / "modtab.pkl", "wb"))
