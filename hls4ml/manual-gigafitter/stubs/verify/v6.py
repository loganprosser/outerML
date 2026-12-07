"""verifier: small checks: plain gigafit + Lorentz z0 1 sigma over all pT (report 1.369 mm); uniqueness of the (pT, eta, phi) key used for the firmware match; first-2000 pT range"""
import json
from pathlib import Path
import numpy as np
import evaluate_stubs as ES
V = Path(__file__).resolve().parent
s68 = lambda e: float(np.diff(np.percentile(e[np.isfinite(e)], [15.87, 84.13]))[0] / 2)
o = {}
r = np.load(ES.DATA / "rows_g17_0_lor.npz")
o["z0_all_pt_lor_all_muons_mm"] = s68(r["e"][:, 1])
ctx = ES.prepare("g17", "beam")
o["z0_all_pt_lor_common_mm"] = s68(ctx["E"]["gigafit + Lorentz"]["z0"][ctx["common"]])
FW = {}
for n in "AB":
    f = np.load(ES.RECO / "kf-firmware" / f"fw_{n}.npz")
    for k in f.files:
        if f[k].ndim:
            FW.setdefault(k, []).append(f[k])
FW = {k: np.concatenate(v) for k, v in FW.items()}
kf = ES.keys(FW["tp_pt"], FW["tp_eta"], FW["tp_phi"])
o["fw_n"], o["fw_unique_keys"] = len(kf), len(set(kf))
D = ctx["D"]
kd = ES.keys(D["pt"], D["eta"], D["phi"])
o["g17_n"], o["g17_unique_kin_keys"] = len(kd), len(set(kd))
print(json.dumps(o))
json.dump(o, open(V / "v6.json", "w"), indent=1)
