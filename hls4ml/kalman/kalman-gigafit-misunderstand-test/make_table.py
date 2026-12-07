"""manual-gigafitter: results.json -> table.tex (placements at 16x16: DSP, W/T/L against the improved KF + LUT) and numbers.json (values quoted in summary.tex)
DSP = ceil(multiplies per track x 22 / 108) summed over the five parameters (fpga-config train.py dsp()); NN1 runs once per measurement: mean measurements per track (gun17)."""
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R = json.load(open(HERE / "results.json"))
PAR = ("z0", "phi", "pt", "eta", "d0")
ROWS = [("1", "NN1: on the stubs"), ("2", "NN2: after fit 1"), ("2w", "NN2, error and scattering scales only"), ("3", "NN3: after fit 2"),
        ("12", "NN1 + NN2"), ("13", "NN1 + NN3"), ("23", "NN2 + NN3"), ("123", "all three")]
nmeas = {m: float(np.load(HERE / "data" / f"g17_{c}.npz")["mk"].sum((1, 2)).mean()) for m, c in (("beam", 0), ("free", 1))}


def dsp(name):
    tot = 0
    for t, i in R["info"][name].items():
        m = i["mults"]
        per = m.get("nn1", 0) * nmeas["free" if t == "d0" else "beam"] + m.get("nn2", 0) + m.get("nn3", 0)
        tot += math.ceil(per * 22 / 108)
    return tot


lines = []
num = dict(nmeas=nmeas, rows={})
for c, lab in ROWS:
    n = f"{c}|16x16|0.003"
    if n not in R["wtl"] or len(R["info"][n]) < 5:
        continue
    w = R["wtl"][n]
    a = w["all"]
    per = " & ".join(f"{w['per'][t]['W']}/{w['per'][t]['T']}/{w['per'][t]['L']}" for t in PAR)
    lines.append(f"{lab} & {dsp(n):,} & \\textbf{{{a['W']}/{a['T']}/{a['L']}}} & {per} \\\\")
    num["rows"][c] = dict(dsp=dsp(n), wtl=a, per=w["per"], seeds=len(R["info"][n]["z0"]["hold_losses"]))
(HERE / "table.tex").write_text("\n".join(lines) + "\n")
json.dump(num, open(HERE / "numbers.json", "w"), indent=1)
print("\n".join(lines))
print(nmeas)
