"""verification part 3: fixed fit with the field recalibrated in the reco frame (v2.json) vs the stored table, test sets, half B and all. Run: bash run.sh verify/v3.py"""
import json
from pathlib import Path
import numpy as np, torch
import field as FL, fixed_fit as FF
HERE = Path(__file__).resolve().parent.parent
M = HERE.parent
def s68(x):
    x = x[np.isfinite(x)]; p = np.percentile(x, [15.87, 84.13]); return float((p[1] - p[0]) / 2)
v2 = json.load(open(HERE / "verify" / "v2.json"))
N = 12126; perm = np.random.default_rng(11).permutation(N); B = np.zeros(N, bool); B[perm[N // 2:]] = True
out = {}
for ds in ("test_disp", "test_prompt"):
    for nm, co in (("stored", FL.load_table()), ("reco_frame", np.array(v2["calib"]["mine_reco_rot"]))):
        r = FF.run(M / "data" / f"{ds}.npz", co, ["fix", "fixrm"])
        for m, e in r.items():
            out[f"{ds}_{nm}_{m}"] = dict(halfB=[s68(e[B, j]) for j in range(5)], all=[s68(e[:, j]) for j in range(5)])
json.dump(out, open(HERE / "verify" / "v3.json", "w"), indent=1)
print(json.dumps(out, indent=0))
