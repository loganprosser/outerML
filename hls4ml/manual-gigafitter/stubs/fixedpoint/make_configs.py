"""scan_*.json -> configs_{beam,free}.json for final.py.  python make_configs.py TAG (e.g. rr_tol0.0012)"""
import json
import sys
from pathlib import Path

import fx

HERE = Path(__file__).resolve().parent
tag = sys.argv[1] if len(sys.argv) > 1 else "rr_tol0.0012"  # scan_{mode}_{tag}.json
S = {m: json.load(open(HERE / f"scan_{m}_{tag}.json")) for m in ("beam", "free")}
lutj = S["beam"]["lut"]
joint = {k: max(S[m]["widths"][k] for m in S) for k in S["beam"]["widths"]}
cls = [k for k in joint if k not in ("in_r", "in_phi", "in_z", "lor")]
for m in ("beam", "free"):
    w = S[m]["widths"]
    C = {
        "min (this mode)": dict(widths=w, lut=lutj),
        "min, LUT retrained on the fixed-point fit": dict(widths=w, lut=lutj, retrain_lut=True),
        "min (joint beam + free: class-wise maximum)": dict(widths=joint, lut=lutj),
        "min + CMS DTC stub input (r 12, phi 15, z 14)": dict(widths=w, lut=lutj, **{"in": list(fx.CMS_IN)}),
        "min + CMS TTTrack output word": dict(widths=w, lut=lutj, out="cms"),
        "CMS stub input + 20-bit internal classes + CMS output word": dict(widths={**{k: 20 for k in cls}, **{k: w[k] for k in ("in_r", "in_phi", "in_z", "lor")}}, lut=lutj, out="cms", **{"in": list(fx.CMS_IN)}),
        "20-bit internal classes, min inputs": dict(widths={**{k: 20 for k in cls}, **{k: w[k] for k in ("in_r", "in_phi", "in_z", "lor")}}, lut=lutj),
    }
    for u in (28, 32, 36, 40, 44):
        C[f"uniform {u} bits (all classes), min inputs"] = dict(widths={**{k: u for k in cls}, **{k: w[k] for k in ("in_r", "in_phi", "in_z", "lor")}}, lut=lutj)
    json.dump(C, open(HERE / f"configs_{m}_{tag}.json", "w"), indent=1)
print(joint)
