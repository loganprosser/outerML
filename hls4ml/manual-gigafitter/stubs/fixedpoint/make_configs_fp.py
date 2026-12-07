"""configs_{beam,free}_fp.json: floating point (mantissa) variant at the scanned widths.  python make_configs_fp.py TAG"""
import json, sys
from pathlib import Path
H = Path(__file__).resolve().parent
tag = sys.argv[1]
S = {m: json.load(open(H / f"scan_{m}_{tag}.json")) for m in ("beam", "free")}
joint = {k: max(S[m]["widths"][k] for m in S) for k in S["beam"]["widths"]}
lut = S["beam"]["lut"]
for m in ("beam", "free"):
    C = {"fp min (this mode)": dict(widths=S[m]["widths"], lut=lut, fmt="fp"),
         "fp joint (class-wise maximum)": dict(widths=joint, lut=lut, fmt="fp"),
         "fp joint, LUT retrained": dict(widths=joint, lut=lut, fmt="fp", retrain_lut=True)}
    for d in (1, 2):
        C[f"fp joint + {d} bit"] = dict(widths={k: v + d for k, v in joint.items()}, lut=lut, fmt="fp")
    json.dump(C, open(H / f"configs_{m}_{tag}.json", "w"), indent=1)
print(joint)
