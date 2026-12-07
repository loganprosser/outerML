"""configs_{beam,free}_narrow.json: uniform mantissa sweeps of the floating / block floating point variants (inputs and Lorentz table as the joint fixed-point design).  python make_configs_narrow.py"""
import json
from pathlib import Path
H = Path(__file__).resolve().parent
S = {m: json.load(open(H / f"scan_{m}_rr_wtl.json")) for m in ("beam", "free")}
joint = {k: max(S[m]["widths"][k] for m in S) for k in S["beam"]["widths"]}
cls = [k for k in joint if k not in ("in_r", "in_phi", "in_z", "lor")]
lut = S["beam"]["lut"]
C = {}
for fmt in ("fp", "bhit", "btrack"):
    for m in (60, 30, 27, 24, 22, 20, 18, 16):
        C[f"{fmt} mantissa {m}"] = dict(widths={**{k: m for k in cls}, **{k: joint[k] for k in ("in_r", "in_phi", "in_z", "lor")}}, lut=lut, fmt=fmt)
for m in ("beam", "free"):
    json.dump(C, open(H / f"configs_{m}_narrow.json", "w"), indent=1)
