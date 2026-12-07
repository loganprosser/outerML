"""DSP / latency (same rule as dsp.py) for the tighter-prior candidates -> dsp_prior.json"""
import json
from pathlib import Path
import dsp

out = {}
for c in json.load(open(Path(__file__).resolve().parent / "specs_final_prior.json")) + json.load(open(Path(__file__).resolve().parent / "specs_final_prior2.json"))[2:]:
    if not c["spec"]:
        continue
    w = dsp.widths_of(c)
    out[c["name"]] = dict(dsp=dsp.total(lambda k: w[k]), latency=dsp.latency(mult=6))
json.dump(out, open("dsp_prior.json", "w"), indent=1)
for k, v in out.items():
    print(k, {m: d["dsp"] for m, d in v["dsp"].items()})
