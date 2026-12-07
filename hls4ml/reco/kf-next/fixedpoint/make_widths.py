"""markdown: widths table (group, classes, format per candidate, magnitude-bit range over all elements from ranges.json) + DSP table from dsp.json.  usage: make_widths.py > widths.md"""
import json
import numpy as np
import specs as SP

R = json.load(open("ranges.json"))
cf = json.load(open("specs_final2.json"))[1:] + json.load(open("specs_final.json"))[2:3] + json.load(open("specs_cms.json"))[1:]
D = json.load(open("dsp.json"))
fm = lambda c, g: "float64" if c["spec"].get(g) is None else ("%d b fixed" % c["spec"][g][1] if c["spec"][g][0] == "fx" else "%d b mantissa + exponent" % c["spec"][g][1])
print("| group | classes | magnitude bits 2^k, min..max over elements (calibration, 6000 muons, 2 x margin) | " + " | ".join(c["name"] for c in cf) + " |\n|---|---|---|" + "---|" * len(cf))
for g, cl in SP.GROUPS.items():
    lo = min(int(np.min(R[c])) for c in cl if c in R)
    hi = max(int(np.max(R[c])) for c in cl if c in R)
    print(f"| {g} | {', '.join(cl)} | {lo}..{hi} | " + " | ".join(fm(c, g) for c in cf) + " |")
print("\n| item | " + " | ".join(c["name"] for c in cf) + " |\n|---|" + "---|" * len(cf))
print("| stub hit grid r / phi / z | " + " | ".join("2^%d cm / 2^%d rad / 2^%d cm" % tuple(c["hk"]) for c in cf) + " |")
print("| 1/x | " + " | ".join(("table 2^%d entries (address %d b), %d-bit words, %d Newton steps, %d fractional bits" % (c["rc"]["A"] - 1, c["rc"]["A"] - 1, c["rc"]["tw"], c["rc"]["nr"], c["rc"]["nrw"])) if c.get("rc") else "float" for c in cf) + " |")
print("\n| design | K4c DSP48E2 | K4 RTS DSP48E2 | B1 DSP48E2 | K4c cycles (360 MHz) | B1 cycles | K4c ns | B1 ns |\n|---|---|---|---|---|---|---|---|")
for k, v in D.items():
    d = v["dsp"]
    print(f"| {k} | {d['K4c']['dsp']} | {d['K4_RTS']['dsp']} | {d['B1']['dsp']} | {v['latency']['K4c_cycles']} | {v['latency']['B1_cycles']} | {v['latency']['K4c_ns']} | {v['latency']['B1_ns']} |")
