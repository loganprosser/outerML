"""B1 + LUT vs K4 RTS + LUT (same algorithm family, same arithmetic): 1 sigma change in % (B1 minus base, relative to base) at 2-5 / 10-30 / >=135 GeV, all |eta|, float vs fixed.  usage: gain_table.py SPEC"""
import json
import sys

r = json.load(open(f"results_{sys.argv[1]}.json"))
S = r["beam"]["sigma"]
names = sorted({k[: -len(" B1 + LUT")] for k in S if k.endswith(" B1 + LUT")})
print("| arithmetic | z0 2-5 | z0 10-30 | z0 >=135 | eta 2-5 | eta 10-30 | eta >=135 | pT 2-5 | pT 10-30 | pT >=135 |\n|---|---|---|---|---|---|---|---|---|---|")
for n in names:
    cells = []
    for p in ("z0", "eta", "pt"):
        for b in ("2-5", "10-30", ">=135"):
            a, c = S[f"{n} B1 + LUT"][f"{p}|all|{b}"], S[f"{n} K4 RTS + LUT"][f"{p}|all|{b}"]
            cells.append(f"{100 * (a / c - 1):+.1f} %")
    print(f"| {n} | " + " | ".join(cells) + " |")
