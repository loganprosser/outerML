"""pipeline.tex, 'Where a network can go': more on the placements and the sizes, from the first paper's results (local, numpy only).
  results_seeds.json (5 seeds per configuration, 12,126 test tracks, 100 bins = 5 parameters x 4 |eta| regions x 5 pT groups) + results.json (multiplications per net)
-> pl_place_param.tex  bins better / worse than the plain fit per parameter (of 20 each), mean over seeds, 16x16
   pl_place_region.tex 1 sigma by |eta| region, all pT, mean over seeds, 16x16
   pl_size_dsp.tex     DSP of every size tried, per placement (make_table.py's rule; asserted against the paper's 16x16 values)"""
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
S = json.load(open(HERE / "results_seeds.json"))
R = json.load(open(HERE / "results.json"))
G, PLAIN = S["groups"], S["plain"]
PAR = ("d0", "z0", "phi", "pt", "eta")
TN = dict(d0=r"$d_0$ [\textmu m]", z0=r"$z_0$ [mm]", phi=r"$\phi$ [mrad]", pt=r"$\pT$ [\% of $\pT$]", eta=r"$\eta$ [$10^{-4}$]")
FMT = dict(d0="{:.1f}", z0="{:.3f}", phi="{:.3f}", pt="{:.2f}", eta="{:.2f}")
ROWS = [("1", "NN1: on the hits"), ("2", "NN2: between the fits"), ("2w", "NN2, error scales only"), ("3", "NN3: after the fit"),
        ("12", "NN1 + NN2"), ("13", "NN1 + NN3"), ("23", "NN2 + NN3"), ("123", "all three")]
FIT = 392


def name(c, h="16x16", lr="0.003"):
    return f"{c}|{h}|{lr}"


def mean_seed(n, key):
    g = G[n]
    return float(np.mean([g["per_seed"][str(s)]["s68"][key] for s in g["seeds"]]))


def fits(c):
    return 5 if ("1" in c or "2" in c) else 1


def dsp(n):
    c = n.split("|")[0]
    nets = sum(math.ceil(i["mults"].get("nn1", 0) * i["nhits"] * 22 / 108) + math.ceil(i["mults"].get("nn2", 0) * 22 / 108) + math.ceil(i["mults"].get("nn3", 0) * 22 / 108)
               for i in R["info"][n].values())
    return fits(c) * FIT + nets


for c, v in (("1", 4925), ("2", 3545), ("3", 1827), ("123", 7945)):  # the paper's Table 2
    assert dsp(name(c)) == v, (c, dsp(name(c)), v)

# per parameter: better / worse of 20, mean over seeds
L = []
for c, lab in ROWS:
    g = G[name(c)]
    per = lambda p, k: np.mean([g["per_seed"][str(s)]["wtl"]["per"][p][k] for s in g["seeds"]])
    allw = np.mean([g["per_seed"][str(s)]["wtl"]["all"]["W"] for s in g["seeds"]])
    alll = np.mean([g["per_seed"][str(s)]["wtl"]["all"]["L"] for s in g["seeds"]])
    L.append(f"{lab} & " + " & ".join(f"{per(p, 'W'):.1f} / {per(p, 'L'):.1f}" for p in PAR) + f" & {allw:.1f} / {alll:.1f} \\\\")
(HERE / "pl_place_param.tex").write_text("\n".join(L) + "\n")

# by |eta| region, all pT
REG = ("all", "barrel", "transition", "endcap")
L = []
for p in PAR:
    L.append(r"\midrule" + "\n" + rf"\multicolumn{{5}}{{@{{}}l}}{{{TN[p]}}} \\")
    L.append("plain fit & " + " & ".join(FMT[p].format(PLAIN["s68"][f"{p}|{r}|all"]) for r in REG) + r" \\")
    for c, lab in [ROWS[0], ROWS[1], ROWS[3], ROWS[7]]:
        L.append(f"{lab} & " + " & ".join(FMT[p].format(mean_seed(name(c), f"{p}|{r}|all")) for r in REG) + r" \\")
(HERE / "pl_place_region.tex").write_text("\n".join(L) + "\n")

# DSP of every size tried
SIZES = [("0", "none (linear)", "0.003"), ("8x8", r"8$\times$8", "0.003"), ("16x16", r"16$\times$16", "0.003"), ("32x32", r"32$\times$32", "0.003"),
         ("64x64", r"64$\times$64", "0.003"), ("128x128", r"128$\times$128", "0.001"), ("256x256", r"256$\times$256", "0.001"), ("512x512", r"512$\times$512", "0.001"),
         ("256x256x256", r"256$\times$256$\times$256", "0.001")]
L = []
for h, lab, lr in SIZES:
    cells = []
    for c in ("1", "2", "3", "123"):
        n = name(c, h, lr if h not in ("8x8", "64x64", "32x32", "16x16", "0") else "0.003")
        cells.append(f"{dsp(n):,}" if n in R["info"] else "--")
    L.append(f"{lab} & " + " & ".join(cells) + r" \\")
(HERE / "pl_size_dsp.tex").write_text("\n".join(L) + "\n")
print(open(HERE / "pl_size_dsp.tex").read())
print(open(HERE / "pl_place_param.tex").read())
