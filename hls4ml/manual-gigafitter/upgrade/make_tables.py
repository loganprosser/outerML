"""manual-gigafitter/upgrade: results_upgrade.json (+ results_nets.json if present) -> tables.md (markdown tables for report.md). Plain python, runs locally.
1 sigma = (P84.13 - P15.87)/2 of (estimate - truth), 12,126 test tracks (d0, phi, pT, eta on test_disp, z0 on test_prompt); units d0 um, z0 mm, phi mrad, pT % of pT, eta 1e-4.
W / T / L = cells (of 100) where the row is better / tied / worse than the reference (paired bootstrap, 95 % interval); one-net rows: mean over the 5 seeds."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PAR = ("d0", "z0", "phi", "pt", "eta")
HEAD = {"d0": "d0 [um]", "z0": "z0 [mm]", "phi": "phi [mrad]", "pt": "pT [% of pT]", "eta": "eta [1e-4]"}
FMT = dict(d0="{:.1f}", z0="{:.3f}", phi="{:.3f}", pt="{:.2f}", eta="{:.2f}")
REG = ("all", "barrel", "transition", "endcap")
BINS = ("0-30", "30-65", "65-100", "100-135", ">=135")
R = json.load(open(HERE / "results_upgrade.json"))
N = json.load(open(HERE / "results_nets.json")) if (HERE / "results_nets.json").exists() else None
ROWS, WTL, DSP = dict(R["rows"]), dict(R["wtl"]), dict(R["dsp"])
if N:
    ROWS |= N["rows"]
    for k, v in N["wtl"].items():
        WTL[k] = WTL.get(k, {}) | v
    DSP |= N["dsp"]
LABEL = {"U0": "U0 lower sensor, 2 steps", "U1": "U1 both sensors, 2 steps", "U2": "U2 = U1 + one chi2 removal + 1 step", "U3": "U3 = U2 + 0-DSP LUT",
         "U2L": "U2L lower sensor only, 2 steps + removal + 1 step (reference)", "U4": "U4 one hit per layer/disk (lower), U2 recipe", "U4b": "U4b = U4 + upper hits of the kept slots",
         "R2": "R2 converged robust fit, both sensors (not FPGA)", "R2 + LUT": "R2 + LUT (not FPGA)", "R2 chosen + LUT": "R2 chosen + LUT: chi2 cluster choice, truth-matched candidates (not FPGA-realistic; test_disp)",
         "limit": "limit: Cramer-Rao, both sensors, calibrated errors + scattering", "limit (stated errors, no scattering)": "limit: Cramer-Rao, both sensors, stated errors, no scattering",
         "plain": "manual-gigafitter plain (= U0)", "NN2": "manual-gigafitter + NN2 (16x16 on U0), one net", "all three": "manual-gigafitter all three (16x16 on U0), one net", "deck one net": "deck Step 5, one net"}


def s68(name, key):
    r = ROWS[name]
    return r["s68"][key]


def sd(name, key):
    r = ROWS[name]
    if not r.get("s68_seeds"):
        return None
    v = np.array([r["s68_seeds"][s][key] for s in r["s68_seeds"]])
    return float(v.std(ddof=1))


def wtl(name, ref, per=None):
    """mean W/T/L of row `name` vs `ref` over its comparisons (all cells, or the 20 cells of parameter `per`)"""
    d = WTL.get(f"{name}|vs|{ref}")
    if not d:
        return None
    k = (lambda w: w["all"]) if per is None else (lambda w: w["per"][per])
    return [float(np.mean([k(w)[c] for w in d.values()])) for c in "WTL"]


def fw(x):
    return "n/a" if x is None else "/".join(f"{v:.0f}" if abs(v - round(v)) < 1e-9 else f"{v:.1f}" for v in x)


def num(name, t, key=None):
    key = key or f"{t}|all|all"
    v = s68(name, key)
    e = sd(name, key)
    return FMT[t].format(v) + (f" ± {FMT[t].format(e)}" if e is not None else "")


def table_main(names):
    out = ["| row | DSP | " + " | ".join(HEAD[t] for t in PAR) + " | W/T/L vs U0 | W/T/L vs U0 + NN2 |", "|---|---|" + "---|" * 5 + "---|---|"]
    for n in names:
        if n not in ROWS:
            continue
        d = DSP.get(n)
        out.append(f"| {LABEL.get(n, n)} | {d if d is not None else 'n/a'} | " + " | ".join(num(n, t) for t in PAR) + f" | {fw(wtl(n, 'U0')) if n != 'U0' else 'reference'} | {fw(wtl(n, 'NN2'))} |")
    return "\n".join(out)


def table_per(names, ref):
    out = [f"| row (W/T/L vs {ref}, 20 cells each) | " + " | ".join(HEAD[t] for t in PAR) + " |", "|---|" + "---|" * 5]
    for n in names:
        if n in ROWS and wtl(n, ref):
            out.append(f"| {LABEL.get(n, n)} | " + " | ".join(fw(wtl(n, ref, t)) for t in PAR) + " |")
    return "\n".join(out)


def table_cells(names, keyf, cols, title):
    out = []
    for t in PAR:
        out += [f"**{HEAD[t]}**, {title}", "", "| row | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
        for n in names:
            if n in ROWS:
                out.append(f"| {LABEL.get(n, n).split(' (')[0] if n.startswith('R2 chosen') else LABEL.get(n, n)} | " + " | ".join(FMT[t].format(s68(n, keyf(t, c))) for c in cols) + " |")
        out.append("")
    return "\n".join(out)


def below_limit(names):
    out = ["| row | cells (of 100) with 1 sigma below the limit | cells with 1 sigma within 10 % above the limit |", "|---|---|---|"]
    for n in names:
        if n not in ROWS:
            continue
        keys = [f"{t}|{g}|{b}" for t in PAR for g in REG for b in BINS]
        a = np.array([s68(n, k) for k in keys])
        l = np.array([s68("limit", k) for k in keys])
        out.append(f"| {LABEL.get(n, n)} | {int(np.nansum(a < l))} | {int(np.nansum((a >= l) & (a < 1.1 * l)))} |")
    return "\n".join(out)


FIT = ["U0", "U1", "U2", "U3", "U2L", "U4", "U4b"]
EARLY = ["R2", "R2 + LUT", "R2 chosen + LUT"]
LIM = ["limit", "limit (stated errors, no scattering)"]
MAN = ["plain", "NN2", "all three", "deck one net"]
NETS = [k for k in ROWS if N and k in N["rows"]]
md = []
md.append("## Table 1: 1 sigma on the 12,126 test tracks (all |eta|, all pT) and the 100 cells\n")
md.append(table_main(FIT + EARLY + ["limit"] + MAN + NETS) + "\n")
md.append("15 of the 100 cells are always empty ({transition, >=135 GeV} and {endcap, 100-135 and >=135 GeV}, x 5 parameters) and always count as ties, so at most 85 cells can be better. Single-row W/T/L counts move by up to about 2 cells with the bootstrap random stream (`spread.json`).\n")
md.append("Limit row: 1 sigma of the mixture of the per-track Gaussians (no draws), no W/T/L (not an estimate per track). DSP: lin.py counting, ceil((150 x hits + 60) x steps x 22 / 108); the LUT is 0 DSP; nets: 392 + ceil(multiplies x 22 / 108) per net (NN1 per hit).\n")
md.append("## Table 2: W/T/L per parameter vs U0\n")
md.append(table_per(FIT[1:] + EARLY + MAN[1:] + NETS, "U0") + "\n")
md.append("## Table 3: W/T/L per parameter vs U0 + NN2 (manual-gigafitter's NN2, mean over its 5 seeds)\n")
md.append(table_per(FIT + EARLY, "NN2") + "\n")
if N:
    for ref in ("U2", "U3"):
        md.append(f"## Table 4{'a' if ref == 'U2' else 'b'}: nets on U2, W/T/L vs {ref}\n")
        md.append(table_per(NETS, ref) + "\n")
sel = ["U0", "U2", "U3", "U4b", "NN2"] + [n for n in NETS if "mean prediction" not in n] + ["limit"]
md.append("## Table 5: 1 sigma by |eta| region (all pT)\n")
md.append(table_cells(sel, lambda t, c: f"{t}|{c}|all", REG[1:], "|eta| region") + "\n")
md.append("## Table 6: 1 sigma by pT group [GeV] (all |eta|)\n")
md.append(table_cells(sel, lambda t, c: f"{t}|all|{c}", list(BINS), "pT group [GeV]") + "\n")
md.append("## Table 7: the 100 cells against the limit\n")
md.append("The limit is a Gaussian Cramer-Rao bound; it is not a strict floor for the 1 sigma of non-Gaussian errors, and fits on the same hits (U2, U3, R2, R2 + LUT) fall below it in several cells. 15 of the 100 cells are empty (no limit, not counted).\n")
md.append(below_limit(FIT + EARLY + MAN + NETS) + "\n")
(HERE / "tables.md").write_text("\n".join(md))
print("tables.md written;", len(md), "blocks")
