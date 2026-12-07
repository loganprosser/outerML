"""recipe_raw.json (+ check.json, train_info.json) -> recipe.json (all numbers) and tables.md. Plain python, runs locally."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R = json.load(open(HERE / "recipe_raw.json"))
C = json.load(open(HERE / "check.json"))
ROWS, WTL, DSP = R["rows"], R["wtl"], R["dsp"]
PAR = ("d0", "z0", "phi", "pt", "eta")
HEAD = {"d0": "d0 [um]", "z0": "z0 [mm]", "phi": "phi [mrad]", "pt": "pT [% of pT]", "eta": "eta [1e-4]"}
FMT = dict(d0="{:.1f}", z0="{:.3f}", phi="{:.3f}", pt="{:.2f}", eta="{:.2f}")
BINS = ("0-30", "30-65", "65-100", "100-135", ">=135")
REG = ("barrel", "transition", "endcap")
ORDER = ["U0", "U2", "U3", "U2F", "U3F", "U3Fnopt", "U0F", "U2LF", "U2LFd", "limit", "NN2", "deck one net"]
LABEL = {"U0": "U0 lower sensor, 2 steps", "U2": "U2 both sensors, 2 steps + removal + 1 step", "U3": "U3 = U2 + LUT", "U2F": "U2F = U2 + field correction", "U3F": "U3F = U2F + LUT",
         "U3Fnopt": "U3F without the pT part of the LUT", "U0F": "U0F = U0 + field (D 'fix')", "U2LF": "U2LF lower sensor, removal, 3rd step always, + field", "U2LFd": "U2LFd = D 'fixrm' (3rd step only after a removal)",
         "limit": "limit (Cramer-Rao reference, not a strict bound)", "NN2": "U0 + NN2 (16x16), one net", "deck one net": "deck Step 5, one net"}


def v(n, k):
    return ROWS[n]["s68"][k]


def sd(n, k):
    s = ROWS[n].get("s68_sd_over_seeds")
    return None if not s else s[k]


def num(n, t, k=None):
    k = k or f"{t}|all|all"
    return FMT[t].format(v(n, k)) + (f" ± {FMT[t].format(sd(n, k))}" if sd(n, k) is not None else "")


def wtl(n, ref, per=None):
    d = WTL.get(f"{n}|vs|{ref}")
    if not d:
        return None
    return [float(np.mean([(w["all"] if per is None else w["per"][per])[c] for w in d.values()])) for c in "WTL"]


def fw(x):
    return "n/a" if x is None else "/".join(f"{y:.0f}" if abs(y - round(y)) < 1e-9 else f"{y:.1f}" for y in x)


md = ["## Table 1: 1 sigma on the 12,126 test tracks (all |eta|, all pT), DSP and W/T/L of the 100 cells\n",
      "| row | DSP | " + " | ".join(HEAD[t] for t in PAR) + " | vs U0 | vs U2 | vs U3 | vs U0 + NN2 |", "|---|---|" + "---|" * 5 + "---|---|---|---|"]
for n in ORDER:
    if n == "limit":
        md.append(f"| {LABEL[n]} | n/a | " + " | ".join(num(n, t) for t in PAR) + " | n/a | n/a | n/a | n/a |")
        continue
    md.append(f"| {LABEL[n]} | {DSP[n]} | " + " | ".join(num(n, t) for t in PAR) + " | " + " | ".join("reference" if n == r else fw(wtl(n, r)) for r in ("U0", "U2", "U3")) + f" | {fw(wtl(n, 'NN2')) if n != 'NN2' else 'reference'} |")
md += ["", "W/T/L = cells better / tied / worse (paired bootstrap, 95 % interval, 2000 resamples). 15 of the 100 cells are always empty and count as ties (at most 85 can be better). One-net rows: mean of 1 sigma over the seeds ± standard deviation over seeds; their W/T/L are means over seeds.", ""]
md += ["## Table 2: W/T/L vs U2F and the pT cells (does the LUT still help after the field?)\n", "| row | all 100 cells vs U2F | pT, 20 cells vs U2F | d0 | z0 | phi | eta |", "|---|---|---|---|---|---|---|"]
for n in ("U3F", "U3Fnopt", "U3", "U2"):
    md.append(f"| {LABEL[n]} | {fw(wtl(n, 'U2F'))} | {fw(wtl(n, 'U2F', 'pt'))} | " + " | ".join(fw(wtl(n, "U2F", t)) for t in ("d0", "z0", "phi", "eta")) + " |")
md += ["", "## Table 3: W/T/L per parameter (20 cells each) vs U3 and vs U0 + NN2\n", "| row | ref | " + " | ".join(HEAD[t] for t in PAR) + " |", "|---|---|" + "---|" * 5]
for ref in ("U3", "NN2"):
    for n in ("U2", "U3", "U2F", "U3F", "U3Fnopt", "U0F", "U2LF"):
        if n != ref and wtl(n, ref):
            md.append(f"| {LABEL[n]} | {'U0 + NN2' if ref == 'NN2' else ref} | " + " | ".join(fw(wtl(n, ref, t)) for t in PAR) + " |")
md += ["", "## Table 4: 1 sigma per pT group [GeV] (all |eta|)\n"]
sel = ["U0", "U2", "U3", "U2F", "U3F", "U0F", "U2LF", "limit", "NN2", "deck one net"]
for t in PAR:
    md += [f"**{HEAD[t]}**\n", "| row | " + " | ".join(BINS) + " |", "|---|" + "---|" * 5]
    for n in sel:
        md.append(f"| {LABEL[n]} | " + " | ".join(FMT[t].format(v(n, f"{t}|all|{b}")) for b in BINS) + " |")
    md.append("")
md += ["## Table 5: 1 sigma per |eta| region (all pT)\n"]
for t in PAR:
    md += [f"**{HEAD[t]}**\n", "| row | " + " | ".join(REG) + " |", "|---|" + "---|" * 3]
    for n in sel:
        md.append(f"| {LABEL[n]} | " + " | ".join(FMT[t].format(v(n, f"{t}|{g}|all")) for g in REG) + " |")
    md.append("")
md += ["## Table 6: median pT error [% of pT] per true |eta| bin (test_disp, all pT)\n", "| row | " + " | ".join(f"{b['lo']:g}-{b['hi']:g}" for b in R["median_pt_error_by_abs_eta"]["U2"]) + " |", "|---|" + "---|" * 7,
       "| n tracks | " + " | ".join(str(b["n"]) for b in R["median_pt_error_by_abs_eta"]["U2"]) + " |"]
for n in ("U0", "U2", "U2F", "U3F"):
    md.append(f"| {LABEL[n]} | " + " | ".join(f"{b['median']:.2f}" for b in R["median_pt_error_by_abs_eta"][n]) + " |")
keys = [f"{t}|{g}|{b}" for t in PAR for g in ("all", "barrel", "transition", "endcap") for b in BINS]
lim = np.array([v("limit", k) for k in keys])
md += ["", "## Table 7: the 100 cells against the limit row (15 empty cells have no limit)\n", "The limit row is a model-dependent reference (stated errors + scattering, 1 sigma of a Gaussian mixture), not a strict bound: fits fall below it in the cells counted in column 2.\n", "| row | cells with 1 sigma below the limit | cells within 10 % above the limit |", "|---|---|---|"]
for n in ("U0", "U2", "U3", "U2F", "U3F", "U0F", "U2LF", "NN2"):
    a = np.array([v(n, k) for k in keys])
    md.append(f"| {LABEL[n]} | {int(np.nansum(a < lim))} | {int(np.nansum((a >= lim) & (a < 1.1 * lim)))} |")
md += ["", "## Table 8: DSP (lin.py counting + study D's field count)\n", "| row | fit DSP | field correction DSP | total |", "|---|---|---|---|"]
for n in ("U0", "U2", "U3", "U0F", "U2LF", "U2F", "U3F"):
    f = R["dsp_field"].get(n, 0)
    md.append(f"| {LABEL[n]} | {DSP[n] - f} | {f} | {DSP[n]} |")
Z = json.load(open(HERE / "zlarge.json"))
md += ["", "## Table 9: hits beyond |z| = 225 cm and the field correction on those tracks (U2F vs U2, test_disp; z0 from test_prompt)\n"]
zd, zp = Z["test_disp"], Z["test_prompt"]
md.append(f"Fit hits beyond 225 cm: {100 * zd['frac_hits_far'][0]:.2f} % of all (upper sensor {100 * zd['frac_upper_hits_far']:.2f} %, lower {100 * zd['frac_lower_hits_far']:.2f} %); {zd['tracks_far']} of {zd['tracks']} tracks ({100 * zd['frac_tracks_far']:.1f} %) have at least one; true |eta| of those tracks: min {zd['abs_eta_far_quantiles'][0]:.2f}, median {zd['abs_eta_far_quantiles'][2]:.2f}.\n")
md += ["| tracks | parameter | U2 | U2F (as built) | U2Fc (table frozen beyond 225 cm) | U2F - U2, 95 % interval | U2F - U2Fc, 95 % interval |", "|---|---|---|---|---|---|---|"]
for g, gl in (("far", "with a hit beyond 225 cm"), ("near", "none beyond 225 cm")):
    for t in PAR:
        x = (zp if t == "z0" else zd)[g][t]
        md.append(f"| {gl} | {HEAD[t]} | {FMT[t].format(x['U2'])} | {FMT[t].format(x['U2F'])} | {FMT[t].format(x['U2Fc'])} | [{x['U2F_minus_U2_ci95'][0]:.3g}, {x['U2F_minus_U2_ci95'][1]:.3g}] | [{x['U2F_minus_U2Fc_ci95'][0]:.3g}, {x['U2F_minus_U2Fc_ci95'][1]:.3g}] |")
(HERE / "tables.md").write_text("\n".join(md))
rec = dict(date=R["date"], tracks=R["tracks"], cells=R["cells"], bootstrap_resamples=R["nb"], dsp=DSP, dsp_field=R["dsp_field"],
           s68={n: ROWS[n]["s68"] for n in ROWS}, s68_sd_over_seeds={n: ROWS[n]["s68_sd_over_seeds"] for n in ROWS if ROWS[n]["s68_sd_over_seeds"]},
           wtl_mean={f"{n}|vs|{r}": dict(all=wtl(n, r), per_parameter={t: wtl(n, r, t) for t in PAR}) for n in ORDER if n != "limit" for r in ("U0", "U2", "U3", "U2F", "NN2") if wtl(n, r)},
           median_pt_error_by_abs_eta=R["median_pt_error_by_abs_eta"], nonfinite_test_errors=R["nonfinite_test_errors"], lut_train_tracks=R["lut_train_n"], train=R["train_info"], checks=C, beyond_225cm=Z,
           units=dict(d0="um", z0="mm", phi="mrad", pt="% of pT", eta="1e-4"))
json.dump(rec, open(HERE / "recipe.json", "w"), indent=1)
print("ok")
