"""tables for report.md from the json files.  python make_report.py SCANTAG FINALTAG  -> tables.md (pasted into report.md)"""
import json
import sys
from pathlib import Path

import dsp

H = Path(__file__).resolve().parent
scan_tag, fin_tag = sys.argv[1], sys.argv[2]
BINS = ["2-5", "5-10", "10-30", "30-65", "65-100", "100-135", ">=135"]
UNIT = dict(d0="um", z0="mm", phi="mrad", pt="% of pT", eta="1e-4")
DESC = dict(hit="stub x, y, z after Lorentz table (sector frame)", arg="angles u = kappa s / 2, phi0 + u, phi0 + 2u", pos="chord, dK/dkappa, helix point", res="residual hit - helix point",
            W="weight matrix entries (table)", J="Jacobians J_p, J_s", WJ="W J_p, W J_s, W r", N="N_pp, N_ps, N_ss, b_p, b_s (accumulated)", schur="1/N_ss, N_ps/N_ss, Schur-reduced N and b",
            sN="Jacobi-scaled (shift by 2^k) normal matrix", piv="LDL^T pivots D, 1/D", L="LDL^T factor L", y="scaled gradient, forward / back substitution values", dp="parameter update",
            par="helix parameters (seed and state)", s="arc lengths (one per hit)", in_r="stub r input (CMS DTC base = range/2^w)", in_phi="stub phi input", in_z="stub z input", lor="Lorentz table (fractional bits)")
out = []
S = {m: json.load(open(H / f"scan_{m}_{scan_tag}.json")) for m in ("beam", "free")}
R = {m: json.load(open(H / f"ranges_{m}.json")) for m in ("beam", "free")} if (H / "ranges_beam.json").exists() else None
F = {m: json.load(open(H / f"final_{m}_{fin_tag}.json")) for m in ("beam", "free")}
cls = list(S["beam"]["widths"])
joint = {k: max(S[m]["widths"][k] for m in S) for k in cls}
out.append("### widths (bits, signed, incl. sign; 2 headroom integer bits above the profile maximum)\n")
out.append("| class | content | integer bits I (min..max over entries) | W beam | W free | joint |\n|---|---|---|---|---|---|")
for k in cls:
    ir = ""
    if R and k in R["beam"]:
        a, b = R["beam"][k], R["free"][k]
        ir = f"{int(min(a['I_min'], b['I_min']))}..{int(max(a['I_max'], b['I_max']))}"
    out.append(f"| {k} | {DESC.get(k, '')} | {ir} | {S['beam']['widths'][k]} | {S['free']['widths'][k]} | {joint[k]} |")
out.append("")
for m in ("beam", "free"):
    pars = ("z0", "phi", "pt", "eta") if m == "beam" else ("d0",)
    fm = F[m]["configs"]
    names = list(fm)
    key = [n for n in names if n.startswith("min (this mode)")][0]
    c = fm[key]
    out.append(f"### 1 sigma, {m} mode, config '{key}': float vs fixed (same muons), all |eta|, [units]\n")
    out.append("| parameter | " + " | ".join(f"{b} GeV" for b in BINS) + " |\n|---|" + "---|" * len(BINS))
    for p in pars:
        out.append(f"| {p} [{UNIT[p]}] float | " + " | ".join(f"{c['sigma_float_same_muons'][f'{p}|all|{b}']:.4g}" for b in BINS) + " |")
        out.append(f"| {p} [{UNIT[p]}] fixed | " + " | ".join(f"{c['sigma'][f'{p}|all|{b}']:.4g}" for b in BINS) + " |")
    worst = sorted(((c["sigma"][k] / c["sigma_float_same_muons"][k] - 1, k) for k in c["sigma"] if F[m]["n_cell"][k.split("|", 1)[1]] >= 100), reverse=True)[:6]
    out.append("\nlargest cell increases (cells >= 100 muons): " + ", ".join(f"{k} {100 * v:+.2f} %" for v, k in worst) + "\n")
    out.append(f"### better / tie / worse vs float ({'112' if m == 'beam' else '28'} cells, paired bootstrap B={F[m]['B']}, 95 %), {m}\n")
    out.append("| configuration | W/T/L | muons lost vs float | tracks with a saturation |\n|---|---|---|---|")
    for n in names:
        q = fm[n]
        out.append(f"| {n} | {q['wtl']['W']}/{q['wtl']['T']}/{q['wtl']['L']} | {q['failed_vs_float_common']} | {q['sat']['tracks_any']} / {q['sat']['tracks']} |")
    out.append("")
out.append("### DSP48E2 slices\n")
out.append("| mode | widths | multiplies / track | multiplies as 1 slice each (DSP) | slices / track | DSP (width rule) |\n|---|---|---|---|---|---|")
for m, b in (("beam", True), ("free", False)):
    for lab, w in (("this mode", S[m]["widths"]), ("joint", joint)):
        t = dsp.dsp_table(w, S[m]["lut"], b)
        out.append(f"| {m} | {lab} | {t['mults']:.0f} | {t['dsp_if_one_slice_per_multiply']} | {t['slices']:.0f} | {t['dsp']} |")
t = dsp.dsp_table(joint, S["beam"]["lut"], True)
out.append("\nper stage (beam, joint widths):\n\n| stage | multiplies / track | slices / track |\n|---|---|---|")
for k, v in t["stages"].items():
    out.append(f"| {k} | {v['mults']:.0f} | {v['slices']:.0f} |")
sd = dsp.seed_estimate(joint, 5.74)
out.append(f"\nseed estimate: {sd['mults']:.0f} multiplies, {sd['slices']:.0f} slices, {sd['dsp']} DSP")
lt = dsp.latency(S["beam"]["lut"], 5.74)
out.append(f"\nlatency: {json.dumps(lt)}")
(H / "tables.md").write_text("\n".join(out))
print("\n".join(out))
