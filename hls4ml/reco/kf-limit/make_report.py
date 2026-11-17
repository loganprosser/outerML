"""results.json + synth.json + validate.json -> report_tables.md (tables for report.md).  usage: make_report.py"""
import json

import numpy as np

import lib as L

R = json.load(open(L.HERE / "results.json"))
SY = json.load(open(L.HERE / "synth.json"))
BINS = ["2-5", "5-10", "10-30", "30-65", "65-100", "100-135", ">=135"]
UNIT = dict(d0="um", z0="mm", phi="mrad", pt="%", eta="1e-4")
FITS = [("official KF", "official KF"), ("firmware KF", "firmware KF"), ("ours + LUT", "ours (kf-holistic final + LUT)"), ("improved KF (K4c) + LUT", "improved KF (K4c + LUT)")]
OWN = {"official KF": "L0p", "firmware KF": "L0p", "ours + LUT": "L4", "improved KF (K4c) + LUT": "L4"}
out = []


def pars(mode):
    return ("d0", "z0", "phi", "pt", "eta") if mode == "free" else ("z0", "phi", "pt", "eta")


def cellv(mode, p, reg, b):
    return R[mode]["cells"].get(f"{p}|{reg}|{b}", {})


def ratio_table(mode, reg, den):
    o = [f"| par | fit | " + " | ".join(BINS) + " |", "|---|---|" + "---|" * len(BINS)]
    for p in pars(mode):
        o.append(f"| {p} [{UNIT[p]}] | limit 1 sigma ({'L4m' if den == 'L4m' else 'L0p / L4'}) | " + " | ".join((f"{cellv(mode, p, reg, b)['lim']['L4m']:.4g}" if den == "L4m" else f"{cellv(mode, p, reg, b)['lim']['L0p']:.4g} / {cellv(mode, p, reg, b)['lim']['L4']:.4g}") if "lim" in cellv(mode, p, reg, b) else "-" for b in BINS) + " |")
        for f, nm in FITS:
            if f not in R[mode]["fits"]:
                continue
            cs = []
            for b in BINS:
                c = cellv(mode, p, reg, b)
                s = "L4m" if den == "L4m" else OWN[f]
                cs.append(f"{c['ratio'][f][s]['r']:.2f}" if "ratio" in c else "-")
            o.append(f"| | {nm} | " + " | ".join(cs) + " |")
    return "\n".join(o)


for mode in ("beam", "free"):
    for reg in ("all", "barrel", "endcap"):
        for den in ("L4m", "own"):
            out.append(f"@@T_{mode}_{reg}_{den}\n{ratio_table(mode, reg, den)}\n")

# ---- pulls
for mode in ("beam", "free"):
    o = ["| par | fit | " + " | ".join(BINS) + " |", "|---|---|" + "---|" * len(BINS)]
    for p in pars(mode):
        for f, nm in (("official KF", "official KF"), ("ours + LUT", "ours + LUT")):
            cs = []
            for b in BINS:
                c = R[mode]["pulls"].get(f"{p}|all|{b}", {}).get(f)
                cs.append(f"{c['pull_s68']:.2f}" if c else "-")
            o.append(f"| {p} | {nm} | " + " | ".join(cs) + " |")
    out.append(f"@@T_pull_{mode}\n" + "\n".join(o) + "\n")

# ---- ladder (limit 1 sigma, beam and free, all eta)
for mode in ("beam", "free"):
    for p in pars(mode):
        o = [f"| set | " + " | ".join(BINS) + " |", "|---|" + "---|" * len(BINS)]
        for s, nm in (("L0n", "L0n official diag errors, no bend, no scattering"), ("L1n", "L1n exact cov, no bend, no scattering"), ("L2n", "L2n + bend, no scattering"), ("L0", "L0 = L0n + scattering"), ("L1", "L1 = L1n + scattering"),
                      ("L2", "L2 (= L3) = L2n + scattering"), ("L0p", "L0p = L0 + pre-first-stub kink"), ("L1p", "L1p = L1 + pre-first-stub kink"), ("L4", "L4 = L2 + pre-first-stub kink"), ("L4m", "L4m = L4 with measured stub errors"), ("L4sl", "L4sl = L4m with measured per-layer scattering")):
            o.append(f"| {nm} | " + " | ".join(f"{R[mode]['sets'][f'{p}|all|{b}'][s]:.4g}" for b in BINS) + " |")
        out.append(f"@@T_ladder_{mode}_{p} [{UNIT[p]}]\n" + "\n".join(o) + "\n")

# ---- information gains (limit ratio), all eta and barrel / endcap
for mode in ("beam", "free"):
    o = ["| par | region | gain | " + " | ".join(BINS) + " |", "|---|---|---|" + "---|" * len(BINS)]
    for p in pars(mode):
        for reg in ("all", "barrel", "endcap"):
            for a, b_, nm in (("Xpl", "Xnp", "cluster-width parity, lower sensor only"), ("Xpb", "Xnp", "parity of both sensors"), ("X2b", "X2a", "second stub of overlapping modules"), ("Xr6", "Xr6t", "per-module X0 (sigma_ln 0.6), known vs two-value table")):
                S = R[mode]["sets"]
                o.append(f"| {p} | {reg} | {nm} | " + " | ".join(f"{(S[f'{p}|{reg}|{b}'][a] / S[f'{p}|{reg}|{b}'][b_]) if a != 'Xr6' else (S[f'{p}|{reg}|{b}']['Xr6t'] / S[f'{p}|{reg}|{b}']['Xr6']):.3f}" for b in BINS) + " |")
    out.append(f"@@T_gain_{mode}\n" + "\n".join(o) + "\n")

# ---- gaps: cells where ours + LUT is > 5 % above L4m
gp = []
nc = {}
for mode in ("beam", "free"):
    for p in pars(mode):
        for reg in ("all", "barrel", "transition", "endcap"):
            for b in BINS:
                c = cellv(mode, p, reg, b)
                if "ratio" not in c:
                    continue
                r = c["ratio"]["ours + LUT"]
                key = (mode, p)
                nc.setdefault(key, [0, 0])
                nc[key][1] += 1
                if r["L4m"]["r"] > 1.05:
                    nc[key][0] += 1
                    pu = R[mode]["pulls"].get(f"{p}|{reg}|{b}", {}).get("ours + LUT", {})
                    gp.append(f"| {mode} | {p} | {reg} | {b} | {r['L4m']['r']:.3f} ({r['L4m']['lo']:.3f}-{r['L4m']['hi']:.3f}) | {r['L4']['r']:.3f} | {r['L4sl']['r']:.3f} | {pu.get('pull_s68', float('nan')):.2f} | {pu.get('tail2', float('nan')):.2f} | {R[mode]['bias'][f'{p}|{reg}|{b}']['ours + LUT'] / c['lim']['L4m']:+.2f} |")
out.append("@@T_gapcount\n| mode | par | cells above 1.05 | cells |\n|---|---|---|---|\n" + "\n".join(f"| {k[0]} | {k[1]} | {v[0]} | {v[1]} |" for k, v in nc.items()) + "\n")
out.append("@@T_gaplist\n| mode | par | region | pT bin [GeV] | ours + LUT / L4m (16-84 %) | / L4 | / L4sl | pull 1 sigma | tail index | median bias / limit |\n|---|---|---|---|---|---|---|---|---|---|\n" + "\n".join(gp) + "\n")

# ---- improved KF vs ours difference
d = []
for mode in ("beam", "free"):
    rr = []
    for p in pars(mode):
        for reg in ("all", "barrel", "transition", "endcap"):
            for b in BINS:
                c = cellv(mode, p, reg, b)
                if "ratio" in c:
                    rr.append(c["ratio"]["improved KF (K4c) + LUT"]["L4m"]["r"] / c["ratio"]["ours + LUT"]["L4m"]["r"])
    d.append(f"{mode}: improved KF / ours 1 sigma ratio over {len(rr)} cells: median {np.median(rr):.3f}, min {min(rr):.3f}, max {max(rr):.3f}")
out.append("@@T_impvsours\n" + "\n".join(d) + "\n")

# ---- bias summary
bs = []
for mode in ("beam", "free"):
    for f in ("official KF", "ours (kf-holistic final)", "ours + LUT"):
        v = []
        for p in pars(mode):
            for reg in ("all", "barrel", "endcap"):
                for b in BINS:
                    c = cellv(mode, p, reg, b)
                    if "lim" in c:
                        v.append((abs(R[mode]["bias"][f"{p}|{reg}|{b}"][f]) / c["lim"]["L4m"], p, reg, b))
        a = np.array([x[0] for x in v])
        w = max(v)
        bs.append(f"| {mode} | {f} | {np.median(a):.3f} | {np.percentile(a, 90):.3f} | {w[0]:.2f} ({w[1]} {w[2]} {w[3]} GeV) | {(a > 0.2).sum()} of {len(a)} |")
out.append("@@T_bias\n| mode | fit | median abs(median error)/limit | 90th percentile | worst | cells above 0.2 |\n|---|---|---|---|---|---|\n" + "\n".join(bs) + "\n")
# ---- synthetic
o = ["| pT bin [GeV] | " + " | ".join(f"{p}" for p in ("d0", "z0", "phi", "pt", "eta")) + " | n |", "|---|---|---|---|---|---|---|"]
for k, v in SY.items():
    o.append(f"| {k.replace('1000000000.0', 'inf')} | " + " | ".join(f"{v[p]['ratio']:.3f}" for p in ("d0", "z0", "phi", "pt", "eta")) + f" | {v['z0']['n']} |")
out.append("@@T_synth\n" + "\n".join(o) + "\n")
open(L.HERE / "report_tables.md", "w").write("\n".join(out))
print("ok", len(out))

# ---- ranges (all eta) and condensed ladder, written to report_tables.md; extra keys merged into results.json
rg = ["| mode | fit | par | vs L4m: min-max over 7 pT bins | vs own set: min-max |", "|---|---|---|---|---|"]
for mode in ("beam", "free"):
    for f, nm in FITS:
        if f not in R[mode]["fits"]:
            continue
        for p in pars(mode):
            a = [cellv(mode, p, "all", b)["ratio"][f]["L4m"]["r"] for b in BINS]
            c = [cellv(mode, p, "all", b)["ratio"][f][OWN[f]]["r"] for b in BINS]
            rg.append(f"| {mode} | {nm} | {p} | {min(a):.2f}-{max(a):.2f} | {min(c):.2f}-{max(c):.2f} |")
cond = ["| set | " + " | ".join(f"{p} {b}" for p in ("z0", "phi", "pt", "eta") for b in ("10-30", ">=135")) + " |", "|---|" + "---|" * 8]
for s, nm in (("L0n", "L0n official diag errors, no bend, no scattering"), ("L1n", "L1n exact module covariance"), ("L2n", "L2n + bend"), ("L0", "L0 = L0n + scattering"), ("L1", "L1 = L1n + scattering"), ("L2", "L2 (= L3) = L2n + scattering"),
              ("L0p", "L0p = L0 + pre-first-stub kink"), ("L4", "L4 = L2 + pre-first-stub kink"), ("L4m", "L4m = L4 with measured stub errors"), ("L4sl", "L4sl = L4m with measured per-layer scattering")):
    cond.append(f"| {nm} | " + " | ".join(f"{R['beam']['sets'][f'{p}|all|{b}'][s]:.4g}" for p in ("z0", "phi", "pt", "eta") for b in ("10-30", ">=135")) + " |")
open(L.HERE / "report_tables.md", "a").write("\n@@T_ranges\n" + "\n".join(rg) + "\n\n@@T_ladder_cond (beam, all |eta|; z0 mm, phi mrad, pT %, eta 1e-4)\n" + "\n".join(cond) + "\n")
R["validation"] = json.load(open(L.HERE / "validate.json"))
R["synthetic_closure_assumed_noise"] = SY
R["synthetic_closure_measured_noise"] = json.load(open(L.HERE / "synth_meas.json"))
json.dump(R, open(L.HERE / "results.json", "w"), indent=1)
