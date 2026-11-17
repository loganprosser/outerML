"""assemble tables for report.md and results.json from rep.json (report_imp.py), cost.json, logs/check_port_full.txt, logs/classes_*.txt.  Usage: python3 make_report.py  -> fragments.md, results.json"""
import json, re
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
r = json.load(open(HERE / "rep.json"))
cost = json.load(open(HERE / "cost.json"))
BINS = ["2-5", "5-10", "10-30", "30-65", "65-100", "100-135", ">=135"]
UN = dict(d0="um", z0="mm", phi="mrad", pt="%", eta="1e-4")
FIN, K4, OFF = "P2 pre-kink 0.08 at 8cm", "K4 +material before first stub (RTS)", "official KF"
def w(mode, o, ref, sel):
    k = "|".join((mode, o, ref, sel))
    if k not in r["grids"]:
        return "-"
    c = r["grids"][k]["count"]
    return f"{c['W']}/{c['T']}/{c['L']}"
STEPS = [("P0 port quantised", "port of the official KF (reproduction, quantised as the official output)"), ("K0 default info", "S0 exact stub geometry, same information as official (KF0)"),
         ("K1 +Lorentz", "S1 (a) + Lorentz-corrected positions"), ("K2 +bend", "S2 (b) + bend as measurement"),
         ("K3a +process noise, filter only", "S3a (c) + process noise, final filtered state (outermost segment)"), ("K3b +process noise, RTS smoother", "S3b (c-i) + RTS smoother to the first segment"),
         ("K3c +process noise, outside-in refit", "S3c (c-ii) outside-in refit instead of smoother"), (K4, "S4 (d) + material before first stub + beam row (RTS)"),
         ("K4c material before first stub (outside-in)", "S4c (d) with the outside-in refit")]
out = []
for mode in ("beam", "free"):
    out.append(f"\n#### {mode}: W/T/L over {'112' if mode=='beam' else '140'} cells (par x 7 pT bins x 4 regions), paired bootstrap B=300\n")
    out.append("| step | vs official KF: all | odd | even | with LUT vs official KF + LUT: all | odd | even | with LUT vs kf-holistic final + LUT: all | odd | even |\n|---|---|---|---|---|---|---|---|---|---|")
    for nm, lab in STEPS:
        g = lambda o, ref, s: w(mode, o, ref, s)
        if nm.startswith("P0"):
            out.append(f"| {lab} | {g(nm, OFF, 'all')} | {g(nm, OFF, 'odd')} | {g(nm, OFF, 'even')} | - | - | - | - | - | - |")
        else:
            out.append(f"| {lab} | {g(nm, OFF, 'all')} | {g(nm, OFF, 'odd')} | {g(nm, OFF, 'even')} | " + " | ".join(g(nm + " + LUT", "official KF + LUT", s) for s in ("all", "odd", "even")) + " | " + " | ".join(g(nm + " + LUT", FIN + " + LUT", s) for s in ("all", "odd", "even")) + " |")
    out.append(f"| kf-holistic final (no LUT / + LUT) | {w(mode, FIN, OFF, 'all')} | {w(mode, FIN, OFF, 'odd')} | {w(mode, FIN, OFF, 'even')} | " + " | ".join(w(mode, FIN + " + LUT", "official KF + LUT", s) for s in ("all", "odd", "even")) + " | - | - | - |")
# step gains each vs previous (all eta), ratio of 1 sigma
chain = [("K0 default info", OFF), ("K1 +Lorentz", "K0 default info"), ("K2 +bend", "K1 +Lorentz"), ("K3a +process noise, filter only", "K2 +bend"), ("K3b +process noise, RTS smoother", "K3a +process noise, filter only"),
         ("K3c +process noise, outside-in refit", "K3b +process noise, RTS smoother"), (K4, "K3c +process noise, outside-in refit")]
S = r
def s68(mode, nm, p, gq, b, sel="all"):
    return S[mode]["rows_s68"][sel][nm][f"{p}|{gq}|{BINS[b]}"]
out.append("\n#### step gains: ratio of 1 sigma (step / previous step; first row: / official KF), all |eta|, pT 2-5, 10-30, >=135 GeV (no LUT); verdict of the paired bootstrap in rep.json\n")
for mode in ("beam", "free"):
    pars = ("z0", "phi", "pt", "eta") if mode == "beam" else ("d0", "z0", "phi", "pt", "eta")
    out.append(f"\n{mode}\n\n| step | " + " | ".join(f"{p} {b}" for p in pars for b in (0, 2, 6)) + " |\n|---|" + "---|" * (3 * len(pars)))
    for nm, prev in chain:
        cells = []
        for p in pars:
            for b in (0, 2, 6):
                cells.append(f"{s68(mode, nm, p, 'all', b) / s68(mode, prev, p, 'all', b):.3f}")
        out.append(f"| {nm} / {prev[:24]} | " + " | ".join(cells) + " |")
# absolute 1 sigma
rowsabs = [OFF, "official KF + LUT", "K0 default info", "K1 +Lorentz", "K2 +bend", "K3b +process noise, RTS smoother", K4, K4 + " + LUT", FIN + " + LUT"]
for mode in ("beam", "free"):
    pars = ("z0", "phi", "pt", "eta") if mode == "beam" else ("d0", "z0", "phi", "pt", "eta")
    for gq in ("all", "endcap"):
        for p in pars:
            out.append(f"\n{mode} | {gq} | {p} [{UN[p]}] 1 sigma (all muons)\n\n| row | " + " | ".join(BINS) + " |\n|---|" + "---|" * 7)
            for nm in rowsabs:
                out.append(f"| {nm} | " + " | ".join(f"{s68(mode, nm, p, gq, b):.4g}" for b in range(7)) + " |")
# K4 vs holistic equality
eq = {}
for mode in ("beam", "free"):
    for o, ref in ((K4 + " + LUT", FIN + " + LUT"), (K4, FIN), ("K3b +process noise, RTS smoother", FIN)):
        g = r["grids"]["|".join((mode, o, ref, "all"))]["cells"]
        rat = np.array([v[1] for v in g.values()])
        eq[f"{mode}|{o}|{ref}"] = dict(min=float(rat.min()), median=float(np.median(rat)), max=float(rat.max()), mean_abs_dev=float(np.mean(np.abs(rat - 1))))
out.append("\n#### ratio of 1 sigma, ours / kf-holistic final, over all cells (all muons)\n\n| mode | row | vs | min | median | max | mean abs deviation from 1 |\n|---|---|---|---|---|---|---|")
for k, v in eq.items():
    m, o, ref = k.split("|")
    out.append(f"| {m} | {o} | {ref} | {v['min']:.3f} | {v['median']:.3f} | {v['max']:.3f} | {v['mean_abs_dev']:.4f} |")
# extras
ex = [("X1 K4 scattering scale 0.5", "scale 0.5"), ("X2 K4 scattering scale 2", "scale 2"), ("X3 K4 with fixed seed pT in Q", "Q with the fixed seed pT instead of the state pT"), ("X5 K4 no bend", "no bend"),
      ("X6 K3b no material before first stub, official unc. term kept", "K3b + official uncorrelated phi term kept"), ("X4c K4 seed prior variance x0.01", "seed prior variance x0.01"), ("X4b K4 seed prior variance x100", "seed prior variance x100"),
      ("X4d K4 seed prior variance x1e4", "seed prior variance x1e4"), ("S0 K4 linearised at the official KF output", "K4 linearised at the official KF output (instead of our W fit)"), ("S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result", "S0 + one re-linearisation"),
      ("S1 K0 default info linearised at the official KF output", "K0 linearised at the official KF output")]
out.append("\n#### other ideas (with LUT unless stated): W/T/L vs K4 + LUT (rows with LUT) and vs kf-holistic final + LUT; tuned on even, scored on odd = compare the odd and even columns\n")
for mode in ("beam", "free"):
    out.append(f"\n{mode}\n\n| variant | vs K4 + LUT: all | odd | even | vs kf-holistic final + LUT: all | odd | even | vs official KF + LUT: all | odd | even |\n|---|---|---|---|---|---|---|---|---|---|")
    for nm, lab in ex:
        a = lambda ref, s: (w(mode, nm + " + LUT", ref, s) if (mode + "|" + nm + " + LUT|" + ref + "|" + s) in "|".join([]) or ("|".join((mode, nm + " + LUT", ref, s)) in r["grids"]) else "-")
        out.append(f"| {lab} | " + " | ".join(a(K4 + " + LUT", s) for s in ("all", "odd", "even")) + " | " + " | ".join(a(FIN + " + LUT", s) for s in ("all", "odd", "even")) + " | " + " | ".join(a("official KF + LUT", s) for s in ("all", "odd", "even")) + " |")
# port vs official W/T/L
out.append("\n#### port of the official KF vs official output, W/T/L\n\n| mode | row | all | odd | even |\n|---|---|---|---|---|")
for mode in ("beam", "free"):
    for nm in ("P0 port float", "P0 port quantised", "P1 port quantised", "P4 port float", "P4 port quantised"):
        out.append(f"| {mode} | {nm} vs official KF | {w(mode, nm, OFF, 'all')} | {w(mode, nm, OFF, 'odd')} | {w(mode, nm, OFF, 'even')} |")
    for nm in ("P4 port float", "P4 port quantised"):
        out.append(f"| {mode} | {nm} vs K0 default info | {w(mode, nm, 'K0 default info', 'all')} | {w(mode, nm, 'K0 default info', 'odd')} | {w(mode, nm, 'K0 default info', 'even')} |")
(HERE / "fragments.md").write_text("\n".join(out))
res = dict(wtl={k: v["count"] for k, v in r["grids"].items()}, K4_vs_holistic=eq, n_muons=r["n_muons"], beam=dict(n_official=r["beam"]["n_official"], n_common=r["beam"]["n_common"]), free=dict(n_official=r["free"]["n_official"], n_common=r["free"]["n_common"]),
           cost=cost, s68_all={m: r[m]["rows_s68"]["all"] for m in ("beam", "free")}, s68_odd={m: r[m]["rows_s68"]["odd"] for m in ("beam", "free")}, s68_even={m: r[m]["rows_s68"]["even"] for m in ("beam", "free")})
(HERE / "results.json").write_text(json.dumps(res, default=float))
print("ok", len(out))
