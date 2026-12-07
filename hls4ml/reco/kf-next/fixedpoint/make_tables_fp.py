"""markdown tables from results_{SPEC}.json (eval_fp.py) and out/sat_test_{SPEC}.json: 1 sigma float vs fixed (lowest / highest pT bin), W/T/L, B1 gain, saturation.  usage: make_tables_fp.py SPEC > tables_SPEC.md"""
import json
import sys

ss = sys.argv[1]
r = json.load(open(f"results_{ss}.json"))
sat = json.load(open(f"out/sat_test_{ss}.json"))
UNIT = dict(d0="um", z0="mm", phi="mrad", pt="% of pT", eta="1e-4")
MODES = ["K4c", "K4 RTS", "B1"]
names = sorted({k.split(" vs ")[0] for k in r["beam"]["wtl"]})
rows = r["beam"]["rows"]
base = [n for n in rows if n.endswith(" K4c")]
cfgs = [n[:-4] for n in base]
out = []
f = lambda v: "-" if v is None or v != v else f"{v:.4g}"
for mode, pars in (("beam", ["pt", "z0", "phi", "eta"]), ("free", ["d0"])):
    S = r[mode]["sigma"]
    for g in ("all", "barrel", "transition", "endcap"):
        out.append(f"\n### {mode}, |eta| {g}: 1 sigma (P84.13 - P15.87)/2 of estimate - truth, with LUT, 2-5 GeV / >=135 GeV\n")
        out.append("| row | " + " | ".join(f"{p} [{UNIT[p]}] 2-5 / >=135" for p in pars) + " |\n|---|" + "---|" * len(pars))
        for c in cfgs:
            for m in MODES:
                nm = f"{c} {m} + LUT"
                if nm in S:
                    out.append(f"| {nm} | " + " | ".join(f"{f(S[nm].get(f'{p}|{g}|2-5'))} / {f(S[nm].get(f'{p}|{g}|>=135'))}" for p in pars) + " |")
out.append("\n### W/T/L (paired bootstrap, 95 percent, B=" + str(r["B"]) + "); W = first row better\n")
out.append("| comparison | beam 112 cells (W/T/L) | d0 free 28 cells (W/T/L) |\n|---|---|---|")
for k, v in r["beam"]["wtl"].items():
    c, d = v["count"], r["free"]["wtl"][k]["count"]
    out.append(f"| {k} | {c['W']}/{c['T']}/{c['L']} | {d['W']}/{d['T']}/{d['L']} |")
out.append("\n### saturation (fraction of quantisations clipped, test set, both modes), classes with any clipping\n")
for k, v in sat.items():
    bad = {c: a / b for c, (a, b) in v.items() if a}
    out.append(f"- {k}: " + (", ".join(f"{c} {x:.2e}" for c, x in sorted(bad.items(), key=lambda t: -t[1])[:12]) if bad else "none"))
print("\n".join(out))
