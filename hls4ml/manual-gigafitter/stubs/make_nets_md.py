"""results_nets_{g17,pu}.json -> markdown tables for report.md section 'Neural networks' (python3 make_nets_md.py g17|pu)"""
import json, sys
t = sys.argv[1]
r = json.load(open(f"results_nets_{t}.json"))
B, F = r["beam"], r["free"]
BINS = ["2-5", "5-10", "10-30", "30-65", "65-100", "100-135", ">=135"]
UN = dict(pt="% of pT", z0="mm", phi="mrad", eta="1e-4", d0="um")
NN = "one net (mean over seeds)"; MP = "5-seed mean prediction"
rows = ["gigafit + Lorentz", "gigafit + Lorentz + LUT", "official KF", "improved KF + LUT", "Frankenstein c 16x16"] + [f"NN{c} 16x16, {NN}" for c in ("1", "2", "3", "123")] + [f"NN{c} 16x16, {MP}" for c in ("1", "2", "3", "123")]
# DSP per row: fit chains x fit + C1 solves + nets (evaluate_nets.fit_dsp); base rows 2 chains (beam, d0 free)
D = B["dsp"]
dsp = {"gigafit + Lorentz": "530 (2 fits; lin.py: 784)", "gigafit + Lorentz + LUT": "530 (2 fits; lin.py: 784)", "official KF": "79 / 111", "improved KF + LUT": "185 to 308", "Frankenstein c 16x16": "1,711 to 1,834"}
for c in ("1", "2", "3", "123"):
    d = D[c]
    dsp[f"NN{c} 16x16, {NN}"] = f"{d['total_265']:,} (lin.py {d['total_392']:,}; {d['chains']} fits; nets {d['nets']:,}; without C1 {d['total_265_no_c1']:,})"
    dsp[f"NN{c} 16x16, {MP}"] = f"{d['mean_prediction_265']:,} (lin.py {d['mean_prediction_392']:,}; {d['mean_prediction_chains']} fits; nets {d['mean_prediction_nets']:,}; without C1 {d['mean_prediction_265_no_c1']:,})"
def sg(nm, p, b, g="all"):
    m = F if p == "d0" else B
    return m["sigma"][nm][f"{p}|{g}|{b}"]
def f(x): return f"{x:.4g}"
def sgs(nm, p, b):
    s = sg(nm, p, b)
    if nm.endswith(NN):
        return f"{f(s)} ({f(sg(nm + ' min', p, b))}-{f(sg(nm + ' max', p, b))})"
    return f(s)
cols = [(p, b) for p in ("pt", "z0", "phi", "eta", "d0") for b in ("2-5", ">=135")]
print(f"### 1 sigma, {t}, all |eta| (one net: mean over 5 seeds, min-max over seeds in brackets)\n")
print("| model | " + " | ".join(f"{p} {b} GeV [{UN[p]}]" for p, b in cols) + " | DSP (fits x 265, + nets; lin.py 392) |\n|---|" + "---|" * (len(cols) + 1))
for nm in rows:
    print(f"| {nm} | " + " | ".join(sgs(nm, p, b) for p, b in cols) + f" | {dsp[nm]} |")
for p in ("pt", "z0"):
    print(f"\n{p} [{UN[p]}], all |eta|, per pT bin\n\n| model | " + " | ".join(f"{b} GeV" for b in BINS) + " |\n|---|" + "---|" * len(BINS))
    for nm in rows:
        print(f"| {nm} | " + " | ".join(sgs(nm, p, b) for b in BINS) + " |")
refs = ["official KF", "improved KF + LUT", "gigafit + Lorentz", "gigafit + Lorentz + LUT", "Frankenstein c 16x16"]
def wc(m, nm, ref):
    w = m["wtl"][f"{nm} vs {ref}"]
    c = w["count"]
    s = "{W}/{T}/{L}".format(**c)
    return s + (f" ({int(min(w['min'][0],w['min'][0]))}-{int(w['max'][0])} W, {int(w['min'][2])}-{int(w['max'][2])} L)" if "min" in w else "")
print(f"\nW/T/L, {t} (one net: mean over seeds, W and L range over seeds in brackets; beam 112 cells, d0 28 cells)\n")
print("| model | " + " | ".join(f"beam vs {x} | d0 vs {x}" for x in refs) + " |\n|---|" + "---|" * (2 * len(refs)))
for nm in rows[5:]:
    print(f"| {nm} | " + " | ".join(wc(B, nm, x) + " | " + wc(F, nm, x) for x in refs) + " |")
print("\nBase rows (single count, same cells)\n\n| model | " + " | ".join(f"beam vs {x} | d0 vs {x}" for x in refs[3:4]) + " |\n|---|---|---|")
for nm in rows[:5]:
    x = "gigafit + Lorentz + LUT"
    if nm != x:
        print(f"| {nm} | " + wc(B, nm, x) + " | " + wc(F, nm, x) + " |")
print("\nW/T/L per parameter (28 cells each; one net, mean over seeds)\n")
for ref in refs:
    print(f"\nvs {ref}\n\n| model | z0 | phi | pT | eta | d0 |\n|---|---|---|---|---|---|")
    for nm in rows[5:]:
        k = f"{nm} vs {ref}"
        g = lambda m, p: "{W}/{T}/{L}".format(**m["wtl_param"][k][p])
        print(f"| {nm} | " + " | ".join(g(B, p) for p in ("z0", "phi", "pt", "eta")) + " | " + g(F, "d0") + " |")
