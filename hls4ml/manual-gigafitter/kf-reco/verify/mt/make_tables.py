"""kf-reco: kf_reco.json (+ theorem, cost, checks json) -> tables.md (markdown fragments, pasted into report.md). Local, numpy only."""
import json
import numpy as np
D = json.load(open("kf_reco.json")); C = json.load(open("cost_kf.json")); T = json.load(open("theorem_test_disp.json")); CH = json.load(open("checks.json"))
PAR = ["d0", "z0", "phi", "pt", "eta"]; U = dict(d0="um", z0="mm", phi="mrad", pt="% of pT", eta="1e-4"); BINS = D["bins"]
NAME = {"O5": "O5 official model, 5 par", "O5s": "O5s = O5 + official scattering term", "O4": "O4 official model, 4 par (d0 = 0)", "O4s": "O4s = O4 + official scattering term",
        "I1": "I1 improved, 1 linearisation", "I2": "I2 improved, 2 linearisations", "P": "plain gigafit (fit 2)"}
nm = lambda r: NAME[r.split("+")[0]] + (" + LUT" if r.endswith("+LUT") else "") if r != "P+LUT" else "plain gigafit (fit 2) + LUT"
ROWS = list(D["rows"])
g = lambda tab, t, reg, b: tab[f"{t}|{reg}|{b}"]
def f(x): return f"{x:.4g}"
refs = D["refs"]
nn2 = lambda t, reg, b: np.mean([g(refs[f"nn2_s{s}"]["s68"], t, reg, b) for s in range(1, 6)])
out = []
def ptab(title, getrow, reg, key):
    out.append(f"\n**{title}**\n")
    out.append("| row | " + " | ".join(f"{t} [{U[t]}]" for t in PAR) + " |\n|---|" + "---|" * 5)
    for name, fn in getrow:
        out.append(f"| {name} | " + " | ".join(f(fn(t, reg, key)) for t in PAR) + " |")
rowsets = [("plain gigafit (fit 2)", lambda t, r, b: g(refs["plain"]["s68"], t, r, b)),
           ("gigafit + NN2 16x16 (mean of 5 nets)", nn2),
           ("gigafit + NN2 16x16, mean prediction of the 5", lambda t, r, b: g(refs["nn2_ens"]["s68"], t, r, b)),
           ("deck Step 5 (mean prediction of 10 nets)", lambda t, r, b: g(refs["deck_ens"]["s68"], t, r, b))]
rowsets += [(nm(r), (lambda r: lambda t, reg, b: g(D["rows"][r]["s68"], t, reg, b))(r)) for r in ROWS]
ptab("1 sigma, all tracks (all |eta|, all pT)", rowsets, "all", "all")
for b in BINS:
    ptab(f"1 sigma, pT {b} GeV, all |eta|", rowsets, "all", b)
# W/T/L
out.append("\n**W/T/L of 100 cells (better / tie / worse), paired bootstrap B = 2000; nets: mean over the net's seeds**\n")
out.append("| filter row | vs plain gigafit | vs NN2 16x16 (5 nets, mean) | vs NN2 mean prediction | vs deck Step 5 (10 nets, mean) | vs deck mean prediction |\n|---|---|---|---|---|---|")
for r in ROWS:
    w = D["rows"][r]["wtl"]
    c = lambda k: f'{w[k]["all"]["W"]}/{w[k]["all"]["T"]}/{w[k]["all"]["L"]}'
    m = lambda k: f'{w[k]["W"]:.1f}/{w[k]["T"]:.1f}/{w[k]["L"]:.1f}'
    out.append(f"| {nm(r)} | {c('plain')} | {m('nn2_seeds_mean')} | {c('nn2_ens')} | {m('deck_seeds_mean')} | {c('deck_ens')} |")
out.append("\n**W/T/L per parameter (20 cells each) vs the plain gigafit; vs gigafit + NN2 (mean over 5 nets)**\n")
out.append("| filter row | " + " | ".join(f"{t}" for t in PAR) + " |\n|---|" + "---|" * 5)
for r in ROWS:
    w = D["rows"][r]["wtl"]
    out.append(f"| {nm(r)} vs plain | " + " | ".join("{W}/{T}/{L}".format(**w["plain"]["per"][t]) for t in PAR) + " |")
    out.append(f"| {nm(r)} vs NN2 | " + " | ".join("{:.1f}/{:.1f}/{:.1f}".format(*w["nn2_seeds_mean"][t]) for t in PAR) + " |")
out.append("\n**non-finite KF errors per row (tracks, of 12,126 per set)**: " + "; ".join(f"{r}: " + ",".join(f"{t} {D['rows'][r]['nonfinite'][t]}" for t in PAR) for r in ROWS[:1] + ROWS[-1:]))
out.append("\n**observed 1 sigma / median predicted sigma (all tracks)**\n\n| row | " + " | ".join(PAR) + " |\n|---|" + "---|" * 5)
for r, v in D["observed_over_median_predicted_sigma"].items():
    out.append(f"| {r} | " + " | ".join(f"{v[t]:.3g}" for t in PAR) + " |")
out.append("\n**DSP**\n\n| filter | mults per update | hits per track | linearisations | mults per track | DSP | DSP, one pass |\n|---|---|---|---|---|---|---|")
for k, v in C.items():
    out.append(f"| {k} | " + (f"{v['mults_per_update']} | {v['hits_per_track']:.2f} | {v['passes']} | {v['mults_per_track']} | {v['dsp']} | {v['dsp_one_pass']} |" if "passes" in v else f"- | - | - | - | {v['dsp']} | - |"))
open("tables.md", "w").write("\n".join(out))
print("\n".join(out))

# ---- theorem tables
th = []
LAB = {"kf30_prior100 vs conv": "KF, process noise off, 30 linearisations, prior x100  vs  converged fit (30 GN steps)",
       "kf30 vs conv": "same, prior x1 (the rows' prior)", "kf2 vs fit2": "KF, process noise off, 2 linearisations, prior x1  vs  fit 2 (2 GN steps)",
       "kf30_prior100 vs fit2": "KF, process noise off, 30 linearisations, prior x100  vs  fit 2 (2 GN steps)", "conv vs fit2": "converged fit (30 GN steps)  vs  fit 2 (2 GN steps)",
       "kf10_pn vs conv": "KF with process noise (10 linearisations)  vs  converged fit (not expected equal)"}
for sel in ("ok", "all"):
    for nmset in ("test_disp", "test_prompt"):
        Tj = json.load(open(f"theorem_{nmset}.json"))
        th.append(f"\n**{nmset}, {sel} tracks ({Tj['n_ok'] if sel == 'ok' else Tj['n_tracks']}): difference of the predicted sigma, max / 99th percentile of |KF - fit| in the parameter's unit** ({', '.join(f'{t} {U[t]}' for t in PAR)})\n")
        th.append("| comparison | " + " | ".join(PAR) + " |\n|---|" + "---|" * 5)
        for k, lab in LAB.items():
            v = Tj[f"{k} [{sel}]"]
            th.append(f"| {lab} | " + " | ".join(f"{v[t]['sigma_diff']['max']:.3g} / {v[t]['sigma_diff']['p99']:.3g}" for t in PAR) + " |")
        th.append(f"\n**{nmset}, {sel} tracks: same, relative to the fit's sigma** \n")
        th.append("| comparison | " + " | ".join(PAR) + " |\n|---|" + "---|" * 5)
        for k, lab in LAB.items():
            v = Tj[f"{k} [{sel}]"]
            th.append(f"| {lab} | " + " | ".join(f"{v[t]['sigma_rel_diff']['max']:.2g} / {v[t]['sigma_rel_diff']['p99']:.2g}" for t in PAR) + " |")
        th.append(f"\n**{nmset}, {sel} tracks: difference of the estimate in units of the fit's predicted sigma, max / 99th percentile of |KF - fit| / sigma**\n")
        th.append("| comparison | " + " | ".join(PAR) + " |\n|---|" + "---|" * 5)
        for k, lab in LAB.items():
            v = Tj[f"{k} [{sel}]"]
            th.append(f"| {lab} | " + " | ".join(f"{v[t]['estimate_diff_in_sigma']['max']:.2g} / {v[t]['estimate_diff_in_sigma']['p99']:.2g}" for t in PAR) + " |")
open("tables_theorem.md", "w").write("\n".join(th))
pr = CH["test_prompt 1 sigma all five parameters"]
pp = ["\n**test_prompt (12,126 tracks), 1 sigma, all tracks, all five parameters (extra: the 4-parameter mode is the right model here)**\n", "| row | " + " | ".join(f"{t} [{U[t]}]" for t in PAR) + " |\n|---|" + "---|" * 5]
for r, v in pr.items():
    pp.append(f"| {r} | " + " | ".join(f"{v[t]:.4g}" for t in PAR) + " |")
open("tables_prompt.md", "w").write("\n".join(pp))
print("\n".join(pp))
