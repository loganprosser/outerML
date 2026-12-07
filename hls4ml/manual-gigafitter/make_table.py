"""manual-gigafitter: results_seeds.json (+ results.json for DSP, learn_*.json) -> the tables of summary.tex and numbers.json
table.tex      placements at 16x16: single nets (mean over 5 seeds, the deck over its 10 single nets) and the mean prediction of the seeds
table_pt.tex   1 sigma by pT group: plain fit (+- bootstrap standard error), NN2, all three, one deck net (mean +- standard deviation over seeds)
table_size.tex cells better / worse against hidden width (mean over seeds), all-three pT losses
table_nn3.tex  what NN3 learns: held-out 1 sigma of plain fit, NN3, the best simple rule, W fit and deck nets (learn_*.json headline)
DSP = 392 for the fit (reco-study lin.json, 'odr 2 steps', lower hits) + ceil(multiplies per track x 22 / 108) per net, summed over the five parameters
(fpga-config train.py dsp()); NN1 runs once per hit (5.19 hits per track). With NN1 or NN2 each parameter has its own pipeline (its networks change the hits or
the hit weights of its own fit), so the fit counts 5 times (FastFit not counted); with NN3 alone the five networks read one fit. A mean prediction of n seeds costs
n x the networks, and with NN1 or NN2 also n x the fits."""
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R = json.load(open(HERE / "results.json"))  # DSP info only
S = json.load(open(HERE / "results_seeds.json"))
G, PLAIN = S["groups"], S["plain"]
PAR = ("d0", "z0", "phi", "pt", "eta")
FIT = 392
ROWS = [("1", "NN1: on the hits"), ("2", "NN2: after FastFit"), ("2w", "NN2, error scales only"), ("3", "NN3: after the fit"),
        ("12", "NN1 + NN2"), ("13", "NN1 + NN3"), ("23", "NN2 + NN3"), ("123", "all three")]
FMT = dict(d0="{:.1f}", z0="{:.3f}", phi="{:.3f}", pt="{:.2f}", eta="{:.2f}")
pm = lambda x: r"\,{\scriptsize$\pm$" + x + "}"


def name(c):
    return c if c == "deck5" else f"{c}|16x16|0.003"


def nets_dsp(n):
    if n == "deck5":
        return sum(i["dsp"] for i in R["info"]["deck5"].values())
    # rounded up per network, as fpga-config train.py dsp(); NN1 runs once per hit (mean hits per track)
    return sum(math.ceil(i["mults"].get("nn1", 0) * i["nhits"] * 22 / 108) + math.ceil(i["mults"].get("nn2", 0) * 22 / 108) + math.ceil(i["mults"].get("nn3", 0) * 22 / 108)
               for i in R["info"][n].values())


def fits(n):
    """fits per track: one pipeline per parameter when NN1 or NN2 changes the fit"""
    c = n.split("|")[0]
    return 5 if c != "deck5" and ("1" in c or "2" in c) else 1


def dsp(n, k=1):
    """k = number of seeds averaged (mean prediction)"""
    return k * fits(n) * FIT + k * nets_dsp(n) if fits(n) > 1 else FIT + k * nets_dsp(n)


def seeds(n, key):
    g = G[n]
    return np.array([g["per_seed"][str(s)]["s68"][key] for s in g["seeds"]])


def ms(n, key, t):
    v = seeds(n, key)
    return FMT[t].format(v.mean()) + pm(FMT[t].format(v.std(ddof=1)))


def cells(n):
    a = G[n]["across"]
    worse = np.mean([G[n]["per_seed"][str(s)]["wtl"]["all"]["L"] for s in G[n]["seeds"]])
    return f"{a['better_mean']:.1f} ({a['better_min']}--{a['better_max']}) / {worse:.1f}", worse


lines, num = [], dict(single={}, ens={}, plain={})
lines.append(f"none (plain fit) & {FIT:,} & -- & " + " & ".join(FMT[t].format(PLAIN["s68"][f"{t}|all|all"]) for t in PAR) + r" \\")
num["plain"] = {t: dict(s68=PLAIN["s68"][f"{t}|all|all"], boot_se=PLAIN["s68_boot_se"][f"{t}|all|all"]) for t in PAR}
lines.append(r"\midrule")
for c, lab in ROWS + [("deck5", "deck Step 5, one net")]:
    n = name(c)
    cl, worse = cells(n)
    lines.append(f"{lab} & {dsp(n):,} & {cl} & " + " & ".join(ms(n, f"{t}|all|all", t) for t in PAR) + r" \\")
    a = G[n]["across"]
    num["single"][c] = dict(dsp=dsp(n), fits=fits(n), n_seeds=len(G[n]["seeds"]), better_mean=a["better_mean"], better_min=a["better_min"], better_max=a["better_max"],
                            better_per_seed=a["better_per_seed"], worse_mean=worse, per={t: a[f"better_{t}"] for t in PAR},
                            s68_mean={t: float(seeds(n, f"{t}|all|all").mean()) for t in PAR}, s68_sd={t: float(seeds(n, f"{t}|all|all").std(ddof=1)) for t in PAR})
lines.append(r"\midrule")
lines.append(r"\multicolumn{8}{@{}l}{\emph{mean prediction of the seeds}} \\")
for c, lab in (("2", "NN2"), ("3", "NN3"), ("123", "all three"), ("deck5", "deck Step 5")):
    n, k = name(c), len(G[name(c)]["seeds"])
    w = G[n]["ens"]["wtl"]["all"]
    lines.append(f"{lab}, {k} seeds & {dsp(n, k):,} & {w['W']} / {w['L']} & " + " & ".join(FMT[t].format(G[n]["ens"]["s68"][f"{t}|all|all"]) for t in PAR) + r" \\")
    num["ens"][c] = dict(n_seeds=k, dsp=dsp(n, k), wtl=w, per=G[n]["ens"]["wtl"]["per"], s68={t: G[n]["ens"]["s68"][f"{t}|all|all"] for t in PAR})
(HERE / "table.tex").write_text("\n".join(lines) + "\n")

# 1 sigma by pT group, all |eta|
NAME = dict(d0=r"$d_0$ [\textmu m]", z0=r"$z_0$ [mm]", phi=r"$\phi$ [mrad]", pt=r"$p_T$ [\% of $p_T$]", eta=r"$\eta$ [$10^{-4}$]")
pt_rows, num["pt"] = [], {}
for t in PAR:
    keys = [f"{t}|all|{b}" for b in S["bins"]]
    pt_rows.append(f"{NAME[t]} & plain fit & " + " & ".join(FMT[t].format(PLAIN["s68"][k]) + pm(FMT[t].format(PLAIN["s68_boot_se"][k])) for k in keys) + r" \\")
    num["pt"][t] = dict(plain={k: [PLAIN["s68"][k], PLAIN["s68_boot_se"][k]] for k in keys})
    for c, lab in (("2", "NN2"), ("123", "all three"), ("deck5", "deck, one net")):
        pt_rows.append(f" & {lab} & " + " & ".join(ms(name(c), k, t) for k in keys) + r" \\")
        num["pt"][t][c] = {k: [float(seeds(name(c), k).mean()), float(seeds(name(c), k).std(ddof=1))] for k in keys}
    pt_rows.append(r"\midrule")
(HERE / "table_pt.tex").write_text("\n".join(pt_rows[:-1]) + "\n")

# cells against hidden width
WID = (("0", "none (linear)"), ("8x8", r"8$\times$8"), ("16x16", r"16$\times$16"), ("32x32", r"32$\times$32"), ("64x64", r"64$\times$64"), ("128x128", r"128$\times$128"),
       ("256x256", r"256$\times$256"), ("512x512", r"512$\times$512"), ("256x256x256", r"256$\times$256$\times$256"))


def gname(c, h):
    return next((n for n in (f"{c}|{h}|0.003", f"{c}|{h}|0.001") if n in G), None)


size_rows, num["size"] = [], {}
for h, lab in WID:
    row = []
    for c in ("1", "2", "3", "123"):
        n = gname(c, h)
        row.append(cells(n)[0] if n else "--")
        if n:
            num["size"][n] = dict(better_mean=G[n]["across"]["better_mean"], better_min=G[n]["across"]["better_min"], better_max=G[n]["across"]["better_max"],
                                  worse_mean=cells(n)[1], n_seeds=len(G[n]["seeds"]))
    n = gname("123", h)
    loss = (np.mean(list(G[n]["train_loss"]["pt"].values())), np.mean(list(G[n]["hold_loss"]["pt"].values()))) if n else None
    if n:
        num["size"][n] |= dict(pt_train_loss=loss[0], pt_hold_loss=loss[1])
    size_rows.append(f"{lab} & " + " & ".join(row) + (f" & {loss[0]:.3f} & {loss[1]:.3f}" if loss else " & -- & --") + r" \\")
(HERE / "table_size.tex").write_text("\n".join(size_rows) + "\n")

# what NN3 learns (learn_*.json headline; NN3 seeds 1-3, deck 10 seeds)
L = {t: json.load(open(HERE / f"learn_{t}.json"))["headline"] for t in PAR}
d, z, p, q, e = (L[t] for t in PAR)  # d0, z0, phi, pt, eta
dt, pt_, qt, zt, et = d["s68"]["table"]["all"], p["s68"]["heldout_half_B0_mrad"]["all"], q["s68"]["table"], z["s68"]["table"], e["s68"]["groups"]["all"]
gd, gp, gq, gz, ge = d["robustness"]["gains"], p["robustness"]["results"], q["robustness"], z["robustness"]["gains_mm"], e["robustness"]["gains"]
NN3T = dict(
    d0=dict(rule=r"shrinkage to $|d_0|<2$\,mm, linear in $c$, $r_{1..3}$", set="half", vals=[dt[k]["s68_um"] for k in ("plain", "nn3", "simple_rule", "w_fit", "deck")],
            share=gd["bayes_wk_plus_linear_c_res0_res2_res4"]["all"]["mean"] / gd["nn3_net"]["all"]["mean"]),
    z0=dict(rule=r"2D table of two residual combinations", set="half", vals=[zt[k]["all"][0] for k in ("plain fit", "NN3 seed mean", "table rule (fit to NN3), on plain fit", "W fit", "deck seed mean")],
            share=gz["table rule (fit to NN3), on plain fit"]["mean"] / gz["NN3 seed mean (no fit), on plain fit"]["mean"]),
    phi=dict(rule=r"$a\,c$ + $d_0$ shrinkage along the error ellipse", set="half",
             vals=[pt_[k]["s68_mrad"] for k in ("plain fit (e_plain)", "NN3 seed mean", "simple rule on plain fit", "W fit (e_w)", "deck seed mean")],
             share=gp["rule a*c + edge (best simple rule)"]["all"]["gain_mean_mrad"] / gp["reference NN3 seed mean (not fitted here), same halves"]["all"]["gain_mean_mrad"]),
    pt=dict(rule=r"median plain-fit error in 20 bins of $|\eta|$", set="all",
            vals=[qt[k]["s68"]["all"] for k in ("plain fit", "plain + NN3 (seed mean)", "simple rule without net: |eta| 20 bins | median of -e_plain", "W fit (deck)", "W fit + deck nets (seed mean)")],
            share=gq["simple_rules"]["|eta| 20 bins | median of -e_plain"]["mean"] / gq["NN3_seed_mean_gain"]),
    eta=dict(rule=r"function of $u = n_1 - n_3$", set="half", vals=[et[k]["s68"] for k in ("plain_fit", "nn3_seed_mean", "simple_rule_u_hinge_fitted_to_nn3", "w_fit", "deck_seed_mean")],
             share=ge["simple u-hinge fitted to NN3"]["mean"] / ge["nn3_net_seed_mean"]["mean"]))
(HERE / "table_nn3.tex").write_text("\n".join(f"{NAME[t]} & {v['rule']} & " + " & ".join(FMT[t].format(x) for x in v["vals"])
                                              + f" & {100 * (v['vals'][0] - v['vals'][2]) / (v['vals'][0] - v['vals'][1]):.0f} & {100 * v['share']:.0f}" + r" \\"
                                              for t, v in NN3T.items()) + "\n")
num["nn3_learns"] = {t: dict(rule=v["rule"], set=v["set"], plain=v["vals"][0], nn3=v["vals"][1], rule_s68=v["vals"][2], w_fit=v["vals"][3], deck=v["vals"][4], rule_share_of_nn3_gain=v["share"], rule_share_half_shown=(v["vals"][0] - v["vals"][2]) / (v["vals"][0] - v["vals"][1]))
                     for t, v in NN3T.items()}
json.dump(num, open(HERE / "numbers.json", "w"), indent=1)
print("\n".join(lines))
print("\n".join(size_rows))
print(open(HERE / "table_nn3.tex").read())
