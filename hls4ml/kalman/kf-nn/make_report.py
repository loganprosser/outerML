"""kf-nn: res_g17.json + res_pu.json (+ sample_stats.json, train_stats.json) -> results.json, fragments.md (tables used by report.md), kf_nn.png (one comparison figure, light background).
Usage: python3 make_report.py [PREFIX=res]"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREF = sys.argv[1] if len(sys.argv) > 1 else "res"
BINS = ["2-5", "5-10", "10-30", "30-65", "65-100", "100-135", ">=135"]
REGS = ["all", "barrel", "transition", "endcap"]
PAR = dict(z0="z0 [mm]", phi="phi [mrad]", pt="pT [% of true pT]", eta="eta [1e-4]", d0="d0 [um]")
MODE = dict(z0="beam", phi="beam", pt="beam", eta="beam", d0="free")
ORDER = ["FastFit", "FastFit + LUT", "a NN 8x8", "a NN 16x16", "a NN-direct-d0 8x8", "a NN-direct-d0 16x16", "official KF", "official KF + LUT", "d NN 8x8", "d NN 16x16",
         "improved KF", "improved KF + LUT", "b_kf NN 8x8", "b_kf NN 16x16", "b NN 8x8", "b NN 16x16", "c NN 8x8", "c NN 16x16"]
LABEL = {"a": "FastFit + net (old method)", "b_kf": "improved KF + net (KF params only)", "b": "Frankenstein b: improved KF + cov + chi2 + layers + net", "c": "Frankenstein c: b + per-stub residuals + net",
         "d": "official KF + chi2 + net"}


def label(m):
    f = m.split(" ")[0]
    if f in LABEL and " NN " in m:
        return f"{LABEL[f]} {m.split(' ')[-1]}" if "direct" not in m else f"{m}"
    return m


def load(name):
    p = HERE / f"{PREF}_{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def cell(R, mode, m, p, reg, b):
    return R[mode]["rows"][m][f"{p}|{reg}|{b}"]


def fmt(x, p):
    return "-" if x is None or not np.isfinite(x) else (f"{x:.1f}" if p in ("d0", "eta") and x >= 10 else f"{x:.3g}")


def sigma_table(R, title):
    ms = [m for m in ORDER if m in R["beam"]["rows"]]
    cols = [("pt", "2-5"), ("pt", ">=135"), ("z0", "2-5"), ("z0", ">=135"), ("phi", "2-5"), ("phi", ">=135"), ("eta", "2-5"), ("eta", ">=135"), ("d0", "2-5"), ("d0", ">=135")]
    out = [f"{title}", "", "| model | " + " | ".join(f"{p} {b} GeV" for p, b in cols) + " |", "|---|" + "---|" * len(cols)]
    for m in ms:
        row = []
        for p, b in cols:
            mode = MODE[p]
            row.append(fmt(cell(R, mode, m, p, "all", b), p) if m in R[mode]["rows"] and np.isfinite(cell(R, mode, m, p, "all", b)) else "-")
        out.append(f"| {label(m)} | " + " | ".join(row) + " |")
    return "\n".join(out)


def wtl_table(R, title):
    ms = [m for m in ORDER if m in R["beam"]["wtl"].get("%s vs official KF" % m, {}) or f"{m} vs official KF" in R["beam"]["wtl"]]
    out = [title, "", "| model | beam (112 cells) vs official KF | beam vs improved KF + LUT | d0 free (28 cells) vs official KF | d0 vs improved KF + LUT |", "|---|---|---|---|---|"]
    f = lambda c: "-" if c is None else f"{c['W']}/{c['T']}/{c['L']}"
    for m in ORDER:
        g = lambda mode, ref: R[mode]["wtl"].get(f"{m} vs {ref}")
        if all(g(mode, ref) is None for mode in ("beam", "free") for ref in ("official KF", "improved KF + LUT")):
            continue
        out.append(f"| {label(m)} | {f(g('beam', 'official KF'))} | {f(g('beam', 'improved KF + LUT'))} | {f(g('free', 'official KF'))} | {f(g('free', 'improved KF + LUT'))} |")
    return "\n".join(out)


def perparam_table(R, title):
    """W/T/L over the 28 cells (4 regions x 7 pT bins) of each parameter, model vs improved KF + LUT"""
    out = [title, "", "| model | pT | z0 | phi | eta | d0 |", "|---|---|---|---|---|---|"]
    for m in ORDER:
        c = R["beam"]["cells"].get(f"{m} vs improved KF + LUT")
        d = R["free"]["cells"].get(f"{m} vs improved KF + LUT")
        if c is None and d is None:
            continue
        row = []
        for p in ("pt", "z0", "phi", "eta", "d0"):
            src = d if p == "d0" else c
            if src is None:
                row.append("-")
                continue
            n = {"W": 0, "T": 0, "L": 0}
            for k, v in src.items():
                if k.split("|")[0] == p:
                    n[v[0]] += 1
            row.append(f"{n['W']}/{n['T']}/{n['L']}")
        out.append(f"| {label(m)} | " + " | ".join(row) + " |")
    return "\n".join(out)


def best_table(R, title):
    """per parameter: model with the lowest 1 sigma in most of the 28 (4 regions x 7 pT bins) cells among the candidates, and its 1 sigma / the improved KF + LUT value at 2-5 and >=135 GeV"""
    cand = [m for m in ORDER if m not in ("FastFit", "FastFit + LUT", "improved KF", "official KF") and "direct" not in m]
    out = [title, "", "| parameter | best model (most cells with lowest 1 sigma) | cells | 1 sigma 2-5 GeV | improved KF + LUT 2-5 GeV | 1 sigma >=135 GeV | improved KF + LUT >=135 GeV |", "|---|---|---|---|---|---|---|"]
    res = {}
    for p in ("pt", "z0", "phi", "eta", "d0"):
        mode = MODE[p]
        ms = [m for m in cand if m in R[mode]["rows"]]
        cnt = {m: 0 for m in ms}
        for reg in REGS:
            for b in BINS:
                v = {m: cell(R, mode, m, p, reg, b) for m in ms}
                v = {m: x for m, x in v.items() if x is not None and np.isfinite(x)}
                if v:
                    cnt[min(v, key=v.get)] += 1
        bm = max(cnt, key=cnt.get)
        res[p] = dict(best=bm, cells=cnt[bm], counts=cnt)
        out.append(f"| {PAR[p]} | {label(bm)} | {cnt[bm]}/28 | {fmt(cell(R, mode, bm, p, 'all', '2-5'), p)} | {fmt(cell(R, mode, 'improved KF + LUT', p, 'all', '2-5'), p)} | {fmt(cell(R, mode, bm, p, 'all', '>=135'), p)} | {fmt(cell(R, mode, 'improved KF + LUT', p, 'all', '>=135'), p)} |")
    return "\n".join(out), res


def cost_table(R):
    """DSP per model: sum over the five nets (z0, phi, pT, eta beam; d0 free) of net DSP (train.py dsp) + fit DSP"""
    FIT = {"a": {"a_cl": 6, "a_local": 5, "a_local_cl": 11}, "b_kf": 0, "b": 0, "c": 0, "d": 0}
    rows = []
    for sz in ("8x8", "16x16"):
        for fam in ("a", "b_kf", "b", "c", "d"):
            nm = f"{fam} NN {sz}"
            net_b = sum(R["beam"]["info"].get(nm, {}).get(t, {}).get("dsp", np.nan) for t in ("z0", "phi", "pt", "eta"))
            net_d = R["free"]["info"].get(nm, {}).get("d0", {}).get("dsp", np.nan)
            if fam == "a":  # extra inputs of the FastFit sets (per-hit offsets 5 DSP, inner-hit fits 6 DSP, fpga-config summary), per set used
                ex = sum(FIT["a"][R["beam"]["info"][nm][t]["set"]] for t in ("z0", "phi", "pt", "eta") if nm in R["beam"]["info"])
                ex_d = FIT["a"].get(R["free"]["info"].get(nm, {}).get("d0", {}).get("set"), 0)
                # the extra input blocks are shared between the nets of one track: count each block once
                sets = {R["beam"]["info"][nm][t]["set"] for t in ("z0", "phi", "pt", "eta") if nm in R["beam"]["info"]} | {R["free"]["info"].get(nm, {}).get("d0", {}).get("set")}
                off = 5 if any("local" in (s or "") for s in sets) else 0
                cl = 6 if any("cl" in (s or "") for s in sets) else 0
                fit = off + cl
            else:
                fit = 0
            rows.append(dict(model=nm, nets_beam=net_b, net_d0=net_d, nets_total=net_b + net_d, extra_inputs_dsp=fit))
    return rows


def main():
    G, P = load("g17"), load("pu")
    out = dict(gun17=G, pu200=P)
    frag = []
    for nm, R in (("gun17 (test, no pileup)", G), ("PU200 muons (frozen)", P)):
        if R is None:
            continue
        frag.append(sigma_table(R, f"### 1 sigma, all |eta|, {nm}"))
        frag.append(wtl_table(R, f"### W/T/L, {nm}"))
        frag.append(perparam_table(R, f"### Per-parameter W/T/L (28 cells each) vs improved KF + LUT, {nm}"))
        t, b = best_table(R, f"### Best per parameter, {nm}")
        frag.append(t)
        out.setdefault("best", {})[nm] = b
    if G is not None:
        out["cost_nets"] = cost_table(G)
    (HERE / "results.json").write_text(json.dumps(out, default=float))
    (HERE / "fragments.md").write_text("\n\n".join(frag))
    figure(G, P)
    print("\n\n".join(frag))


def figure(G, P):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "font.size": 9})
    show = [("official KF + LUT", "#888888", "--"), ("a NN 16x16", "#d95f02", "-"), ("d NN 16x16", "#7570b3", "-"), ("improved KF", "#1b9e77", ":"),
            ("b NN 16x16", "#1f78b4", "-"), ("c NN 16x16", "#e7298a", "-")]
    R = G
    fig, ax = plt.subplots(2, 3, figsize=(13, 7))
    x = np.arange(len(BINS))
    for a, p in zip(ax.ravel(), ("pt", "z0", "phi", "eta", "d0")):
        mode = MODE[p]
        ref = [cell(R, mode, "improved KF + LUT", p, "all", b) for b in BINS]
        for m, col, ls in show:
            if m not in R[mode]["rows"]:
                continue
            v = [cell(R, mode, m, p, "all", b) for b in BINS]
            a.plot(x, np.array(v) / np.array(ref), ls, color=col, marker="o", ms=3, label=label(m))
        a.set_ylim(top=min(a.get_ylim()[1], 2.6))
        a.axhline(1, color="black", lw=0.8)
        a.set_xticks(x)
        a.set_xticklabels(BINS, rotation=30)
        a.set_xlabel("true pT bin [GeV]")
        a.set_ylabel("1 sigma / (improved KF + LUT)")
        a.set_title(PAR[p] + ("  (free fit)" if p == "d0" else "  (beam fit)"))
        a.grid(alpha=0.3)
    cost = {r["model"]: r for r in (json.loads((HERE / "results.json").read_text()).get("cost_nets", []) if (HERE / "results.json").exists() else [])}
    a = ax.ravel()[5]
    names = [m for m in ("a NN 16x16", "d NN 16x16", "b NN 16x16", "c NN 16x16") if m in cost]
    if names:
        a.bar(range(len(names)), [cost[m]["nets_total"] for m in names], color=["#d95f02", "#7570b3", "#1f78b4", "#e7298a"][:len(names)])
        a.set_xticks(range(len(names)))
        a.set_xticklabels([m.split(" ")[0] for m in names])
        a.set_ylabel("net DSP, five parameters")
        a.set_title("Net cost (16x16)")
    h, l = ax.ravel()[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle("gun17 test muons, all |eta|: 1 sigma relative to the improved KF + LUT (below 1 = better)")
    fig.tight_layout(rect=(0, 0.08, 1, 0.97))
    fig.savefig(HERE / "kf_nn.png", dpi=130)


if __name__ == "__main__":
    main()
