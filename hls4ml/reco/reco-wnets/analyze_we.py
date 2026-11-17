"""Scores of the error-aware input sets (runs_recowe after train_we.py + quant_we.py), same protocol as analyze_wf.py (lr by best mean holdout NLL over the
10 seeds; holdout 1 sigma on hold_disp for every target; test on test_prompt for z0 and test_disp for the rest; 1 sigma = (P84.13 - P15.87)/2 of the error of the
10-seed mean fixed-point prediction; seed std of the per-seed test 1 sigma). Compares with eval_features.json (old sets, not touched).
Writes eval_errfeat.json {base, all (new sets), choice (same rule as analyze_wf over old + new eligible sets)} and tables_errfeat.md. Nothing in runs_recowf,
eval_features.json or w_nets_opt.npz is written.
Run from outerML: FC_DATA=data_recowe FC_RUNS=runs_recowe FC_CLIP_WIDTHS=75 PYTHONPATH=hls4ml/reco/reco-wnets:small-NN ../venv/bin/python hls4ml/reco/reco-wnets/analyze_we.py
"""
import json
import math
from pathlib import Path

import numpy as np

import train_we as TE

T = TE.T
HERE = Path(__file__).resolve().parent
SIZES, LRS = ("4x4", "8x8", "16x16"), ("0.003", "0.001", "0.0003")
SEEDS = (42, 1337, 2024) + tuple(range(1001, 1008))
SAMPLE = dict(d0="disp", z0="prompt", phi="disp", pt="disp", eta="disp")
UNIT = dict(d0=1.0, z0=1e-3, phi=1.0, pt=1.0, eta=1.0)
# feature DSP per track, ceil(mults x 22 / 108), see report_errfeat.md section 4 (sums of the items, no sharing between items)
FEAT_DSP = dict(D_w=22, E2_w=27, C_p=39, B_cov=18, ALL=86)
OLD_DSP = dict(A=0, B=2, C=7, D=8, E2=13, F=13, O=13)
PAIRS = dict(D_w="D", E2_w="E2", C_p="C", B_cov="B")  # error-aware set -> its classic counterpart
s68 = lambda e: float(np.diff(np.percentile(e, [15.87, 84.13]))[0] / 2)


def err(t, d, p):
    y = T.target(d, t) - (1e4 * d["X"][:, 3] if t == "d0" else 0.0)
    e = 100 * ((1 + y / 100) / (1 + p / 100) - 1) if t == "pt" else (p - y) * (1e-3 if t == "phi" else 1.0)
    return e * UNIT[t]


def hold_pred(m, X):
    W = [(np.array(w), np.array(b)) for w, b in m["weights"]]
    x = (X[:, T.SETS[m["inputs"]]] - np.array(m["x_mean"])) / np.array(m["x_std"])
    return T.forward_fx(W, x, m["int_bits_cal"])[0][:, 0] * m["y_std"] + m["y_mean"]


def main():
    H = dict(np.load(T.DATA / "hold_disp.npz"))
    D = {k: dict(np.load(T.DATA / f"test_{k}.npz")) for k in ("prompt", "disp")}
    allr = {}
    for t in T.TARGETS:
        for size in SIZES:
            for s in TE.NEW:
                js = {(lr, sd): json.loads((T.RUNS / size / f"{t}_{s}_lr{lr}_seed{sd}.json").read_text()) for lr in LRS for sd in SEEDS}
                nll = {lr: np.mean([js[lr, sd]["best_hold_nll"] for sd in SEEDS]) for lr in LRS}
                lr = min(nll, key=nll.get)
                d, tag = D[SAMPLE[t]], SAMPLE[t]
                off_h = 1e4 * H["X"][:, 3] if t == "d0" else 0.0
                off_t = 1e4 * d["X"][:, 3] if t == "d0" else 0.0
                ph = [hold_pred(js[lr, sd], H["X"]) - off_h for sd in SEEDS]
                pt_ = []
                for sd in SEEDS:
                    with np.load(T.RUNS / size / f"{t}_{s}_lr{lr}_seed{sd}.npz") as z:
                        pt_.append(z[f"{tag}_fixq_pred_um"] - off_t)
                eh, et = (lambda p: s68(err(t, H, p))), (lambda p: s68(err(t, d, p)))
                n_in = len(T.SETS[s])
                dsp_net = T.dsp(n_in, [int(x) for x in size.split("x")])
                allr[f"{t}|{size}|{s}"] = dict(
                    target=t, size=size, set=s, lr=lr, n_in=n_in, dsp_net=dsp_net, dsp_feat=FEAT_DSP[s], dsp=dsp_net + FEAT_DSP[s], n_seeds=len(SEEDS),
                    hold=eh(np.mean(ph, 0)), hold_seeds=[eh(p) for p in ph], test=et(np.mean(pt_, 0)),
                    test_barrel=s68(err(t, d, np.mean(pt_, 0))[d["eta"] < 0.9]), test_seeds=[et(p) for p in pt_], hold_nll=float(nll[lr]),
                    hold_std=float(np.std([eh(p) for p in ph], ddof=1)), test_std=float(np.std([et(p) for p in pt_], ddof=1)),
                    hold3=eh(np.mean(ph[:3], 0)), test3=et(np.mean(pt_[:3], 0)))
    old = json.loads((HERE / "eval_features.json").read_text())
    base = old["base"]
    # decision over old + new eligible sets, same rule as analyze_wf.py
    pool = {**{k: v for k, v in old["all"].items() if v["set"] in TE.TW.ELIGIBLE}, **allr}
    choice = {}
    for t in T.TARGETS:
        el = [r for r in pool.values() if r["target"] == t]
        best = min(el, key=lambda r: r["hold"])
        ok = [r for r in el if r["hold"] <= 1.01 * best["hold"]]
        c = min(ok, key=lambda r: (r["dsp"], r["hold"]))
        choice[t] = dict(best_eligible=best, chosen=c, n_within_1pct=len(ok), old_chosen=old["choice"][t]["chosen"])
    (HERE / "eval_errfeat.json").write_text(json.dumps(dict(base=base, all=allr, choice=choice), indent=1))

    fmt = dict(d0=".1f", z0=".4f", phi=".4f", pt=".3f", eta=".2f")
    unit = dict(d0="um", z0="mm", phi="mrad", pt="%", eta="1e-4")
    md = []
    for t in T.TARGETS:
        f = fmt[t]
        md.append(f"\n### {t} ({unit[t]}); W alone: holdout {base[t]['hold']:{f}}, test {base[t]['test']:{f}} ({base[t]['test_barrel']:{f}} barrel)\n")
        md.append("| set | n_in | feat DSP | " + " | ".join(f"{s}: hold / test / DSP" for s in SIZES) + " |\n|---|---|---|" + "---|" * len(SIZES))
        for s in list(OLD_DSP) + list(TE.NEW):
            rows = [(old["all"][f"{t}|{z}|{s}"] if s in OLD_DSP else allr[f"{t}|{z}|{s}"]) for z in SIZES]
            fd = OLD_DSP.get(s, FEAT_DSP.get(s))
            md.append(f"| {s}{' (new)' if s in TE.NEW else ''} | {rows[0]['n_in']} | {fd} | " +
                      " | ".join(f"{r['hold']:{f}} / {r['test']:{f}} (±{r['test_std']:{f}}, n={r['n_seeds']}) / {r['dsp']}" for r in rows) + " |")
    md.append("\n### comparison: error-aware set minus classic counterpart, test 1 sigma (negative = error-aware is better)\n")
    md.append("noise = sqrt((std_new^2 + std_old^2) / 10), the seed noise of the difference of two 10-seed means; ratio = |difference| / noise.\n")
    md.append("| target | size | classic set | test | error-aware set | test | difference | noise | ratio | beyond noise (ratio > 2) | DSP classic / error-aware |\n|---|---|---|---|---|---|---|---|---|---|---|")
    sel = {}
    for t in T.TARGETS:
        f = fmt[t]
        for size in ("16x16", old["choice"][t]["chosen"]["size"]):
            if (t, size) in sel:
                continue
            sel[t, size] = 1
            tag = f"{size}" + (" (chosen)" if size == old["choice"][t]["chosen"]["size"] else "")
            for new, o in list(PAIRS.items()) + [("ALL", "E2")]:
                a, b = allr[f"{t}|{size}|{new}"], old["all"][f"{t}|{size}|{o}"]
                dif = a["test"] - b["test"]
                nz = math.sqrt((a["test_std"] ** 2 + b["test_std"] ** 2) / 10)
                md.append(f"| {t} | {tag} | {o} | {b['test']:{f}} | {new} | {a['test']:{f}} | {dif:+{f}} | {nz:{f}} | {abs(dif) / nz:.1f} | "
                          f"{'yes' if abs(dif) > 2 * nz else ('marginal' if abs(dif) > nz else 'no')} | {b['dsp']} / {a['dsp']} |")
    md.append("\n### decision over old + new eligible sets (same rule: cheapest within 1 % of the best holdout 1 sigma)\n")
    md.append("| target | best (hold) | chosen | hold | test | DSP | old choice (report_features.md) test / DSP |\n|---|---|---|---|---|---|---|")
    for t, c in choice.items():
        f = fmt[t]
        r, b, o = c["chosen"], c["best_eligible"], c["old_chosen"]
        md.append(f"| {t} | {b['set']} {b['size']} {b['hold']:{f}} | {r['set']} {r['size']} | {r['hold']:{f}} | {r['test']:{f}} (±{r['test_std']:{f}}) | {r['dsp']} | {o['set']} {o['size']} {o['test']:{f}} / {o['dsp']} |")
    (HERE / "tables_errfeat.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
