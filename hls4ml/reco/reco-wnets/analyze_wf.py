"""Feature study scores, cost and decision (new files only; reads runs_recowf after train_wf.py + quant_wf.py).
Per (target, size, set): lr with the best mean holdout NLL over the 3 seeds; holdout 1 sigma of the 3-seed mean fixed-point prediction on hold_disp
(for every target, there is no prompt holdout), test 1 sigma (z0 on test_prompt, the rest on test_disp), 3-seed spread of both, DSP.
All seeds available for the eligible sets (10), the G references 3 seeds; "3" fields use the first 3 seeds. Units: d0 um, z0 mm, phi mrad, pT %, eta 1e-4. Decision per target over the eligible sets (no G inputs): the cheapest (set, size) with holdout
1 sigma within 1 % of the best eligible one. Writes eval_features.json, tables_features.md and reco-final/data/w_nets_opt.npz.
Run from outerML:  FC_DATA=data_recowf FC_RUNS=runs_recowf FC_CLIP_WIDTHS=75 PYTHONPATH=hls4ml/reco/reco-wnets:small-NN ../venv/bin/python hls4ml/reco/reco-wnets/analyze_wf.py
"""
import json
import math
from pathlib import Path

import numpy as np

import train_wf as TW

T = TW.T
HERE = Path(__file__).resolve().parent
SIZES, LRS, SEEDS3 = ("4x4", "8x8", "16x16"), ("0.003", "0.001", "0.0003"), (42, 1337, 2024)
SEEDS_ALL = SEEDS3 + tuple(range(1001, 1008))  # eligible sets: 10 seeds; the G references only have the first 3
SAMPLE = dict(d0="disp", z0="prompt", phi="disp", pt="disp", eta="disp")
UNIT = dict(d0=1.0, z0=1e-3, phi=1.0, pt=1.0, eta=1.0)
# FPGA cost of the features in DSP per track (22 tracks per 108 clocks: ceil(mult * 22 / 108)); see report_features.md
FEAT_DSP = dict(A=0, B=2, C=7, D=8, E2=13, F=13, O=13, ff_local_cl_eq=None, ff_all=None)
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
    allr, preds = {}, {}
    for t in T.TARGETS:
        for size in SIZES:
            for s in TW.STUDY_SETS:
                SEEDS = SEEDS_ALL if s in TW.ELIGIBLE and (T.RUNS / size / f"{t}_{s}_lr0.003_seed1007.json").exists() else SEEDS3
                js = {(lr, sd): json.loads((T.RUNS / size / f"{t}_{s}_lr{lr}_seed{sd}.json").read_text()) for lr in LRS for sd in SEEDS}
                nll = {lr: np.mean([js[lr, sd]["best_hold_nll"] for sd in SEEDS]) for lr in LRS}
                lr = min(nll, key=nll.get)
                d, tag = D[SAMPLE[t]], SAMPLE[t]
                off_h = 1e4 * H["X"][:, 3] if t == "d0" else 0.0
                off_t = 1e4 * d["X"][:, 3] if t == "d0" else 0.0
                ph = [hold_pred(js[lr, sd], H["X"]) - off_h for sd in SEEDS]
                rs = []
                for sd in SEEDS:  # arrays only, files closed (many nets)
                    with np.load(T.RUNS / size / f"{t}_{s}_lr{lr}_seed{sd}.npz") as z:
                        rs.append({f"{g}_fixq_{k}_um": z[f"{g}_fixq_{k}_um"] for g in ("prompt", "disp") for k in ("pred", "sigma")})
                pt_ = [r[f"{tag}_fixq_pred_um"] - off_t for r in rs]
                eh = lambda p: s68(err(t, H, p))
                et = lambda p: s68(err(t, d, p))
                n_in = len(T.SETS[s])
                dsp_net = T.dsp(n_in, [int(x) for x in size.split("x")])
                fd = FEAT_DSP[s]
                allr[f"{t}|{size}|{s}"] = dict(
                    target=t, size=size, set=s, lr=lr, n_in=n_in, dsp_net=dsp_net, dsp_feat=fd, dsp=None if fd is None else dsp_net + fd,
                    n_seeds=len(SEEDS), hold=eh(np.mean(ph, 0)), hold_seeds=[eh(p) for p in ph], test=et(np.mean(pt_, 0)),
                    test_barrel=s68(err(t, d, np.mean(pt_, 0))[d["eta"] < 0.9]), test_seeds=[et(p) for p in pt_], hold_nll=float(nll[lr]),
                    hold_std=float(np.std([eh(p) for p in ph], ddof=1)), test_std=float(np.std([et(p) for p in pt_], ddof=1)),
                    hold3=eh(np.mean(ph[:3], 0)), test3=et(np.mean(pt_[:3], 0)), test3_barrel=s68(err(t, d, np.mean(pt_[:3], 0))[d["eta"] < 0.9]))
                preds[t, size, s] = (lr, rs)
    base = {t: dict(hold=s68(err(t, H, np.zeros(len(H["d0"])))), test=s68(err(t, D[SAMPLE[t]], np.zeros(len(D[SAMPLE[t]]["d0"])))),
                    test_barrel=s68(err(t, D[SAMPLE[t]], np.zeros(len(D[SAMPLE[t]]["d0"])))[D[SAMPLE[t]]["eta"] < 0.9])) for t in T.TARGETS}
    # decision
    choice = {}
    for t in T.TARGETS:
        el = [r for r in allr.values() if r["target"] == t and r["set"] in TW.ELIGIBLE]
        best = min(el, key=lambda r: r["hold"])
        ok = [r for r in el if r["hold"] <= 1.01 * best["hold"]]
        c = min(ok, key=lambda r: (r["dsp"], r["hold"]))
        gref = [r for r in allr.values() if r["target"] == t and r["set"] in TW.REFS and r["size"] == ("16x16" if t == "d0" else "8x8")]
        choice[t] = dict(best_eligible=best, chosen=c, n_within_1pct=len(ok), g_refs=gref)
    (HERE / "eval_features.json").write_text(json.dumps(dict(base=base, all=allr, choice=choice), indent=1))

    # export
    out, meta = {}, {}
    for t, c in choice.items():
        lr, rs = preds[t, c["chosen"]["size"], c["chosen"]["set"]]
        for tag in ("prompt", "disp"):
            for k in ("pred", "sigma"):
                out[f"{t}_{tag}_{k}"] = np.array([r[f"{tag}_fixq_{k}_um"] for r in rs[:3]], np.float32)
                out[f"{t}_{tag}_{k}_all"] = np.array([r[f"{tag}_fixq_{k}_um"] for r in rs], np.float32)
        r = c["chosen"]
        meta[t] = dict(size=r["size"], inputs=r["set"], columns=T.SETS[r["set"]], lr=lr, seeds=list(SEEDS_ALL[:r["n_seeds"]]), first3_are_standard_keys=True, hold_1sigma=r["hold"],
                       dsp_net=r["dsp_net"], dsp_features=r["dsp_feat"], dsp_total=r["dsp"], w_fit_dsp_common=392)
    out_dir = HERE.parents[1] / "reco-final" / "data"
    np.savez_compressed(out_dir / "w_nets_opt.npz", meta=json.dumps(meta), **out)

    # tables
    fmt = dict(d0=".1f", z0=".4f", phi=".4f", pt=".3f", eta=".2f")
    md = []
    for t in T.TARGETS:
        md.append(f"\n### {t} ({'mm' if t == 'z0' else dict(d0='um', phi='mrad', pt='%', eta='1e-4')[t]}); W alone: holdout {base[t]['hold']:{fmt[t]}}, test {base[t]['test']:{fmt[t]}} ({base[t]['test_barrel']:{fmt[t]}} barrel)\n")
        md.append("| set | n_in | feat DSP | " + " | ".join(f"{s}: hold / test / DSP" for s in SIZES) + " |\n|---|---|---|" + "---|" * len(SIZES))
        for s in TW.STUDY_SETS:
            row = [allr[f"{t}|{z}|{s}"] for z in SIZES]
            md.append(f"| {s}{' (G, not eligible)' if s in TW.REFS else ''} | {row[0]['n_in']} | {FEAT_DSP[s] if FEAT_DSP[s] is not None else 'n/a'} | " +
                      " | ".join(f"{r['hold']:{fmt[t]}} / {r['test']:{fmt[t]}} (±{r['test_std']:{fmt[t]}}, n={r['n_seeds']}) / {r['dsp'] if r['dsp'] is not None else str(r['dsp_net']) + '+G'}" for r in row) + " |")
    md.append("\n### decision\n\n| target | best eligible (hold) | chosen | hold 1s | test 1s all (barrel) | hold 1s seed std | test seeds (std) | test 1s with first 3 seeds (barrel) | total DSP (net + feat) | W alone test | G-dependent pick at same size test |\n|---|---|---|---|---|---|---|---|---|---|")
    for t, c in choice.items():
        r, b = c["chosen"], c["best_eligible"]
        sd = lambda v: ", ".join(f"{x:{fmt[t]}}" for x in v)
        g = "; ".join(f"{x['set']} {x['test']:{fmt[t]}} ({x['test_barrel']:{fmt[t]}})" for x in c["g_refs"])
        md.append(f"| {t} | {b['set']} {b['size']} {b['hold']:{fmt[t]}} | {r['set']} {r['size']} lr {r['lr']} | {r['hold']:{fmt[t]}} | {r['test']:{fmt[t]}} ({r['test_barrel']:{fmt[t]}}) | {r['hold_std']:{fmt[t]}} (n={r['n_seeds']}) | {r['test_std']:{fmt[t]}} | {r['test3']:{fmt[t]}} ({r['test3_barrel']:{fmt[t]}}) | {r['dsp_net']}+{r['dsp_feat']}={r['dsp']} | {base[t]['test']:{fmt[t]}} ({base[t]['test_barrel']:{fmt[t]}}) | {g} |")
    (HERE / "tables_features.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
