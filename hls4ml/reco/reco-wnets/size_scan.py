"""Size scan of the W-based cheap feature sets (A, B, C, E2, F; 10 seeds), 4x4 to 128x128. Sizes 4x4, 8x8, 16x16 are taken from eval_features.json
(analyze_wf.py); 32x32, 64x64, 128x128 are scored here the same way (lr by mean holdout NLL over the 10 seeds; holdout = hold_disp for all targets;
test z0 on test_prompt, the rest on test_disp; fixed point, 10-seed mean prediction; seed std of the per-seed 1 sigma; DSP = net + features).
Marks per target the knee: the smallest size from which no larger size improves the best set's holdout 1 sigma by as much as that set's per-seed holdout std.
Writes size_scan.json and size_scan.md. Run from outerML:
  FC_DATA=data_recowf FC_RUNS=runs_recowf FC_CLIP_WIDTHS=75 PYTHONPATH=hls4ml/reco/reco-wnets:small-NN:small-NN/z0d0_64x64 ../venv/bin/python hls4ml/reco/reco-wnets/size_scan.py
"""
import json
from pathlib import Path

import numpy as np

import analyze_wf as AW
import train_wf as TW

T, HERE = TW.T, Path(__file__).resolve().parent
SETS, SIZES_OLD, SIZES_NEW = ("A", "B", "C", "E2", "F"), ("4x4", "8x8", "16x16"), ("32x32", "64x64", "128x128")
SEEDS = AW.SEEDS_ALL
KEEP = ("target", "size", "set", "lr", "n_in", "dsp_net", "dsp_feat", "dsp", "n_seeds", "hold", "hold_std", "test", "test_barrel", "test_std")


def score(t, size, s, H, D):
    js = {(lr, sd): json.loads((T.RUNS / size / f"{t}_{s}_lr{lr}_seed{sd}.json").read_text()) for lr in AW.LRS for sd in SEEDS}
    nll = {lr: np.mean([js[lr, sd]["best_hold_nll"] for sd in SEEDS]) for lr in AW.LRS}
    lr = min(nll, key=nll.get)
    tag = AW.SAMPLE[t]
    d = D[tag]
    off_h = 1e4 * H["X"][:, 3] if t == "d0" else 0.0
    off_t = 1e4 * d["X"][:, 3] if t == "d0" else 0.0
    ph = [AW.hold_pred(js[lr, sd], H["X"]) - off_h for sd in SEEDS]
    pt = []
    for sd in SEEDS:
        with np.load(T.RUNS / size / f"{t}_{s}_lr{lr}_seed{sd}.npz") as z:
            pt.append(z[f"{tag}_fixq_pred_um"] - off_t)
    eh = lambda p: AW.s68(AW.err(t, H, p))
    et = lambda p: AW.s68(AW.err(t, d, p))
    n_in = len(T.SETS[s])
    dn = T.dsp(n_in, [int(x) for x in size.split("x")])
    pm = np.mean(pt, 0)
    return dict(target=t, size=size, set=s, lr=lr, n_in=n_in, dsp_net=dn, dsp_feat=AW.FEAT_DSP[s], dsp=dn + AW.FEAT_DSP[s], n_seeds=len(SEEDS),
                hold=eh(np.mean(ph, 0)), hold_std=float(np.std([eh(p) for p in ph], ddof=1)), test=et(pm),
                test_barrel=AW.s68(AW.err(t, d, pm)[d["eta"] < 0.9]), test_std=float(np.std([et(p) for p in pt], ddof=1)))


def main():
    H = dict(np.load(T.DATA / "hold_disp.npz"))
    D = {k: dict(np.load(T.DATA / f"test_{k}.npz")) for k in ("prompt", "disp")}
    old = json.loads((HERE / "eval_features.json").read_text())["all"]
    res = {}
    for t in T.TARGETS:
        for s in SETS:
            for size in SIZES_OLD:
                res[f"{t}|{size}|{s}"] = {k: old[f"{t}|{size}|{s}"][k] for k in KEEP}
            for size in SIZES_NEW:
                res[f"{t}|{size}|{s}"] = score(t, size, s, H, D)
                print(t, s, size, round(res[f"{t}|{size}|{s}"]["hold"], 4), flush=True)
    sizes = SIZES_OLD + SIZES_NEW
    knee = {}
    for t in T.TARGETS:
        best = [min((res[f"{t}|{z}|{s}"] for s in SETS), key=lambda r: r["hold"]) for z in sizes]
        steps = [dict(frm=a["size"], to=b["size"], best_set_from=a["set"], gain=a["hold"] - b["hold"], spread=a["hold_std"]) for a, b in zip(best, best[1:])]
        # knee: smallest size whose best-set holdout is beaten by less than its own per-seed std by the best of ALL larger sizes
        k = next(b["size"] for i, b in enumerate(best) if b["hold"] - min([b["hold"]] + [c["hold"] for c in best[i + 1:]]) < b["hold_std"])
        knee[t] = dict(size=k, best_by_size=[dict(size=b["size"], set=b["set"], hold=b["hold"], hold_std=b["hold_std"], test=b["test"], dsp=b["dsp"]) for b in best], steps=steps)
    (HERE / "size_scan.json").write_text(json.dumps(dict(units=dict(d0="um", z0="mm", phi="mrad", pt="%", eta="1e-4"), sets=SETS, sizes=sizes, results=res, knee=knee), indent=1))
    fmt = dict(d0=".1f", z0=".4f", phi=".4f", pt=".3f", eta=".2f")
    md = ["# Size scan (W-based cheap sets, 10 seeds)\n",
          "Cells: holdout 1s (hold_disp) / test 1s (10-seed mean; z0 on test_prompt, rest test_disp) (+- seed std of the per-seed test 1s) / DSP (net + features; W fit's 392 not included). "
          "Units: d0 um, z0 mm, phi mrad, pT %, eta 1e-4. lr per cell by mean holdout NLL. Test is for reporting only.\n"]
    for t in T.TARGETS:
        f = fmt[t]
        md.append(f"\n## {t}\n\n| set | " + " | ".join(sizes) + " |\n|---|" + "---|" * len(sizes))
        for s in SETS:
            md.append(f"| {s} | " + " | ".join(
                f"{r['hold']:{f}} / {r['test']:{f}} (±{r['test_std']:{f}}) / {r['dsp']}" for r in (res[f"{t}|{z}|{s}"] for z in sizes)) + " |")
        k = knee[t]
        md.append(f"\nBest set per size (holdout): " + ", ".join(f"{b['size']} {b['set']} {b['hold']:{f}}" for b in k["best_by_size"]) +
                  f"\n\nKnee: beyond **{k['size']}** no larger size improves the best set's holdout 1s by as much as that set's per-seed holdout std. Steps (gain / std): " +
                  ", ".join(f"{st['frm']}->{st['to']} {st['gain']:{f}} / {st['spread']:{f}}" for st in k["steps"]) + "\n")
    (HERE / "size_scan.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
