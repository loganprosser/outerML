"""Phase 2 results (train_views.py runs): per target, size and input set, the learning rate with the best mean holdout NLL, then
the 3-seed mean ± sd of the 1σ resolution (all |eta|, barrel, endcap), the tail fraction (|error| > 3 FastFit 1σ), and the
populations where phase01.py found the nets beat a linear fit (pT < 30 GeV, 3-4 hits). d0 on the displaced test, z0 on the
prompt test, float and fixed point. Writes results/phase2.json.

Run from outerML:
  python hls4ml/next-tests/analyze_phase2.py
"""
import json
from pathlib import Path

import numpy as np

import features

HERE = Path(__file__).resolve().parent
SEEDS, LRS = (42, 1337, 2024), ("0.01", "0.003", "0.001", "0.0003")  # the lrs a run has are picked from these
s68 = lambda e: float(np.diff(np.percentile(e, [15.87, 84.13]))[0] / 2)


def main(root="runs"):
    T = {tag: np.load(HERE / "data" / f"test_{tag}.npz") for tag in ("disp", "prompt")}
    truth = dict(d0=("disp", lambda d, p: p - 1e4 * d["d0"]), z0=("prompt", lambda d, p: 1e4 * d["X"][:, 4] + p - 1e4 * d["z0"]))
    out = {}
    for t, (tag, err) in truth.items():
        d = T[tag]
        ff = 1e4 * (d["X"][:, 3 if t == "d0" else 4] - d[t])
        cut = 3 * s68(ff)
        aeta, pt, nh = np.abs(d["X"][:, 1]), d["pt"], d["X"][:, 35:59].reshape(-1, 6, 4)[:, :, 3].sum(1)
        pops = dict(all=np.ones(len(ff), bool), barrel=aeta < 0.9, endcap=aeta >= 1.6, low_pt=pt < 30, few_hits=nh <= 4)
        print(f"\n{t} ({tag} test)  1σ resolution [um], 3-seed mean ± sd; tails = |error| > {cut:.0f} um")
        print(f"  {'run':16s} {'set':14s} {'n_in':>4s} {'lr':>6s} " + " ".join(f"{p:>13s}" for p in pops) + "   tails   fixed   ens3")
        print(f"  {'':16s} {'FastFit':14s} {'':4s} {'':6s} " + " ".join(f"{s68(ff[m]):13.1f}" for m in pops.values())
              + f"  {100 * np.mean(np.abs(ff) > cut):5.1f}%")
        for size in sorted(p.name for p in (HERE / root).iterdir()):
            for s in (k for k in features.SETS if k.startswith(t)):
                stem = lambda lr, sd: HERE / root / size / f"{t}_{s}_lr{lr}_seed{sd}"
                lrs = [lr for lr in LRS if all(Path(f"{stem(lr, sd)}.json").exists() for sd in SEEDS)]
                if not lrs:
                    continue
                lr = min(lrs, key=lambda lr: np.mean([json.loads(Path(f"{stem(lr, sd)}.json").read_text())["best_hold_nll"] for sd in SEEDS]))
                E = {nm: [err(d, np.load(f"{stem(lr, sd)}.npz")[f"{tag}_{nm}_pred_um"]) for sd in SEEDS] for nm in ("float", "fixed")}
                res = {p: [s68(e[m]) for e in E["float"]] for p, m in pops.items()}
                tails = float(np.mean([np.mean(np.abs(e) > cut) for e in E["float"]]))
                fixed = float(np.mean([s68(e) for e in E["fixed"]]))
                ens = s68(np.mean(E["float"], 0))  # the 3 seeds averaged per track (3x the DSPs)
                n_in = json.loads(Path(f"{stem(lr, SEEDS[0])}.json").read_text())["n_in"]
                out[f"{size}|{s}"] = dict(lr=lr, n_in=n_in, tails=tails, fixed=fixed, ens3=ens,
                                         **{p: (float(np.mean(v)), float(np.std(v))) for p, v in res.items()})
                print(f"  {size:16s} {s[3:]:14s} {n_in:4d} {lr:>6s} " + " ".join(f"{np.mean(v):7.1f} ± {np.std(v):3.1f}" for v in res.values())
                      + f"  {100 * tails:5.1f}%  {fixed:6.1f}  {ens:5.1f}")
    (HERE / "results" / f"{'phase2' if root == 'runs' else root}.json").write_text(json.dumps(out, indent=1))


def shape_nets(tag):
    """the cross-fitted shape nets (train2.py --crossfit): 1σ resolution of FastFit and of the out-of-fold prediction"""
    for t in features.SHAPE:
        f = HERE / "results" / f"crossfit_{tag}_{t}.npz"
        if not f.exists():
            continue
        P = np.load(f)
        line = []
        for name in ("train_disp", "test_disp"):
            d = np.load(HERE / "data" / f"{name}.npz")
            y = d["X"][:, features.COL[f"or_{t}"][0]]  # the truth, in the target's units (FastFit = 0)
            line.append(f"{name}: FastFit {s68(y):.3f} -> net {s68(y - P[name]):.3f}")
        print(f"shape net {t} ({tag}): " + "; ".join(line))


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "runs")
    if len(sys.argv) > 2:
        shape_nets(sys.argv[2])
