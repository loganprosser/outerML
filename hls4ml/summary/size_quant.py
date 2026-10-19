"""Measuring-mode d0 nets (flat +-2 mm d0 prior, displaced_eval.py): how the d0 resolution scales with net size and
with the fixed-point bit width. 3 seeds per (inputs, arch); post-training quantization of the float weights.
Precisions are ap_fixed<W, I> (floor, saturate), integer bits from the measured ranges (|x| < 28, |w| < 4.1,
activations < 23): inputs I=6, weights I=4, activations I=6. Each scan moves one width with the rest in float,
'all' moves all three together; 'ref' is the 64x64 study's choice (18,10)/(18,4)/(20,10).
Writes tables/size_quant.json (plotted by hls4ml/deck/make_deck_plots.py: size_scan.png, quant_scan.png).

Run from outerML (torch venv):
  MPLCONFIGDIR=/private/tmp/mplconfig ../SimToRecoDL/venv/bin/python hls4ml/summary/size_quant.py
"""
import json
import math
import sys
from pathlib import Path

import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from displaced_eval import RUNS, SEEDS, W, s68, samples  # noqa: E402
from analyze import FIXED, N_TRK, CYCLES, forward  # noqa: E402

ARCHS = ["4x4", "8x8", "16x16", "32x32", "64x64", "128x128", "256x256", "64x64x64"]
INPUTS = ("ff_only", "ff_hitfeat")
INT = dict(inp=6, wgt=4, act=6)
WIDTHS = (24, 20, 18, 16, 14, 12, 10, 8)


def precisions():
    big = (64, 32)  # effectively float
    out = {"float": None, "ref": FIXED}
    for w in WIDTHS:
        out[f"all{w}"] = {k: (w, INT[k]) for k in INT}
        for k in INT:
            out[f"{k}{w}"] = {j: ((w, INT[j]) if j == k else big) for j in INT}
    return out


def macs(n_in, arch):
    dims = [n_in, *map(int, arch.split("x"))]
    return sum(a * b for a, b in zip(dims, dims[1:])) + dims[-1] * 2  # mu + logvar heads


def main():
    P = precisions()
    rows = []
    for inputs in INPUTS:
        D = samples(inputs)
        b, barrel = D["bundle"], D["eta"] < 0.9
        for arch in ARCHS:
            per = {k: [] for k in P}
            for seed in SEEDS:
                sd = torch.load(RUNS / "results" / f"nll_direct_{arch}_{inputs}_d0_disp{W}_seed{seed}.pt")
                for k, fx in P.items():
                    m = {}
                    for s in ("disp", "prompt"):
                        e = predict_fx(sd, b, D[s]["x"], fx) - D[s]["true"]
                        m |= {f"{s}_core": s68(e), f"{s}_core_barrel": s68(e[barrel]), f"{s}_rmse": float(np.sqrt(np.mean(e ** 2)))}
                    per[k].append(m)
            n_mac = macs(b.x_train.shape[1], arch)
            row = dict(inputs=inputs, arch=arch, macs=n_mac, dsp=math.ceil(n_mac * N_TRK / CYCLES),
                       params=sum(v.numel() for v in sd.values()),
                       prec={k: {q: [float(np.mean([m[q] for m in v])), float(np.std([m[q] for m in v]))] for q in v[0]}
                             for k, v in per.items()})
            rows.append(row)
            f, r = row["prec"]["float"], row["prec"]["ref"]
            print(f"{inputs:10} {arch:9} {row['dsp']:5} DSP  float {f['disp_core'][0]:.1f}/{f['disp_core_barrel'][0]:.1f}"
                  f"  ref {r['disp_core'][0]:.1f}/{r['disp_core_barrel'][0]:.1f}  "
                  + " ".join(f"all{w} {row['prec'][f'all{w}']['disp_core'][0]:.1f}" for w in WIDTHS))
    ff = {}
    for s in ("disp", "prompt"):
        D = samples("ff_only")
        e = D[s]["ff"] - D[s]["true"]
        ff |= {f"{s}_core": s68(e), f"{s}_core_barrel": s68(e[D["eta"] < 0.9])}
    (HERE / "tables" / "size_quant.json").write_text(json.dumps(dict(rows=rows, fastfit=ff, int_bits=INT, widths=WIDTHS), indent=1))


def predict_fx(sd, b, x, fx):
    mu, _ = forward(sd, x, fx)  # fx None = float
    return (mu[:, 0] * b.y_std[0] + b.y_mean[0]) * 1e4


if __name__ == "__main__":
    main()
