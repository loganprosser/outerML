"""Collect every nll_direct run: float + fixed-point metrics, z0 sigma gate, DSP cost,
permutation importance. Writes results/summary.json for the summary plots.

Run (torch venv), from small-NN/:  ../../SimToRecoDL/venv/bin/python z0d0_64x64/analyze.py
"""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from bdt import GROUPS  # noqa: E402
from train import BANDS, COLS, INPUT_SETS, HeteroTrackNet, load  # noqa: E402

# FPGA cost model: one MAC per DSP48E2 per cycle (P = A*B + C), 240 MHz, TMUX 18
# -> 108 cycles per event per board, ~22 tracks per nonant at PU200.
CYCLES, N_TRK, VU13P_DSP = 108, 22, 12_288
FIXED = dict(inp=(18, 10), wgt=(18, 4), act=(20, 10))  # chosen in the 64x64 study
GATE_PCT = 99  # z0 falls back to FastFit above the train-set 99th percentile of sigma_z0


ROUND = False  # floor = ap_fixed default AP_TRN: biases d0 by -2..-6 um; True = AP_RND, unbiased, same width


def q(a, wi):
    w, i = wi
    step = 2.0 ** (i - w)
    return np.clip((np.round if ROUND else np.floor)(a / step) * step, -(2.0 ** (i - 1)), 2.0 ** (i - 1) - step)


def forward(sd, x, fixed=None):
    """numpy forward of HeteroTrackNet / SplitNet; fixed=(inp, wgt, act) emulates ap_fixed (floor, saturate)."""
    if any(k.startswith("nets.") for k in sd):
        subs = sorted({k.split(".")[1] for k in sd}, key=int)
        outs = [forward({k[len(f"nets.{i}."):]: v for k, v in sd.items() if k.startswith(f"nets.{i}.")}, x, fixed) for i in subs]
        return np.concatenate([o[0] for o in outs], 1), np.concatenate([o[1] for o in outs], 1)
    W = {k: v.double().numpy() for k, v in sd.items()}
    qi, qw, qa = [(lambda a, f=f: q(a, f)) if fixed else (lambda a: a) for f in
                  ((fixed or FIXED)["inp"], (fixed or FIXED)["wgt"], (fixed or FIXED)["act"])]
    h = qi(x)
    for k in sorted({k.split(".")[1] for k in W if k.startswith("backbone")}, key=int):
        h = qa(np.maximum(h @ qw(W[f"backbone.{k}.weight"]).T + qw(W[f"backbone.{k}.bias"]), 0))
    head = lambda n: qa(h @ qw(W[f"{n}.weight"]).T + qw(W[f"{n}.bias"]))
    return head("mu_head"), head("logvar_head")


def macs(n_in, hidden, split=False):
    dims = [n_in, *hidden]
    if split:  # one single-output net per target
        return len(COLS) * (sum(a * b for a, b in zip(dims, dims[1:])) + hidden[-1] * 2)
    return sum(a * b for a, b in zip(dims, dims[1:])) + hidden[-1] * 2 * len(COLS)  # mu + logvar heads


def dsp(n_macs):
    return math.ceil(n_macs * N_TRK / CYCLES)


class Data:
    """Physical-unit arrays for one (inputs, frame, band) configuration."""

    def __init__(self, inputs, frame, band):
        arrays, tr, va, b = load("direct", inputs, frame, band)
        self.va = va
        self.x_tr, self.x_va = b.x_train.double().numpy(), b.x_val.double().numpy()
        self.fast_tr, self.fast_va = b.fast_train.numpy() * 1e4, b.fast_val.numpy() * 1e4
        self.ym, self.ys = b.y_mean * 1e4, b.y_std * 1e4
        self.truth = arrays["y_truth_raw"][va][:, COLS] * 1e4
        self.ff_z0 = arrays["fast_fit_raw"][va][:, 4] * 1e4
        self.abs_eta = arrays["abs_eta"][va]

    def predict(self, sd, fixed=None):
        """Returns (pred [N,2] um, gated z0 [N] um) on the validation tracks."""
        mu, lv = forward(sd, self.x_va, fixed)
        _, lv_tr = forward(sd, self.x_tr, fixed)  # gate threshold from TRAINING tracks only
        thr = np.percentile(lv_tr[:, 1], GATE_PCT)
        pred = self.fast_va + mu * self.ys + self.ym
        return pred, np.where(lv[:, 1] > thr, self.ff_z0, pred[:, 1])


def metrics(pred, z0_gated, truth, abs_eta):
    e = pred - truth
    bands = {}
    for b, (lo, hi) in BANDS.items():
        m = (abs_eta >= lo) & (abs_eta < hi)
        if b != "overall" and m.any():
            bands[f"d0_rmse_{b}"] = float(np.sqrt(np.mean(e[m, 0] ** 2)))
            bands[f"z0_med_{b}"] = float(np.median(np.abs(e[m, 1])))
    return dict(**bands,d0_rmse=float(np.sqrt(np.mean(e[:, 0] ** 2))),
                d0_r=float(np.corrcoef(pred[:, 0], truth[:, 0])[0, 1]),
                z0_med=float(np.median(np.abs(e[:, 1]))),
                z0_rmse=float(np.sqrt(np.mean(e[:, 1] ** 2))),
                z0_rmse_gated=float(np.sqrt(np.mean((z0_gated - truth[:, 1]) ** 2))))


def importance(sd, data, repeats=5):
    """Permutation importance per input group (all-inputs nets only), in um:
    d0 RMSE increase, z0 median |error| increase (z0 RMSE is set by a few outliers)."""
    rng = np.random.default_rng(1)

    def score(x):
        e = (data.fast_va + forward(sd, x)[0] * data.ys + data.ym) - data.truth
        return np.array([np.sqrt(np.mean(e[:, 0] ** 2)), np.median(np.abs(e[:, 1]))])

    base, out = score(data.x_va), {}
    for g, cols in GROUPS.items():
        inc = np.mean([score(_shuffle(data.x_va, cols, rng)) - base for _ in range(repeats)], axis=0)
        out[g] = {"d0": float(inc[0]), "z0": float(inc[1])}
    return out


def _shuffle(x, cols, rng):
    xp = x.copy()
    xp[:, cols] = x[rng.permutation(len(x))][:, cols]
    return xp


def main():
    runs = defaultdict(list)
    for p in sorted((HERE / "results").glob("nll_direct_*.json")):
        m = json.loads(p.read_text())
        if m.get("params", ["d0", "z0"]) != ["d0", "z0"]:
            continue  # other output sets: see small-NN/eta-vs-param/plot_small_nn_vs_eta.py
        key = (m.get("arch", "64x64"), m.get("inputs", "all"), m.get("frame", "canonical"), m.get("band", "overall"),
               m.get("split", False))
        runs[key].append((m.get("seed", int(p.stem.split("seed")[-1])), p.with_suffix(".pt")))

    data_cache, out, sliced = {}, [], defaultdict(dict)
    for (arch, inputs, frame, band, split), seeds in sorted(runs.items()):
        dkey = (inputs, frame, band)
        data = data_cache.setdefault(dkey, Data(*dkey))
        hidden = [int(h) for h in arch.split("x")]
        n_macs = macs(len(INPUT_SETS[inputs]), hidden, split)
        per_seed = []
        for seed, pt in sorted(seeds):
            sd = torch.load(pt)
            pred, zg = data.predict(sd)
            pred_q, zg_q = data.predict(sd, FIXED)
            row = dict(seed=seed, float=metrics(pred, zg, data.truth, data.abs_eta), fixed=metrics(pred_q, zg_q, data.truth, data.abs_eta))
            if (arch, inputs, frame, band, split) == ("64x64", "all", "canonical", "overall", False):
                row["importance"] = importance(sd, data)
            if band != "overall" and not split:
                sliced[seed][band] = (data.va, pred_q, zg_q)
            per_seed.append(row)
        out.append(dict(arch=arch, inputs=inputs, n_inputs=len(INPUT_SETS[inputs]), frame=frame, band=band, split=split,
                        macs=n_macs, dsp=dsp(n_macs), seeds=per_seed))
        f = per_seed[0]["fixed"]
        print(f"{arch:7}{'s' if split else ' '} {inputs:12} {frame:9} {band:10} DSP {dsp(n_macs):5}  "
              + "  ".join(f"d0 {s['fixed']['d0_rmse']:5.2f} z0med {s['fixed']['z0_med']:6.1f} zg {s['fixed']['z0_rmse_gated']:5.0f}"
                          for s in per_seed), flush=True)

    # eta-sliced: three band nets stitched over the full validation set (fixed point)
    full = data_cache[("all", "canonical", "overall")]
    pos = {v: i for i, v in enumerate(full.va)}
    stitched = []
    for seed, bands in sorted(sliced.items()):
        if len(bands) < 3:
            continue
        pred, zg = np.zeros_like(full.truth), np.zeros(len(full.va))
        for va, p, z in bands.values():
            idx = [pos[v] for v in va]
            pred[idx], zg[idx] = p, z
        covered = np.zeros(len(full.va), bool)
        covered[[pos[v] for va, _, _ in bands.values() for v in va]] = True
        stitched.append(dict(seed=seed, fixed=metrics(pred[covered], zg[covered], full.truth[covered], full.abs_eta[covered]),
                             n=int(covered.sum())))
    band_rows = [r for r in out if r["band"] != "overall"]
    if stitched:
        out.append(dict(arch="64x64", inputs="all", n_inputs=35, frame="canonical", band="eta-sliced (3 nets)", split=False,
                        macs=sum(r["macs"] for r in band_rows), dsp=sum(r["dsp"] for r in band_rows), seeds=stitched))
        print("eta-sliced", [round(s["fixed"]["d0_rmse"], 2) for s in stitched], [s["n"] for s in stitched])
    ff = np.stack([full.ff_z0 * 0, full.ff_z0], 1)  # FastFit z0; FastFit d0 is 177 um RMSE, use zero for d0
    baselines = dict(zero_d0_fastfit_z0=metrics(ff, full.ff_z0, full.truth, full.abs_eta))
    (HERE / "results" / "summary.json").write_text(json.dumps(dict(baselines=baselines,
        cost_model=dict(cycles=CYCLES, n_trk=N_TRK, vu13p_dsp=VU13P_DSP, fixed=FIXED, gate_pct=GATE_PCT),
        runs=out), indent=1))


if __name__ == "__main__":
    main()
