"""FPGA-sized d0 and z0 nets on the leak-free flat-d0 data (data.py), one hidden-layer shape per call, all configs batched on the GPU:
targets x input sets x 3 learning rates x 3 seeds. Separate nets per target (a shared net lets z0 starve d0).
  targets : d0 = true d0 directly (FastFit d0 is an input); z0 = true z0 - FastFit z0 (a correction);
            phi, pt, eta = corrections to FastFit (urad; % of the FastFit curvature; 1e-4), truth from truth.py
  inputs  : ff (FastFit c, eta, phi, d0, z0), ff_local (+ per hit r, xy offset, z offset, mask), ff_xy (+ xy offset, mask),
            ff_z (+ z offset, mask); offsets in um from the FastFit helix (hits-signal/data.py); *_cl: + the 4 classical
            inner-hit estimates of classic.py
z0 trains only on the un-mirrored rows: data.py z-mirrors every second displaced copy, which is harmless for d0 but flips
FastFit's constant +196 um z0 offset to -196 um (the small eta bias is odd in eta, so the mirror is harmless there). Correction
targets are scaled robustly (median, 1.4826 MAD) and clipped for training at CLIP (z0: 0.24% of rows, FastFit z0 has outliers out to
2 m; phi, eta: 0.03%, pt: none).
Gaussian NLL (mean + sigma head), AdamW, OneCycle, batch 512, best-holdout checkpoint. Each net is then run in float and in
fixed point (ap_fixed with round-to-nearest, saturate; integer bits from the training ranges) on both test samples.
Writes runs/{hidden}/{target}_{inputs}_lr{lr}_seed{seed}.{npz,json}; --frac F trains on a random fraction F of the training tracks
(all their copies; learning curve) and writes runs/{hidden}_frac{F}/.

Run from outerML (torch venv):
  ../SimToRecoDL/venv/bin/python hls4ml/fpga-config/train.py --hidden 8 8
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np

try:
    import torch
except ImportError:  # bdt.py imports the targets and input sets from the xgboost venv, which has no torch
    torch = None

HERE = Path(__file__).resolve().parent
DATA, RUNS = (HERE / os.environ.get(k, v) for k, v in (("FC_DATA", "data"), ("FC_RUNS", "runs")))  # e.g. FC_DATA=data_reco for the reco-hit datasets
FF = list(range(5))
LOC = lambda f: [35 + 4 * k + "rxzm".index(f) for k in range(6)]  # r, xy offset, z offset, mask per hit slot
CL = list(range(59, 63))  # classical inner-hit estimates (classic.py): d0_in2R, d0_in3, z0_in2, z0_in1, um relative to FastFit
SETS = {"ff": FF, "ff_local": FF + list(range(35, 59)), "ff_xy": FF + LOC("x") + LOC("m"), "ff_z": FF + LOC("z") + LOC("m")}
SETS |= {f"{k}_cl": v + CL for k, v in SETS.items()}
TARGETS = ("d0", "z0", "phi", "pt", "eta")
LRS, SEEDS = (3e-3, 1e-3, 3e-4), (42, 1337, 2024)
N_COL = 63
N_TRK, CYCLES = 22, 108  # tracks per nonant per event, clocks per event at 240 MHz, TMUX 18
BITS = dict(inp=18, wgt=18, act=20)
K_COPIES = 32  # displaced copies per training track in data.py (hits-signal K); odd copies are z-mirrored
CLIP = dict(z0=5000.0, phi=15000.0, pt=100.0, eta=125.0)  # ~75 robust widths around the median
CLIP_WIDTHS = float(os.environ.get("FC_CLIP_WIDTHS", 0))  # > 0: clip at this many robust widths instead (reco hits: z0 width ~10 mm)


def macs(n_in, hidden):
    dims = [n_in, *hidden]
    return sum(a * b for a, b in zip(dims, dims[1:])) + 2 * hidden[-1]  # + mu and logvar heads


def dsp(n_in, hidden):
    return math.ceil(macs(n_in, hidden) * N_TRK / CYCLES)


def target(d, t):
    wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
    return dict(d0=lambda: 1e4 * d["d0"], z0=lambda: 1e4 * (d["z0"] - d["X"][:, 4]), phi=lambda: 1e6 * wrap(d["phi_t"] - d["X"][:, 2]),
                pt=lambda: 100 * (np.abs(d["c_t"] / d["X"][:, 0]) - 1), eta=lambda: 1e4 * (d["eta_t"] - d["X"][:, 1]))[t]()


def init(seed, n_in, hidden):
    g = torch.Generator().manual_seed(seed)
    u = lambda shape, fan: (torch.rand(shape, generator=g) * 2 - 1) / math.sqrt(fan)
    dims, fans, out = [N_COL, *hidden], [n_in, *hidden], []
    for a, b, f in zip(dims, dims[1:], fans):
        out += [u((a, b), f), u((1, b), f)]
    return out + [u((dims[-1], 1), dims[-1]), u((1, 1), dims[-1]), u((dims[-1], 1), dims[-1]), u((1, 1), dims[-1])]


def forward(P, x, n_hidden):
    h = x
    for i in range(0, 2 * n_hidden, 2):
        h = torch.relu(torch.baddbmm(P[i + 1], h, P[i]))
    j = 2 * n_hidden
    return torch.baddbmm(P[j + 1], h, P[j]), torch.baddbmm(P[j + 3], h, P[j + 2])


def q(a, w, i):
    """ap_fixed<w, i>, round to nearest, saturate."""
    step = 2.0 ** (i - w)
    return np.clip(np.round(a / step) * step, -(2.0 ** (i - 1)), 2.0 ** (i - 1) - step)


def ibits(m):
    return int(math.ceil(math.log2(max(m, 1e-9) * 1.1))) + 1  # sign + headroom


def forward_fx(W, x, ints):
    """numpy fixed-point forward; W = [(w, b), ...] for hidden layers then mu, logvar heads; ints = integer bits per layer output."""
    h = q(x, BITS["inp"], ints["inp"])
    for k, (w, b) in enumerate(W[:-2]):
        h = q(np.maximum(h @ q(w, BITS["wgt"], ints["wgt"]) + q(b, BITS["wgt"], ints["wgt"]), 0), BITS["act"], ints["act"])
    return [q(h @ q(w, BITS["wgt"], ints["wgt"]) + q(b, BITS["wgt"], ints["wgt"]), BITS["act"], ints["act"]) for w, b in W[-2:]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, nargs="+", required=True)
    ap.add_argument("--steps", type=int, default=200_000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--targets", nargs="+", choices=TARGETS, default=list(TARGETS))
    ap.add_argument("--sets", nargs="+", choices=tuple(SETS), default=list(SETS))
    ap.add_argument("--frac", type=float, default=1.0)
    args = ap.parse_args()
    dev, H, nh = torch.device(args.device), args.hidden, len(args.hidden)
    nets = [(lr, t, s, sd) for lr in LRS for t in args.targets for s in args.sets for sd in SEEDS]
    K = len(nets)

    tr = np.load(DATA / "train_disp.npz")
    xm, xs = tr["X"].mean(0), tr["X"].std(0)
    xs[xs == 0] = 1.0
    Y = np.stack([target(tr, t) for t in TARGETS], 1)
    n = len(Y)
    assert n % K_COPIES == 0
    mirrored = (np.arange(n) // (n // K_COPIES)) % 2 == 1
    blk = n // K_COPIES
    assert np.corrcoef(tr["X"][:blk, 1], tr["X"][blk:2 * blk, 1])[0, 1] < -0.99  # copy 1 is copy 0 z-mirrored (eta flipped)
    ym, ys = Y.mean(0), Y.std(0)
    z = TARGETS.index("z0")
    lo, hi = np.full(len(TARGETS), -np.inf), np.full(len(TARGETS), np.inf)
    for t, c in CLIP.items():
        i = TARGETS.index(t)
        yu = Y[~mirrored, i] if t == "z0" else Y[:, i]
        ym[i] = np.median(yu)
        ys[i] = 1.4826 * np.median(np.abs(yu - ym[i]))
        c = CLIP_WIDTHS * ys[i] if CLIP_WIDTHS > 0 else c
        lo[i], hi[i] = ym[i] - c, ym[i] + c
    clip = lambda Yr: np.clip(Yr, lo, hi)
    keep = np.isin(np.arange(n) % blk, np.random.default_rng(0).permutation(blk)[:round(args.frac * blk)])  # same tracks in every copy
    Y = clip(Y)
    Xn = (tr["X"] - xm) / xs
    Xt = torch.tensor(Xn, dtype=torch.float32, device=dev)
    Yt = torch.tensor((Y - ym) / ys, dtype=torch.float32, device=dev)
    ho = np.load(DATA / "hold_disp.npz")
    Xh = torch.tensor((ho["X"] - xm) / xs, dtype=torch.float32, device=dev)
    Yh = torch.tensor((clip(np.stack([target(ho, t) for t in TARGETS], 1)) - ym) / ys, dtype=torch.float32, device=dev)
    mask = torch.zeros(K, 1, N_COL, device=dev)
    for k, (_, _, s, _) in enumerate(nets):
        mask[k, 0, SETS[s]] = 1.0
    tcol = torch.tensor([TARGETS.index(t) for _, t, _, _ in nets], device=dev)
    is_z0 = (tcol == z)[:, None]
    rows = torch.tensor(np.flatnonzero(keep), device=dev)
    unmirrored = torch.tensor(np.flatnonzero(~mirrored & keep), device=dev)

    per = [init(10_000 * SEEDS.index(sd) + k, len(SETS[s]), H) for k, (_, _, s, sd) in enumerate(nets)]
    groups = [[torch.stack([per[k][i] for k in range(K) if nets[k][0] == lr]).to(dev).requires_grad_() for i in range(len(per[0]))]
              for lr in LRS]
    opt = torch.optim.AdamW([{"params": g, "lr": lr} for g, lr in zip(groups, LRS)], weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=list(LRS), total_steps=args.steps, pct_start=0.05, final_div_factor=1e3)
    params = lambda: [torch.cat([g[i] for g in groups]) for i in range(len(groups[0]))]

    def nll(P, xb, yb):  # [K, B, 59], [K, B]
        mu, lv = forward(P, xb * mask, nh)
        lv = lv[..., 0].clamp(-12, 12)
        return 0.5 * (lv + (yb - mu[..., 0]) ** 2 * torch.exp(-lv)).mean(1)

    torch.manual_seed(0)
    best, best_state, curves = np.full(K, np.inf), [None] * K, []
    yh_k = Yh[:, tcol].T  # [K, n_hold]
    t0 = time.time()
    run = torch.zeros(K, device=dev)
    for step in range(args.steps):
        u = torch.rand(K, args.batch, device=dev)
        idx = torch.where(is_z0, unmirrored[(u * len(unmirrored)).long()], rows[(u * len(rows)).long()])
        opt.zero_grad()
        loss = nll(params(), Xt[idx], Yt[idx, tcol[:, None]])
        loss.sum().backward()
        opt.step()
        sched.step()
        run = 0.98 * run + 0.02 * loss.detach() if step else loss.detach()
        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            with torch.no_grad():
                P = params()
                h = nll(P, Xh.expand(K, -1, -1), yh_k).cpu().numpy()
            curves.append(np.c_[np.full(K, step + 1), run.cpu().numpy(), h])
            for k in np.flatnonzero(h < best):
                best[k], best_state[k] = h[k], [p[k].detach().cpu().clone() for p in P]
    print(f"{'x'.join(map(str, H))}: trained {K} nets in {(time.time() - t0) / 60:.1f} min", flush=True)

    curves = np.stack(curves, 1)
    out_dir = RUNS / ("x".join(map(str, H)) + (f"_frac{args.frac:g}" if args.frac < 1 else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    tests = {tag: np.load(DATA / f"test_{tag}.npz") for tag in ("prompt", "disp")}
    sub = Xn[np.random.default_rng(0).choice(len(Xn), 50_000, replace=False)]  # activation ranges
    for k, (lr, t, s, sd) in enumerate(nets):
        cols, ti = SETS[s], TARGETS.index(t)
        P = [p.numpy().astype(np.float64) for p in best_state[k]]
        W = [(P[2 * i][cols] if i == 0 else P[2 * i], P[2 * i + 1][0]) for i in range(nh + 2)]
        # integer bits from the ranges on training data (float forward)
        h, amax = sub[:, cols], 0.0
        for w, b in W[:-2]:
            h = np.maximum(h @ w + b, 0)
            amax = max(amax, np.abs(h).max())
        heads = [h @ w + b for w, b in W[-2:]]
        amax = max(amax, *(np.abs(o).max() for o in heads))
        ints = dict(inp=ibits(np.abs(sub[:, cols]).max()), wgt=ibits(max(np.abs(a).max() for wb in W for a in wb)), act=ibits(amax))
        res = {}
        for tag, d in tests.items():
            x = (d["X"][:, cols] - xm[cols]) / xs[cols]
            hf = x
            for w, b in W[:-2]:
                hf = np.maximum(hf @ w + b, 0)
            mu_f, lv_f = (hf @ w + b for w, b in W[-2:])
            mu_q, lv_q = forward_fx(W, x, ints)
            for nm, mu, lv in (("float", mu_f, lv_f), ("fixed", mu_q, lv_q)):
                res[f"{tag}_{nm}_pred_um"] = mu[:, 0] * ys[ti] + ym[ti]  # d0 itself, or the correction (in the target's units)
                res[f"{tag}_{nm}_sigma_um"] = np.exp(0.5 * lv[:, 0]) * ys[ti]
        name = f"{t}_{s}_lr{lr:g}_seed{sd}"
        np.savez_compressed(out_dir / f"{name}.npz", curve=curves[k], **res)
        meta = dict(target=t, inputs=s, lr=lr, seed=sd, hidden=H, n_in=len(cols), macs=macs(len(cols), H), dsp=dsp(len(cols), H),
                    best_hold_nll=float(best[k]), best_step=int(curves[k][np.argmin(curves[k][:, 2]), 0]), int_bits=ints,
                    bits=BITS, steps=args.steps, frac=args.frac, x_mean=xm[cols].tolist(), x_std=xs[cols].tolist(), y_mean=float(ym[ti]), y_std=float(ys[ti]),
                    weights=[[w.tolist(), b.tolist()] for w, b in W])
        (out_dir / f"{name}.json").write_text(json.dumps(meta))
    print(f"{'x'.join(map(str, H))}: done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
