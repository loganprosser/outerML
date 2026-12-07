"""nnbox copy of kf-nn train_nn.py (only change: fpga-config path from nnbox; build_nn = nnbox copy with the ep block). kf-nn: nets per parameter on FastFit / improved-KF / official-KF products, protocol of fpga-config/train.py (imported by path: macs, dsp, forward, q, ibits, forward_fx, LRS, SEEDS, BITS):
batched on the GPU: input sets x targets x 3 learning rates x 3 seeds, Gaussian NLL (mean + sigma head), AdamW (wd 1e-5), OneCycle, batch 512, best-holdout-NLL checkpoint, then float and fixed point
(ap_fixed 18/18/20 bits, round to nearest, saturate, integer bits from the training ranges) on every test set. One call = one hidden-layer shape.
Differences to train.py: (1) targets are corrections to the base fit of the set (FastFit / improved KF / official KF) for all five parameters; 'd0dir' = true d0 directly (train.py's d0 target), only for the FastFit sets a_cl, a_local_cl;
(2) inputs are scaled by median / 1.4826 MAD per column (std if MAD = 0) and clipped to +-10 (fixed affine + clip stage, no DSP), training targets clipped at +-CLIPW robust widths (as FC_CLIP_WIDTHS);
(3) data = the stub-level sample of build_nn.py (no displaced copies; the d0 data is the displaced-vertex CMSSW sample).
Usage (run.sh): train_nn.py DATA_PREFIX --hidden 8 8 --targets z0 phi pt eta [--tests name=path ...] [--steps N] [--out DIR] [--sets ...]   (DATA_PREFIX_{train,hold}.npz)"""
import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import torch

import build_nn as B

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("fc_train", HERE.parents[2] / "fpga-config" / "train.py")
FC = importlib.util.module_from_spec(spec)
spec.loader.exec_module(FC)
LRS, SEEDS, BITS = FC.LRS, FC.SEEDS, FC.BITS
CLIPW, XCLIP = 15.0, 10.0
NCOL = B.NCOL


def init(seed, n_in, hidden):
    import math
    g = torch.Generator().manual_seed(seed)
    u = lambda shape, fan: (torch.rand(shape, generator=g) * 2 - 1) / math.sqrt(fan)
    dims, fans, out = [NCOL, *hidden], [n_in, *hidden], []
    for a, b, f in zip(dims, dims[1:], fans):
        out += [u((a, b), f), u((1, b), f)]
    return out + [u((dims[-1], 1), dims[-1]), u((1, 1), dims[-1]), u((dims[-1], 1), dims[-1]), u((1, 1), dims[-1])]


def slot_target(D, base, t):
    return D["Yd"] if t == "d0dir" else D["Y"][:, base, B.TARGETS.index(t)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--hidden", type=int, nargs="+", required=True)
    ap.add_argument("--targets", nargs="+", required=True)
    ap.add_argument("--sets", nargs="+", default=list(B.SETS))
    ap.add_argument("--steps", type=int, default=200_000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--tests", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    dev, H, nh = torch.device(args.device), args.hidden, len(args.hidden)
    tr, ho = dict(np.load(args.data + "_train.npz")), dict(np.load(args.data + "_hold.npz"))
    tests = {kv.split("=")[0]: dict(np.load(kv.split("=")[1])) for kv in args.tests}
    # nets: (lr, target, set, seed)
    combos = [(t, s) for t in args.targets for s in args.sets] + [("d0dir", s) for s in ("a_cl", "a_local_cl") if "d0" in args.targets and s in args.sets]
    nets = [(lr, t, s, sd) for lr in LRS for (t, s) in combos for sd in SEEDS]
    K = len(nets)
    # input scaling (robust) and clipping
    med = np.median(tr["X"], 0)
    mad = 1.4826 * np.median(np.abs(tr["X"] - med), 0)
    sd_ = tr["X"].std(0)
    xs = np.where(mad > 1e-12, mad, np.where(sd_ > 0, sd_, 1.0))
    scale = lambda X: np.clip((X - med) / xs, -XCLIP, XCLIP)
    Xt = torch.tensor(scale(tr["X"]), dtype=torch.float32, device=dev)
    Xh_np = scale(ho["X"])
    # target slots: (base, target)
    slots = sorted({(B.BASE_OF[s[0]], t) for _, t, s, _ in nets})
    ym, ys, lo, hi = {}, {}, {}, {}
    Yt_cols, Yh_cols = [], []
    for sl in slots:
        y = slot_target(tr, *sl)
        ym[sl] = float(np.median(y))
        ys[sl] = float(1.4826 * np.median(np.abs(y - ym[sl])))
        lo[sl], hi[sl] = ym[sl] - CLIPW * ys[sl], ym[sl] + CLIPW * ys[sl]
        Yt_cols.append((np.clip(y, lo[sl], hi[sl]) - ym[sl]) / ys[sl])
        Yh_cols.append((np.clip(slot_target(ho, *sl), lo[sl], hi[sl]) - ym[sl]) / ys[sl])
    Yt = torch.tensor(np.stack(Yt_cols, 1), dtype=torch.float32, device=dev)
    Yh = torch.tensor(np.stack(Yh_cols, 1), dtype=torch.float32, device=dev)
    slot_of = torch.tensor([slots.index((B.BASE_OF[s[0]], t)) for _, t, s, _ in nets], device=dev)
    mask = torch.zeros(K, 1, NCOL, device=dev)
    for k, (_, _, s, _) in enumerate(nets):
        mask[k, 0, B.SETS[s]] = 1.0
    n = len(Xt)
    per = [init(10_000 * SEEDS.index(sd) + k, len(B.SETS[s]), H) for k, (_, _, s, sd) in enumerate(nets)]
    groups = [[torch.stack([per[k][i] for k in range(K) if nets[k][0] == lr]).to(dev).requires_grad_() for i in range(len(per[0]))] for lr in LRS]
    # nets are ordered lr-major, so the concatenation of the lr groups restores the net order
    opt = torch.optim.AdamW([{"params": g, "lr": lr} for g, lr in zip(groups, LRS)], weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=list(LRS), total_steps=args.steps, pct_start=0.05, final_div_factor=1e3)
    params = lambda: [torch.cat([g[i] for g in groups]) for i in range(len(groups[0]))]

    def nll(P, xb, yb):
        mu, lv = FC.forward(P, xb * mask, nh)
        lv = lv[..., 0].clamp(-12, 12)
        return 0.5 * (lv + (yb - mu[..., 0]) ** 2 * torch.exp(-lv)).mean(1)

    nho = min(len(Xh_np), 30_000)
    Xh = torch.tensor(Xh_np[:nho], dtype=torch.float32, device=dev)
    yh_k = Yh[:nho][:, slot_of].T
    torch.manual_seed(0)
    best, best_state, curves = np.full(K, np.inf), [None] * K, []
    t0 = time.time()
    run = torch.zeros(K, device=dev)
    for step in range(args.steps):
        idx = (torch.rand(K, args.batch, device=dev) * n).long()
        opt.zero_grad()
        loss = nll(params(), Xt[idx], Yt[idx, slot_of[:, None]])
        loss.sum().backward()
        opt.step()
        sched.step()
        run = 0.98 * run + 0.02 * loss.detach() if step else loss.detach()
        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            with torch.no_grad():
                P = params()
                h = np.zeros(K)
                for a in range(0, nho, 10_000):  # chunks bound the [K, chunk, NCOL] masked input
                    h += nll(P, Xh[a:a + 10_000].expand(K, -1, -1), yh_k[:, a:a + 10_000]).cpu().numpy() * len(Xh[a:a + 10_000]) / nho
            curves.append(np.c_[np.full(K, step + 1), run.cpu().numpy(), h])
            for k in np.flatnonzero(h < best):
                best[k], best_state[k] = h[k], [p[k].detach().cpu().clone() for p in P]
            if (step + 1) % 20_000 == 0:
                print(f"step {step + 1} {(time.time() - t0) / 60:.1f} min, best hold NLL median {np.median(best):.4f}", flush=True)
    print(f"{'x'.join(map(str, H))}: trained {K} nets in {(time.time() - t0) / 60:.1f} min", flush=True)
    curves = np.stack(curves, 1)
    out_dir = Path(args.out) / "x".join(map(str, H))
    out_dir.mkdir(parents=True, exist_ok=True)
    evals = {"hold": Xh_np, **{k: scale(v["X"]) for k, v in tests.items()}}
    sub = scale(tr["X"][np.random.default_rng(0).choice(n, min(n, 50_000), replace=False)])
    for k, (lr, t, s, sd) in enumerate(nets):
        cols = B.SETS[s]
        sl = slots.index((B.BASE_OF[s[0]], t))
        Pk = [p.numpy().astype(np.float64) for p in best_state[k]]
        W = [(Pk[2 * i][cols] if i == 0 else Pk[2 * i], Pk[2 * i + 1][0]) for i in range(nh + 2)]
        h, amax = sub[:, cols], 0.0
        for w, b in W[:-2]:
            h = np.maximum(h @ w + b, 0)
            amax = max(amax, np.abs(h).max())
        heads = [h @ w + b for w, b in W[-2:]]
        amax = max(amax, *(np.abs(o).max() for o in heads))
        ints = dict(inp=FC.ibits(np.abs(sub[:, cols]).max()), wgt=FC.ibits(max(np.abs(a).max() for wb in W for a in wb)), act=FC.ibits(amax))
        res = {}
        for tag, X in evals.items():
            x = X[:, cols]
            hf = x
            for w, b in W[:-2]:
                hf = np.maximum(hf @ w + b, 0)
            mu_f, lv_f = (hf @ w + b for w, b in W[-2:])
            mu_q, lv_q = FC.forward_fx(W, x, ints)
            for nm, mu, lv in (("float", mu_f, lv_f), ("fixed", mu_q, lv_q)):
                res[f"{tag}_{nm}_pred"] = (mu[:, 0] * ys[slots[sl]] + ym[slots[sl]]).astype(np.float32)
                res[f"{tag}_{nm}_sigma"] = (np.exp(0.5 * lv[:, 0]) * ys[slots[sl]]).astype(np.float32)
        name = f"{t}_{s}_lr{lr:g}_seed{sd}"
        np.savez_compressed(out_dir / f"{name}.npz", curve=curves[k], **res)
        meta = dict(target=t, inputs=s, lr=lr, seed=sd, hidden=H, n_in=len(cols), macs=FC.macs(len(cols), H), dsp=FC.dsp(len(cols), H), best_hold_nll=float(best[k]), int_bits=ints, bits=BITS, steps=args.steps,
                    y_mean=ym[slots[sl]], y_std=ys[slots[sl]], x_med=med[cols].tolist(), x_scale=xs[cols].tolist(), weights=[[w.tolist(), b.tolist()] for w, b in W])
        (out_dir / f"{name}.json").write_text(json.dumps(meta))
    print(f"{'x'.join(map(str, H))}: done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
