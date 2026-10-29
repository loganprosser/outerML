"""fpga-config/train.py's recipe (batched nets on one GPU, AdamW one-cycle, best-holdout checkpoint, float + fixed-point test) on
next-tests/data and features.SETS, with three additions:
  --loss laplace : Laplace NLL (log b + |y - mu| / b) instead of the Gaussian one; the BDT pilot found absolute-error loss gave
                   the narrowest 1σ resolution. The saved sigma is sqrt(2) b (the Laplace sd).
  --crossfit K   : K folds by track (all 32 copies of a track in one fold): each net trains on K-1 folds and predicts its own
                   fold, so every training row gets an out-of-fold prediction; holdout and test get the mean of the K nets.
                   Writes results/crossfit_{tag}_{target}.npz (target units; train/holdout float, test fixed point) for features.py --hat.
  --lrs / --seeds: subsets of the 3 x 3 grid.
Depth is free: --hidden 32 32 32 gives three hidden layers (fpga-config/train.py's forward and init take any depth).
Writes runs2/{tag}/{target}_{set}_lr{lr}_seed{seed}[_fold{f}].{npz,json}.

Run from outerML:
  python hls4ml/next-tests/train2.py --tag r1_laplace --hidden 64 64 --targets d0 --sets d0_cl d0_F --loss laplace --device cuda:0
"""
import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import torch

import features

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("fc_train", HERE.parent / "fpga-config" / "train.py")
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)
T.N_COL = features.N_COL
SETS, TARGETS, K_COPIES = features.SETS, T.TARGETS, T.K_COPIES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--hidden", type=int, nargs="+", required=True)
    ap.add_argument("--targets", nargs="+", choices=TARGETS, required=True)
    ap.add_argument("--sets", nargs="+", choices=tuple(SETS), required=True)
    ap.add_argument("--loss", choices=("gauss", "laplace"), default="gauss")
    ap.add_argument("--lrs", type=float, nargs="+", default=list(T.LRS))
    ap.add_argument("--seeds", type=int, nargs="+", default=list(T.SEEDS))
    ap.add_argument("--crossfit", type=int, default=0)
    ap.add_argument("--steps", type=int, default=300_000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    dev, H, nh = torch.device(args.device), args.hidden, len(args.hidden)
    folds = list(range(args.crossfit)) or [None]
    nets = [(lr, t, s, sd, f) for lr in args.lrs for t in args.targets for s in args.sets for sd in args.seeds for f in folds]
    K = len(nets)

    tr = np.load(HERE / "data" / "train_disp.npz")
    xm, xs = tr["X"].mean(0), tr["X"].std(0)
    xs[xs == 0] = 1.0
    Y = np.stack([T.target(tr, t) for t in TARGETS], 1)
    n = len(Y)
    blk = n // K_COPIES
    mirrored = (np.arange(n) // blk) % 2 == 1
    fold_of = np.random.default_rng(0).permutation(blk)[np.arange(n) % blk] % max(args.crossfit, 1)
    ym, ys = Y.mean(0), Y.std(0)
    lo, hi = np.full(len(TARGETS), -np.inf), np.full(len(TARGETS), np.inf)
    for t, c in T.CLIP.items():
        i = TARGETS.index(t)
        yu = Y[~mirrored, i] if t == "z0" else Y[:, i]
        ym[i] = np.median(yu)
        ys[i] = 1.4826 * np.median(np.abs(yu - ym[i]))
        lo[i], hi[i] = ym[i] - c, ym[i] + c
    clip = lambda Yr: np.clip(Yr, lo, hi)
    Xn = (tr["X"] - xm) / xs
    Xt = torch.tensor(Xn, dtype=torch.float32, device=dev)
    Yt = torch.tensor((clip(Y) - ym) / ys, dtype=torch.float32, device=dev)
    ho = np.load(HERE / "data" / "hold_disp.npz")
    Xh = torch.tensor((ho["X"] - xm) / xs, dtype=torch.float32, device=dev)
    Yh = torch.tensor((clip(np.stack([T.target(ho, t) for t in TARGETS], 1)) - ym) / ys, dtype=torch.float32, device=dev)
    mask = torch.zeros(K, 1, features.N_COL, device=dev)
    for k, (_, _, s, _, _) in enumerate(nets):
        mask[k, 0, SETS[s]] = 1.0
    tcol = torch.tensor([TARGETS.index(t) for _, t, _, _, _ in nets], device=dev)

    # row pools: z0 trains on the un-mirrored copies only (train.py); a cross-fit net never sees its own fold
    keys = sorted({(t == "z0", f) for _, t, _, _, f in nets}, key=str)
    pools = [np.flatnonzero((~mirrored if z else np.ones(n, bool)) & (fold_of != f if f is not None else True)) for z, f in keys]
    plen = torch.tensor([len(p) for p in pools], device=dev)
    pool_t = torch.zeros(len(pools), max(plen).item(), dtype=torch.long, device=dev)
    for i, p in enumerate(pools):
        pool_t[i, :len(p)] = torch.tensor(p, device=dev)
    pid = torch.tensor([keys.index((t == "z0", f)) for _, t, _, _, f in nets], device=dev)

    per = [T.init(10_000 * (sd % 9973) + k, len(SETS[s]), H) for k, (_, _, s, sd, _) in enumerate(nets)]
    lrs = sorted(set(args.lrs), reverse=True)
    groups = [[torch.stack([per[k][i] for k in range(K) if nets[k][0] == lr]).to(dev).requires_grad_() for i in range(len(per[0]))]
              for lr in lrs]
    order = [k for lr in lrs for k in range(K) if nets[k][0] == lr]  # net index of each row of the concatenated parameters
    opt = torch.optim.AdamW([{"params": g, "lr": lr} for g, lr in zip(groups, lrs)], weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lrs, total_steps=args.steps, pct_start=0.05, final_div_factor=1e3)
    params = lambda: [torch.cat([g[i] for g in groups]) for i in range(len(groups[0]))]
    inv = torch.tensor(np.argsort(order), device=dev)  # concatenated row -> back to net order
    mask_o, tcol_o, pid_o = mask[order], tcol[order], pid[order]
    laplace = args.loss == "laplace"

    def nll(P, xb, yb):
        mu, lv = T.forward(P, xb * mask_o, nh)
        lv, r = lv[..., 0].clamp(-12, 12), yb - mu[..., 0]
        if laplace:  # lv = 2 log b
            return (0.5 * lv + r.abs() * torch.exp(-0.5 * lv)).mean(1)
        return 0.5 * (lv + r ** 2 * torch.exp(-lv)).mean(1)

    torch.manual_seed(0)
    best, best_state, curves = np.full(K, np.inf), [None] * K, []
    yh_k = Yh[:, tcol_o].T
    t0, run = time.time(), torch.zeros(K, device=dev)
    for step in range(args.steps):
        u = torch.rand(K, args.batch, device=dev)
        idx = pool_t[pid_o[:, None], (u * plen[pid_o][:, None]).long()]
        opt.zero_grad()
        loss = nll(params(), Xt[idx], Yt[idx, tcol_o[:, None]])
        loss.sum().backward()
        opt.step()
        sched.step()
        run = 0.98 * run + 0.02 * loss.detach() if step else loss.detach()
        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            with torch.no_grad():
                P = params()
                h = nll(P, Xh.expand(K, -1, -1), yh_k).cpu().numpy()
            curves.append(np.c_[np.full(K, step + 1), run.cpu().numpy(), h][inv.cpu().numpy()])
            for j in np.flatnonzero(h < best[order]):
                k = order[j]
                best[k], best_state[k] = h[j], [p[j].detach().cpu().clone() for p in P]
    print(f"{args.tag} {'x'.join(map(str, H))}: trained {K} nets in {(time.time() - t0) / 60:.1f} min", flush=True)

    curves = np.stack(curves, 1)
    out_dir = HERE / "runs2" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    tests = {tag: np.load(HERE / "data" / f"test_{tag}.npz") for tag in ("prompt", "disp")}
    sub = Xn[np.random.default_rng(0).choice(len(Xn), 50_000, replace=False)]
    sig = np.sqrt(2) if laplace else 1.0
    oof = {}
    for k, (lr, t, s, sd, f) in enumerate(nets):
        cols, ti = SETS[s], TARGETS.index(t)
        P = [p.numpy().astype(np.float64) for p in best_state[k]]
        W = [(P[2 * i][cols] if i == 0 else P[2 * i], P[2 * i + 1][0]) for i in range(nh + 2)]
        h, amax = sub[:, cols], 0.0
        for w, b in W[:-2]:
            h = np.maximum(h @ w + b, 0)
            amax = max(amax, np.abs(h).max())
        amax = max(amax, *(np.abs(h @ w + b).max() for w, b in W[-2:]))
        ints = dict(inp=T.ibits(np.abs(sub[:, cols]).max()), wgt=T.ibits(max(np.abs(a).max() for wb in W for a in wb)), act=T.ibits(amax))

        def fwd(x):
            hf = x
            for w, b in W[:-2]:
                hf = np.maximum(hf @ w + b, 0)
            return [hf @ w + b for w, b in W[-2:]]

        res = {}
        for tag, d in tests.items():
            x = (d["X"][:, cols] - xm[cols]) / xs[cols]
            for nm, (mu, lv) in (("float", fwd(x)), ("fixed", T.forward_fx(W, x, ints))):
                res[f"{tag}_{nm}_pred_um"] = mu[:, 0] * ys[ti] + ym[ti]
                res[f"{tag}_{nm}_sigma_um"] = sig * np.exp(0.5 * np.clip(lv[:, 0], -40, 40)) * ys[ti]
        name = f"{t}_{s}_lr{lr:g}_seed{sd}" + (f"_fold{f}" if f is not None else "")
        if f is not None:
            o = oof.setdefault((t, s, lr, sd), dict(train_disp=np.zeros(n), hold_disp=0.0, test_prompt=0.0, test_disp=0.0))
            rows = np.flatnonzero(fold_of == f)
            for a in range(0, len(rows), 200_000):
                r = rows[a:a + 200_000]
                o["train_disp"][r] = fwd(Xn[r][:, cols])[0][:, 0] * ys[ti] + ym[ti]
            o["hold_disp"] = o["hold_disp"] + (fwd(((ho["X"] - xm) / xs)[:, cols])[0][:, 0] * ys[ti] + ym[ti]) / len(folds)
            for tag in ("prompt", "disp"):
                o[f"test_{tag}"] = o[f"test_{tag}"] + res[f"{tag}_fixed_pred_um"] / len(folds)  # test: as deployed
        np.savez_compressed(out_dir / f"{name}.npz", curve=curves[k], **res)
        meta = dict(target=t, inputs=s, lr=lr, seed=sd, fold=f, hidden=H, loss=args.loss, n_in=len(cols), macs=T.macs(len(cols), H),
                    dsp=T.dsp(len(cols), H), best_hold_nll=float(best[k]), int_bits=ints, steps=args.steps,
                    x_mean=xm[cols].tolist(), x_std=xs[cols].tolist(), y_mean=float(ym[ti]), y_std=float(ys[ti]),
                    weights=[[w.tolist(), b.tolist()] for w, b in W])
        (out_dir / f"{name}.json").write_text(json.dumps(meta))
    (HERE / "results").mkdir(exist_ok=True)
    for (t, s, lr, sd), o in oof.items():
        np.savez(HERE / "results" / f"crossfit_{args.tag}_{t}.npz", **o)
        print(f"{args.tag}: out-of-fold {t} ({s}, lr {lr:g}, seed {sd}) written", flush=True)
    print(f"{args.tag} {'x'.join(map(str, H))}: done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
