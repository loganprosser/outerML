"""All 90 nets of the study (2 regimes x 5 input sets x 3 learning rates x 3 seeds, 256x128 each) trained at once as one
batched tensor program on the GPU (Apple MPS). Equivalent to train.py run 90 times, except that each step draws its
batch with replacement instead of walking an epoch:
  - inputs: all 59 columns, standardized per regime on that regime's training set; a net's unused columns are
    multiplied by 0, which is exactly a net without those inputs (zero input -> zero contribution, zero gradient);
  - each net: own seeded nn.Linear-default init (fan-in = its real input count), own AdamW state, own OneCycle schedule
    (one parameter group per learning rate); Adam is elementwise, so stacking nets changes nothing but speed.
  - best-holdout checkpoint per net, holdout of its own regime.
Writes runs/{regime}_{inputs}_lr{lr}_seed{seed}.{pt,npz,json}, as train.py.

Run from outerML (torch venv):
  ../SimToRecoDL/venv/bin/python hls4ml/hits-signal/train_batched.py [--steps 400000]
"""
import argparse
import json
import math
import time

import numpy as np
import torch

from train import HERE, HIDDEN, SETS

LRS, SEEDS, REGIMES = (3e-3, 1e-3, 3e-4), (42, 1337, 2024), ("disp", "prompt")
N_COL = 59


def init(seed, n_in):
    """nn.Linear default init (U(+-1/sqrt(fan_in)) for weight and bias): [59, 256], [256, 128], mu and logvar heads."""
    g = torch.Generator().manual_seed(seed)
    u = lambda shape, fan: (torch.rand(shape, generator=g) * 2 - 1) / math.sqrt(fan)
    dims = [N_COL, *HIDDEN]
    fans = [n_in, *HIDDEN]
    out = []
    for a, b, f in zip(dims, dims[1:], fans):
        out += [u((a, b), f), u((1, b), f)]
    return out + [u((dims[-1], 1), dims[-1]), u((1, 1), dims[-1]), u((dims[-1], 1), dims[-1]), u((1, 1), dims[-1])]


def forward(P, x):
    """P: list of [K, ...] tensors; x: [K, B, 59] -> mu, logvar [K, B, 1]."""
    h = x
    for i in range(0, 2 * len(HIDDEN), 2):
        h = torch.relu(torch.baddbmm(P[i + 1], h, P[i]))
    j = 2 * len(HIDDEN)
    return torch.baddbmm(P[j + 1], h, P[j]), torch.baddbmm(P[j + 3], h, P[j + 2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=400_000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--tag", default="", help="suffix for a test run")
    args = ap.parse_args()
    dev = torch.device(args.device)
    # nets ordered by learning rate, so each lr is one contiguous parameter group
    nets = [(lr, reg, inp, s) for lr in LRS for reg in REGIMES for inp in SETS for s in SEEDS]
    K = len(nets)

    data, stats, off = {}, {}, {}
    Xall, yall, start = [], [], 0
    for reg in REGIMES:
        d = np.load(HERE / "data" / f"train_{reg}.npz")
        xm, xs = d["X"].mean(0), d["X"].std(0)
        xs[xs == 0] = 1.0
        stats[reg] = (xm, xs, d["y"].mean(), d["y"].std())
        Xall.append((d["X"] - xm) / xs)
        yall.append((d["y"] - stats[reg][2]) / stats[reg][3])
        off[reg] = (start, len(d["y"]))
        start += len(d["y"])
        h = np.load(HERE / "data" / f"hold_{reg}.npz")
        data[reg] = (torch.tensor((h["X"] - xm) / xs, dtype=torch.float32, device=dev),
                     torch.tensor((h["y"] - stats[reg][2]) / stats[reg][3], dtype=torch.float32, device=dev))
    Xt = torch.tensor(np.concatenate(Xall), dtype=torch.float32, device=dev)
    yt = torch.tensor(np.concatenate(yall), dtype=torch.float32, device=dev)
    del Xall, yall
    mask = torch.zeros(K, 1, N_COL, device=dev)
    for k, (_, _, inp, _) in enumerate(nets):
        mask[k, 0, SETS[inp]] = 1.0
    base = torch.tensor([off[r][0] for _, r, _, _ in nets], device=dev)[:, None]
    size = torch.tensor([off[r][1] for _, r, _, _ in nets], device=dev, dtype=torch.float32)[:, None]
    is_reg = {reg: torch.tensor([r == reg for _, r, _, _ in nets], device=dev) for reg in REGIMES}

    per = [init(1000 * SEEDS.index(s) + k, len(SETS[inp])) for k, (_, _, inp, s) in enumerate(nets)]
    groups = [[torch.stack([per[k][i] for k in range(K) if nets[k][0] == lr]).to(dev).requires_grad_() for i in range(len(per[0]))]
              for lr in LRS]
    opt = torch.optim.AdamW([{"params": g, "lr": lr} for g, lr in zip(groups, LRS)], weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=list(LRS), total_steps=args.steps, pct_start=0.05, final_div_factor=1e3)
    params = lambda: [torch.cat([g[i] for g in groups]) for i in range(len(groups[0]))]

    def nll(P, xb, yb):  # xb [K, B, 59], yb [K, B] -> per-net mean NLL [K]
        mu, lv = forward(P, xb * mask)
        lv = lv[..., 0].clamp(-12, 12)
        return 0.5 * (lv + (yb - mu[..., 0]) ** 2 * torch.exp(-lv)).mean(1)

    torch.manual_seed(0)
    best, best_state, curves = np.full(K, np.inf), [None] * K, []
    t0 = time.time()
    run = torch.zeros(K, device=dev)
    for step in range(args.steps):
        idx = (torch.rand(K, args.batch, device=dev) * size).long() + base
        opt.zero_grad()
        loss = nll(params(), Xt[idx], yt[idx])
        loss.sum().backward()  # nets share no parameters: each gets the gradient of its own mean loss
        opt.step()
        sched.step()
        run = 0.98 * run + 0.02 * loss.detach() if step else loss.detach()
        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            with torch.no_grad():
                P = params()
                h = torch.zeros(K, device=dev)
                for reg in REGIMES:
                    Xh, yh = data[reg]
                    h = torch.where(is_reg[reg], nll(P, Xh.expand(K, -1, -1), yh.expand(K, -1)), h)
                h = h.cpu().numpy()
            curves.append(np.c_[np.full(K, step + 1), run.cpu().numpy(), h])
            for k in np.flatnonzero(h < best):
                best[k], best_state[k] = h[k], [p[k].detach().cpu().clone() for p in P]
            if (step + 1) % (10 * args.eval_every) == 0:
                print(f"step {step + 1}: {(time.time() - t0) / 60:.1f} min, best holdout NLL median {np.median(best):.4f}", flush=True)

    curves = np.stack(curves, 1)
    (HERE / "runs").mkdir(exist_ok=True)
    tests = {tag: np.load(HERE / "data" / f"test_{tag}.npz") for tag in ("prompt", "disp")}
    names = [f"backbone.{2 * i}" for i in range(len(HIDDEN))] + ["mu_head", "logvar_head"]
    for k, (lr, reg, inp, seed) in enumerate(nets):
        xm, xs, ym, ys = stats[reg]
        cols = SETS[inp]
        P = [p[None] for p in best_state[k]]
        out = {}
        for tag, d in tests.items():
            x = torch.tensor((d["X"] - xm) / xs, dtype=torch.float32)[None] * mask[k].cpu()
            with torch.no_grad():
                mu, lv = forward(P, x)
            out[f"{tag}_pred_um"] = 1e4 * (mu[0, :, 0].double().numpy() * ys + ym)
            out[f"{tag}_sigma_um"] = 1e4 * np.exp(0.5 * lv[0, :, 0].double().numpy()) * ys
        name = f"{reg}_{inp}_lr{lr:g}_seed{seed}{args.tag}"
        # HeteroTrackNet state dict on the net's own inputs (nn.Linear weight is [out, in]); x standardized with x_mean/x_std
        sd = {}
        for i, nm in enumerate(names):
            w = P[2 * i][0]
            sd[f"{nm}.weight"] = (w[cols] if i == 0 else w).T.contiguous()
            sd[f"{nm}.bias"] = P[2 * i + 1][0, 0].contiguous()
        torch.save(dict(state_dict=sd, x_mean=xm[cols], x_std=xs[cols], y_mean=ym, y_std=ys), HERE / "runs" / f"{name}.pt")
        np.savez_compressed(HERE / "runs" / f"{name}.npz", curve=curves[k], **out)
        meta = dict(regime=reg, inputs=inp, lr=lr, seed=seed, steps=args.steps, batch=args.batch, name=name, n_in=len(cols),
                    hidden=HIDDEN, best_hold_nll=float(best[k]), seconds=time.time() - t0, batched=K,
                    n_params=int(len(cols) * HIDDEN[0] + sum(p[0].numel() for p in P[1:])),
                    best_step=int(curves[k][np.argmin(curves[k][:, 2]), 0]))
        (HERE / "runs" / f"{name}.json").write_text(json.dumps(meta, indent=1))
        e = out[f"{reg}_pred_um"] - 1e4 * tests[reg]["y"]
        print(f"{name}: hold nll {best[k]:.4f} (step {meta['best_step']}), test core {np.diff(np.percentile(e, [15.87, 84.13]))[0] / 2:.2f} um",
              flush=True)


if __name__ == "__main__":
    main()
