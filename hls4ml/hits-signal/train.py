"""Train one 256x128 d0 net (Gaussian NLL, direct truth-d0 target) on one input set and regime (data.py).
Same architecture, step budget, batch and schedule for every input set; the best holdout-NLL checkpoint is kept.
Saves runs/{regime}_{inputs}_lr{lr}_seed{seed}.{pt,npz,json}: test predictions on BOTH test samples (prompt and displaced),
and the train/holdout loss curve.

Run from outerML (torch venv):
  ../SimToRecoDL/venv/bin/python hls4ml/hits-signal/train.py --regime disp --inputs ff_local --lr 1e-3 --seed 42
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "small-NN"))
from pipeline import HeteroTrackNet  # noqa: E402

FF, RAW, LOCAL = list(range(5)), list(range(5, 35)), list(range(35, 59))
SETS = {"ff": FF, "ff_raw": FF + RAW, "ff_local": FF + LOCAL, "ff_raw_local": FF + RAW + LOCAL, "raw": RAW}
HIDDEN = [256, 128]


def load(name, cols):
    d = np.load(HERE / "data" / f"{name}.npz")
    return d["X"][:, cols], d["y"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", choices=("prompt", "disp"), required=True)
    ap.add_argument("--inputs", choices=tuple(SETS), required=True)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=200_000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    cols = SETS[args.inputs]

    X, y = load(f"train_{args.regime}", cols)
    xm, xs = X.mean(0), X.std(0)
    xs[xs == 0] = 1.0
    ym, ys = y.mean(), y.std()
    T = lambda a: torch.tensor(((a - xm) / xs), dtype=torch.float32)
    Xt, yt = T(X), torch.tensor((y - ym) / ys, dtype=torch.float32)[:, None]
    Xh, yh = load(f"hold_{args.regime}", cols)
    Xh, yh = T(Xh), torch.tensor((yh - ym) / ys, dtype=torch.float32)[:, None]

    model = HeteroTrackNet(len(cols), HIDDEN, output_dim=1)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05, final_div_factor=1e3)

    def nll(xb, yb):
        mu, lv = model(xb)
        lv = lv.clamp(-12, 12)
        return 0.5 * (lv + (yb - mu) ** 2 * torch.exp(-lv)).mean()

    gen = torch.Generator().manual_seed(args.seed)
    best, best_state, curve, run = np.inf, None, [], 0.0
    t0, step = time.time(), 0
    while step < args.steps:
        perm = torch.randperm(len(Xt), generator=gen)
        for i in range(0, len(Xt) - args.batch + 1, args.batch):
            idx = perm[i:i + args.batch]
            model.train()
            opt.zero_grad()
            loss = nll(Xt[idx], yt[idx])
            loss.backward()
            opt.step()
            sched.step()
            run = 0.98 * run + 0.02 * loss.item() if step else loss.item()
            step += 1
            if step % args.eval_every == 0 or step == args.steps:
                model.eval()
                with torch.no_grad():
                    h = nll(Xh, yh).item()
                curve.append((step, run, h))
                if h < best:
                    best, best_state = h, {k: v.clone() for k, v in model.state_dict().items()}
            if step == args.steps:
                break

    model.load_state_dict(best_state)
    model.eval()
    out = {}
    for tag in ("prompt", "disp"):
        Xe, ye = load(f"test_{tag}", cols)
        with torch.no_grad():
            mu, lv = model(T(Xe))
        out[f"{tag}_pred_um"] = 1e4 * (mu[:, 0].double().numpy() * ys + ym)
        out[f"{tag}_sigma_um"] = 1e4 * np.exp(0.5 * lv[:, 0].double().numpy()) * ys
    name = f"{args.regime}_{args.inputs}_lr{args.lr:g}_seed{args.seed}"
    (HERE / "runs").mkdir(exist_ok=True)
    torch.save(model.state_dict(), HERE / "runs" / f"{name}.pt")
    np.savez_compressed(HERE / "runs" / f"{name}.npz", curve=np.array(curve), **out)
    meta = dict(vars(args), name=name, n_in=len(cols), hidden=HIDDEN, best_hold_nll=best, seconds=time.time() - t0,
                n_params=sum(p.numel() for p in model.parameters()), best_step=int(curve[int(np.argmin([c[2] for c in curve]))][0]))
    (HERE / "runs" / f"{name}.json").write_text(json.dumps(meta, indent=1))
    e = out[f"{args.regime}_pred_um"] - 1e4 * load(f"test_{args.regime}", [0])[1]
    print(f"{name}: hold nll {best:.4f} (step {meta['best_step']}), test core {np.diff(np.percentile(e, [15.87, 84.13]))[0] / 2:.2f} um, "
          f"{meta['seconds'] / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
