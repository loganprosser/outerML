"""reco-nn step 3: batched GPU training of small MLPs on top of the robust class-error fit (recipe of fpga-config/train.py: Gaussian NLL
(mean, log sigma^2), AdamW, one-cycle LR, 3 LRs x 3 seeds, best hold-out step).  One call = one hidden shape; trains every
(learning rate, target, input set, seed) net at once.  Target = the ERROR of the fit (units of evaluate.py), the net predicts it and it is
subtracted (pT: ratio).  Inputs: standardised (median / 1.4826 MAD, std for binary columns), clipped to +-10 widths.
  sets: fit (fit outputs) | fit+res (+ per-hit whitened residuals, dropped flag) | fit+feat (+ hit characteristics) | all
usage: ./run.sh hls4ml/reco/reco-nn/train_nn.py --hidden 16 16 [--steps 40000] [--sets ...] [--device cuda:0]
Writes runs/<HxH>.npz."""
import argparse, json, math, time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
T5 = ("d0", "z0", "phi", "pt", "eta")
LRS, SEEDS = (3e-3, 1e-3, 3e-4), (42, 1337, 2024)
N_TRK, CYCLES = 22, 108
CLIPW = 20.0


def macs(n_in, hidden):
    dims = [n_in, *hidden]
    return sum(a * b for a, b in zip(dims, dims[1:])) + 2 * hidden[-1]


def dsp(n_in, hidden):
    return math.ceil(macs(n_in, hidden) * N_TRK / CYCLES)


def load():
    cols = json.load(open(HERE / "ds" / "cols.json"))
    sets = {"fit": cols["glob"], "fit+res": cols["glob"] + cols["res"], "fit+feat": cols["glob"] + cols["feat"],
            "all": cols["glob"] + cols["res"] + cols["feat"], "fit+sum": cols["glob"] + cols["sum"]}
    D = {s: dict(np.load(HERE / "ds" / f"{s}.npz")) for s in ("train_disp", "hold_disp", "test_disp", "test_prompt")}
    return cols, sets, D


def scaler(X):
    med = np.median(X, 0)
    sc = 1.4826 * np.median(np.abs(X - med), 0)
    sd = X.std(0)
    sc = np.where(sc < 1e-9, sd, sc)
    sc[sc < 1e-9] = 1.0
    return med, sc


def init(seed, n_in, ncol, hidden):
    g = torch.Generator().manual_seed(seed)
    u = lambda shape, fan: (torch.rand(shape, generator=g) * 2 - 1) / math.sqrt(fan)
    dims, fans, out = [ncol, *hidden], [n_in, *hidden], []
    for a, b, f in zip(dims, dims[1:], fans):
        out += [u((a, b), f), u((1, b), f)]
    return out + [u((dims[-1], 1), dims[-1]), u((1, 1), dims[-1]), u((dims[-1], 1), dims[-1]), u((1, 1), dims[-1])]


def forward(P, x, nh):
    h = x
    for i in range(0, 2 * nh, 2):
        h = torch.relu(torch.baddbmm(P[i + 1], h, P[i]))
    j = 2 * nh
    return torch.baddbmm(P[j + 1], h, P[j]), torch.baddbmm(P[j + 3], h, P[j + 2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, nargs="+", required=True)
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--targets", nargs="+", default=list(T5))
    ap.add_argument("--sets", nargs="+", default=["fit", "fit+sum", "fit+res", "fit+feat", "all"])
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    cols, SETS, D = load()
    dev, H, nh = torch.device(a.device), a.hidden, len(a.hidden)
    nets = [(lr, t, s, sd) for lr in LRS for t in a.targets for s in a.sets for sd in SEEDS]
    K = len(nets)
    tr, ho = D["train_disp"], D["hold_disp"]
    assert tr["ok"].all() and ho["ok"].all(), "failed fits in train/hold"
    ncol = tr["X"].shape[1]
    med, sc = scaler(tr["X"])
    nz = lambda X: np.clip((X - med) / sc, -CLIPW / 2, CLIPW / 2).astype(np.float32)
    Xt, Xh = (torch.tensor(nz(d["X"]), device=dev) for d in (tr, ho))
    ym, ys = np.zeros(5), np.ones(5)
    unm = ~tr["mirror"]
    for i, t in enumerate(T5):
        yu = tr["e"][unm if t == "z0" else slice(None), i]
        ym[i] = np.median(yu)
        ys[i] = 1.4826 * np.median(np.abs(yu - ym[i]))
    clipy = lambda Y: np.clip(Y, ym - CLIPW * ys, ym + CLIPW * ys)
    Yt = torch.tensor((clipy(tr["e"]) - ym) / ys, dtype=torch.float32, device=dev)
    Yh = torch.tensor((clipy(ho["e"]) - ym) / ys, dtype=torch.float32, device=dev)
    mask = torch.zeros(K, 1, ncol, device=dev)
    for k, (_, _, s, _) in enumerate(nets):
        mask[k, 0, SETS[s]] = 1.0
    tcol = torch.tensor([T5.index(t) for _, t, _, _ in nets], device=dev)
    is_z0 = (tcol == T5.index("z0"))[:, None]
    nrow = len(Xt)
    unmirrored = torch.tensor(np.flatnonzero(unm), device=dev)
    per = [init(10_000 * SEEDS.index(sd) + k, len(SETS[s]), ncol, H) for k, (_, _, s, sd) in enumerate(nets)]
    groups = [[torch.stack([per[k][i] for k in range(K) if nets[k][0] == lr]).to(dev).requires_grad_() for i in range(len(per[0]))] for lr in LRS]
    opt = torch.optim.AdamW([{"params": g, "lr": lr} for g, lr in zip(groups, LRS)], weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=list(LRS), total_steps=a.steps, pct_start=0.05, final_div_factor=1e3)
    params = lambda: [torch.cat([g[i] for g in groups]) for i in range(len(groups[0]))]

    def nll(P, xb, yb):
        mu, lv = forward(P, xb * mask, nh)
        lv = lv[..., 0].clamp(-12, 12)
        return 0.5 * (lv + (yb - mu[..., 0]) ** 2 * torch.exp(-lv)).mean(1)

    torch.manual_seed(0)
    best, best_state, curves = np.full(K, np.inf), [None] * K, []
    yh_k = Yh[:, tcol].T
    t0 = time.time()
    for step in range(a.steps):
        u = torch.rand(K, a.batch, device=dev)
        idx = torch.where(is_z0, unmirrored[(u * len(unmirrored)).long()], (u * nrow).long())
        opt.zero_grad()
        loss = nll(params(), Xt[idx], Yt[idx, tcol[:, None]])
        loss.sum().backward()
        opt.step()
        sched.step()
        if (step + 1) % a.eval_every == 0 or step + 1 == a.steps:
            with torch.no_grad():
                P = params()
                h = nll(P, Xh.expand(K, -1, -1), yh_k).cpu().numpy()
            curves.append(np.c_[np.full(K, step + 1), loss.detach().cpu().numpy(), h])
            for k in np.flatnonzero(h < best):
                best[k], best_state[k] = h[k], [p[k].detach().cpu().clone() for p in P]
            if (step + 1) % (a.eval_every * 5) == 0:
                print(f"  step {step+1} {(time.time()-t0)/60:.1f} min  mean hold nll {h.mean():.3f}", flush=True)
    name = "x".join(map(str, H)) + a.tag
    print(f"{name}: trained {K} nets in {(time.time() - t0) / 60:.1f} min", flush=True)
    (HERE / "runs").mkdir(exist_ok=True)
    out = dict(nets=json.dumps(nets), best=best, curves=np.stack(curves, 1), x_med=med, x_sc=sc, y_med=ym, y_sc=ys, hidden=np.array(H))
    Ps = [[p.numpy().astype(np.float64) for p in best_state[k]] for k in range(K)]
    for tag in ("hold_disp", "test_disp", "test_prompt"):
        x = nz(D[tag]["X"]).astype(np.float64)
        mus, sgs = [], []
        for k, (lr, t, s, sd) in enumerate(nets):
            c, ti = SETS[s], T5.index(t)
            h = x[:, c]
            for i in range(nh):
                w = Ps[k][2 * i][c] if i == 0 else Ps[k][2 * i]
                h = np.maximum(h @ w + Ps[k][2 * i + 1][0], 0)
            mu, lv = (h @ Ps[k][2 * nh + 2 * j] + Ps[k][2 * nh + 2 * j + 1][0] for j in range(2))
            mus.append(mu[:, 0] * ys[ti] + ym[ti])
            sgs.append(np.exp(0.5 * np.clip(lv[:, 0], -12, 12)) * ys[ti])
        out[f"mu_{tag}"], out[f"sg_{tag}"] = np.array(mus, np.float32), np.array(sgs, np.float32)
    for k, (lr, t, s, sd) in enumerate(nets):  # weights, first layer cut to the net columns
        c = SETS[s]
        for i in range(nh + 2):
            out[f"W{k}_{i}"] = Ps[k][2 * i][c] if i == 0 else Ps[k][2 * i]
            out[f"b{k}_{i}"] = Ps[k][2 * i + 1][0]
    np.savez_compressed(HERE / "runs" / f"{name}.npz", **out)


if __name__ == "__main__":
    main()
