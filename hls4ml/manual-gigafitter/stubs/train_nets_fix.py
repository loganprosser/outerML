"""train_nets_fix.py: train_nets.py with one guard in the Gauss-Newton solve (see nn1_skips.md).  Tracks whose normal matrix is not numerically positive definite (Cholesky fails) get a zero
step and a finite diagonal covariance instead of NaN.  Everything else (arguments, data, loss, schedule, skip rule, checkpoint rule) is train_nets.py.
  train_nets_fix.py --cfg 1 --target d0 --hidden 16 16 --seed 1 --lr 0.003 --out runs_nn1_fix/1_d0_16x16_lr0.003_s1
The guard only acts in this training script: evaluate_nets.py / gfs.py are untouched, the plain fit and the cache are not changed (no failure there)."""
import torch

import gfs
import train_nets

G = gfs.G
STATS = dict(guarded=0)


def solve_guard(N, b):
    d = 1 / torch.sqrt(torch.diagonal(N, dim1=1, dim2=2).clamp_min(1e-300))
    M = d[:, :, None] * N * d[:, None, :]
    with torch.no_grad():
        L0, info = torch.linalg.cholesky_ex(M)
        bad = (info > 0) | ~torch.isfinite(L0).all(-1).all(-1) | ~torch.isfinite(M).all(-1).all(-1)
    STATS["guarded"] += int(bad.sum())
    eye = torch.eye(N.shape[-1], dtype=N.dtype, device=N.device)
    L = torch.linalg.cholesky_ex(torch.where(bad[:, None, None], eye, M))[0]
    x = d * torch.cholesky_solve((d * b)[..., None], L)[..., 0]
    x = torch.where(bad[:, None], torch.zeros_like(x), x)
    C = d[:, :, None] * torch.cholesky_inverse(L) * d[:, None, :]
    return x, 0.5 * (C + C.transpose(1, 2))


G.solve = solve_guard

if __name__ == "__main__":
    import json, sys
    train_nets.main()
    out = sys.argv[sys.argv.index("--out") + 1]
    r = json.load(open(out + ".json"))
    r["guarded_solves"] = STATS["guarded"]
    json.dump(r, open(out + ".json", "w"))
    print("guarded solves (training + eval, all steps):", STATS["guarded"], flush=True)
