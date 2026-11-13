"""reco-nn step 1: refit (cls+fpga class errors, R2 chosen, exactly hmfit.one) and keep per-hit fit quantities for the nets.
usage (via run.sh from reco-hitmodel env): fitfeat.py <split> <N or all> [procs]   split: test_disp test_prompt hold_disp train_disp
Writes reco-nn/feat/<split>.npz: out [N,18] (params 5, offsets from FastFit 5, predicted sigma 5, chi2, ndf, dropped idx),
hit [N,12,7] per (sensor*6+slot): have, whitened residual n0 (module normal), n1 (pitch axis), n2 (strip axis), residual along the pitch axis [um],
dropped flag, chosen candidate index (-1 none); rows (dataset rows), kept (track index into hitfeat_tracks)."""
import os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import hmfit as HF
import fitlib as FL
import fits as FT
import run_fits as RF
import models

HERE = Path(__file__).resolve().parent
VAR = ("W2 chosen", "R2 chosen", "R2 chosen + beam")


def resid(H, C, q):
    A, _ = FT.whiteners(C)
    r = H - FT.traj(q[:5], q[5:], np.zeros((0, 2)))
    ex, _ = HF.mid_axis(C)
    return np.einsum("nij,nj->ni", A, r), 1e4 * np.einsum("ni,ni->n", r, ex)


def one(job):
    P, Cv, S, M_, _, low, ff = RF.prepare(job[:7])
    out = np.full(18, np.nan)
    hit = np.zeros((12, 7)); hit[:, 6] = -1
    chosen = FL.choose(P, Cv)
    H, C = FL.ordered(P, Cv, chosen)
    Hu = np.array([p[c] for p, c in zip(P, chosen)])
    perm = np.argsort(np.linalg.norm(Hu, axis=1))  # ordered j -> entry perm[j]
    cand = job[0]
    ent = [(s, k) for s in range(2) for k in range(6) if not np.isnan(cand[s, k, 0, 0])]
    try:
        w = FL.wfit(H, C)
        r = FL.robust(H, C, out=w)
        out[:] = np.r_[r[0], FT.offsets(r[0], ff), r[3], r[1], r[2], r[4]]
        n = len(H)
        qa = FL._w(H, C)[0].x
        wn, rx = resid(H, C, qa)
        if r[4] >= 0:
            keep = np.arange(n) != r[4]
            qk = FL._w(H[keep], C[keep])[0].x
            wk, rxk = resid(H[keep], C[keep], qk)
            wn[keep], rx[keep] = wk, rxk
        for j in range(n):
            s, k = ent[perm[j]]
            hit[s * 6 + k] = [1, *wn[j], rx[j], float(j == r[4]), chosen[perm[j]]]
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        pass
    return out, hit


def main(split, N, procs):
    H, F = HF.load_all()
    Hm, _ = models.apply("cls+fpga", H, F)
    if N != "all":
        HF.TRAIN_N = int(N)
    jobs, rows, k = HF.jobs_for(split, Hm)
    if N != "all" and split != "train_disp":
        jobs, rows, k = jobs[:int(N)], rows[:int(N)], k[:int(N)]
    t0 = time.time()
    with Pool(procs) as pool:
        res = pool.map(one, jobs, chunksize=16)
    out, hit = np.array([r[0] for r in res]), np.array([r[1] for r in res])
    tag = split if N == "all" or split == "train_disp" else f"{split}_{N}"
    np.savez_compressed(HERE / "feat" / f"{tag}.npz", out=out, hit=hit, rows=rows, kept=k)
    print(f"{tag}: {len(out):,} tracks, {time.time()-t0:.0f} s, failed {np.isnan(out[:,0]).sum()}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 16)
