"""Class-dependent hit-error models and the refits.  A model maps every candidate cluster to (precise-axis sigma [um], bias [um]); the stated 3x3 error
matrix is kept except along the module's local x axis (the strip-pitch axis), where the variance is replaced:  C' = C + (s'^2 - e_x^T C e_x) e_x e_x^T.
Everything from reco-improve (fitlib, run_fits) is imported, nothing there is edited.

Run on lnx4555 from claude_autorun/outerML (see run.sh):  hmfit.py <model> <split> [procs]   split: hold_disp | test_disp | test_prompt | train_sub | tt
Writes fits_hm/<model>_<split>.npz  (out [N,V,18], V = W2 chosen, R2 chosen, R2 chosen + beam; same columns as reco-improve/fits_*.npz)."""
import os, sys, json
from multiprocessing import Pool
from pathlib import Path
import numpy as np

os.environ.setdefault("FC_DATA", "data_reco")
HERE = Path(__file__).resolve().parent
import fitlib as FL
import fits as FT
import run_fits as RF
import hmlib as M

hs = FT.hs
VARIANTS = ("W2 chosen", "R2 chosen", "R2 chosen + beam")
G = M.load_geo()
ROT = np.stack([G[c] for c in M.COLS[5:14]], -1).reshape(-1, 3, 3)


def class_id(F, lowonly=False, bendexact=None):
    """FPGA-available class: module kind (2S, PS-p, PS-s) x barrel flat / barrel tilted / endcap x parity of the cluster width (0 even, 1 odd;
    lowonly: 2 = unknown for the upper sensor, whose parity needs the stub bend)"""
    ok = F["row"] >= 0
    r = np.where(ok, F["row"], 0)
    tilt = (np.abs(G["rzz"][r]) > 0.01) & (F["sub"] == 5)
    geom = np.where(F["sub"] == 4, 2, tilt.astype(int))
    par = np.where(np.arange(2)[None, :, None, None] == 1, 2, F["odd"]) if lowonly else F["odd"]
    if bendexact is not None:  # FPGA view: upper parity only where the stub's degraded bend is exact (bend_exact.py)
        par = np.where((np.arange(2)[None, :, None, None] == 1) & ~bendexact[:, None, :, None], 2, F["odd"])
    return np.where(ok, (F["mtype"] * 3 + geom) * 3 + par, -1)


def stated_sx(cov, row):
    """sqrt(e_x^T C e_x) in cm for every candidate (cov [..,6] xx xy yy zz yz zx)"""
    ex = ROT[row][..., 0, :]
    C = np.zeros(cov.shape[:-1] + (3, 3))
    for k, (i, j) in enumerate(((0, 0), (0, 1), (1, 1), (2, 2), (1, 2), (0, 2))):
        C[..., i, j] = cov[..., k]
        C[..., j, i] = cov[..., k]
    return np.sqrt(np.einsum("...i,...ij,...j->...", ex, C, ex)), ex


def reshape_cov(cov, row, s_new):
    """cov [..,6] with the variance along local x replaced by s_new^2 (cm); NaN where there is no candidate"""
    s0, ex = stated_sx(np.nan_to_num(cov), np.where(row >= 0, row, 0))
    d = (s_new ** 2 - s0 ** 2)[..., None] * np.stack([ex[..., 0] ** 2, ex[..., 0] * ex[..., 1], ex[..., 1] ** 2, ex[..., 2] ** 2,
                                                         ex[..., 1] * ex[..., 2], ex[..., 0] * ex[..., 2]], -1)
    out = cov + d
    return np.where(row[..., None] >= 0, out, cov)


def load_all():
    H = dict(np.load(RF.HERE / "hits_mu.npz"))
    keep = (~np.isnan(H["cand"][:, 0, :, 0, 0])).sum(1) >= 3
    H = {k: v[keep] for k, v in H.items() if k in ("cand", "cov", "sim", "merged", "radl", "ncand")}
    F = dict(np.load(HERE / "hmfeat.npz"))
    if (HERE / "bendflag.npz").exists():
        F["bendexact"] = np.load(HERE / "bendflag.npz")["exact"]
    return H, F


def jobs_for(name, H):
    """as run_fits.mu_jobs but for the hold set too and with the hits H (possibly modified): -> (jobs, rows)"""
    I = np.load(HERE / "idx.npz")
    J = FT.D.jobs()
    idx = dict(test_prompt=I["test"], test_disp=I["test"], hold_disp=I["hold"], train_disp=np.tile(I["fit"], hs.K))
    i = idx[name]
    rows, T, d, m, _, _ = J[name]
    sel = np.arange(len(i))
    if name == "train_disp":
        sel = np.sort(np.random.default_rng(0).choice(len(i), TRAIN_N, replace=False))
    k = i[sel]
    mine = H["cand"][k, 0, :, 0]
    ok = ~np.isnan(mine[..., 0])
    assert np.array_equal(ok, rows[sel][:, [g["mask"] for g in hs.GROUPS]] > 0.5), name
    return [(H["cand"][j], H["cov"][j], H["sim"][j], H["merged"][j], T[a], d[a], m[a], H["cls"][j]) for j, a in zip(k, sel)], sel, k


TRAIN_N = 48_000


MIX = None  # (f, s1, s2) per class id in cm, set by main() before the pool forks


def mid_axis(C):
    """unit vector of the middle eigenvalue of each 3x3 error matrix: the strip-pitch axis (the module normal has ~0 variance, the strip axis the largest)"""
    lam, U = np.linalg.eigh(C + FT.EPS * np.eye(3))
    return U[:, :, 1], lam[:, 1] - FT.EPS


def mixfit(H, C, cls, bs=None, iters=3):
    """IRLS for a two-Gaussian error mixture along the pitch axis of every hit: weights from the posterior of the core component given the
    residual of the current fit; returns wfit's tuple of the last fit"""
    ex, s2 = mid_axis(C)
    f, s1c, s2c = (MIX[i][cls] for i in range(3))
    out = FL.wfit(H, C, bs)
    for _ in range(iters):
        w = FL._w(H, C, bs)[0]
        pts = FT.traj(w.x[:5], w.x[5:], np.zeros((0, 2)))
        r = np.einsum("ni,ni->n", H - pts, ex)
        g = lambda s: np.exp(-0.5 * (r / s) ** 2) / s
        pc = f * g(s1c) / np.maximum(f * g(s1c) + (1 - f) * g(s2c), 1e-300)
        se2 = 1 / (pc / s1c ** 2 + (1 - pc) / s2c ** 2)
        C2 = C + (se2 - s2)[:, None, None] * ex[:, :, None] * ex[:, None, :]
        out = FL.wfit(H, C2, bs)
    return out


NLLT = None  # (g [ncls, ngrid], step um, half-range um): signed sqrt(2 (NLL - NLL_min)) of the class residual density, set by main()


def gtab(cid, rx_um):
    g, step, L = NLLT
    t = (np.clip(rx_um, -L, L) + L) / step
    i0 = np.minimum(t.astype(int), g.shape[1] - 2)
    f = t - i0
    v = g[cid, i0] * (1 - f) + g[cid, i0 + 1] * f
    over = np.abs(rx_um) - L  # beyond the table: grow quadratically
    return v + np.sign(rx_um) * np.maximum(over, 0) / 100.0 * 3.0


def nllfit(H, C, cid, bs=None):
    """maximum likelihood with the measured class densities along the pitch axis (box-like for 1-strip endcap clusters, narrow core + tail for
    2-strip ones), Gaussian along the other two axes; least squares on signed sqrt(2 NLL) residuals from the weighted-LS solution.
    -> wfit's tuple"""
    w, S, A = FL._w(H, C, bs)
    n = len(H)
    lam, U = np.linalg.eigh(C + FT.EPS * np.eye(3))
    ux = U[:, :, 1]

    def res(q):
        r = H - FT.traj(q[:5], q[5:], np.zeros((0, 2)))
        comp = np.einsum("nij,nj->ni", A, r)
        comp[:, 1] = gtab(cid, 1e4 * np.einsum("ni,ni->n", r, ux))
        out = comp.ravel()
        return out if bs is None else np.r_[out, q[2] / bs]

    f = __import__("scipy.optimize").optimize.least_squares(res, w.x, method="lm", x_scale=S, xtol=1e-12, ftol=1e-12)
    JS = f.jac * S
    cov = (S[:, None] * np.linalg.pinv(JS.T @ JS) * S[None, :])[:5, :5]
    return FL.params(H, f.x[:5]), 2 * f.cost, max(2 * n - 5 + (bs is not None), 1), FL.sigma(H, f.x[:5], cov)


def one(job):
    P, Cv, S, M_, _, low, ff = RF.prepare(job[:7])
    if len(job) > 8:  # diagnosis models: FastFit (the dataset's reference for the offsets) from the original clusters
        ff = RF.prepare(job[8])[6]
    out = np.full((len(VARIANTS), 18), np.nan)
    chosen = FL.choose(P, Cv)
    H, C = FL.ordered(P, Cv, chosen)
    cand, cls = job[0], job[7]
    ent = [(s, k) for s in range(2) for k in range(6) if not np.isnan(cand[s, k, 0, 0])]
    cid = np.array([cls[s, k][c] for (s, k), c in zip(ent, chosen)])
    cid = cid[np.argsort(np.linalg.norm(np.array([p[c] for p, c in zip(P, chosen)]), axis=1))]  # same order as FL.ordered
    put = lambda v, p, rest: out.__setitem__((VARIANTS.index(v), slice(None)), np.r_[p, FT.offsets(p, ff), rest])
    try:
        w = FL.wfit(H, C)
        put("W2 chosen", w[0], np.r_[w[3], w[1], w[2], -1])
        r = FL.robust(H, C, out=w)
        keep = np.arange(len(H)) != r[4]
        if NLLT is not None:
            r = nllfit(H[keep], C[keep], cid[keep]) + (r[4],)
            put("R2 chosen", r[0], np.r_[r[3], r[1], r[2], r[4]])
            b = nllfit(H[keep], C[keep], cid[keep], FL.BS)
        elif MIX is not None:
            r = mixfit(H[keep], C[keep], cid[keep]) + (r[4],)
            put("R2 chosen", r[0], np.r_[r[3], r[1], r[2], r[4]])
            b = mixfit(H[keep], C[keep], cid[keep], FL.BS)
        else:
            put("R2 chosen", r[0], np.r_[r[3], r[1], r[2], r[4]])
            b = FL.wfit(H[keep], C[keep], FL.BS)
        put("R2 chosen + beam", b[0], np.r_[b[3], b[1], b[2], b[1] - r[1]])
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        pass
    return out


def run(jobs, path, procs):
    with Pool(procs) as pool:
        out = np.array(pool.map(one, jobs, chunksize=16))
    return out


def main(model_name, split, procs):
    import models
    H, F = load_all()
    global MIX, NLLT
    cut = next((float(o[3:]) for o in model_name.split("+") if o.startswith("cut")), 1.0)
    FL.CUT = FL.CUT * cut  # the robust fit's chi2 drop, scaled (the class errors change the chi2 scale)
    Hm, MIX = models.apply(model_name, H, F)
    if isinstance(MIX, dict):
        NLLT, MIX = MIX["nll"], None
    jobs, rows, k = jobs_for(split, Hm)
    if model_name == "simhits":
        j0, _, _ = jobs_for(split, models.apply("stated", H, F)[0])
        jobs = [a + (b[:7],) for a, b in zip(jobs, j0)]
    import time
    t0 = time.time()
    out = run(jobs, None, procs)
    (HERE / "fits_hm").mkdir(exist_ok=True)
    np.savez_compressed(HERE / "fits_hm" / f"{model_name}_{split}.npz", out=out, variants=VARIANTS, rows=rows, kept=k)
    print(f"{model_name} {split}: {len(out):,} tracks, {time.time() - t0:.0f} s, failed " + ", ".join(f"{v} {np.isnan(out[:, i, 0]).sum()}" for i, v in enumerate(VARIANTS)), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 16)
