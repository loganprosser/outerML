"""manual-gigafitter: reco hits -> [NN1] -> fit 1 (FastFit's least squares: Kasa circle + equal-weight z line) -> [NN2] -> fit 2 (2 Gauss-Newton steps of the
hit-error-weighted helix from that seed: reco-study/lin.py 'odr 2 steps', deck Step 4) -> [NN3] -> parameter. No Kalman filter, no lookup table.
Both fits batched in torch (float64), so the nets train end to end through them on the final error of ONE target parameter: Gaussian NLL,
sigma = the plain fit's predicted sigma x a learned scale (NN3's second output, or a sigma-only head when there is no NN3; the scale never moves the estimate),
errors clipped at 15 predicted sigmas.
  NN1 per hit, shared weights, hit features only (F1): offset along the across-strip / along-strip axis (in stated sigmas) and log scale of both errors (all within +-3); feeds both fits
  NN2 per track, from fit 1 (params, sigmas of the weighted fit at the seed, residuals in the track frame, hit pattern): log scale of both errors of every hit, and an
      estimate (mean, width) added to fit 2 as one more 5-parameter measurement (cfg "2w": scales only)
  NN3 per track, from fit 2 (same inputs + correlations, chi2): correction of the target (in predicted sigmas) and a scale of the predicted sigma
All final layers start at 0, so every configuration starts as the plain fit.
  gf.py DATA_DIR --cfg 123 --target z0 --hidden 16 16 --seed 1 --out runs/x   [--steps 8000 --lr 3e-3 --batch 2048]   (--check: parity with lin.py, no training)"""
import argparse
import json
import math
import time

import numpy as np
import torch

PAR = ("d0", "z0", "phi", "pt", "eta")
NS, K_FF, N_GN = 6, 0.003 * 3.811, 2  # FastFit c = -kappa / K_FF
XCLIP, CLIPW = 10.0, 15.0
f64 = torch.float64


def wrap(a):
    return torch.remainder(a + math.pi, 2 * math.pi) - math.pi


def helix(p, s):
    """p [B,5] perigee (kappa, phi0, d, z0, tanl), s [B,NS] transverse arc length from the PCA -> points [B,NS,3], dP/dp [B,NS,3,5], dP/ds [B,NS,3]"""
    k, f, d, z0, tl = (p[:, i:i + 1] for i in range(5))
    u = k * s / 2
    ch = s * torch.sinc(u / math.pi)  # 2 sin(u) / k, smooth at k -> 0
    a = f + u
    ca, sa, cf, sf = torch.cos(a), torch.sin(a), torch.cos(f).expand_as(s), torch.sin(f).expand_as(s)
    dch = torch.where(u.abs() < 1e-3, -k * s ** 3 / 12, (s * torch.cos(u) - ch) / k)
    P = torch.stack([d * sf + ch * ca, -d * cf + ch * sa, z0 + tl * s], -1)
    z = torch.zeros_like(s)
    Jp = torch.stack([torch.stack([dch * ca - ch * sa * s / 2, d * cf - ch * sa, sf, z, z], -1),
                      torch.stack([dch * sa + ch * ca * s / 2, d * sf + ch * ca, -cf, z, z], -1),
                      torch.stack([z, z, z, torch.ones_like(s), s], -1)], -2)
    Js = torch.stack([torch.cos(f + 2 * u), torch.sin(f + 2 * u), tl.expand_as(s)], -1)
    return P, Jp, Js


def seed(h, mk):
    """lin.py seed(): Kasa circle, z = dz + tanl s on it (s from the PCA, signed along the hits), as a perigee helix (F3.to_perigee); + lin.py's start arc lengths
    (cumulative transverse chords from the PCA)"""
    x, y = h[..., 0], h[..., 1]
    A = torch.stack([x, y, torch.ones_like(x)], -1) * mk[..., None]
    abc = torch.linalg.solve_ex(A.transpose(1, 2) @ A, -(A.transpose(1, 2) @ ((x * x + y * y) * mk)[..., None]))[0][..., 0]
    xc, yc = -abc[:, 0] / 2, -abc[:, 1] / 2
    R = torch.sqrt(xc * xc + yc * yc - abc[:, 2])
    th = torch.atan2(y - yc[:, None], x - xc[:, None])
    last = th.gather(1, (mk.sum(1).long() - 1)[:, None])[:, 0]
    sig = torch.where(wrap(last - th[:, 0]) < 0, -1.0, 1.0).to(f64)
    s = sig[:, None] * R[:, None] * wrap(th - torch.atan2(-yc, -xc)[:, None]) * mk
    S = torch.stack([mk, s], -1)
    dz, tl = torch.linalg.solve_ex(S.transpose(1, 2) @ S, S.transpose(1, 2) @ (h[..., 2] * mk)[..., None])[0][..., 0].unbind(1)
    c = torch.stack([xc, yc], 1)
    p0 = c - R[:, None] * c / c.norm(dim=1, keepdim=True)
    t = torch.stack([p0[:, 1] - yc, xc - p0[:, 0]], 1) / R[:, None]
    mean = (h[..., :2] * mk[..., None]).sum(1) / mk.sum(1, keepdim=True)
    t = torch.where(((t * (mean - p0)).sum(1) > 0)[:, None], t, -t)
    f0 = torch.atan2(t[:, 1], t[:, 0])
    cp = c - p0
    k = torch.where(t[:, 0] * cp[:, 1] - t[:, 1] * cp[:, 0] > 0, 1.0, -1.0).to(f64) / R
    d = p0[:, 0] * torch.sin(f0) - p0[:, 1] * torch.cos(f0)
    p = torch.stack([k, f0, d, dz, tl], 1)
    pts = torch.cat([torch.stack([d * torch.sin(f0), -d * torch.cos(f0)], 1)[:, None], h[..., :2]], 1)
    return p, torch.cumsum((pts[:, 1:] - pts[:, :-1]).norm(dim=-1) * mk, 1)


def wmat(U, lam):
    """per hit weight matrix (C + EPS)^-1 = U diag(1 / lam) U^T"""
    return U @ (U.transpose(-1, -2) / lam[..., :, None])


def solve(N, b):
    """Jacobi-scaled Cholesky: N x = b, and N^-1"""
    d = 1 / torch.sqrt(torch.diagonal(N, dim1=1, dim2=2))
    L = torch.linalg.cholesky_ex(d[:, :, None] * N * d[:, None, :])[0]
    x = d * torch.cholesky_solve((d * b)[..., None], L)[..., 0]
    C = d[:, :, None] * torch.cholesky_inverse(L) * d[:, None, :]
    return x, 0.5 * (C + C.transpose(1, 2))


def normal(p, s, h, W, mk, est):
    """normal equations of the weighted helix at (p, s), arc lengths eliminated per hit (Schur complement) -> Np [B,5,5], bp, the per-hit pieces, chi2"""
    P, Jp, Js = helix(p, s)
    r = (h - P) * mk[..., None]
    WJp, WJs = W @ Jp, (W @ Js[..., None])[..., 0]
    Npp = (Jp.transpose(-1, -2) @ WJp * mk[..., None, None]).sum(1)
    Nps = (Jp.transpose(-1, -2) @ WJs[..., None])[..., 0] * mk[..., None]
    Nss = (Js * WJs).sum(-1) * mk + (1 - mk)
    bp = (WJp.transpose(-1, -2) @ r[..., None])[..., 0].sum(1)
    bs = (WJs * r).sum(-1)
    Np = Npp - (Nps[..., :, None] * Nps[..., None, :] / Nss[..., None, None]).sum(1)
    bp = bp - (Nps * (bs / Nss)[..., None]).sum(1)
    if est is not None:
        Np = Np + torch.diag_embed(1 / est[1])
        bp = bp + (est[0] - p) / est[1]
    chi = ((r[..., None, :] @ W @ r[..., None])[..., 0, 0]).sum(1)
    return Np, bp, Nps, Nss, bs, chi


def gn(p, s, h, W, mk, est):
    """one Gauss-Newton step on (p, s)"""
    Np, bp, Nps, Nss, bs, _ = normal(p, s, h, W, mk, est)
    dp = solve(Np, bp)[0]
    return p + dp, s + (bs - (Nps * dp[:, None, :]).sum(-1)) / Nss * mk


def errors(p, b):
    """perigee -> errors (estimate - truth) in report units: d0 um, z0 mm, phi mrad, pT % of pT, eta 1e-4 (FastFit conventions: c = -kappa/K_FF, d0 = -d)"""
    return torch.stack([1e4 * (-p[:, 2] - b["d0"]), 10 * (p[:, 3] - b["z0"]), 1e3 * wrap(p[:, 1] + b["rot"] - b["phi_t"]),
                        100 * ((b["c_t"] * K_FF / p[:, 0]).abs() - 1), 1e4 * (torch.asinh(p[:, 4]) - b["eta_t"])], 1)


def sigmas(p, C):
    sd = torch.sqrt(torch.diagonal(C, dim1=1, dim2=2).clamp_min(1e-300))
    return torch.stack([1e4 * sd[:, 2], 10 * sd[:, 3], 1e3 * sd[:, 1], 100 * sd[:, 0] / p[:, 0].abs(), 1e4 * sd[:, 4] / torch.sqrt(1 + p[:, 4] ** 2)], 1)


def frame_res(p, s, h, mk):
    """hit - helix point in the plane normal to the track: transverse (r-phi) and the other normal [um] -> [B, 2 NS]"""
    P, _, Js = helix(p, s)
    n1 = torch.stack([-Js[..., 1], Js[..., 0], torch.zeros_like(Js[..., 0])], -1)
    t = Js / Js.norm(dim=-1, keepdim=True)
    n2 = torch.linalg.cross(t, n1, dim=-1)
    r = h - P
    return (1e4 * torch.stack([(r * n1).sum(-1), (r * n2).sum(-1)], -1) * mk[..., None]).reshape(len(p), -1)


def track_feats(b, p, C, res, chi=None):
    """fit products -> NN2 / NN3 inputs: params (FastFit conventions, phi relative to the first hit), log sigmas, [correlations, log chi2/ndf], residuals, hit pattern"""
    q = torch.stack([-p[:, 0] / K_FF, torch.asinh(p[:, 4]), wrap(p[:, 1] - b["phi1"]), -p[:, 2], p[:, 3]], 1)
    sd = torch.sqrt(torch.diagonal(C, dim1=1, dim2=2).clamp_min(1e-300))
    out = [q, torch.log(sd), res, b["stat"]]
    if chi is not None:
        iu = torch.triu_indices(5, 5, 1)
        nd = (2 * b["mk"].sum(1) - 5).clamp_min(1)
        out += [(C / (sd[:, :, None] * sd[:, None, :]))[:, iu[0], iu[1]], torch.log((chi / nd).clamp_min(1e-6))[:, None]]
    return torch.cat(out, 1)


class MLP(torch.nn.Module):
    def __init__(self, n_in, hidden, n_out):
        super().__init__()
        self.n_in = n_in
        dims = [n_in, *hidden]
        layers = []
        for a, c in zip(dims, dims[1:]):
            layers += [torch.nn.Linear(a, c), torch.nn.ReLU()]
        self.body = torch.nn.Sequential(*layers)
        self.head = torch.nn.Linear(dims[-1], n_out)
        torch.nn.init.zeros_(self.head.weight)
        torch.nn.init.zeros_(self.head.bias)

    def forward(self, x):
        return self.head(self.body(x))


def mults(n_in, hidden, n_out):
    dims = [n_in, *hidden, n_out]
    return sum(a * c for a, c in zip(dims, dims[1:]))


class Scaler:
    """robust affine (median, 1.4826 MAD) + clip, fixed from the training sample"""

    def __init__(self, X, w=None):
        X = X[w > 0] if w is not None else X
        self.med = X.median(0).values
        mad = 1.4826 * (X - self.med).abs().median(0).values
        sd = X.std(0)
        self.s = torch.where(mad > 1e-12, mad, torch.where(sd > 0, sd, torch.ones_like(sd)))

    def __call__(self, X):
        return ((X - self.med) / self.s).clamp(-XCLIP, XCLIP).float()


def plain(b):
    """the fit without nets -> p, C, chi, s (for the scalers, the cache and the parity check)"""
    p, s = seed(b["h"], b["mk"])
    W = wmat(b["U"], b["lam"])
    for _ in range(N_GN):
        p, s = gn(p, s, b["h"], W, b["mk"], None)
    Np, _, _, _, _, chi = normal(p, s, b["h"], W, b["mk"], None)
    return p, solve(Np, torch.zeros_like(p))[1], chi, s


class Pipe(torch.nn.Module):
    def __init__(self, cfg, hidden, target, sc):
        super().__init__()
        self.cfg, self.t, self.sc = cfg, PAR.index(target), sc
        if "1" in cfg:
            self.nn1 = MLP(sc["f1"].med.numel(), hidden, 4)
        if "2" in cfg:
            self.nn2 = MLP(sc["t1"].med.numel(), hidden, 2 * NS + 10)
        if "3" in cfg:
            self.nn3 = MLP(sc["t2"].med.numel(), hidden, 2)  # correction (in predicted sigmas), log scale of the predicted sigma
        elif cfg:
            self.sh = MLP(sc["t2"].med.numel(), hidden, 1)  # sigma head for the loss only (never changes the estimate)

    def forward(self, b, extra=False):
        t, ex = self.t, {}
        if "t2c" in b:  # no NN1 / NN2: the plain fit cached by cache()
            e, sig = b["e_base"], b["s_ref"]
            if "3" in self.cfg:
                o3 = self.nn3(self.sc["t2"](b["t2c"])).double()
                e, sig = e + sig * o3[:, 0], sig * torch.exp(o3[:, 1].clamp(-5, 5))
                ex["nn3"] = b["s_ref"] * o3[:, 0]
            return e, sig, ex
        B = len(b["h"])
        h, lam, U, mk = b["h"], b["lam"], b["U"], b["mk"]
        z = torch.zeros(B, NS, 1, dtype=f64, device=h.device)
        if "1" in self.cfg:  # per hit
            o = self.nn1(self.sc["f1"](b["f1"].reshape(B * NS, -1))).double().reshape(B, NS, 4).clamp(-3, 3)
            sd = torch.sqrt(lam)
            h = h + (U[..., :, 1] * (o[..., :1] * sd[..., 1:2]) + U[..., :, 2] * (o[..., 1:2] * sd[..., 2:3])) * mk[..., None]
            lam = lam * torch.exp(2 * torch.cat([z, o[..., 2:]], -1))
            if extra:
                ex["nn1"] = torch.stack([1e4 * o[..., 0] * sd[..., 1], 1e4 * o[..., 1] * sd[..., 2], o[..., 2], o[..., 3]], -1)
        p, s = seed(h, mk)
        W, est = wmat(U, lam), None
        if "2" in self.cfg:
            C1 = solve(normal(p, s, h, W, mk, None)[0], torch.zeros_like(p))[1]
            o = self.nn2(self.sc["t1"](track_feats(b, p, C1, frame_res(p, s, h, mk)))).double()
            g = o[:, :2 * NS].reshape(B, NS, 2).clamp(-3, 3)
            lam = lam * torch.exp(2 * torch.cat([z, g], -1))
            W = wmat(U, lam)
            if "w" not in self.cfg:
                s1 = torch.sqrt(torch.diagonal(C1, dim1=1, dim2=2))
                est = (p + s1 * o[:, 2 * NS:2 * NS + 5], (s1 * torch.exp(4 - o[:, 2 * NS + 5:].clamp(-6, 12))) ** 2)
            if extra:
                ex["nn2_scale"] = g
        for _ in range(N_GN):
            p, s = gn(p, s, h, W, mk, est)
        Np, _, _, _, _, chi = normal(p, s, h, W, mk, est)
        C2 = solve(Np, torch.zeros_like(p))[1]
        if extra and est is not None:
            ex["nn2_weight"] = torch.diagonal(C2, dim1=1, dim2=2) / est[1]  # weight of the NN2 estimate per parameter (0 = ignored, 1 = replaces the fit)
        e, sig = errors(p, b)[:, t], b["s_ref"]  # loss sigma = the plain fit's predicted sigma x (NN3 or sigma-head) scale
        f2 = self.sc["t2"](track_feats(b, p, C2, frame_res(p, s, h, mk), chi))
        if "3" in self.cfg:
            o3 = self.nn3(f2).double()
            e, sig = e + b["s_ref"] * o3[:, 0], sig * torch.exp(o3[:, 1].clamp(-5, 5))
            if extra:
                ex["nn3"] = b["s_ref"] * o3[:, 0]
        else:
            sig = sig * torch.exp(self.sh(f2)[:, 0].double().clamp(-5, 5))
        return e, sig, ex


def load(path, dev):
    """data/NAME.npz -> batch dict on dev (float64) + meta"""
    D = np.load(path)
    b = {k: torch.tensor(D[k], dtype=f64, device=dev) for k in ("h", "mk", "U", "lam", "radl", "d0", "z0", "c_t", "eta_t", "phi_t", "rot")}
    meta = {k: D[k] for k in ("pt", "eta", "mirror") + (("p_seed", "p_ref", "ff_ref") if "p_ref" in D.files else ())}
    return b, meta


def prep(b):
    """static per-hit (f1) and per-track (stat) features of a batch"""
    h, U, lam, mk = b["h"], b["U"], b["lam"], b["mk"]
    phi = torch.atan2(h[..., 1], h[..., 0])
    Bv = torch.stack([torch.stack([torch.cos(phi), torch.sin(phi), 0 * phi], -1), torch.stack([-torch.sin(phi), torch.cos(phi), 0 * phi], -1),
                      torch.stack([0 * phi, 0 * phi, torch.ones_like(phi)], -1)], -2)
    loc = (Bv @ U).reshape(*mk.shape, 9)  # (r, phi, z) components of the normal, across-strip and along-strip axes
    r, zz = torch.hypot(h[..., 0], h[..., 1]), h[..., 2]
    barrel = (zz.abs() < 120).double()
    ls = torch.log10(1e4 * torch.sqrt(lam[..., 1:]))
    b["f1"] = torch.cat([r[..., None], zz[..., None], barrel[..., None], ls, loc, b["radl"][..., None]], -1) * mk[..., None]
    b["stat"] = torch.cat([mk, r * mk, zz * mk, barrel * mk, ls[..., 0] * mk, ls[..., 1] * mk, mk.sum(1, keepdim=True)], 1)
    b["phi1"] = phi[:, 0]
    return b


def sub(b, ix):
    return prep({k: v[ix] for k, v in b.items() if k not in ("f1", "stat", "phi1")})


def chunks(b, n, fn, size=8192):
    return [fn(sub(b, slice(i, min(i + size, n)))) for i in range(0, n, size)]


def cache(b, t, keep_feats):
    """plain fit for every track -> b["e_base"] (target error), b["s_ref"] (its predicted sigma), b["t2c"] (NN3 inputs, if keep_feats),
    b["ok"]: the plain fit is usable (fit-only criteria; 0.27 % of tracks fail, a FastFit seed with R < 1 m, i.e. pT < 1.1 GeV, or the fit at |d| > 3 cm, |z0| > 50 cm).
    Failed tracks are left out of training and of the losses; they stay in every 1 sigma."""
    def one(c):
        p, C, chi, s = plain(c)
        f = track_feats(c, p, C, frame_res(p, s, c["h"], c["mk"]), chi) if keep_feats else p[:, :0]
        good = (seed(c["h"], c["mk"])[0][:, 0].abs() < 0.01) & (p[:, 2].abs() < 3) & (p[:, 3].abs() < 50)
        return errors(p, c)[:, t], sigmas(p, C)[:, t], f, good
    with torch.no_grad():
        out = chunks(b, len(b["h"]), one)
    b["e_base"], b["s_ref"], f, good = (torch.cat([o[i] for o in out]) for i in range(4))
    if keep_feats:
        b["t2c"] = f.float()
    b["ok"] = good & torch.isfinite(b["e_base"]) & torch.isfinite(b["s_ref"]) & (b["s_ref"] > 0)


def s68(e):
    e = e[np.isfinite(e)]
    if len(e) < 20:
        return float("nan")
    p = np.percentile(e, [15.87, 84.13])
    return float((p[1] - p[0]) / 2)


def check(b, meta):
    """torch seed / fit against lin.py's numpy ones; FastFit conventions against fit3d.params; analytic helix Jacobian against autograd"""
    n = min(len(b["h"]), 4000)
    c = sub(b, slice(0, n))
    ps, _ = seed(c["h"], c["mk"])
    p, C, _, _ = plain(c)
    sd = torch.sqrt(torch.diagonal(C, dim1=1, dim2=2))
    pr, ok = torch.tensor(meta["p_ref"][:n], device=p.device), torch.tensor(np.isfinite(meta["p_ref"][:n]).all(1), device=p.device)
    sdiff = ((ps - torch.tensor(meta["p_seed"][:n], device=p.device)).abs() / sd)
    fdiff = ((p - pr).abs() / sd)[ok]
    ff = torch.tensor(meta["ff_ref"][:n], device=p.device)[ok]
    q = pr[ok]
    conv = torch.stack([-q[:, 0] / K_FF - ff[:, 0], torch.asinh(q[:, 4]) - ff[:, 1], wrap(q[:, 1] - ff[:, 2]), -q[:, 2] - ff[:, 3], q[:, 3] - ff[:, 4]], 1).abs().max(0).values
    pp, ss = p[:3].clone(), c["h"][:3].norm(dim=-1)
    Ja = torch.autograd.functional.jacobian(lambda x: helix(x, ss)[0], pp)  # [3,NS,3,3,5]
    Ja = torch.stack([Ja[i, :, :, i] for i in range(3)])
    jdiff = float(((helix(pp, ss)[1] - Ja).abs().amax((0, 1, 2)) / Ja.abs().amax((0, 1, 2)).clamp_min(1e-30)).max())
    return dict(seed_vs_lin_max_sigma=float(sdiff.max()), fit_vs_lin_median_sigma=float(fdiff.median()), fit_vs_lin_p99_sigma=float(torch.quantile(fdiff.max(1).values, 0.99)),
                fit_vs_lin_max_sigma=float(fdiff.max()), ff_conv_maxdiff=[float(x) for x in conv], jac_rel_maxdiff=jdiff, lin_failed=int((~ok).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--cfg", default="")
    ap.add_argument("--target", required=True)
    ap.add_argument("--hidden", type=int, nargs="+", default=[16, 16])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    a.hidden = [h for h in a.hidden if h > 0]  # --hidden 0: no hidden layer (linear net)
    torch.manual_seed(a.seed)
    dev = torch.device(a.device)
    t = PAR.index(a.target)
    tr, mtr = load(f"{a.data}/train_disp.npz", dev)
    ho, mho = load(f"{a.data}/hold_disp.npz", dev)
    te, mte = load(f"{a.data}/{'test_prompt' if a.target == 'z0' else 'test_disp'}.npz", dev)
    chk = check(te, mte)
    print("check", chk, flush=True)
    if a.check:
        with torch.no_grad():
            p, C, _, _ = plain(te)
            e = errors(p, te).cpu().numpy()
        print("plain fit, test 1 sigma (all):", {k: round(s68(e[:, i]), 4) for i, k in enumerate(PAR)}, flush=True)
        return
    keep = "1" not in a.cfg and "2" not in a.cfg
    for bb in (tr, ho, te):
        cache(bb, t, keep)
    itr = torch.nonzero(tr["ok"] & (torch.tensor(~mtr["mirror"], device=dev) if a.target == "z0" else True))[:, 0]  # z0: un-mirrored copies only (as fpga-config)
    with torch.no_grad():  # input scalers from the plain chain on 20k training tracks
        bs = sub(tr, itr[torch.randperm(len(itr), device=dev)[:20000]])
        p1, s1 = seed(bs["h"], bs["mk"])
        W = wmat(bs["U"], bs["lam"])
        C1 = solve(normal(p1, s1, bs["h"], W, bs["mk"], None)[0], torch.zeros_like(p1))[1]
        p, C, chi, s = plain(bs)
        sc = dict(f1=Scaler(bs["f1"].reshape(-1, bs["f1"].shape[-1]), bs["mk"].reshape(-1)), t1=Scaler(track_feats(bs, p1, C1, frame_res(p1, s1, bs["h"], bs["mk"]))),
                  t2=Scaler(track_feats(bs, p, C, frame_res(p, s, bs["h"], bs["mk"]), chi)))
        del bs
    torch.save({k: (v.med, v.s) for k, v in sc.items()}, a.out + ".sc.pt")  # input scalers, to rebuild the net (explain.py)
    net = Pipe(a.cfg, a.hidden, a.target, sc).to(dev)
    nm = {k: mults(m.n_in, a.hidden, m.head.out_features) for k, m in (("nn1", getattr(net, "nn1", None)), ("nn2", getattr(net, "nn2", None)), ("nn3", getattr(net, "nn3", None))) if m is not None}

    def lossf(e, sig, s):
        return (torch.log(sig / s) + 0.5 * (e.clamp(-CLIPW * s, CLIPW * s) / sig) ** 2).mean()  # Gaussian NLL, errors clipped at CLIPW predicted sigmas

    def evalset(bb):
        o = chunks(bb, len(bb["h"]), lambda c: net(c)[:2])
        return torch.cat([x[0] for x in o]).detach(), torch.cat([x[1] for x in o]).detach()

    def okloss(bb, e, sg):
        m = bb["ok"] & torch.isfinite(e) & torch.isfinite(sg)
        return float(lossf(e[m], sg[m], bb["s_ref"][m])), int((~m).sum())

    res = dict(cfg=a.cfg, target=a.target, hidden=a.hidden, seed=a.seed, lr=a.lr, steps=a.steps, mults=nm, check=chk, curve=[],
               nhits=float(tr["mk"].sum(1).mean()), n_train=len(itr), skipped=0)
    t0 = time.time()
    if a.cfg:
        opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-5)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps)
        g = torch.Generator(device=dev).manual_seed(a.seed)
        best, best_state = math.inf, None
        for step in range(1, a.steps + 1):
            bb = sub(tr, itr[torch.randint(len(itr), (a.batch,), device=dev, generator=g)])
            loss = lossf(*net(bb)[:2], bb["s_ref"])
            opt.zero_grad()
            if torch.isfinite(loss):
                loss.backward()
            if not torch.isfinite(loss) or not torch.isfinite(torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)):
                res["skipped"] += 1  # a fit that failed inside the batch: no update
                opt.zero_grad()
            else:
                opt.step()
            sch.step()
            if step % a.eval_every == 0 or step == a.steps:
                with torch.no_grad():
                    eh, sh = evalset(ho)
                    lh, _ = okloss(ho, eh, sh)
                res["curve"].append((step, float(loss.detach()), lh, s68(eh.cpu().numpy())))
                if lh < best:
                    best, best_state = lh, {k: v.clone() for k, v in net.state_dict().items()}
                print(step, f"train {float(loss.detach()):.4f} hold {lh:.4f} hold s68 {res['curve'][-1][3]:.4g}  {time.time() - t0:.0f}s", flush=True)
        net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        out = {}
        for name, bb in (("train", sub(tr, itr[:200000])), ("hold", ho), ("test", te)):
            e, sg = evalset(bb)
            res[f"{name}_loss"], res[f"{name}_bad"] = okloss(bb, e, sg)
            if name != "train":
                out[f"{name}_e"], out[f"{name}_sig"] = e.cpu().numpy(), sg.float().cpu().numpy()
                res[f"{name}_s68"] = s68(out[f"{name}_e"])
            if name == "test":
                ex = chunks(bb, len(bb["h"]), lambda c: net(c, extra=True)[2])
                for k in ex[0]:
                    out[f"test_{k}"] = torch.cat([q[k] for q in ex]).float().cpu().numpy()
    res["time_s"] = time.time() - t0
    np.savez_compressed(a.out + ".npz", **out)
    torch.save(net.state_dict(), a.out + ".pt")
    json.dump(res, open(a.out + ".json", "w"))
    print(json.dumps({k: v for k, v in res.items() if k != "curve"}), flush=True)


if __name__ == "__main__":
    main()
