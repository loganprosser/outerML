"""manual-gigafitter: hits -> [NN1] -> fit 1 (weighted least squares, no scattering) -> [NN2] -> fit 2 (improved KF: scattering, pre-kink, beam) -> [NN3] -> parameter.
Both fits run the improved KF's linear algebra (feat.kf_oi) at the frozen reference helix of dump.py, batched in torch (float64), so the nets train end to end through them
on the final error of ONE target parameter: Gaussian NLL, sigma = improved KF's predicted sigma x a learned scale (NN3's second output, or a sigma-only head
when there is no NN3; the scale never moves the estimate), errors clipped at 15 improved-KF sigmas
(--loss huber: pseudo-Huber of error / improved-KF predicted sigma, delta 2).
  NN1 per measurement, shared weights, stub features only (FEAT1): offset along the module's x / v axis (in stated sigmas) and log scale of the stated errors; feeds both fits
  NN2 per track, from fit 1 (params, sigmas, chi2, n, layer pattern, per-hit pulls): log error scale per measurement (u, v of the lower hit, u of the bend hit),
      log scale of the scattering, and an estimate (mean, width) added to fit 2 as one more 5-parameter measurement
  NN3 per track, from fit 2 (same inputs + correlations): correction of the target (in units of the improved KF's predicted sigma) and a scale of the fit's sigma
All final layers start at 0, so every configuration starts as the improved KF.
  gf.py TRAIN.npz TEST.npz --cfg 123 --target z0 --hidden 16 16 --seed 1 --out runs/x   [--steps 8000 --lr 3e-3 --batch 2048]; cfg "2w" = NN2 without its estimate"""
import argparse
import json
import math
import time

import numpy as np
import torch

PAR = ("d0", "z0", "phi", "pt", "eta")
NS, BSF, SIGB = 8, 2.5e-7, 1e-3
IPR = 3.8112 * 2.99792458e10 / 1e13
PRIOR = torch.tensor([2 * 0.0314 * IPR / 2, 0.0102, 1.0, 5.0, 0.5], dtype=torch.float64) ** 2  # kfimp.prior(False)
XCLIP, HUB, CLIPW = 10.0, 2.0, 15.0
f64 = torch.float64


def inv2(S):
    a, b, c, d = S[..., 0, 0], S[..., 0, 1], S[..., 1, 0], S[..., 1, 1]
    det = a * d - b * c
    return torch.stack([torch.stack([d, -b], -1), torch.stack([-c, a], -1)], -2) / det[..., None, None]


def kf(b, R, dm, th2, th2pre, beam):
    """outside-in KF of feat.kf_oi on batch b with measurement covariances R [B,NS,2,2,2], measurement offsets dm [B,NS,2,2], kink variances th2 [B,NS], th2pre [B]
    -> x [B,5] (correction to the reference q), C [B,5,5], chi2 [B,2] (lower hits, bend hits)"""
    B = R.shape[0]
    x = torch.zeros(B, 5, dtype=f64, device=R.device)
    C = torch.diag(PRIOR.to(R.device)).expand(B, 5, 5).clone()
    chi = torch.zeros(B, 2, dtype=f64, device=R.device)
    eye = torch.eye(5, dtype=f64, device=R.device)
    m = b["m"] + dm
    for i in range(NS - 1, -1, -1):
        for k in range(2):
            Hm, w = b["H"][:, i, k], b["mk"][:, i, k]
            HC = Hm @ C
            Si = inv2(R[:, i, k] + HC @ Hm.transpose(1, 2))
            v = m[:, i, k] - (Hm @ x[:, :, None])[..., 0]
            Kg = HC.transpose(1, 2) @ Si
            chi[:, k] = chi[:, k] + w * (v[:, None, :] @ Si @ v[:, :, None])[:, 0, 0]
            x = x + w[:, None] * (Kg @ v[:, :, None])[..., 0]
            Cn = (eye - Kg @ Hm) @ C
            C = torch.where(w[:, None, None] > 0, 0.5 * (Cn + Cn.transpose(1, 2)), C)
        if i > 0:
            G = b["G"][:, i - 1]
            C = C + th2[:, i - 1, None, None] * (G @ G.transpose(1, 2))
    C = C + th2pre[:, None, None] * (b["Gpre"] @ b["Gpre"].transpose(1, 2))
    if beam:
        Kg = C[:, :, 2] / (C[:, 2, 2] + SIGB ** 2)[:, None]
        x = x + Kg * (-(b["qref"][:, 2] + x[:, 2]))[:, None]
        C = C - Kg[:, :, None] * C[:, 2, None, :]
    return x, C, chi


LOWER = torch.tril(torch.ones(NS, NS - 1, dtype=f64), -1)  # [i, j] = 1 if kink j (after step j) lies inside step i


def gls(b, R, dm, th2, th2pre, beam, est=None):
    """kf() as one least-squares solve: unknowns = final (beam-segment) state x (5) + pre-first-stub kink (2) + kink after every step (2 (NS - 1));
    kink priors th2, the KF's seed prior on the outermost segment, beam row; est = (mean [B,5], variance [B,5]) adds a 5-parameter measurement of x (NN2).
    Same estimate as kf() (linear Gaussian model); chi2 here is the fitted one (with kinks). -> x, C [B,5,5], chi2 [B,2]"""
    B, dev = R.shape[0], R.device
    H, G = b["H"], b["G"][:, :NS - 1]
    kinks = bool((th2 > 0).any() or (th2pre > 0).any())  # fit 1 (no scattering): 5 unknowns only
    if kinks:
        vk, vp = (th2[:, :NS - 1] > 0).double(), (th2pre > 0).double()
        HG = torch.einsum("bikpq,bjqr->bikpjr", H, G * vk[:, :, None, None]) * LOWER.to(dev)[None, :, None, None, :, None]
        Hp = (H @ (b["Gpre"] * vp[:, None, None])[:, None, None])
        A = torch.cat([H, Hp, HG.reshape(B, NS, 2, 2, -1)], -1).reshape(B, NS * 2, 2, -1)
    else:
        A = H.reshape(B, NS * 2, 2, 5)
    W = inv2(R).reshape(B, NS * 2, 2, 2) * b["mk"].reshape(B, NS * 2)[:, :, None, None]
    m = (b["m"] + dm).reshape(B, NS * 2, 2)
    AW = A.transpose(-1, -2) @ W
    N = (AW @ A).sum(1)
    rhs = (AW @ m[..., None])[..., 0].sum(1)
    if kinks:
        prec = torch.cat([torch.where(vp > 0, 1 / th2pre.clamp_min(1e-300), 1.0)[:, None].expand(B, 2),
                          torch.where(vk > 0, 1 / th2[:, :NS - 1].clamp_min(1e-300), 1.0).repeat_interleave(2, 1)], 1)
        N = N + torch.diag_embed(torch.cat([torch.zeros(B, 5, dtype=f64, device=dev), prec], 1))
        Mout = torch.cat([torch.eye(5, dtype=f64, device=dev).expand(B, 5, 5), b["Gpre"] * vp[:, None, None], (G * vk[:, :, None, None]).permute(0, 2, 1, 3).reshape(B, 5, -1)], 2)
        N = N + Mout.transpose(1, 2) @ (Mout / PRIOR.to(dev)[None, :, None])
    else:
        N = N + torch.diag(1 / PRIOR.to(dev))
    if beam:
        N[:, 2, 2] = N[:, 2, 2] + 1 / SIGB ** 2
        rhs[:, 2] = rhs[:, 2] - b["qref"][:, 2] / SIGB ** 2
    if est is not None:
        N = N + torch.diag_embed(torch.cat([1 / est[1], torch.zeros(B, N.shape[1] - 5, dtype=f64, device=dev)], 1))
        rhs = rhs + torch.cat([est[0] / est[1], torch.zeros(B, N.shape[1] - 5, dtype=f64, device=dev)], 1)
    d = 1 / torch.sqrt(torch.diagonal(N, dim1=1, dim2=2))
    L = torch.linalg.cholesky(d[:, :, None] * N * d[:, None, :])
    u = d * torch.cholesky_solve((d * rhs)[..., None], L)[..., 0]
    E = torch.zeros(B, N.shape[1], 5, dtype=f64, device=dev)
    E[:, :5, :5] = torch.eye(5, dtype=f64, device=dev)
    C = (d[:, :, None] * torch.cholesky_solve(d[:, :, None] * E, L))[:, :5]
    r = m - (A @ u[:, None, :, None])[..., 0]
    chi = ((r[..., None, :] @ W @ r[..., None])[..., 0, 0]).reshape(B, NS, 2).sum(1)
    return u[:, :5], 0.5 * (C + C.transpose(1, 2)), chi


def Rmat(b, var):
    """R = P diag(var) P^T + BSF I per measurement"""
    P = b["P"]
    return P @ (var[..., :, None] * P.transpose(-1, -2)) + BSF * torch.eye(2, dtype=f64, device=P.device)


def track_feats(b, x, C, chi, dm, corr):
    """fit products -> NN2/NN3 inputs: params (phi in the first-hit frame), log sigmas, [correlations], chi2/ndf (2), n, pattern (11), residuals of every hit in the plane normal to the track [um] (NS x 4), masks (NS x 2), stub r, z (NS x 2)"""
    p = b["qref"] + x
    p = torch.cat([p[:, :1], (p[:, 1:2] + b["rot"][:, None] + math.pi) % (2 * math.pi) - math.pi, p[:, 2:]], 1)
    sd = torch.sqrt(torch.diagonal(C, dim1=1, dim2=2).clamp_min(1e-30))
    nd = 2 * b["mk"].sum(1).clamp_min(1)
    r = b["m"] + dm - (b["H"] @ x[:, None, None, :, None])[..., 0]  # [B,NS,2,2] residual in the measurement plane
    pulls = (1e4 * r * b["mk"][..., None]).reshape(len(x), -1)  # residuals in the plane normal to the track [um], as kf-nn (module-axis pulls were 3 % worse for NN3)
    rz = b["f1"][:, :, 0, :2].reshape(len(x), -1) * b["mk"][:, :, :1].expand(-1, -1, 2).reshape(len(x), -1)  # r, z of every stub (cm)
    out = [p, torch.log(sd), torch.log((chi / nd).clamp_min(1e-6)), b["n"][:, None], b["pattern"], pulls, b["mk"].reshape(len(x), -1), rz]
    if corr:
        iu = torch.triu_indices(5, 5, 1)
        out.insert(2, (C / (sd[:, :, None] * sd[:, None, :]))[:, iu[0], iu[1]])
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


class Pipe(torch.nn.Module):
    def __init__(self, cfg, hidden, target, beam, sc):
        super().__init__()
        self.cfg, self.t, self.beam, self.sc = cfg, PAR.index(target), beam, sc
        if "1" in cfg:
            self.nn1 = MLP(sc["f1"].med.numel(), hidden, 4)
        if "2" in cfg:
            self.nn2 = MLP(sc["t1"].med.numel(), hidden, 3 * NS + 1 + 10)
        if "3" in cfg:
            self.nn3 = MLP(sc["t2"].med.numel(), hidden, 2)  # correction (in improved-KF sigmas), log scale of the improved KF's sigma
        elif cfg:
            self.sh = MLP(sc["t2"].med.numel(), hidden, 1)  # sigma head for the loss only (never changes the estimate): without it NN1/NN2 lower the NLL by calibrating the fit's errors at the cost of accuracy

    def forward(self, b, extra=False):
        if "t2c" in b:  # no NN1 / NN2: both fits cached by cache()
            e, sig, ex = b["e_base"], b["s_kf"][:, self.t], {}
            if "3" in self.cfg:
                o3 = self.nn3(self.sc["t2"](b["t2c"])).double()
                e = e + b["s_kf"][:, self.t] * o3[:, 0]
                sig = sig * torch.exp(o3[:, 1].clamp(-5, 5))
                ex["nn3"] = b["s_kf"][:, self.t] * o3[:, 0]
            return e, sig, ex
        B = len(b["qref"])
        var, dm = b["var"], torch.zeros_like(b["m"])
        ex = {}
        if "1" in self.cfg:  # per measurement
            o = self.nn1(self.sc["f1"](b["f1"].reshape(B * NS * 2, -1))).double().reshape(B, NS, 2, 4)
            isb = torch.tensor([0.0, 1.0], dtype=f64, device=o.device)[None, None, :]
            du, dv = o[..., 0], o[..., 1] * (1 - isb)
            lu, lv = o[..., 2].clamp(-3, 3), (o[..., 3] * (1 - isb)).clamp(-3, 3)
            sd = torch.sqrt(var)
            dm = (b["P"] @ torch.stack([du * sd[..., 0], dv * sd[..., 1]], -1)[..., None])[..., 0] * b["mk"][..., None]
            var = var * torch.exp(2 * torch.stack([lu, lv], -1))
            if extra:
                ex["nn1"] = torch.stack([1e4 * du * sd[..., 0], 1e4 * dv * sd[..., 1], lu, lv], -1)
        R = Rmat(b, var)
        z2 = torch.zeros_like(b["th2"])
        x1, C1, chi1 = gls(b, R, dm, z2, z2[:, 0], self.beam)
        th2, th2pre, comb = b["th2"], b["th2pre"], None
        if "2" in self.cfg:
            o = self.nn2(self.sc["t1"](track_feats(b, x1, C1, chi1, dm, False))).double()
            ls = o[:, :3 * NS].reshape(B, NS, 3).clamp(-3, 3)
            var = var * torch.exp(2 * torch.stack([ls[..., :2], torch.cat([ls[..., 2:], torch.zeros_like(ls[..., 2:])], -1)], 2))
            R = Rmat(b, var)
            g = torch.exp(2 * o[:, 3 * NS].clamp(-3, 3))
            th2, th2pre = th2 * g[:, None], th2pre * g
            s1 = torch.sqrt(torch.diagonal(C1, dim1=1, dim2=2))
            if "w" not in self.cfg:  # cfg "2w": NN2 sets only the error and scattering scales
                comb = (x1 + s1 * o[:, 3 * NS + 1:3 * NS + 6], (s1 * torch.exp(4 - o[:, 3 * NS + 6:].clamp(-6, 12))) ** 2)
            if extra:
                ex["nn2_scale"], ex["nn2_scat"] = ls, g
        x2, C2, chi2 = gls(b, R, dm, th2, th2pre, self.beam, est=comb)  # NN2 estimate = one more measurement of all 5 parameters
        if extra and comb is not None:
            ex["nn2_weight"] = torch.diagonal(C2, dim1=1, dim2=2) / comb[1]  # weight of the NN2 estimate per parameter (0 = ignored, 1 = replaces the fit)
        e = b["e_kf"][:, self.t] + (b["J"][:, self.t] * (x2 - b["x_kf"])).sum(1)
        sig = b["s_kf"][:, self.t]  # loss sigma = improved KF's predicted sigma x (NN3 or sigma-head) scale
        f2 = self.sc["t2"](track_feats(b, x2, C2, chi2, dm, True))
        if "3" in self.cfg:
            o3 = self.nn3(f2).double()
            e = e + b["s_kf"][:, self.t] * o3[:, 0]
            sig = sig * torch.exp(o3[:, 1].clamp(-5, 5))
            if extra:
                ex["nn3"] = b["s_kf"][:, self.t] * o3[:, 0]
        else:
            sig = sig * torch.exp(self.sh(f2)[:, 0].double().clamp(-5, 5))
        return e, sig, ex


KEYS = ("m", "H", "P", "var", "mk", "f1", "G", "th2", "Gpre", "th2pre", "qref", "x_kf", "cov_kf", "J", "e_kf", "s_kf", "n", "pattern", "rot")


def load(path, dev):
    D = np.load(path)
    b = {k: torch.tensor(D[k], dtype=f64, device=dev) for k in KEYS}
    eye = torch.eye(2, dtype=f64, device=dev)
    b["Ps"] = torch.where(b["mk"][..., None, None] > 0, b["P"], eye)  # padded measurements: identity (pulls are masked)
    b["var"] = torch.where(b["mk"][..., None] > 0, b["var"], torch.ones_like(b["var"]))
    meta = {k: D[k] for k in ("evt", "pt", "eta", "q")}
    return b, meta


def cache(b, t, beam):
    """fits without nets for every track -> b["e_base"] (target error of fit 2), b["t2c"] (NN3 inputs)"""
    def one(c):
        R = Rmat(c, c["var"])
        dm = torch.zeros_like(c["m"])
        x2, C2, chi2 = gls(c, R, dm, c["th2"], c["th2pre"], beam)
        Jt = c["J"][:, t]
        return Jt, x2, C2, track_feats(c, x2, C2, chi2, dm, True), c
    def two(c):
        Jt, x2, C2, f, c = one(c)
        return c["e_kf"][:, t] + (Jt * (x2 - c["x_kf"])).sum(1), torch.sqrt((Jt[:, None, :] @ C2 @ Jt[:, :, None])[:, 0, 0]), f
    with torch.no_grad():
        out = chunks(b, len(b["qref"]), two)
    b["e_base"], b["sig_base"], b["t2c"] = (torch.cat([o[i] for o in out]) for i in range(3))


def sub(b, ix):
    return {k: v[ix] for k, v in b.items()}


def chunks(b, n, fn, size=4096):
    return [fn(sub(b, slice(i, min(i + size, n)))) for i in range(0, n, size)]


def phuber(u):
    return HUB * HUB * (torch.sqrt(1 + (u / HUB) ** 2) - 1)


def s68(e):
    p = np.percentile(e, [15.865, 84.135])
    return float((p[1] - p[0]) / 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("train")
    ap.add_argument("test")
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
    ap.add_argument("--loss", default="nll", choices=("nll", "huber"))
    a = ap.parse_args()
    a.hidden = [h for h in a.hidden if h > 0]  # --hidden 0: no hidden layer (linear net)
    torch.manual_seed(a.seed)
    dev = torch.device(a.device)
    beam = a.target != "d0"
    tr, mtr = load(a.train, dev)
    te, mte = load(a.test, dev)
    hold = torch.tensor((mtr["evt"] // 7) % 10 == 0, device=dev)
    itr, iho = torch.nonzero(~hold)[:, 0], torch.nonzero(hold)[:, 0]
    t = PAR.index(a.target)
    # input scalers from the plain chain (no nets) on 20k training tracks
    with torch.no_grad():
        bs = sub(tr, itr[:20000])
        R = Rmat(bs, bs["var"])
        dm0, z2 = torch.zeros_like(bs["m"]), torch.zeros_like(bs["th2"])
        x1, C1, c1 = gls(bs, R, dm0, z2, z2[:, 0], beam)
        x2, C2, c2 = gls(bs, R, dm0, bs["th2"], bs["th2pre"], beam)
        xk = kf(bs, R, dm0, bs["th2"], bs["th2pre"], beam)[0]
        sc = dict(f1=Scaler(bs["f1"].reshape(-1, bs["f1"].shape[-1]), bs["mk"].reshape(-1)), t1=Scaler(track_feats(bs, x1, C1, c1, dm0, False)),
                  t2=Scaler(track_feats(bs, x2, C2, c2, dm0, True)))
        sk = torch.sqrt(torch.diagonal(bs["cov_kf"], dim1=1, dim2=2))
        chk = dict(fit2_vs_kf=float(((x2 - bs["x_kf"]).abs() / sk).max()), torchkf_vs_kf=float(((xk - bs["x_kf"]).abs() / sk).max()),
                   cov_vs_kf=float((torch.sqrt(torch.diagonal(C2, dim1=1, dim2=2)) / sk - 1).abs().max()), fit1_shift=float(np.median((x1.abs() / sk).cpu().numpy(), 0).max()))
        print("check", chk, flush=True)
        if a.check:
            return
        del bs, R, x1, C1, c1, x2, C2, c2, xk
        torch.cuda.empty_cache()
    if "1" not in a.cfg and "2" not in a.cfg:
        cache(tr, t, beam)
        cache(te, t, beam)
    net = Pipe(a.cfg, a.hidden, a.target, beam, sc).to(dev)
    nm = {k: mults(m.n_in, a.hidden, m.head.out_features) for k, m in (("nn1", getattr(net, "nn1", None)), ("nn2", getattr(net, "nn2", None)), ("nn3", getattr(net, "nn3", None))) if m is not None}
    def lossf(e, sig, s):
        if a.loss == "huber":
            return phuber(e / s).mean()
        return (torch.log(sig / s) + 0.5 * (e.clamp(-CLIPW * s, CLIPW * s) / sig) ** 2).mean()  # Gaussian NLL, errors clipped at CLIPW improved-KF sigmas

    loss_of = lambda bb: lossf(*net(bb)[:2], bb["s_kf"][:, t])

    def evalset(bb, n):
        o = chunks(bb, n, lambda c: net(c)[:2])
        return torch.cat([x[0] for x in o]).detach(), torch.cat([x[1] for x in o]).detach()
    res = dict(cfg=a.cfg, target=a.target, hidden=a.hidden, seed=a.seed, lr=a.lr, steps=a.steps, loss=a.loss, mults=nm, check=chk, curve=[])
    t0 = time.time()
    if a.cfg:
        opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-5)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps)
        g = torch.Generator(device=dev).manual_seed(a.seed)
        bho, nho = sub(tr, iho), len(iho)
        best, best_state = math.inf, None
        for step in range(1, a.steps + 1):
            ix = itr[torch.randint(len(itr), (a.batch,), device=dev, generator=g)]
            loss = loss_of(sub(tr, ix))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
            opt.step()
            sch.step()
            if step % a.eval_every == 0 or step == a.steps:
                with torch.no_grad():
                    eh, sh = evalset(bho, nho)
                    lh = float(lossf(eh, sh, bho["s_kf"][:, t]))
                res["curve"].append((step, float(loss.detach()), lh, s68(eh.cpu().numpy())))
                if lh < best:
                    best, best_state = lh, {k: v.clone() for k, v in net.state_dict().items()}
                print(step, f"train {float(loss.detach()):.4f} hold {lh:.4f} hold s68 {res['curve'][-1][3]:.4g}  {time.time() - t0:.0f}s", flush=True)
        net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        out = {}
        for name, bb, ix in (("train", tr, itr), ("hold", tr, iho), ("test", te, None)):
            bb = sub(bb, ix) if ix is not None else bb
            n = len(bb["qref"])
            e, sg = evalset(bb, n)
            out[f"{name}_e"], out[f"{name}_sig"] = e.cpu().numpy(), sg.float().cpu().numpy()
            res[f"{name}_loss"] = float(lossf(e, sg, bb["s_kf"][:, t]))
            res[f"{name}_s68"] = s68(out[f"{name}_e"])
            if name == "test":
                ex = chunks(bb, n, lambda c: net(c, extra=True)[2])
                for k in ex[0]:
                    out[f"test_{k}"] = torch.cat([q[k] for q in ex]).float().cpu().numpy()
        out["train_idx"], out["hold_idx"] = itr.cpu().numpy(), iho.cpu().numpy()
    res["time_s"] = time.time() - t0
    np.savez_compressed(a.out + ".npz", **out)
    torch.save(net.state_dict(), a.out + ".pt")
    json.dump(res, open(a.out + ".json", "w"))
    print(json.dumps({k: v for k, v in res.items() if k != "curve"}), flush=True)


if __name__ == "__main__":
    main()
