"""bias study: a z-dependent bending field for the gigafit's helix, calibrated on SIM hits of the training tracks (no test track, no net).
Model: transverse curvature along the track kappa(s) = kappa0 (1 + beta(|z|)), z = z0 + tanl s, beta(0) = 0 (kappa0 = the curvature at the production region; K_FF = 0.003 * 3.811 unchanged),
beta = a1 u^2 + a2 u^4 + a3 u^6, u = min(|z|, 270 cm) / 100 cm.  To first order in beta the hits lie off the uniform-field helix by
  delta(s) = integral_0^s n(s') dPhi(s') ds',  dPhi(s') = kappa0 integral_0^s' beta ds'',  n = (-sin phi, cos phi), phi = phi0 + kappa0 s          ('quad', exact to first order)
  ~ kappa0 G(s) n(s),  G(s) = [Gam(z) - Gam(z0) - tanl s F(z0)] / tanl^2,  F = int beta dz, Gam = int F dz, z = z0 + tanl s                        ('closed': two 1D tables)
calibration: sim hits of the first 43,658 train_disp rows (one copy of each training track), pT >= 15 GeV (energy loss and scattering negligible), the true helix of each track
(gf.errors conventions) gives s_i and the uniform-field point; least squares of the 2D hit - point residual on delta(beta) (second-difference smoothing 1e-2).
-> field_table.json.   Run: bash run.sh field.py"""
import json
from pathlib import Path

import numpy as np
import torch

import gf as G

HERE = Path(__file__).resolve().parent
M = HERE.parent
K_FF = G.K_FF
ZK = np.arange(0, 301, 20.0)  # cm, where the table is quoted
NPOLY = 3  # beta(|z|) = sum_j a_j (min(|z|, 270 cm) / 100)^(2 j)
f64 = torch.float64


def true_helix(b):
    """canonical-frame perigee of the truth (kappa, phi0, d, z0, tanl) and the transverse arc length of every hit on it"""
    p = torch.stack([-b["c_t"] * K_FF, b["phi_t"] - b["rot"], -b["d0"], b["z0"], torch.sinh(b["eta_t"])], 1)
    k, f, d = p[:, 0:1], p[:, 1:2], p[:, 2:3]
    P0 = torch.cat([d * torch.sin(f), -d * torch.cos(f)], 1)
    Cc = P0 + torch.cat([-torch.sin(f), torch.cos(f)], 1) / k
    ang = torch.atan2(b["h"][..., 1] - Cc[:, None, 1], b["h"][..., 0] - Cc[:, None, 0])
    s = G.wrap(ang + torch.sign(k) * math.pi / 2 - f) / k
    return p, s


import math  # noqa: E402


def interp(x, grid, val):
    """linear interpolation of val on the uniform grid (constant beyond the ends)"""
    dx = float(grid[1] - grid[0])
    val = val.to(x.device)  # tables are built on the CPU; training runs on the GPU
    t = (x.abs() / dx).clamp(0, len(grid) - 1 - 1e-9)
    i = t.floor().long()
    w = t - i
    return val[i] * (1 - w) + val[i + 1] * w


def delta_quad(p, s, betaf, nq=40):
    """first-order hit displacement [B,NS,2] (x, y) for beta(|z|) = betaf(|z|)"""
    k, f, z0, tl = p[:, 0:1], p[:, 1:2], p[:, 3:4], p[:, 4:5]
    u = torch.linspace(0, 1, nq + 1, dtype=f64)
    sn = s[..., None] * u
    b = betaf((z0[..., None] + tl[..., None] * sn).abs())
    ds = torch.diff(sn, dim=-1)
    dphi = k[..., None] * torch.cat([torch.zeros_like(b[..., :1]), torch.cumsum(0.5 * (b[..., 1:] + b[..., :-1]) * ds, -1)], -1)
    ph = f[..., None] + k[..., None] * sn
    vec = torch.stack([-torch.sin(ph) * dphi, torch.cos(ph) * dphi], -1)
    return (0.5 * (vec[..., 1:, :] + vec[..., :-1, :]) * ds[..., None]).sum(-2)


def beta_poly(a, z):
    return sum(aj * (np.minimum(np.abs(z), 270.0) / 100) ** (2 * (j + 1)) for j, aj in enumerate(a))


def tables(a, dz=0.5):
    """beta on a fine z grid, F = int beta, Gam = int F (cm units) from the polynomial coefficients"""
    zg = np.arange(0, 400 + dz, dz)
    be = beta_poly(a, zg)
    F = np.concatenate([[0], np.cumsum(0.5 * (be[1:] + be[:-1]) * dz)])
    Gm = np.concatenate([[0], np.cumsum(0.5 * (F[1:] + F[:-1]) * dz)])
    return [torch.tensor(a, dtype=f64) for a in (zg, be, F, Gm)]


def delta_closed(p, s, tab):
    """kappa0 G(s) n(s): z-profile tables only (F, Gam odd/even extension: beta is even in z)"""
    zg, be, F, Gm = tab
    k, f, z0, tl = p[:, 0:1], p[:, 1:2], p[:, 3:4], p[:, 4:5]
    z = z0 + tl * s
    Fs = lambda x: torch.sign(x) * interp(x, zg, F)
    Gs = lambda x: interp(x, zg, Gm)
    num = Gs(z) - Gs(z0) - tl * s * Fs(z0)
    Gv = num / torch.where(tl.abs() < 1e-3, torch.full_like(tl, 1e-3), tl) ** 2
    ph = f + k * s
    return torch.stack([-torch.sin(ph), torch.cos(ph)], -1) * (k * Gv)[..., None]


def calibrate(nmax=43658, ptmin=15.0, smooth=1e-2):
    D = np.load(HERE / "data" / "train_disp_sim.npz")
    sel = np.where(D["pt"][:nmax] >= ptmin)[0]
    b = {k: torch.tensor(D[k][sel], dtype=f64) for k in ("h", "mk", "d0", "z0", "c_t", "eta_t", "phi_t", "rot")}
    p, s = true_helix(b)
    mk = b["mk"] > 0
    P, _, _ = G.helix(p, s * b["mk"])
    res = (b["h"][..., :2] - P[..., :2])  # [B,NS,2]
    K = NPOLY
    cols = []
    for j in range(1, NPOLY + 1):
        d = delta_quad(p, s, lambda z, j=j: (z.clamp(max=270.0) / 100) ** (2 * j))
        cols.append(d[mk].reshape(-1).numpy())
    A = np.stack(cols, 1)
    y = res[mk].reshape(-1).numpy()
    ay = np.abs(y)
    D2 = np.zeros((1, K))
    pair = lambda v: np.hypot(v[0::2], v[1::2])  # |2D residual| per hit
    keep = np.ones(len(y), bool)
    for cut in (0.3, 0.1, 0.05, 0.03, 0.03):  # cm: robust fit (heavy tails: delta rays, hard scatters); the cut tightens around the model
        k2 = np.repeat(pair(y - (A @ beta if "beta" in dir() else 0 * y)) < cut, 2)
        lhs = A[k2].T @ A[k2] + smooth * k2.sum() * ((A[k2] ** 2).mean()) * (D2.T @ D2) / 100
        beta = np.linalg.solve(lhs, A[k2].T @ y[k2])
        keep = k2
    r1 = y - A @ beta
    q = lambda v, m: [1e4 * float(np.quantile(pair(v[m]), x)) for x in (0.5, 0.9, 0.99)]
    info = dict(n_tracks=int(len(sel)), n_hits=int(mk.sum()), n_hits_used=int(keep.sum() // 2), residual_um_P50_P90_P99_all_before=q(y, np.ones(len(y), bool)),
                residual_um_P50_P90_P99_all_after=q(r1, np.ones(len(y), bool)), residual_um_P50_P90_P99_used_after=q(r1, keep))
    return beta, info


def delta_eloss(p, s, e0):
    """energy-loss term: p falls linearly along the 3D path, dE = e0 [GeV/cm] ds_3D, so beta_E(s) = dE / p = e0 |c| s  (c = kappa0 / K_FF in 1/GeV): displacement kappa0 e0 |c| s^3 / 6 along n"""
    k, f = p[:, 0:1], p[:, 1:2]
    ph = f + k * s
    return torch.stack([-torch.sin(ph), torch.cos(ph)], -1) * (k * e0 * (k / K_FF).abs() * s ** 3 / 6)[..., None]


def calibrate_eloss(coef, ptmin=1.9, ptmax=12.0, nmax=43658):
    """e0 [GeV/cm] by weighted least squares (weight pT^2 = inverse scattering variance) of the hit residuals left after the field displacement; hits within 0.1 cm"""
    D = np.load(HERE / "data" / "train_disp_sim.npz")
    sel = np.where((D["pt"][:nmax] >= ptmin) & (D["pt"][:nmax] < ptmax))[0]
    b = {k: torch.tensor(D[k][sel], dtype=f64) for k in ("h", "mk", "d0", "z0", "c_t", "eta_t", "phi_t", "rot")}
    p, s = true_helix(b)
    mk = b["mk"] > 0
    tab = tables(coef)
    P, _, _ = G.helix(p, s * b["mk"])
    y = (b["h"][..., :2] - P[..., :2] - delta_quad(p, s, lambda z: interp(z, tab[0], tab[1])))
    x = delta_eloss(p, s, 1.0)
    w = (torch.tensor(D["pt"][sel], dtype=f64) ** 2)[:, None, None].expand_as(y)
    use = mk[..., None].expand_as(y) & (y.norm(dim=-1, keepdim=True) < 0.1).expand_as(y)
    e0 = float((w * x * y)[use].sum() / (w * x * x)[use].sum())
    se = float(torch.sqrt((w * (y - e0 * x) ** 2)[use].sum() / (w * x * x)[use].sum() ** 2 * 1.0))
    return e0, se, dict(n_tracks=int(len(sel)), n_hits_used=int(use.sum() // 2))


def load_table(path=None):
    return np.array(json.load(open(path or HERE / "field_table.json"))["coef"])


def load_e0(path=None):
    return float(json.load(open(path or HERE / "field_table.json"))["e0_GeV_per_cm"])


if __name__ == "__main__":
    beta, info = calibrate()
    bz = beta_poly(beta, ZK)
    json.dump(dict(coef=beta.tolist(), knots_z_cm=ZK.tolist(), beta_at_knots=bz.tolist(), B_eff_T_at_knots=(3.811 * (1 + bz)).tolist(), calibration=info,
                   note="beta(|z|) = sum a_j (min(|z|, 270 cm) / 100)^(2 j); kappa(s) = kappa0 (1 + beta); B_eff = 3.811 T (1 + beta); calibrated on sim hits of the first 43,658 train_disp rows with pT >= 15 GeV"),
              open(HERE / "field_table.json", "w"), indent=1)
    e0, se, einfo = calibrate_eloss(beta)
    d_ = json.load(open(HERE / "field_table.json"))
    d_.update(e0_GeV_per_cm=e0, e0_se_rough=se, e0_info=einfo, e0_note="dE = e0 ds_3D, beta_E(s) = e0 |c| s; calibrated on sim hits of the train_disp copy 0 with 1.9 <= pT < 12 GeV after the field displacement; equivalent energy loss over 110 cm at eta = 0: e0 * 110 [MeV]")
    json.dump(d_, open(HERE / "field_table.json", "w"), indent=1)
    print("e0 [GeV/cm]", e0, "x 110 cm =", 1e3 * e0 * 110, "MeV", einfo)
    print(json.dumps(info, indent=1))
    print("coef", beta)
    print("beta", np.round(bz, 4))
    print("B_eff [T]", np.round(3.811 * (1 + bz), 3))
    # closed form vs quad on 3000 train tracks
    D = np.load(HERE / "data" / "train_disp_sim.npz")
    b = {k: torch.tensor(D[k][:3000], dtype=f64) for k in ("h", "mk", "d0", "z0", "c_t", "eta_t", "phi_t", "rot")}
    p, s = true_helix(b)
    tab = tables(beta)
    dq = delta_quad(p, s, lambda z: interp(z, tab[0], tab[1]))  # table beta
    dc = delta_closed(p, s, tab)
    m = b["mk"] > 0
    diff = 1e4 * (dq - dc).norm(dim=-1)[m]
    print("closed vs quad hit displacement [um]: median", float(diff.median()), "P99", float(diff.quantile(0.99)), "max", float(diff.max()), "| quad displacement median / P99 / max [um]",
          [float(1e4 * dq.norm(dim=-1)[m].quantile(q)) for q in (0.5, 0.99, 1.0)])
