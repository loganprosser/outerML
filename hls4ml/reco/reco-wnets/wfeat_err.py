"""Error-aware versions of the W-anchored net inputs (question: why do the nets use classic inner fits, not fits that use the hit error matrices?).
Anchored on the stored W (cols 0-4 of fpga-config/data_recowf), no refit. The per-hit error matrix is the one W itself uses
(reco-study/fits.py fit_wg): the 3x3 ph2 covariance (xx, xy, yy, zz, yz, zx) of the reco hit + (5 um)^2 * identity (the plane constraint stays finite),
mirrored with the hit (z-flip), and rotated into the canonical frame (hits rotated about z so the innermost hit is at phi = 0) with the hits.
Needs the hits' covariances (fits.jobs(): reco_hits.npz), which data_recowf does not store (it keeps only the long error axis).

Writes data_recowe = data_recowf (109 columns) + 31:
  109-112 weighted inner fits [um relative to W]: d0_w2, d0_w3, z0_w2, z0_w3 (definitions in report_errfeat.md)
  113-124 pulls, slot-major (xy, z) x 6: W residual / hit sigma projected on the residual direction (dimensionless; 0 for an empty slot)
  125-129 log10 of W's parameter sigmas: c (relative, sigma_c/|c|), eta [1e-4], phi [urad], d0 [um], z0 [um]
  130-139 W correlations rho(c,eta) rho(c,phi) rho(c,d0) rho(c,z0) rho(eta,phi) rho(eta,d0) rho(eta,z0) rho(phi,d0) rho(phi,z0) rho(d0,z0)

Run from outerML:  FC_DATA=data_reco FC_HITS_CSV=$PWD/hls4ml/reco/reco-hits/filtered_particles_reco.csv \
  PYTHONPATH=small-NN:small-NN/z0d0_64x64:hls4ml/reco/reco-study:hls4ml/reco/reco-wnets ../venv/bin/python hls4ml/reco/reco-wnets/wfeat_err.py
Checks: wfeat_err_check.py (same environment).
"""
from multiprocessing import Pool

import numpy as np

import fits as FT

F3, hs, GROUPS, EPS, FC = FT.F3, FT.hs, FT.GROUPS, FT.EPS, FT.FC
PAIRS = [(i, j) for i in range(5) for j in range(i + 1, 5)]
N_NEW = 31


def geometry(job, x):
    """hits, V (hit error matrix + EPS I), both in the canonical frame, W's circle/line, perigee form of W, arc lengths. Returns a dict."""
    row, truth, delta, mirror, cov, radl = job
    slots = [k for k, g in enumerate(GROUPS) if row[g["mask"]] > 0.5]
    h = np.array([[row[GROUPS[k]["x"]], row[GROUPS[k]["y"]], row[GROUPS[k]["z"]]] for k in slots], dtype=np.float64)
    C = np.array([FT.cov3(cov[k]) for k in slots])
    truth = np.array(truth, dtype=np.float64)
    if mirror:
        h[:, 2] *= -1
        truth[[1, 4]] *= -1
        C[:, :2, 2] *= -1
        C[:, 2, :2] *= -1
    if delta:
        h = hs.repropagate(h, truth, delta)[0]
    rot = -np.arctan2(h[0, 1], h[0, 0])
    c, s_ = np.cos(rot), np.sin(rot)
    Rz = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1.0]])
    h, C = h @ Rz.T, np.einsum("ij,njk,lk->nil", Rz, C, Rz)
    p = np.asarray(x[:5], dtype=np.float64)  # W as stored (canonical frame)
    Cc, R, sign, u = hs.circle(p)
    dz, tanl, s = F3.zline(h, Cc[0], Cc[1], R)  # arc lengths from the PCA, FastFit's convention (same s as wfeat.py)
    q5 = F3.to_perigee(h, Cc[0], Cc[1], R, p[4], np.sinh(p[1]), s)
    return dict(slots=slots, h=h, C=C, V=C + EPS * np.eye(3), p=p, Cc=Cc, R=R, sign=sign, u=u, s=s, tanl=np.sinh(p[1]), q5=q5,
                whit=FT.whiteners(C)[0])


def pulls(g):
    """(xy, second) pulls per hit and the xy sigma. xy: W's distance to the circle over sqrt(n^T V n), n = unit radial direction from W's centre.
    second: barrel hits (|z| < 120 cm, as hits-signal) z minus W's line over sqrt(V_zz); disk hits (z is the precise coordinate and the circle-projected arc
    length is not, so a z residual would be meaningless): r of the hit minus r of W's helix at the hit's z, over sqrt(rhat^T V rhat) (reco-study/lin.py 'proj' model)."""
    h, V, Cc, R, p, s, tanl = g["h"], g["V"], g["Cc"], g["R"], g["p"], g["s"], g["tanl"]
    d = h[:, :2] - Cc
    rho = np.hypot(d[:, 0], d[:, 1])
    n3 = np.c_[d / rho[:, None], np.zeros(len(h))]
    sxy = np.sqrt(np.einsum("ni,nij,nj->n", n3, V, n3))
    second = (h[:, 2] - (p[4] + tanl * s)) / np.sqrt(V[:, 2, 2])
    for i in np.flatnonzero(np.abs(h[:, 2]) >= FT.Z_DISK):
        P = F3.helix(g["q5"], np.array([(h[i, 2] - p[4]) / tanl]))[0]
        r = np.hypot(h[i, 0], h[i, 1])
        rh = np.array([h[i, 0] / r, h[i, 1] / r, 0.0])
        second[i] = (r - np.hypot(P[0], P[1])) / np.sqrt(rh @ V[i] @ rh)
    return (rho - R) / sxy, second, sxy


def d0_weighted(g, n_it=1):
    """um relative to W. d0_wk (k = 2, 3): the innermost k hits, W's R and W's centre direction fixed, the centre distance |C| (= R - sign d0) free, weighted
    least squares on the radial distance rho_i(|C|) - R, weight 1/(n^T V n), n = W's unit radial direction at the hit. n_it Gauss-Newton steps from W's |C|
    (1 step is converged to < 0.01 um rms; a 3-hit fit with the centre free in both coordinates was tried first: ill-conditioned, 1 vs 3 steps differ by 8.6 mm rms)."""
    h, Cc, R, sign = g["h"], g["Cc"], g["R"], g["sign"]
    w = 1 / pulls(g)[2] ** 2
    c0 = np.linalg.norm(Cc)
    uc = Cc / c0
    out = np.zeros(2)
    for j, m in enumerate((2, 3)):
        c = c0
        for _ in range(n_it):
            d = h[:m, :2] - c * uc
            rho = np.hypot(d[:, 0], d[:, 1])
            grad = -(d @ uc) / rho  # d rho / d c
            den = (w[:m] * grad ** 2).sum()
            if den <= 0:
                break
            c += -(w[:m] * grad * (rho - R)).sum() / den
        out[j] = -sign * (c - c0)
    return 1e4 * out


def z0_weighted(g):
    """um relative to W. z0_wk: weighted mean over the innermost k hits (k = 2, 3) of q_i = z_i - tan(lambda_W) s_i (W's dip fixed, W's arc lengths),
    weight 1/(e^T V e), e = dq/d(hit) = (-tanl t_x, -tanl t_y, 1), t = W's transverse unit tangent at s_i."""
    k, f0 = g["q5"][0], g["q5"][1]
    s, tanl, V, h = g["s"], g["tanl"], g["V"], g["h"]
    t = np.c_[np.cos(f0 + k * s), np.sin(f0 + k * s)]
    e = np.c_[-tanl * t, np.ones(len(h))]
    w = 1 / np.einsum("ni,nij,nj->n", e, V, e)
    q = h[:, 2] - tanl * s
    return 1e4 * np.array([(w[:m] * q[:m]).sum() / w[:m].sum() - g["p"][4] for m in (2, 3)])


def w_covariance(g):
    """W's parameter covariance (J^T J)^-1 of the whitened 3D residuals A (h - helix(q, s)) at W (5 helix parameters + one arc length per hit; the 5x5 block
    of the full inverse = inverse of the arc-length Schur complement), in the net's parametrisation (c, eta, phi, d0, z0).
    Returns sigma [c relative, eta, phi, d0, z0] (rad, cm) and the 5x5 correlation matrix."""
    h, A, q5, s = g["h"], g["whit"], g["q5"], g["s"].copy()
    n = len(h)
    for _ in range(4):  # W's arc lengths: per hit the s that minimises its own whitened residual (circle-projected s is only the start)
        for i in range(n):
            P0 = F3.helix(q5, s[i:i + 1])[0]
            t = (F3.helix(q5, s[i:i + 1] + 1e-4)[0] - P0) / 1e-4
            Vi = np.linalg.inv(g["V"][i])
            s[i] += t @ Vi @ (h[i] - P0) / (t @ Vi @ t)
    res = lambda q: np.einsum("nij,nj->ni", A, h - F3.helix(q[:5], q[5:])).ravel()
    q = np.r_[q5, s]
    st = np.r_[1e-7, 1e-6, 1e-5, 1e-5, 1e-6, np.full(n, 1e-5)]
    r0 = res(q)
    J = np.stack([(res(q + hi * e) - r0) / hi for e, hi in zip(np.eye(len(q)), st)], 1)
    JTJ = J.T @ J
    cov_q = np.linalg.inv(JTJ + 1e-12 * np.diag(np.diag(JTJ)))[:5, :5]
    conv = lambda q5_: F3.params(h, *F3.from_perigee(q5_))
    p0 = conv(q5)
    T = np.zeros((5, 5))
    for j, hj in enumerate((1e-8, 1e-6, 1e-6, 1e-5, 1e-6)):
        dq = np.zeros(5)
        dq[j] = hj
        dp = conv(q5 + dq) - p0
        dp[2] = (dp[2] + np.pi) % (2 * np.pi) - np.pi
        T[:, j] = dp / hj
    cov = T @ cov_q @ T.T
    sd = np.sqrt(np.diag(cov))
    sig = sd.copy()
    sig[0] = sd[0] / abs(p0[0])
    return sig, cov / np.outer(sd, sd)


def feats_e(args):
    job, x = args
    out = np.zeros(N_NEW)
    try:
        g = geometry(job, x)
        px, pz, _ = pulls(g)
        out[:2] = d0_weighted(g)
        out[2:4] = z0_weighted(g)
        for i, k in enumerate(g["slots"]):
            out[4 + 2 * k:6 + 2 * k] = px[i], pz[i]
        sig, corr = w_covariance(g)
        out[16:21] = np.log10(sig * np.array([1.0, 1e4, 1e6, 1e4, 1e4]))
        out[21:] = [corr[i, j] for i, j in PAIRS]
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        out[:] = np.nan
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0), bool(np.isnan(out).any())


def main():
    names = ["test_prompt", "test_disp", "hold_disp", "train_disp"]
    Js = FT.jobs(names)
    out = FC / "data_recowe"
    out.mkdir(exist_ok=True)
    with Pool(8) as pool:
        for name in names:
            d = dict(np.load(FC / "data_recowf" / f"{name}.npz"))
            X = d["X"]
            assert X.shape[1] == 109 and len(X) == len(Js[name]), name
            res = pool.map(feats_e, list(zip(Js[name], X)), chunksize=256)
            F = np.array([r[0] for r in res])
            print(name, "failed rows (features 0):", sum(r[1] for r in res), "of", len(res), flush=True)
            d["X"] = np.c_[X, F].astype(X.dtype)
            np.savez_compressed(out / f"{name}.npz", **d)
            print(name, d["X"].shape, flush=True)


if __name__ == "__main__":
    main()
