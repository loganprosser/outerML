"""Batched (numpy, over tracks) version of lin.py's FPGA-shaped fit and the cheaper variants. Hits padded to 12 per track, `valid` masks them.
Model (as lin.fit_odr): helix P(p, s_i), p = (kappa, phi0, d, z0, tanl), one arc length s_i per hit eliminated per hit (Schur), residual whitened with
W_i = (C_i + EPS)^-1.  Gauss-Newton steps from the lin.py seed.  Analytic Jacobian (lin.py uses finite differences; same step)."""
import numpy as np

EPS = (5e-4) ** 2
CUT = 11.0
PCA = 0.003 * 3.811


def whitener(C):
    return np.linalg.inv(C + EPS * np.eye(3))


def geom(p, s):
    """P [N,n,3], js = dP/ds [N,n,3], J = dP/dp [N,n,3,5]"""
    k, f, d, z0, tl = (p[:, i, None] for i in range(5))
    x = k * s
    c = s * np.sinc(x / (2 * np.pi))
    a = f + x / 2
    sa, ca, sf, cf = np.sin(a), np.cos(a), np.sin(f), np.cos(f)
    P = np.stack([d * sf + c * ca, -d * cf + c * sa, z0 + tl * s], -1)
    g = f + x
    js = np.stack([np.cos(g), np.sin(g), tl + 0 * s], -1)
    ks = np.where(np.abs(k) > 1e-9, k, 1e-9)
    dck = np.where(np.abs(x) < 1e-3, -k * s ** 3 / 12, (s * np.cos(x / 2) - c) / ks)
    J = np.zeros(s.shape + (3, 5))
    J[..., 0, 0] = dck * ca - c * sa * s / 2
    J[..., 1, 0] = dck * sa + c * ca * s / 2
    J[..., 0, 1] = d * cf - c * sa
    J[..., 1, 1] = d * sf + c * ca
    J[..., 0, 2] = sf
    J[..., 1, 2] = -cf
    J[..., 2, 3] = 1.0
    J[..., 2, 4] = s
    return P, js, J


def build(p, s, H, W):
    """linearisation state of every hit at (p, s): Schur-eliminated per-hit normal matrix A_i (5x5) and the matrices to make the gradient"""
    P, js, J = geom(p, s)
    r = H - P
    Wjs = np.einsum("nhij,nhj->nhi", W, js)
    Hss = (js * Wjs).sum(-1)
    inv = np.where(Hss > 1e-12, 1 / np.maximum(Hss, 1e-12), 0.0)
    Weff = W - inv[..., None, None] * Wjs[..., :, None] * Wjs[..., None, :]
    WJ = np.einsum("nhij,nhja->nhia", Weff, J)
    A_i = np.einsum("nhia,nhib->nhab", J, WJ)
    return dict(J=J, js=js, Wjs=Wjs, inv=inv, WJ=WJ, A_i=A_i, r=r)


def grad(st, r):
    return np.einsum("nhia,nhi->nha", st["WJ"], r)


def solve(A, g):
    d = 1 / np.sqrt(np.maximum(np.einsum("naa->na", A), 1e-300))
    As = A * d[:, :, None] * d[:, None, :]
    As = As + 1e-12 * np.einsum("na,ab->nab", np.einsum("naa->na", As), np.eye(5))
    try:
        x = np.linalg.solve(As, (g * d)[..., None])[..., 0]
    except np.linalg.LinAlgError:
        x = np.stack([np.linalg.lstsq(a, b, rcond=None)[0] for a, b in zip(As, g * d)])
    return x * d


def ds_update(st, dp):
    return st["inv"] * np.einsum("nhi,nhi->nh", st["Wjs"], st["r"] - np.einsum("nhia,na->nhi", st["J"], dp))


def fit(H, W, valid, p0, s0, nmain=2, removal=True, frozen=False, tail="rebuild", ntail=1):
    """lin.py shape: nmain Gauss-Newton steps from the seed; removal: drop the hit with the largest chi2 if > CUT (>= 5 hits), then ntail more steps.
    frozen: J and W_eff (so the per-hit normal matrices) from the first build are reused by the later steps (only residuals are redone).
    tail: 'rebuild' = linearise again without the hit (lin.py); 'downdate' = subtract the hit's stored contribution from the stored normal matrix
    and gradient (the last built J, W_eff are used).  Returns p, removed index (-1: none)."""
    p, s = p0.copy(), s0.copy()
    w = valid.astype(float)
    st = None
    for it in range(nmain):
        if st is None or not frozen:
            st = build(p, s, H, W)
        else:
            st["r"] = H - geom(p, s)[0]
        g_i = grad(st, st["r"])
        A = (w[..., None, None] * st["A_i"]).sum(1)
        g = (w[..., None] * g_i).sum(1)
        dp = solve(A, g)
        st["_ds"] = ds_update(st, dp)
        p, s = p + dp, s + st["_ds"]
    rem = np.full(len(p), -1)
    if removal:
        r = H - geom(p, s)[0]
        chi = np.einsum("nhi,nhij,nhj->nh", r, W, r)
        chi = np.where(valid, chi, -1.0)
        i = chi.argmax(1)
        do = (chi[np.arange(len(p)), i] > CUT) & (valid.sum(1) >= 5)
        w2 = w.copy()
        w2[do, i[do]] = 0.0
        rem = np.where(do, i, -1)
        for t in range(ntail):
            if tail == "rebuild" or t > 0 and not frozen:
                st = build(p, s, H, W)
                r = st["r"]
            else:  # downdate: stored A_i, gradient at the new residual
                st["r"] = r
            g_i = grad(st, st["r"])
            A = (w2[..., None, None] * st["A_i"]).sum(1)
            g = (w2[..., None] * g_i).sum(1)
            dp = solve(A, g)
            p = np.where(do[:, None], p + dp, p)
            if t + 1 < ntail:
                s = s + ds_update(st, dp) * do[:, None]
                r = H - geom(p, s)[0]
    return p, rem


def to_params(p, H, valid):
    """[c, eta, phi, d0, z0] in FastFit's conventions (fit3d.from_perigee + params, sign = sign of kappa)"""
    k, f, d, z0, tl = p.T
    xc = d * np.sin(f) - np.sin(f) / k
    yc = -d * np.cos(f) + np.cos(f) / k
    R = 1 / np.abs(k)
    sign = -np.sign(k)
    phi = np.arctan2(xc, -yc)
    d0 = R - np.hypot(xc, yc)
    phi = np.where(sign < 0, phi + np.pi, phi)
    d0 = np.where(sign < 0, -d0, d0)
    phi = (phi + np.pi) % (2 * np.pi) - np.pi
    return np.stack([sign / (PCA * R), np.arcsinh(tl), phi, d0, z0], 1)


def offsets(par, ff):
    dphi = (par[:, 2] - ff[:, 2] + np.pi) % (2 * np.pi) - np.pi
    return np.stack([1e4 * (par[:, 3] - ff[:, 3]), 1e4 * (par[:, 4] - ff[:, 4]), 1e6 * dphi, 100 * (np.abs(par[:, 0] / ff[:, 0]) - 1),
                     1e4 * (par[:, 1] - ff[:, 1])], 1)
