"""Module as one measurement (variant c).  The two sensor hits of a module -> one point on the lower sensor's plane + its information matrix.
  c1 ideal   : lower hit and upper hit, both with their full 3x3 information matrices (needs the upper cluster itself).
  c2 stub    : what the L1 stub carries: the lower cluster (3D) and the bend = upper - lower position along the strip pitch (x_u = x_l + bend).
               The bend is exact in the half-strip units only where the stub's degraded bend identifies the half strip (cache `bx`, reco-hitmodel
               bend_exact.py); elsewhere the module is the lower cluster alone.  The upper cluster's strip-axis coordinate is not available:
               its information matrix is rank 1 along the pitch axis (middle eigenvector of C_u, class sigma).
The upper point is moved to the lower plane along the SEED track direction js (h_u' = h_u - l t / (n.t), l = n.(h_u - h_l), n = plane normal),
then W_m = W_l + W_u, h_m = W_m^-1 (W_l h_l + W_u h_u').  The bend as a direction measurement is not used on its own: the seed direction is
already 1e-3 rad, the bend 0.02 rad."""
import numpy as np
import engine as E


def modules(D, mode):
    H, C, W, valid, slot, bx = D["H"], D["C"], D["W"], D["valid"], D["slot"], D["bx"]
    N = len(H)
    Hm, Wm, vm, s0m = np.zeros((N, 6, 3)), np.zeros((N, 6, 3, 3)), np.zeros((N, 6), bool), np.zeros((N, 6))
    rl, bxm, typ = np.zeros((N, 6)), np.zeros((N, 6), bool), np.zeros((N, 6), np.int64)
    _, js, _ = E.geom(D["p0"], D["s0"])
    ar = np.arange(N)
    for k in range(6):
        hl, hu = valid & (slot == k), valid & (slot == 6 + k)
        il, iu = hl.argmax(1), hu.argmax(1)
        has_l, has_u = hl.any(1), hu.any(1)
        Hl, Wl, Cl = H[ar, il], W[ar, il], C[ar, il]
        Hu, Wu, Cu = H[ar, iu], W[ar, iu], C[ar, iu]
        t = js[ar, il]
        lam, U = np.linalg.eigh(Cl + E.EPS * np.eye(3))
        n = U[:, :, 0]
        ell = np.einsum("ni,ni->n", n, Hu - Hl)
        Hu2 = Hu - ell[:, None] * t / np.einsum("ni,ni->n", n, t)[:, None]
        if mode == "stub":
            lu, Uu = np.linalg.eigh(Cu + E.EPS * np.eye(3))
            ex = Uu[:, :, 1]
            Wu = ex[:, :, None] * ex[:, None, :] / lu[:, 1, None, None]
            Wu = Wu * (bx[ar, iu] & has_l)[:, None, None]  # exact bend only; needs the lower cluster
        Wu = Wu * has_u[:, None, None]
        Wl = Wl * has_l[:, None, None]
        Ws = Wl + Wu
        rhs = np.einsum("nij,nj->ni", Wl, Hl) + np.einsum("nij,nj->ni", Wu, Hu2)
        ok = has_l | (has_u & (mode == "ideal"))
        Hm[:, k] = np.einsum("nij,nj->ni", np.linalg.pinv(Ws), rhs)
        Wm[:, k] = Ws * ok[:, None, None]
        vm[:, k] = ok
        s0m[:, k] = np.where(has_l, D["s0"][ar, il], D["s0"][ar, iu])
        typ[:, k] = np.where(has_l, D["cls"][ar, il] // 3 + 1, np.where(has_u, D["cls"][ar, iu] // 3 + 1, 0))
        rl[:, k] = np.where(has_l, D["radl"][ar, il], D["radl"][ar, iu])
        bxm[:, k] = bx[ar, iu] & has_u & has_l
    return dict(H=Hm, W=Wm, valid=vm, s0=s0m, p0=D["p0"], radl=rl, bxm=bxm, typ=typ)


def hit_slots(D):
    """the 12-hit data scattered into fixed slots (sensor*6 + layer slot) so that gain-matrix columns mean the same hit"""
    N = len(D["H"])
    ar = np.arange(N)[:, None]
    sl = np.where(D["valid"], D["slot"], 0)
    out = dict(H=np.zeros((N, 12, 3)), W=np.zeros((N, 12, 3, 3)), valid=np.zeros((N, 12), bool), s0=np.zeros((N, 12)), radl=np.zeros((N, 12)),
               bxm=np.zeros((N, 12), bool), p0=D["p0"], typ=np.zeros((N, 12), np.int64))
    v = D["valid"]
    for key, src in (("H", D["H"]), ("W", D["W"]), ("s0", D["s0"]), ("radl", D["radl"]), ("bxm", D["bx"]), ("typ", D["cls"] // 3 + 1)):
        out[key][ar, sl] = np.where(v.reshape(v.shape + (1,) * (src.ndim - 2)), src, out[key][ar, sl])
    out["valid"][ar, sl] = v
    return out
