"""Variant d: linearised fit with precomputed gain matrices.  delta_p = K r, K = (J^T P J)^-1 J^T P from a table binned by
(measurement pattern [, bend-exact flags], |eta| bin of the seed, |kappa| (pT) bin of the seed, charge).  K is the mean over the training tracks of
the bin of each track's own gain matrix, in the frame rotated by the seed phi0 (r' = R(-phi0) r).  Passes: p <- p + K r(p) (residual at the current p,
arc lengths fixed at the seed's).  P = W_eff (hit information, arc length eliminated) or, with scattering, P = V^-1 - V^-1 S (S^T V^-1 S)^-1 S^T V^-1
with V = C + Highland covariance of the bin's pT (kink after every measurement, bending and dip plane).
Removal: no scattering -> exact leave-one-out downdate with tabulated K_j (5x3) and J_j (3x5): p -= K_j (I - J_j K_j)^-1 r_j;
         scattering   -> tables K^(-j) for the module removed (one more pass with it)."""
import numpy as np
import engine as E

CUT = E.CUT
DIV = 4


def rotation(f0):
    c, s = np.cos(f0), np.sin(f0)
    R = np.zeros((len(f0), 3, 3))
    R[:, 0, 0], R[:, 0, 1], R[:, 1, 0], R[:, 1, 1], R[:, 2, 2] = c, s, -s, c, 1.0
    return R


def local_axes(X):
    """[N,m,3,2] unit vectors (u: precise pitch axis, v: coarse strip axis) of every measurement from its information matrix, sign fixed
    (u . tangential > 0; v . z > 0 for barrel-like v, v . radial > 0 for endcap-like v)"""
    lam, U = np.linalg.eigh(X["W"] + 1e-12 * np.eye(3))
    v, u = U[..., :, 0], U[..., :, 1]
    H = X["H"]
    tang = np.stack([-H[..., 1], H[..., 0], 0 * H[..., 0]], -1)
    rad = np.stack([H[..., 0], H[..., 1], 0 * H[..., 0]], -1)
    u = u * np.where((u * tang).sum(-1) < 0, -1.0, 1.0)[..., None]
    vz = np.abs(v[..., 2]) > np.abs((v * rad).sum(-1)) / np.maximum(np.linalg.norm(rad, axis=-1), 1e-9)
    sg = np.where(vz, np.sign(v[..., 2]), np.sign((v * rad).sum(-1)))
    v = v * np.where(sg == 0, 1.0, sg)[..., None]
    nn = U[..., :, 2]
    nn = nn * np.where((nn * H).sum(-1) < 0, -1.0, 1.0)[..., None]
    return np.stack([u, v, nn], -1) * X["valid"][..., None, None]


def pc_resid(p, X, U):
    """residual at the module-plane crossing in the local (u, v) axes: s* = s0 + n.(h - P)/(n.js), r_pc = h - P(s*)"""
    P, js, _ = E.geom(p, X["s0"])
    r = X["H"] - P
    n = U[..., 2]
    ds = (n * r).sum(-1) / np.where(np.abs((n * js).sum(-1)) > 1e-6, (n * js).sum(-1), 1e-6)
    r = r - js * ds[..., None]
    return np.einsum("nhij,nhi->nhj", U[..., :2], r)


def theta0(radl, z, pt, tl):
    path = np.sqrt(1 + tl * tl)[:, None] * np.where(np.abs(z) < 120, 1.0, 1 / np.maximum(np.abs(tl), 1e-3)[:, None])
    x = np.maximum(radl * path, 1e-4)
    return 0.0136 / (pt * np.sqrt(1 + tl * tl))[:, None] * np.sqrt(x) * (1 + 0.038 * np.log(x))


def gains(X, scatter, drop=None):
    """per track: K' [N,m,5,3] (rotated frame), J' [N,m,3,5]; drop: measurement index (per track, -1 none) removed first"""
    H, W, valid = X["H"], X["W"].copy(), X["valid"].copy()
    if drop is not None:
        i = np.where(drop >= 0)[0]
        W[i, drop[i]] = 0.0
        valid[i, drop[i]] = False
    p0, s0 = X["p0"], X["s0"]
    N, m = valid.shape
    P_, js, J = E.geom(p0, s0)
    if not scatter:
        st = E.build(p0, s0, H, W)
        A = (valid[..., None, None] * st["A_i"]).sum(1) + 1e-18 * np.eye(5)
        Kt = np.einsum("nab,nhib->nhai", np.linalg.inv(A + 1e-12 * np.einsum("na,ab->nab", np.einsum("naa->na", A), np.eye(5))), st["WJ"])
    else:
        C = np.linalg.inv(np.where(valid[..., None, None], W, np.eye(3)) + 0) * valid[..., None, None]
        big = np.where(valid, 0.0, 1e8)
        V = np.zeros((N, 3 * m, 3 * m))
        pt = 0.0114 / np.abs(p0[:, 0])
        th = theta0(X["radl"], H[..., 2], pt, p0[:, 4]) * valid
        o = np.argsort(np.where(valid, s0, 1e9), 1)
        sp = np.take_along_axis(s0, o, 1)
        tn = js / np.linalg.norm(js, axis=-1, keepdims=True)
        Ls = np.sqrt(1 + p0[:, 4] ** 2)[:, None] * 1.0
        for a in range(m):
            for b in range(m):
                ia, ib = o[:, a], o[:, b]
                # scattering at measurements k (in s order) before both a and b
                acc = np.zeros(N)
                for k in range(min(a, b)):
                    ik = o[:, k]
                    acc += (th[np.arange(N), ik] ** 2) * (sp[:, a] - sp[:, k]) * (sp[:, b] - sp[:, k]) * Ls[:, 0] ** 2
                t = tn[np.arange(N), ia] + tn[np.arange(N), ib]
                t = t / np.linalg.norm(t, axis=1, keepdims=True)
                blk = acc[:, None, None] * (np.eye(3) - t[:, :, None] * t[:, None, :])
                for u in range(3):
                    for w_ in range(3):
                        V[np.arange(N), 3 * ia + u, 3 * ib + w_] += blk[:, u, w_]
        for h in range(m):
            for u in range(3):
                for w_ in range(3):
                    V[:, 3 * h + u, 3 * h + w_] += C[:, h, u, w_] + (E.EPS if u == w_ else 0) * 0
            for u in range(3):
                V[:, 3 * h + u, 3 * h + u] += big[:, h]
        Vi = np.linalg.inv(V)
        S = np.zeros((N, 3 * m, m))
        for h in range(m):
            S[:, 3 * h:3 * h + 3, h] = js[:, h] * valid[:, h, None]
        VS = Vi @ S
        Q = np.einsum("nra,nrb->nab", S, VS) + 1e-12 * np.eye(m)
        Pm = Vi - VS @ np.linalg.solve(Q, VS.transpose(0, 2, 1))
        Jm = J.reshape(N, 3 * m, 5)
        PJ = Pm @ Jm
        A = Jm.transpose(0, 2, 1) @ PJ
        A = A + 1e-12 * np.einsum("na,ab->nab", np.einsum("naa->na", A), np.eye(5))
        Kfull = np.linalg.solve(A, PJ.transpose(0, 2, 1))  # [N,5,3m]
        Kt = Kfull.reshape(N, 5, m, 3).transpose(0, 2, 1, 3)
    Kt = Kt * valid[..., None, None]
    U = local_axes(X)
    return np.einsum("nhai,nhij->nhaj", Kt, U)[..., :2], np.einsum("nhia,nhij->nhja", J, U)[:, :, :2], A


def keys(X, eta_w, edges, use_bx, level, use_type=False):
    p0 = X["p0"]
    if use_type:
        pat = (X["typ"] * X["valid"] * 10 ** np.arange(X["valid"].shape[1], dtype=np.int64)).sum(1)
    else:
        pat = (X["valid"] * (1 << np.arange(X["valid"].shape[1]))).sum(1).astype(np.int64)
    if use_bx:
        pat = pat * (1 << X["bxm"].shape[1]) + (X["bxm"] * (1 << np.arange(X["bxm"].shape[1]))).sum(1)
    k = pat * 2 + (p0[:, 0] > 0)
    if level >= 1:
        k = k * 128 + np.clip(np.floor(np.arcsinh(p0[:, 4]) / eta_w) + 64, 0, 127).astype(np.int64)
    if level >= 2:
        k = k * 16 + np.searchsorted(edges, np.abs(p0[:, 0]))
    return k


class Table:
    def __init__(self, X, scatter, removal, eta_w, npt, use_bx, min_n=3, use_type=False, avg="gain"):
        self.use_type = use_type
        self.eta_w, self.use_bx, self.scatter, self.removal = eta_w, use_bx, scatter, removal
        self.edges = np.quantile(np.abs(X["p0"][:, 0]), np.linspace(0, 1, npt + 1)[1:-1]) if npt > 1 else np.zeros(0)
        self.m = X["valid"].shape[1]
        variants = [None]
        Kr, Jr, At = gains(X, scatter)
        self.avg = avg
        self.tabs = []
        sets = [(Kr, Jr, At)]
        if removal and scatter:
            for j in range(self.m):
                d = np.where(X["valid"][:, j], j, -1)
                g_ = gains(X, True, d)
                sets.append((g_[0], None, g_[2]))
        self.levels = (2, 1, 0)  # fine (pattern, eta, pT, charge) -> pattern, eta, charge -> pattern, charge
        self.t = {}
        for lev in self.levels:
            k = keys(X, eta_w, self.edges if lev == 2 else None, use_bx, lev, use_type)
            u, inv, cnt = np.unique(k, return_inverse=True, return_counts=True)
            ok = cnt >= min_n
            tabs = []
            for K, J, A_ in sets:
                if self.avg == "info":  # K_bin = mean(A)^-1 mean(A K): the average information, not the average gain
                    B = np.einsum("nab,nhbj->nhaj", A_, K)
                    sB, sA = np.zeros((len(u),) + B.shape[1:]), np.zeros((len(u), 5, 5))
                    np.add.at(sB, inv, B)
                    np.add.at(sA, inv, A_)
                    tabs.append(np.einsum("nab,nhbj->nhaj", np.linalg.inv(sA / cnt[:, None, None] + 1e-30 * np.eye(5)), sB / cnt[:, None, None, None]))
                else:
                    s = np.zeros((len(u),) + K.shape[1:])
                    np.add.at(s, inv, K)
                    tabs.append(s / cnt[:, None, None, None])
            Jt = None
            if sets[0][1] is not None:
                Jt = np.zeros((len(u),) + Jr.shape[1:])
                np.add.at(Jt, inv, Jr)
                Jt /= cnt[:, None, None, None]
            self.t[lev] = (u, ok, tabs, Jt)
        self.entries = int(self.t[2][1].sum())
        self.entries_by_level = {lev: int(self.t[lev][1].sum()) for lev in self.levels}

    def lookup(self, X):
        n = len(X["p0"])
        idx, lev_used = np.full(n, -1), np.full(n, -1)
        for lev in self.levels:
            u, ok, _, _ = self.t[lev]
            k = keys(X, self.eta_w, self.edges if lev == 2 else None, self.use_bx, lev, self.use_type)
            pos = np.searchsorted(u, k)
            pos = np.minimum(pos, len(u) - 1)
            hit = (u[pos] == k) & ok[pos] & (idx < 0)
            idx = np.where(hit, pos, idx)
            lev_used = np.where(hit, lev, lev_used)
        return idx, lev_used


def apply(tab, X, passes=2, removal=True):
    n, m = X["valid"].shape
    idx, lev = tab.lookup(X)
    p = X["p0"].copy()
    U = local_axes(X)
    Kb = np.zeros((n, m, 5, 2))
    Jb = np.zeros((n, m, 2, 5))
    Kj = {}
    for l in tab.levels:
        sel = lev == l
        if sel.any():
            _, _, tabs, Jt = tab.t[l]
            Kb[sel] = tabs[0][idx[sel]]
            if Jt is not None:
                Jb[sel] = Jt[idx[sel]]
            Kj[l] = (sel, tabs)
    miss = lev < 0
    resid = lambda p: pc_resid(p, X, U)
    for _ in range(passes):
        p = p + np.einsum("nhai,nhi->na", Kb, resid(p))
    rem = np.full(n, -1)
    if removal:
        r = X["H"] - E.geom(p, X["s0"])[0]
        chi = np.where(X["valid"], np.einsum("nhi,nhij,nhj->nh", r, X["W"], r), -1.0)
        j = chi.argmax(1)
        do = (chi[np.arange(n), j] > CUT) & (X["valid"].sum(1) >= 5) & ~miss
        rem = np.where(do, j, -1)
        rp = resid(p)
        if not tab.scatter:
            a = np.arange(n)
            Kjj, Jjj, v = Kb[a, j], Jb[a, j], rp[a, j]
            S = np.eye(2) - Jjj @ Kjj
            x = np.linalg.solve(S + 1e-9 * np.eye(2), v[..., None])[..., 0]
            p = np.where(do[:, None], p - np.einsum("nai,ni->na", Kjj, x), p)
        else:
            Kd = np.zeros((n, m, 5, 2))
            for l, (sel, tabs) in Kj.items():
                for jj in range(m):
                    s2 = sel & do & (j == jj)
                    if s2.any():
                        Kd[s2] = tabs[1 + jj][idx[s2]]
            p = np.where(do[:, None], p + np.einsum("nhai,nhi->na", Kd, rp), p)
    p[miss] = np.nan
    return p, miss


def cost_mults(m, passes, removal, scatter, combine=0):
    per_pass = m * (5 + 3 + 3 + DIV + 1 + 3 + 6 + 10)  # P (5), n.r (3), n.js (3), 1/(n.js) (DIV), ds (1), r - js ds (3), u,v projections (6), K_loc 5x2 (10)
    c = passes * per_pass + combine
    if removal:
        c += m * (5 + 3 + 3 + DIV + 1 + 3 + 6 + 2)  # plane-crossing residual at the final p, chi2 = wu ru^2 + wv rv^2 (tabulated weights)
        c += per_pass if scatter else (20 + 6 + DIV + 10)  # downdate: I - J K (2x5x2 = 20), 2x2 solve (6 + DIV), K_j x (10)
    return c
