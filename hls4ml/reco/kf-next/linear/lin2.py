"""linear stage 2: linearization around the stage-1 estimate.  Stage 1 = lin.Lin (p = c + M x per |eta| x pattern sector, coords phi-diff, z, r).
Stage 2: reference helix from the stage-1 parameters; features = residuals of the stubs from it (tangential t_i [cm], z dz_i [cm]);
correction dp = c_k + M_k [t, dz] per sector k = |eta| bin x pattern x curvature bin of stage 1.  Constants trained on training muons only."""
import numpy as np
import lin
BC = 0.299792458 * 3.8 / 100  # 1/cm per 1/GeV
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
CE = {6: np.array([1 / 100, 1 / 30, 1 / 10, 1 / 5, 1 / 3])}


def resid(d, P, pr, zs, use_d0=True):
    """P [n,5] (kappa, tanl folded, dphi, d0, z0 folded) -> [n,12] (t_i, dz_i) with 0 for missing slots"""
    h, mk = d["hl"].astype(np.float64), d["mk"] > 0
    r = np.hypot(h[..., 0], h[..., 1]); ph = np.arctan2(h[..., 1], h[..., 0])
    k, tl, dphi, d0, z0 = (P[:, j][:, None] for j in range(5))
    u = np.clip(BC * k * r / 2, -0.99, 0.99)
    pref = pr[:, None] + dphi - np.arcsin(u) + (d0 / np.maximum(r, 1e-3) if use_d0 else 0)
    t = r * wrap(ph - pref)
    s = r * np.arcsin(u) / np.where(np.abs(u) < 1e-9, 1, u)
    s = np.where(np.abs(u) < 1e-9, r, s)
    dz = h[..., 2] * zs[:, None] - (z0 + tl * s)
    return np.concatenate([np.where(mk, t, 0), np.where(mk, dz, 0)], 1)


def classes(d, ez=(0.05, 5.0), et=(100.0,), er=()):
    """per-stub module class from the stub's own error ellipse (z error [mm], tangential error [um]); code over the 6 slots (0 = no stub)"""
    h, mk = d["hl"].astype(np.float64), d["mk"] > 0
    ph = np.arctan2(h[..., 1], h[..., 0]); t = np.stack([-np.sin(ph), np.cos(ph)], -1)
    U, lam = d["U"].astype(np.float64), d["lam"].astype(np.float64)
    pj = np.einsum('nsij,nsi->nsj', U[..., :2, :], t)
    st = 1e4 * np.sqrt((lam * pj ** 2).sum(-1)); sz = 10 * np.sqrt((lam * U[..., 2, :] ** 2).sum(-1))
    rh = np.stack([np.cos(ph), np.sin(ph)], -1)
    pr_ = np.einsum('nsij,nsi->nsj', U[..., :2, :], rh)
    sr = 10 * np.sqrt((lam * pr_ ** 2).sum(-1))  # radial error [mm]
    c = np.where(mk, (np.digitize(sz, ez) * (len(et) + 1) + np.digitize(st, et)) * (len(er) + 1) + np.digitize(sr, er) + 1, 0).astype(np.int64)
    base = (len(ez) + 1) * (len(et) + 1) * (len(er) + 1) + 1
    return sum(c[:, i] * base ** i for i in range(6))


def sec2(eta, pat, k1, de, nk):
    kb = np.minimum(np.searchsorted(CE[6], np.abs(k1)), 5) if nk else 0
    kb = kb if nk != 2 else (np.abs(k1) > 1 / 30)  # nk=2: two curvature classes
    return ((pat * 64 + np.minimum((eta / de).astype(int), int(2.5 / de) - 1)) * 6 + kb) * 2 + (k1 > 0 if nk == 6 else 0)


class Lin2:
    def __init__(self, de1=0.2, de2=0.2, qphi=0.1, wk=True, use_d0=True, ridge=1e-8, ez=(0.05, 5.0), et=(100.0,), nmin=30, nst=1, nk=6, nr=0, er=(), wls=0, free=False, wf=0, c0t=(3e-3)**2, c0z=(0.04)**2):
        self.de1, self.de2, self.qphi, self.wk, self.use_d0, self.ridge, self.ez, self.et, self.nmin, self.nst, self.nk, self.nr, self.er, self.wls, self.free, self.wf, self.c0t, self.c0z = de1, de2, qphi, wk, use_d0, ridge, ez, et, nmin, nst, nk, nr, er, wls, free, wf, c0t, c0z

    def _s1(self, d, train=None, keep=None):
        X, pr, zs, eta, _ = lin.feats(d, "pzr", self.qphi)
        pat = classes(d, self.ez, self.et, self.er)
        sec = sec2(eta, pat, 0, self.de1, 0)
        if train is not None:
            m = keep
            self.W1 = lin.fit_sectors(X[m], train(pr, zs)[m], sec[m])
        P = lin.predict(X, 5, sec, self.W1)
        return np.nan_to_num(P), pr, zs, eta, pat, X

    def _stage(self, d, P, pr, zs, eta, pat, k):
        R = resid(d, P, pr, zs, self.use_d0)
        if self.wf:
            import oracle
            _, _, C11, _, C22 = oracle.rho_cov(d, P, pr, zs)
            mk = d["mk"] > 0
            u = np.concatenate([np.where(mk, np.minimum(1.0, self.c0t / np.maximum(C11, 1e-12)), 0), np.where(mk, np.minimum(1.0, self.c0z / np.maximum(C22, 1e-12)), 0)], 1)
            R = np.concatenate([R, R * u] if self.wf == 1 else [R * u], 1)
        if self.wls:
            import oracle
            dp = oracle.step(d, P, pr, zs, self.free) - P
            R = np.concatenate([R, dp], 1)
        if self.nr:
            h = d["hl"].astype(np.float64); r = np.hypot(h[..., 0], h[..., 1]); r2 = np.concatenate([r, r], 1) / 100
            R = np.concatenate([R] + [R * r2 ** j for j in range(1, self.nr + 1)], 1)  # first-order (nr=1) geometry correction: M_i + M'_i r_i
        return R, sec2(eta, pat, P[:, 0], self.de2, self.nk)

    def train(self, d, keep=None):
        keep0 = np.ones(len(d["pt"]), bool) if keep is None else keep
        P, pr, zs, eta, pat, _ = self._s1(d, lambda pr, zs: lin.targets(d, pr, zs, 1), keep0)
        T = lin.targets(d, pr, zs, 1)
        self.W2, self.nsec = [], [len(self.W1)]
        for k in range(self.nst):
            Y = T - P; Y[:, 2] = wrap(Y[:, 2])
            R, s2 = self._stage(d, P, pr, zs, eta, pat, k)
            u, cnt = np.unique(s2[keep0], return_counts=True)
            kk = keep0 & np.isin(s2, u[cnt >= self.nmin])
            w = 1 / np.maximum(np.abs(P[:, 0]), 1e-2) ** 2 if self.wk else None
            W = lin.fit_sectors(R[kk], Y[kk], s2[kk], None if w is None else w[kk], self.ridge)
            self.W2.append(W); self.nsec.append(len(W))
            C = lin.predict(R, 5, s2, W)
            P = P + np.where(np.isfinite(C), C, 0)
        self.nconst = sum(v.size for v in self.W1.values()) + sum(v.size for W in self.W2 for v in W.values())
        return self

    def predict(self, d):
        P, pr, zs, eta, pat, _ = self._s1(d)
        self.unseen = 0.0
        for k, W in enumerate(self.W2):
            R, s2 = self._stage(d, P, pr, zs, eta, pat, k)
            C = lin.predict(R, 5, s2, W)
            self.unseen = max(self.unseen, float(np.mean(~np.isfinite(C[:, 0]))))
            P = P + np.where(np.isfinite(C), C, 0)  # unseen sector: keep the previous estimate (rate reported)
        c, tl, dphi, d0, z0 = P.T
        return np.stack([c, np.arcsinh(tl * zs), pr + dphi, d0, z0 * zs], 1)
