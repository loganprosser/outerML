"""Variant d': tabulated Hessian, exact gradient.  Dp = A_bin^-1 g(p): g = sum_i J_i^T W_eff_i r_i(p) from the per-track seed linearisation (J_i, W_eff_i
frozen at the seed), A_bin = mean over the training tracks of the bin of the per-track normal matrix (A_bin^-1 tabulated, 0 DSP, 25 mults to apply).
Removal: A' = A_bin - A_i (frozen), g without the hit, one more solve."""
import numpy as np
import engine as E
import kgain as KG


class Hyb:
    def __init__(self, X, eta_w=0.1, npt=8, use_type=True, min_n=3):
        self.eta_w, self.use_type = eta_w, use_type
        self.edges = np.quantile(np.abs(X["p0"][:, 0]), np.linspace(0, 1, npt + 1)[1:-1]) if npt > 1 else np.zeros(0)
        st = E.build(X["p0"], X["s0"], X["H"], X["W"])
        A = (X["valid"][..., None, None] * st["A_i"]).sum(1)
        Ai = np.linalg.inv(A + 1e-12 * np.einsum('na,ab->nab', np.einsum('naa->na', A), np.eye(5)))
        A = Ai
        self.t = {}
        for lev in (2, 1, 0):
            k = KG.keys(X, eta_w, self.edges if lev == 2 else None, False, lev, use_type)
            u, inv, cnt = np.unique(k, return_inverse=True, return_counts=True)
            s = np.zeros((len(u), 5, 5))
            np.add.at(s, inv, A)
            Ab = s / cnt[:, None, None]
            self.t[lev] = (u, cnt >= min_n, Ab)
        self.entries = int(self.t[2][1].sum())

    def lookup(self, X):
        n = len(X["p0"])
        idx, lev = np.full(n, -1), np.full(n, -1)
        Ab = np.zeros((n, 5, 5))
        for l in (2, 1, 0):
            u, ok, A = self.t[l]
            k = KG.keys(X, self.eta_w, self.edges if l == 2 else None, False, l, self.use_type)
            pos = np.minimum(np.searchsorted(u, k), len(u) - 1)
            hit = (u[pos] == k) & ok[pos] & (lev < 0)
            Ab[hit] = A[pos[hit]]
            lev = np.where(hit, l, lev)
        return Ab, lev < 0


def apply(h, X, passes=2, removal=True, ntail=1):
    n = len(X["p0"])
    Ab, miss = h.lookup(X)
    Ab = np.linalg.inv(Ab + miss[:, None, None] * np.eye(5))  # tabulated mean covariance (A^-1) -> the information
    H, W, v, s0 = X["H"], X["W"], X["valid"], X["s0"]
    st = E.build(X["p0"], s0, H, W)
    p = X["p0"].copy()
    w = v.astype(float)
    for _ in range(passes):
        r = H - E.geom(p, s0)[0]
        g = (w[..., None] * E.grad(st, r)).sum(1)
        p = p + E.solve(Ab, g)
    rem = np.full(n, -1)
    if removal:
        r = H - E.geom(p, s0)[0]
        Wjs, inv = st["Wjs"], st["inv"]
        Weff = W - inv[..., None, None] * Wjs[..., :, None] * Wjs[..., None, :]
        chi = np.where(v, np.einsum("nhi,nhij,nhj->nh", r, Weff, r), -1.0)
        j = chi.argmax(1)
        a = np.arange(n)
        do = (chi[a, j] > E.CUT) & (v.sum(1) >= 5) & ~miss
        w2 = w.copy()
        w2[a[do], j[do]] = 0
        A2 = Ab - st["A_i"][a, j] * do[:, None, None]
        g = (w2[..., None] * E.grad(st, r)).sum(1)
        p = np.where(do[:, None], p + E.solve(A2, g), p)
    p[miss] = np.nan
    return p, miss
