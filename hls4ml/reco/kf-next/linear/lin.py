"""linear: trained linearized track fit on the official L1 stubs. p = c_k + M_k x per sector k (|eta| bin x hit pattern [x curvature bin in stage 2]).
x = stub coordinates in a frame rotated to the phi of the last stub: (y', z, x') per stub (z folded to z>0). Pure numpy."""
import numpy as np

D = "/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/manual-gigafitter/stubs/data/"
CEDGE = np.array([1 / 100, 1 / 30, 1 / 10, 1 / 5, 1 / 3])  # |kappa| edges [1/GeV] of stage 2 (pT 100, 30, 10, 5, 3 GeV)


def load(name):
    d = np.load(D + name + ".npz")
    return {k: d[k] for k in ("hl", "mk", "evt", "q", "pt", "eta", "phi", "d0h", "z0h", "U", "lam")}


def feats(d, coord="yzx", qphi=0.0):
    """-> X [n,F], phi_ref, zsign, eta seed, pattern id"""
    h, mk = d["hl"].astype(np.float64), d["mk"] > 0
    n = len(h)
    last = (np.where(mk, np.arange(6), -1)).max(1)
    hl = h[np.arange(n), last]
    pr = np.arctan2(hl[:, 1], hl[:, 0])
    if qphi:
        pr = np.round(pr / qphi) * qphi  # quantized frame: the last stub's own noise stays in the features
    c, s = np.cos(pr)[:, None], np.sin(pr)[:, None]
    xp, yp = h[..., 0] * c + h[..., 1] * s, -h[..., 0] * s + h[..., 1] * c
    zs = np.where(hl[:, 2] < 0, -1.0, 1.0)
    z = h[..., 2] * zs[:, None]
    wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
    cols = dict(y=yp, z=z, x=xp, p=wrap(np.arctan2(h[..., 1], h[..., 0]) - pr[:, None]), r=np.hypot(h[..., 0], h[..., 1]))
    X = np.concatenate([np.where(mk, cols[k], 0.0) for k in coord], 1)
    eta = np.abs(np.arcsinh(hl[:, 2] / np.hypot(hl[:, 0], hl[:, 1])))
    pat = (mk[:, 5] * 1 + mk[:, 4] * 2).astype(int)  # 0: 4 stubs, 2: 5, 3: 6  (slots filled in order)
    return X, pr, zs, eta, pat


def targets(d, pr, zs, beam):
    wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
    return np.stack([d["q"] / d["pt"], np.sinh(d["eta"]) * zs, wrap(d["phi"] - pr), -d["d0h"], d["z0h"] * zs], 1)  # kappa, tan(lambda), dphi, d0 (sign as harness), z0


def sector(eta, pat, k1, de, stage):
    s = np.minimum((eta / de).astype(int), int(2.5 / de) - 1) * 4 + pat
    if stage == 2:
        s = s * 12 + np.minimum(np.searchsorted(CEDGE, np.abs(k1)), 5) * 2 + (k1 > 0)
    return s


def fit_sectors(X, Y, sec, w=None, ridge=1e-6):
    """-> dict sector -> W [F+1, ntargets]"""
    out = {}
    order = np.argsort(sec, kind="stable")
    ss = sec[order]
    cut = np.flatnonzero(np.diff(ss)) + 1
    for idx in np.split(order, cut):
        k = sec[idx[0]]
        Xs = X[idx]
        m0 = Xs.mean(0)
        sd = Xs.std(0)
        sd = np.where(sd > 1e-9, sd, 1.0)
        An = (Xs - m0) / sd
        sw = np.ones(len(idx)) if w is None else np.sqrt(w[idx])
        Y0 = (Y[idx] * sw[:, None]).sum(0) / (sw ** 2).sum()  # weighted mean target
        G = (An * sw[:, None]).T @ (An * sw[:, None]) + ridge * len(idx) * np.eye(An.shape[1])
        B = np.linalg.solve(G, (An * sw[:, None]).T @ ((Y[idx] - Y0) * sw[:, None])) / sd[:, None]
        out[k] = np.vstack([B, Y0 - m0 @ B])
    return out


def predict(X, Y0, sec, W, fallback=None):
    P = np.full((len(X), Y0), np.nan)
    A = np.hstack([X, np.ones((len(X), 1))])
    for k in np.unique(sec):
        m = sec == k
        if k in W:
            P[m] = A[m] @ W[k]
    return P


class Lin:
    def __init__(self, de=0.1, stages=1, coord="pzr", wpt=False, qphi=0.1):
        self.de, self.stages, self.coord, self.wpt, self.qphi = de, stages, coord, wpt, qphi

    def _prep(self, d):
        X, pr, zs, eta, pat = feats(d, self.coord, self.qphi)
        return X, pr, zs, eta, pat

    def train(self, d, beam, keep=None):
        X, pr, zs, eta, pat = self._prep(d)
        Y = targets(d, pr, zs, beam)
        m = np.ones(len(X), bool) if keep is None else keep
        w = d["pt"] ** 2 if self.wpt else None
        self.W = []
        k1 = np.zeros(len(X))
        for st in range(1, self.stages + 1):
            sec = sector(eta, pat, k1, self.de, st)
            W = fit_sectors(X[m], Y[m], sec[m], None if w is None else w[m])
            self.W.append(W)
            if st < self.stages:
                k1 = predict(X, 5, sec, W)[:, 0]
                k1 = np.nan_to_num(k1)
        self.nsec = [len(W) for W in self.W]
        return self

    def predict(self, d):
        """-> P [n,5] = (c, eta, phi, d0, z0) in harness convention"""
        X, pr, zs, eta, pat = self._prep(d)
        k1 = np.zeros(len(X))
        for st in range(1, self.stages + 1):
            sec = sector(eta, pat, k1, self.de, st)
            P = predict(X, 5, sec, self.W[st - 1])
            k1 = np.nan_to_num(P[:, 0])
        c, tl, dphi, d0, z0 = P.T
        return np.stack([c, np.arcsinh(tl * zs), pr + dphi, d0, z0 * zs], 1)

    def mults(self, nh=6):
        F = nh * len(self.coord)
        return 5 * F * 1 * self.stages  # ponytail: 5 targets x F mults x stages (sector select / rotation excluded here, counted in cost())
