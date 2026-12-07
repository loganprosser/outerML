"""manual-gigafitter/stubs: ../gf.py (hits -> FastFit seed -> 2 weighted Gauss-Newton steps, batched torch float64) on the official-stub hits of dump_stubs.py.
Imports gf.py and replaces only what must change (functions of the gf module are looked up at call time, so the replacements reach plain(), cache(), Pipe):
  gf.errors   report errors in kf-holistic report.errs() conventions on the GLOBAL frame (d0 um = 1e4 (d0 + d0h), z0 mm, phi mrad, pT % of pT, eta 1e-4), truth from the stub dump (d0h, z0h, phi_t, pt, eta_t)
  gf.normal   beam mode: the beam line as one more measurement, perigee d = 0 +- 10 um (fitlib.BS = 1e-3 cm; kf-holistic's beam-line row, kf-nn K4c's beam row) added to the normal equations of every Gauss-Newton step
  gf.NS       number of hit slots = the largest stub count of the samples (set_ns)
Free mode = no beam line (5 free parameters, d0 cells)."""
import json
import math
from pathlib import Path

import numpy as np
import torch

import gf as G

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
f64 = torch.float64
K_FF, BS = G.K_FF, 1e-3
STATE = dict(beam=False)
_normal0 = G.normal
_E2 = torch.zeros(5, dtype=f64)
_E2[2] = 1.0


def normal(p, s, h, W, mk, est):
    Np, bp, Nps, Nss, bs, chi = _normal0(p, s, h, W, mk, est)
    if STATE["beam"]:  # measurement d = 0 +- BS: residual -d / BS, Jacobian 1 on d
        e = _E2.to(p.device)
        Np = Np + torch.diag_embed(e / BS ** 2).expand_as(Np)
        bp = bp - p[:, 2:3] * e / BS ** 2
        chi = chi + (p[:, 2] / BS) ** 2
    return Np, bp, Nps, Nss, bs, chi


def errors(p, b):
    """perigee (kappa, phi0, d, z0, tanl) -> errors in report units (kf-holistic errs: d0 = -d, c = -kappa / K_FF, 1/|c| = K_FF / |kappa|)"""
    return torch.stack([1e4 * (-p[:, 2] + b["d0h"]), 10 * (p[:, 3] - b["z0h"]), 1e3 * G.wrap(p[:, 1] - b["phi_t"]), 100 * (K_FF / p[:, 0].abs() / b["pt"] - 1),
                        1e4 * (torch.asinh(p[:, 4]) - b["eta_t"])], 1)


def params(p):
    """perigee -> (c, eta, phi, d0, z0) as fitlib.params / kf-holistic"""
    return torch.stack([-p[:, 0] / K_FF, torch.asinh(p[:, 4]), p[:, 1], -p[:, 2], p[:, 3]], 1)


G.normal, G.errors = normal, errors


def set_beam(beam):
    STATE["beam"] = bool(beam)


def ns_all():
    """largest stub count over all dumps (ns.json written by run_gigafit.py --ns)"""
    f = HERE / "ns.json"
    return json.load(open(f))["NS"] if f.exists() else max(int(np.load(p)["mk"].shape[1]) for p in DATA.glob("*_[01].npz"))


def set_ns(ns):
    G.NS = ns


def load(name, ver="hl", ns=None, dev="cpu", limit=None):
    """data/NAME.npz -> batch dict (float64 tensors, padded to ns slots as ../dump.py: h 0, mask 0, axes identity, variances 1) + meta (numpy)"""
    D = np.load(DATA / f"{name}.npz")
    ns = ns or G.NS
    n = D["hr"].shape[1]
    assert ns >= n, (name, ns, n)
    sl = slice(None, limit)

    def pad(a, fill):
        a = a[sl]
        if ns == n:
            return a
        out = np.broadcast_to(np.asarray(fill, a.dtype), (len(a), ns) + a.shape[2:]).copy()
        out[:, :n] = a
        return out

    b = dict(h=pad(D[ver], 0.0), mk=pad(D["mk"], 0.0), U=pad(D["U"], np.eye(3)), lam=pad(D["lam"], 1.0), radl=pad(D["radl"], 0.0))
    b = {k: torch.tensor(v, dtype=f64, device=dev) for k, v in b.items()}
    for k, kk in (("d0h", "d0h"), ("z0h", "z0h"), ("phi_t", "phi"), ("pt", "pt"), ("eta_t", "eta")):
        b[k] = torch.tensor(D[kk][sl], dtype=f64, device=dev)
    meta = {k: D[k][sl] for k in ("evt", "tp", "q", "pt", "eta", "phi", "d0h", "z0h", "samp", "nst")}
    return b, meta


def run_fit(b, beam, chunk=8192):
    """plain gigafit (FastFit seed + 2 weighted GN steps) on every track -> perigee p [N,5], params (c, eta, phi, d0, z0), errors, predicted sigmas (report units), chi2"""
    set_beam(beam)
    out = {k: [] for k in ("p", "par", "e", "sig", "chi")}
    n = len(b["h"])
    with torch.no_grad():
        for i in range(0, n, chunk):
            c = G.sub(b, slice(i, min(i + chunk, n)))
            p, C, chi, s = G.plain(c)
            for k, v in (("p", p), ("par", params(p)), ("e", errors(p, c)), ("sig", G.sigmas(p, C)), ("chi", chi)):
                out[k].append(v.cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def plain_n(b, beam, nstep):
    """the same fit with nstep Gauss-Newton steps (convergence check)"""
    set_beam(beam)
    p, s = G.seed(b["h"], b["mk"])
    W = G.wmat(b["U"], b["lam"])
    for _ in range(nstep):
        p, s = G.gn(p, s, b["h"], W, b["mk"], None)
    Np, _, _, _, _, chi = G.normal(p, s, b["h"], W, b["mk"], None)
    return p, G.solve(Np, torch.zeros_like(p))[1], chi, s
