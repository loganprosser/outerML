"""Reproduction of the official L1 KF by the python port: per muon, port vs official output (pt, eta, phi, z0, d0).
Usage: check_port.py FILE_TAG [FILE_TAG..]   (imp_{A,B}_TAG.npz)"""
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
tags = sys.argv[1:]
IPR_H, X_OUT, ST_R = 3.8112 * 2.99792458e10 / 1e13, 0.0114192, 1.0449e-6
def quantised(P, toff=0.5):
    """official output quantisation (HybridFit.cc:~150, Tracklet setFitPars; grids measured on the official values, centre of the bin): rinv step 1.0449e-6 1/cm, tanL 1/512, z0 120/2048 cm, d0 0.0024414 cm"""
    ri = (np.floor(IPR_H * np.abs(P[:, 0]) / ST_R) + 0.5) * ST_R
    tl = (np.floor(P[:, 3] * 512) + toff) / 512
    return dict(pt=X_OUT / ri, eta=np.arcsinh(tl), phi=P[:, 1], z0=(np.floor(P[:, 2] / 0.05859375) + 0.5) * 0.05859375, d0=(np.floor(P[:, 4] / 0.0024414) + 0.5) * 0.0024414)
TOFF = float(__import__("os").environ.get("TOFF", 0.5))
for c, mode in ((0, "beam (4 par)"), (1, "free (5 par)")):
    D = {}
    for n in "AB":
        for t in tags:
            f = np.load(HERE / f"imp_{n}_{t}.npz")
            for k in ("port", "off0_pt", "off0_eta", "off0_phi", "off0_z0", "off0_d0", "off1_pt", "off1_eta", "off1_phi", "off1_z0", "off1_d0", "pt"):
                D.setdefault(k, []).append(f[k])
    D = {k: np.concatenate(v) for k, v in D.items()}
    off = {p: D[f"off{c}_{p}"] for p in ("pt", "eta", "phi", "z0", "d0")}
    for r, name in enumerate(f["portrows"]):
        P = D["port"][:, c, r]
        mine = quantised(P, TOFF)
        ok = np.isfinite(off["pt"]) & np.isfinite(P).all(1)
        print(f"\n== {mode} | {name} | {ok.sum()} muons with official track and port result")
        for p in ("pt", "eta", "phi", "z0", "d0"):
            a, b = mine[p][ok], off[p][ok]
            if p == "phi":
                d = (a - b + np.pi) % (2 * np.pi) - np.pi
            else:
                d = a - b
            # relative to official value, plus absolute differences in physical units
            rel = np.abs(d) / np.maximum(np.abs(b), 1e-12)
            unit = dict(pt="% of pt", eta="1e-4", phi="mrad", z0="mm", d0="um")[p]
            sc = dict(pt=100 / np.abs(b), eta=1e4, phi=1e3, z0=10, d0=1e4)[p]
            ad = np.abs(d) * sc
            print(f"{p:3s}: frac rel<1e-3 {np.mean(rel < 1e-3):.3f} | median |diff| {np.median(ad):.4g} {unit} | 90% {np.percentile(ad, 90):.4g} | 99% {np.percentile(ad, 99):.4g} | max {ad.max():.4g} | median signed diff {np.median(d * sc):+.4g}")
