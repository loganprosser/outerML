import sys, pickle
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
G17 = Path("/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/l1-vs-offline/gun17/fits")
T = pickle.load(open(HERE.parent / "kf-holistic" / "modtab.pkl", "rb"))
S, tag, lim = sys.argv[1], sys.argv[2], int(sys.argv[3])
J = pickle.load(open(G17 / f"jobs_{S}.pkl", "rb"))[:lim]
f = np.load(HERE / f"imp_{S}_{tag}.npz")
for c in (0, 1):
    P = f["port"][:, c, 0]
    n2 = np.array([sum(1 for d in j["off"][c]["stubs"] if (not T[d["detId"]]["barrel"]) and not T[d["detId"]]["ps"]) if c in j["off"] else -1 for j in J])
    nd = np.array([sum(1 for d in j["off"][c]["stubs"] if not T[d["detId"]]["barrel"]) if c in j["off"] else -1 for j in J])
    ok = np.isfinite(P).all(1) & np.isfinite(f[f"off{c}_pt"])
    d_phi = ((P[:, 1] - f[f"off{c}_phi"] + np.pi) % (2 * np.pi) - np.pi) * 1e3 - 0.0077
    d_eta = (np.arcsinh(P[:, 3]) - f[f"off{c}_eta"]) * 1e4
    d_z = (P[:, 2] - f[f"off{c}_z0"]) * 10
    d_pt = (1 / np.abs(P[:, 0]) / f[f"off{c}_pt"] - 1) * 100
    d_d0 = (P[:, 4] - f[f"off{c}_d0"]) * 1e4
    for nm, m in (("no disk", nd == 0), ("disk, no 2S", (nd > 0) & (n2 == 0)), ("2S disk", n2 > 0)):
        m = m & ok
        print(f"c={c} {nm:12s} n={m.sum():4d} | rms diff: pt {np.sqrt(np.mean(d_pt[m]**2)):.3g} % (sd 68%: {np.percentile(np.abs(d_pt[m]),68):.3g}) phi {np.percentile(np.abs(d_phi[m]),68):.3g} mrad eta {np.percentile(np.abs(d_eta[m]),68):.3g}e-4 z0 {np.percentile(np.abs(d_z[m]),68):.3g} mm d0 {np.percentile(np.abs(d_d0[m]),68):.3g} um")
