"""reproduce kf-holistic 'final' (P2 pre-kink 0.08 at 8cm) with tails.gfit_t (no tail) on the first N muons of A and B: max abs diff of the five fit parameters"""
import sys
import numpy as np
HOL = "/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/kf-holistic"
f, N = sys.argv[1], int(sys.argv[2])
r = np.load(f)
ref = []
for n in "AB":
    h = np.load(f"{HOL}/hol_{n}_final.npz")
    ref.append(h["res"][:N, :, list(h["rows"]).index("P2 pre-kink 0.08 at 8cm")])
ref = np.concatenate(ref)
mine = r["res"][:, :, 0]
d = np.abs(mine - ref)
print("max abs diff per param (c, eta, phi, d0, z0), beam:", np.nanmax(d[:, 0], 0), " free:", np.nanmax(d[:, 1], 0), "NaN mismatch", (np.isnan(mine) != np.isnan(ref)).sum())
