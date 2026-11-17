"""Check: our row '0 W raw stubs' (module-table geometry covariance, raw stub positions, W fit, no removal) vs kf-compare's plain W (offline rechit covariance) per muon.
Expected: identical up to float noise because the offline covariance equals pitch/sqrt12 x length/sqrt12 rotated by the module axes (build_tables.py: rel diff 3e-7)."""
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
KC = Path("/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/kf-compare")
for n in "AB":
    a = np.load(HERE / f"hol_{n}_steps.npz")
    k = np.load(KC / f"kfc_{n}.npz")
    assert np.array_equal(a["evt"], k["evt"]) and np.array_equal(a["tp"], k["tp"])
    for c, name in ((0, "beam"), (1, "free")):
        x, y = a["res"][:, c, 0], k["res"][:, c, 0]
        both = np.isfinite(x).all(1) & np.isfinite(y).all(1)
        d = np.abs(x - y)[both]
        rel = d / np.maximum(np.abs(y[both]), 1e-9)
        print(n, name, "muons", int(both.sum()), "of", len(x), "| max abs diff per param (c, eta, phi, d0, z0):", d.max(0), "| 99.9pct rel diff", np.percentile(rel, 99.9, axis=0))
