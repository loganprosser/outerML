"""manual-gigafitter: median of (reco - sim) hit position [um] across / along the strips per hit class, test_prompt (same matching as explain.measured).
-> hit_bias.json. Run through run.sh."""
import json

import numpy as np

import explain as X

D = np.load(X.HERE / "data" / "test_prompt.npz")
D = {k: D[k].astype(np.float64) for k in ("h", "U", "lam", "mk")}
import fits as FT  # noqa: E402  (on run.sh's path, as in explain.measured)

snn = FT.D.module("snn_train", X.O / "small-NN" / "z0d0_64x64" / "train.py")
va = snn.load("direct", "ff_only", cols=[3])[2]
R = np.load(X.O / "hls4ml" / "reco" / "reco-hits" / "reco_hits.npz")
nh = (R["reco"][:, :, 0] != -999).sum(1)
reco, sim = R["reco"][nh >= 3][va], R["sim"][nh >= 3][va]
du = np.full(D["mk"].shape + (2,), np.nan)
for i in range(len(reco)):
    v = reco[i, :, 0] != -999
    o = np.argsort(np.linalg.norm(reco[i][v], axis=1))
    n = v.sum()
    assert np.allclose(reco[i][v][o], D["h"][i, :n]), i
    d = reco[i][v][o] - sim[i][v][o]
    U = D["U"][i, :n]
    du[i, :n] = 1e4 * np.stack([np.einsum("nk,nk->n", d, U[:, :, 1]), np.einsum("nk,nk->n", d, U[:, :, 2])], 1)  # cm -> um
mk = D["mk"] > 0
cl = np.where(mk, X.classes(D), "")
out = {c: dict(n=int((cl == c).sum()), median_across_um=float(np.median(du[..., 0][cl == c])), median_along_um=float(np.median(du[..., 1][cl == c])))
       for c in np.unique(cl[mk])}
json.dump(out, open(X.HERE / "hit_bias.json", "w"), indent=1)
print(json.dumps(out, indent=1))
