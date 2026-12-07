"""diagnose the largest U2 differences to lin.py's numpy fit (one-off, cluster)"""
import numpy as np, torch
import gfu as G
te, mte = G.load("test_disp", torch.device("cpu"), "data")
n = len(te["h"])
for spec, key in (("U1", "p_u1"), ("U2", "p_u2")):
    P, SD, CH = [], [], []
    for i in range(0, n, 8192):
        c = G.sub(te, slice(i, min(i + 8192, n)))
        with torch.no_grad():
            p, C, chi, s, mk = G.plain(c, spec)
        P.append(p); SD.append(torch.sqrt(torch.diagonal(C, dim1=1, dim2=2)))
    p, sd = torch.cat(P), torch.cat(SD)
    d = ((p - torch.tensor(mte[key])).abs() / sd).max(1).values.numpy()
    print(spec, "tracks above 1e-3 / 1e-2 / 1e-1 / 1 sigma:", [(d > x).sum() for x in (1e-3, 1e-2, 1e-1, 1)], "max", d.max())
    for i in np.argsort(-d)[:5]:
        n_h = int(te["mk"][i].sum())
        print("  track", i, "diff sigma", d[i], "hits", n_h, "pt", mte["pt"][i], "eta", mte["eta"][i], "lin chi max", mte["p_u2_chi"][i] if spec == "U2" else None, "drop", mte["p_u2_drop"][i] if spec == "U2" else None,
              "sd d0 um", 1e4 * sd[i, 2].item())
