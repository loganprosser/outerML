"""engine vs lin.fit_odr (200 test tracks) and params conversion vs fit3d"""
import numpy as np, sys
import engine as E
import lin as L, fits as FT
F3 = FT.F3
Z = np.load("hls4ml/reco/reco-cheapfit/cache_test_disp.npz")
n = 200
H, C, valid, p0, s0, ff = Z["H"][:n], Z["C"][:n], Z["n"][:n, None] > np.arange(12), Z["p0"][:n], Z["s0"][:n], Z["ff"][:n]
W = E.whitener(C) * valid[..., None, None]
for nm, rem in ((2, True), (3, False)):
    p, rm = E.fit(H, W, valid, p0, s0, nmain=nm, removal=rem)
    par = E.to_params(p, H, valid)
    dif = []
    for i in range(n):
        k = int(Z["n"][i])
        q = L.fit_odr(H[i, :k], C[i, :k], p0[i], nm, rem)
        ref = F3.params(H[i, :k], *F3.from_perigee(q))
        dif.append((np.abs(F3.params(H[i,:k], *F3.from_perigee(p[i]))[[0,1,3,4]] - ref[[0,1,3,4]]) / (np.abs(ref[[0,1,3,4]]) + 1e-9)).max())
        if i == 0: print("ref", ref, "mine", par[0])
    dif = np.array(dif)
    print(nm, rem, "rel diff max", dif.max(), "median", np.median(dif), "n>1e-3:", (dif > 1e-3).sum())
