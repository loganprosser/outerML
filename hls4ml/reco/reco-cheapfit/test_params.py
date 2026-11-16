import numpy as np
import engine as E, fits as FT
F3 = FT.F3
Z = np.load("hls4ml/reco/reco-cheapfit/cache_test_disp.npz")
n = 3000
H, valid, p0, ff = Z["H"][:n], Z["n"][:n, None] > np.arange(12), Z["p0"][:n], Z["ff"][:n]
par = E.to_params(p0, H, valid)
bad = 0; mx = 0
for i in range(n):
    k = int(Z["n"][i]); ref = F3.params(H[i,:k], *F3.from_perigee(p0[i]))
    d = np.abs(par[i]-ref); d[2] = abs((par[i,2]-ref[2]+np.pi)%(2*np.pi)-np.pi)
    mx = max(mx, d.max()); bad += d.max() > 1e-9
print("max abs diff", mx, "bad", bad)
