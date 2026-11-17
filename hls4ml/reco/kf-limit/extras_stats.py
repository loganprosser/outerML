import numpy as np, lib as L
for n in "AB":
    f=np.load(L.HERE/f"lim_{n}.npz"); nx=f["nextra"]
    print(n, "frac of muons with >=1 second stub (beam, free):", round(float((nx[:,0]>0).mean()),3), round(float((nx[:,1]>0).mean()),3), "mean extra stubs (beam)", round(float(nx[:,0].mean()),3))
