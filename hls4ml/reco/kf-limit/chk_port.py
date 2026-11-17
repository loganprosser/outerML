import numpy as np, lib as L
p=np.load(L.HERE/"pull_B_test.npz"); im=np.load(L.RECO/"kf-improve"/"imp_B_main.npz")
ref=im["port"][:200,:,0,:5]; mine=p["port"][:,:,:5]
d=np.nanmax(np.abs(ref-mine),axis=(0)); print("max abs diff port vs kf-improve P0 [coll, 5]:\n", d)
print("sig_off beam first 3", p["sig_off"][:3,0]); print("sig_our beam first 3", p["sig_our"][:3,0])
