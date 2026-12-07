import numpy as np, lin
wrap=lambda a:(a+np.pi)%(2*np.pi)-np.pi
BC=0.299792458*3.8/100
for name in ("g17_0","g17_1","w_1"):
    d=lin.load(name); n=20000; d={k:v[:n] for k,v in d.items()}
    h=d["hl"].astype(float); mk=d["mk"]>0
    r=np.hypot(h[...,0],h[...,1]); ph=np.arctan2(h[...,1],h[...,0])
    kap=d["q"]/d["pt"]
    for sk in (1,-1):
        for sd in (1,-1,0):
            u=BC*kap[:,None]*r/2
            pref=d["phi"][:,None]-sk*np.arcsin(np.clip(u,-.99,.99))+sd*(-d["d0h"])[:,None]/r
            t=np.where(mk,r*wrap(ph-pref),np.nan)
            print(name,"sk",sk,"sd",sd,"median |t| (um) %.1f  std %.1f"%(1e4*np.nanmedian(abs(t)),1e4*np.nanstd(t)), "d0 rms um %.0f"%(1e4*np.std(d["d0h"])))
