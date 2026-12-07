import numpy as np, lin
d=lin.load("g17_0"); n=len(d["pt"])
h=d["hl"].astype(float); mk=d["mk"]>0; U=d["U"].astype(float); lam=d["lam"].astype(float)
ph=np.arctan2(h[...,1],h[...,0]); t=np.stack([-np.sin(ph),np.cos(ph),0*ph],-1)
vt=np.einsum('nsj,nsjk,nsk->nsj',lam**0+0,U*0,U)[...,0] if False else None
# variance along t: sum_j lam_j (U[:,:,:,j]^T t)^2  ; U columns = axes -> U[...,:,j]
proj=np.einsum('nsij,nsi->nsj',U,t); vt=(lam*proj**2).sum(-1)
vz=(lam*U[...,2,:]**2).sum(-1)
r=np.hypot(h[...,0],h[...,1])
for e0,e1 in ((0,.2),(.5,.7),(1.0,1.2),(1.8,2.0)):
    m=(np.abs(d["eta"])>=e0)&(np.abs(d["eta"])<e1)
    print("eta",e0,e1,m.sum())
    for s in range(6):
        q=m&mk[:,s]
        if q.sum()<100: continue
        print(" slot",s,"frac %.2f"%(q.sum()/m.sum()),"r med %.1f [%.1f,%.1f]"%tuple(np.percentile(r[q,s],[50,5,95])),"sig_t um med %.0f [%.0f,%.0f]"%tuple(1e4*np.sqrt(np.percentile(vt[q,s],[50,5,95]))),"sig_z mm med %.2f [%.2f,%.2f]"%tuple(10*np.sqrt(np.percentile(vz[q,s],[50,5,95]))))
