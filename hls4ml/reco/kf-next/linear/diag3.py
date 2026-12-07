import numpy as np, lin
d=lin.load("tr_0"); h=d["hl"].astype(float); mk=d["mk"]>0; U=d["U"].astype(float); lam=d["lam"].astype(float)
ph=np.arctan2(h[...,1],h[...,0]); t=np.stack([-np.sin(ph),np.cos(ph),0*ph],-1)
proj=np.einsum('nsij,nsi->nsj',U,t); vt=(lam*proj**2).sum(-1); vz=(lam*U[...,2,:]**2).sum(-1)
st=1e4*np.sqrt(vt); sz=10*np.sqrt(vz)
print("sig_t quantiles",np.percentile(st[mk],[1,10,30,50,70,90,99]).round(0))
print("sig_z quantiles",np.percentile(sz[mk],[1,10,30,50,70,90,99]).round(3))
for ez,et in (([.05,1,5],[35,100,300]),([1],[100]),([.05,5],[])):
    cz=np.digitize(sz,ez); ct=np.digitize(st,et) if et else 0*cz
    c=np.where(mk,cz*(len(et)+1)+ct+1,0)
    code=(c*(np.array([ (len(ez)+1)*(len(et)+1)+1 ]**np.arange(6)))).sum(1) if False else None
    base=(len(ez)+1)*(len(et)+1)+1
    code=sum(c[:,i].astype(np.int64)*base**i for i in range(6))
    eb=np.minimum((np.abs(d["eta"])/0.2).astype(int),11)
    key=code*16+eb
    u,cnt=np.unique(key,return_counts=True)
    cs=np.sort(cnt)[::-1]
    print(ez,et,"unique patterns x eta0.2:",len(u),"cover top100 %.3f top300 %.3f top1000 %.3f; n>=200: %d (cover %.3f)"%(cs[:100].sum()/len(d["pt"]),cs[:300].sum()/len(d["pt"]),cs[:1000].sum()/len(d["pt"]),(cs>=200).sum(),cs[cs>=200].sum()/len(d["pt"])))
