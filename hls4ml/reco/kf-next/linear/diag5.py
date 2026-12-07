import numpy as np, lin, lin2, oracle
from evaluate_stubs import s68
te=lin.load("g17_0"); tr=lin.load("tr_0"); m=lin2.Lin2(wk=False); m.train(tr,(tr["evt"]//7)%10!=0)
P1,pr,zs,eta,pat,_=m._s1(te); d=te
orig=oracle.rho_cov
cls=lin2.classes(te)
def make(mode):
    def f(dd,P,pr_,zs_):
        t,z,C11,C12,C22=orig(dd,P,pr_,zs_)
        if mode=="class":
            key=(cls*16+np.minimum((eta/0.2).astype(int),11))
            C11=C11.copy(); C22=C22.copy(); 
            for s in range(6):
                for k in np.unique(key):
                    q=(key==k)&(dd["mk"][:,s]>0)
                    if q.sum()<2: continue
                    C11[q,s]=np.median(C11[q,s]); C22[q,s]=np.median(C22[q,s])
            C12=0*C12
        return t,z,C11,C12,C22
    return f
w=lambda a:(a+np.pi)%(2*np.pi)-np.pi
for mode in ("full","class"):
    oracle.rho_cov=make(mode)
    P=oracle.step(te,P1,pr,zs,False)
    c,tl,dphi,d0,z0=P.T; e=1e3*w(pr+dphi-te["phi"]); ez=10*(z0*zs-te["z0h"])
    for a,b in ((0,.9),(.9,1.6),(1.6,3)):
        q=(te["pt"]>=135)&(abs(te["eta"])>=a)&(abs(te["eta"])<b); print(mode,a,b,"phi %.3f z0 %.2f"%(s68(e[q]),s68(ez[q])))
