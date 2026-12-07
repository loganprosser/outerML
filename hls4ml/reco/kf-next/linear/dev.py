import sys, numpy as np, time
import lin
from evaluate_stubs import s68
BINS=[2,5,10,30,65,100,135,1e9]
def rep(d, P, tag, pars=("pt","z0","phi","eta")):
    c,eta,phi,d0,z0=P.T
    wrap=lambda a:(a+np.pi)%(2*np.pi)-np.pi
    e=dict(d0=1e4*(d0+d["d0h"]),z0=10*(z0-d["z0h"]),phi=1e3*wrap(phi-d["phi"]),pt=100*(1/np.abs(c)/d["pt"]-1),eta=1e4*(eta-d["eta"]))
    ok=np.isfinite(P).all(1)
    out=[]
    for p in pars:
        out.append(p+" "+" ".join("%.4g"%s68(e[p][ok&(d["pt"]>=BINS[b])&(d["pt"]<BINS[b+1])]) for b in (0,2,4,6)))
    print(tag, "|", " | ".join(out), flush=True)
if __name__=="__main__":
    mode=sys.argv[1]; kw=eval(sys.argv[2]) if len(sys.argv)>2 else {}
    tr=lin.load("tr_0" if mode=="beam" else "w_1"); te=lin.load("g17_0" if mode=="beam" else "g17_1")
    keep=((tr["evt"]//7)%10!=0)
    t=time.time(); m=lin.Lin(**kw).train(tr,mode=="beam",keep); print("train %.0fs"%(time.time()-t), m.nsec)
    rep(te,m.predict(te),str(kw),("pt","z0","phi","eta") if mode=="beam" else ("d0",))
