import sys, numpy as np, time, lin, lin2
from dev import rep
mode=sys.argv[1]; kw=eval(sys.argv[2]) if len(sys.argv)>2 else {}
tr=lin.load("tr_0" if mode=="beam" else "w_1"); te=lin.load("g17_0" if mode=="beam" else "g17_1")
keep=((tr["evt"]//7)%10!=0)
t=time.time(); m=lin2.Lin2(**kw).train(tr,keep); print("train %.0fs"%(time.time()-t), m.nsec, m.nconst)
rep(te,m.predict(te),str(kw)+" unseen %.4f"%m.unseen,("pt","z0","phi","eta") if mode=="beam" else ("d0",))
if mode=="beam":
    from evaluate_stubs import s68
    P=m.predict(te); w=lambda a:(a+np.pi)%(2*np.pi)-np.pi
    e=1e3*w(P[:,2]-te["phi"]); ez=10*(P[:,4]-te["z0h"])
    out=[]
    for a,b in ((0,.9),(.9,1.6),(1.6,3)):
        q=(te["pt"]>=135)&(abs(te["eta"])>=a)&(abs(te["eta"])<b); out.append("eta %.1f-%.1f phi %.3f z0 %.2f"%(a,b,s68(e[q]),s68(ez[q])))
    print("   >=135:"," | ".join(out))
