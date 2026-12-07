import numpy as np, torch, gf, kfr
D=np.load("/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/manual-gigafitter/data/test_disp.npz")
b,_=gf.load("/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/manual-gigafitter/data/test_disp.npz","cpu"); n=12126; eta=D["eta"][:n]
with torch.no_grad():
  p0,C0,_,_=gf.plain(b); E={"plain":gf.errors(p0,b).numpy()}
  E["O5"]=gf.errors(kfr.filt(b,"official",2)[0],b).numpy(); E["Oexact"]=gf.errors(kfr.filt(b,"official",2,exact=True)[0],b).numpy()
  E["I2"]=gf.errors(kfr.filt(b,"improved",2,pn=True)[0],b).numpy()
for reg,m in (("barrel",eta<0.9),("trans",(eta>=0.9)&(eta<1.6)),("endcap",eta>=1.6)):
  print(reg,{k:[round(gf.s68(e[m][:,i]),3) for i in (0,1,2,3,4)] for k,e in E.items()})
