import numpy as np, torch, gf, kfr
b,_=gf.load("/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/manual-gigafitter/data/test_disp.npz","cpu"); b=gf.sub(b,slice(0,3000))
with torch.no_grad():
  for a in (dict(model="official",n_lin=2,exact=True),dict(model="official",n_lin=2),dict(model="improved",n_lin=2)):
    p,C=kfr.filt(b,**a); e=gf.errors(p,b).numpy(); print(a,{k:round(gf.s68(e[:,i]),4) for i,k in enumerate(gf.PAR)})
