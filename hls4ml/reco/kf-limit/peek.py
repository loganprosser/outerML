import json,sys,numpy as np
R=json.load(open("results.json"))
BINS=["2-5","5-10","10-30","30-65","65-100","100-135",">=135"]
mode=sys.argv[1]; reg=sys.argv[2]; sets=sys.argv[3].split(","); fits=sys.argv[4].split(",")
pars=("d0","z0","phi","pt","eta") if mode=="free" else ("z0","phi","pt","eta")
for p in pars:
    print(p, reg)
    for f in fits:
        for s in sets:
            print(f"  {f[:14]:14s} /{s:5s}", " ".join(f"{R[mode]['cells'][f'{p}|{reg}|{b}']['ratio'][f][s]['r']:.3f}" if 'ratio' in R[mode]['cells'][f'{p}|{reg}|{b}'] else '  -  ' for b in BINS))
    print("  lim L4m", " ".join(f"{R[mode]['cells'][f'{p}|{reg}|{b}']['lim']['L4m']:.4g}" for b in BINS))
