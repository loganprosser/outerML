import json,sys
sel=sys.argv[1]; tag=sys.argv[2]; regs=sys.argv[3].split(","); bins=sys.argv[4].split(",")
r=json.load(open(f"{tag}_{sel}.json"))
for mode in ("beam","free"):
    rows=r[mode]["rows"]
    pars=("z0","phi","pt","eta") if mode=="beam" else ("d0","z0","phi","pt","eta")
    for reg in regs:
        print("==",sel,mode,reg,r[mode]["n_common"])
        for nm in rows:
            if "(|eta|" in nm: continue
            print(f"  {nm[:36]:36s} | "+" | ".join(p+": "+" ".join(f"{rows[nm][f'{p}|{reg}|{b}']:.4g}" for b in bins) for p in pars))
