import pickle,numpy as np
J=pickle.load(open("l1-vs-offline/gun17/fits/jobs_A.pkl","rb"))
j=J[0]
for c,o in j["off"].items():
    print(c,{k:(v if k!="stubs" else len(v)) for k,v in o.items()})
    for s in o["stubs"][:2]: print({k:(np.round(v,5) if hasattr(v,'shape') else v) for k,v in s.items()})
print(set(k for j in J for c in j["off"] for k in j["off"][c].keys()))
