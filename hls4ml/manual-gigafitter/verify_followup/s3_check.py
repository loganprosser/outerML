import json, math
B='/Users/logan/Documents/dev/classe/trackDL/outerML/hls4ml/manual-gigafitter/stubs/'
G=json.load(open(B+'results_nets_g17.json')); P=json.load(open(B+'results_nets_pu.json'))
R=json.load(open(B+'results_g17.json'))
ONE=lambda c:f"NN{c} 16x16, one net (mean over seeds)"
rows=["official KF","official KF + LUT","firmware KF","improved KF + LUT","Frankenstein c 16x16","gigafit, raw stubs","gigafit + Lorentz","gigafit + Lorentz + LUT",ONE(3),ONE(2),ONE(123),"Cramer-Rao limit (L4m)"]
cols=[("beam","pt","2-5"),("beam","pt",">=135"),("beam","z0","2-5"),("beam","z0",">=135"),("beam","phi","2-5"),("beam","phi",">=135"),("free","d0","2-5"),("free","d0",">=135")]
for r in rows:
    print(r.ljust(42), [G[m]['sigma'].get(r,{}).get(f"{t}|all|{b}") for m,t,b in cols])
print('--- cross check results_g17 vs nets json (base rows)')
for r in rows[:8]+[rows[-1]]:
    for m,t,b in cols:
        a=G[m]['sigma'].get(r,{}).get(f"{t}|all|{b}"); c=R[m]['sigma'].get(r,{}).get(f"{t}|all|{b}") if 'sigma' in R[m] else None
        if a!=c: print('DIFF',r,t,b,a,c)
print('--- WL')
wr=["gigafit, raw stubs","gigafit + Lorentz","gigafit + Lorentz + LUT",ONE(3),ONE(2),ONE(123)]
for r in wr:
    out=[]
    for J,m,ref in ((G,"beam","official KF"),(G,"free","official KF"),(G,"beam","improved KF + LUT"),(G,"free","improved KF + LUT"),(P,"beam","official KF"),(P,"beam","improved KF + LUT")):
        c=J[m]['wtl'][f"{r} vs {ref}"]['count']; out.append((c['W'],c.get('T'),c['L']))
    print(r.ljust(42),out)
for r in wr[2:]:
    for ref in ("gigafit + Lorentz + LUT","Frankenstein c 16x16","gigafit + Lorentz"):
        if r==ref: continue
        print(r,'vs',ref,[G[m]['wtl'][f"{r} vs {ref}"]['count'] for m in ('beam','free')])
print('Frank vs impr', [G[m]['wtl']["Frankenstein c 16x16 vs improved KF + LUT"]['count'] for m in ('beam','free')])
print('notes', G['beam']['notes'], G['free']['notes'], P['beam']['notes']['n_common'], P['free']['notes']['n_common'])
# worse cells of LUT row vs official
c=G['beam']['wtl']["gigafit + Lorentz + LUT vs official KF"]['cells']
print([(k,v) for k,v in c.items() if v[0]=='L'])
print('ncell', G['beam']['sigma'].get('_n_cell',{}).get('z0|endcap|2-5'))
