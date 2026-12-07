"""spec files for the tighter-prior study (2026-12-07). usage: mkspecs_prior.py K   (K = prior width in sigma of the seed spread). Row 0 of every file = float with the seed prior."""
import json
import sys
from mkspecs import G, cfg, HK10, CMS, HK  # noqa: E402  (importing runs mkspecs: rewrites the old spec files with identical content)

K = float(sys.argv[1]) if len(sys.argv) > 1 else 3.0
RC = dict(A=8, nr=2, nrw=28, tw=18)
F0 = dict(cfg("float prior %gx" % K, {}), prior=K)


def P(name, spec, hk=HK10, rc=None):
    return dict(cfg(name, spec, hk, rc), prior=K)


fl = lambda M, **o: {g: ("fl", o.get(g, M)) for g in G}
fx = lambda W, **o: {g: ("fx", o.get(g, W)) for g in G}
sp1 = [F0]
sp1 += [P(f"all float-exp M={M}", fl(M), HK10, RC) for M in (10, 12, 14, 16, 18, 20, 24)]
sp1 += [P(f"all fixed W={W}", fx(W), HK10, RC) for W in (16, 18, 20, 24, 28, 32, 40)]
sp1 += [P("CMS widths, CMS stub grid", CMS["spec"] and {g: tuple(v) for g, v in CMS["spec"].items()}, HK, dict(A=10, nr=1, nrw=20, tw=16)),
        P("CMS widths, fine stub grid", {g: tuple(v) for g, v in CMS["spec"].items()}, HK10, dict(A=10, nr=1, nrw=20, tw=16))]
json.dump(sp1, open("specs_sp1_prior.json", "w"))
# sp2: one group at a time (others float M=24 / M=28): float M and fixed W
sp2 = [F0]
for g in G:
    for M in (8, 10, 12, 14, 16):
        sp2.append(P(f"{g} fl M={M}, rest 24", fl(24, **{g: M}), HK10, RC))
    for W in (16, 20, 24, 28, 32):
        sp2.append(P(f"{g} fx W={W}, rest fl24", fl(24, **{g: W}) if False else dict(fl(24), **{g: ("fx", W)}), HK10, RC))
json.dump(sp2, open("specs_sp2_prior.json", "w"))

# final_prior: float rows + candidates
RCf = dict(A=8, nr=2, nrw=28, tw=18)
ff = {"in": ("fl", 26), "cov": ("fl", 26), "S": ("fl", 26), "inv": ("fl", 26), "gain": ("fl", 26), "state": ("fl", 20), "proc": ("fl", 20), "smo": ("fl", 26), "ep": ("fl", 22)}
lo = {"in": ("fl", 22), "cov": ("fl", 22), "S": ("fl", 22), "inv": ("fl", 22), "gain": ("fl", 22), "state": ("fl", 16), "proc": ("fl", 16), "smo": ("fl", 22), "ep": ("fl", 18)}
fxn = {"in": ("fx", 28), "proc": ("fx", 24), "state": ("fx", 24), "cov": ("fx", 32), "S": ("fl", 24), "inv": ("fl", 24), "gain": ("fx", 32), "smo": ("fx", 36), "ep": ("fx", 40)}
fxw = {"in": ("fx", 36), "proc": ("fx", 28), "state": ("fx", 32), "cov": ("fx", 44), "S": ("fl", 26), "inv": ("fl", 26), "gain": ("fx", 40), "smo": ("fx", 40), "ep": ("fx", 44)}
FLT = dict(cfg("float", {}), prior=None)
FLT.pop("prior")
fin = [FLT, F0, P("PF1 float-exp M 20-26 (F1c widths)", ff, HK10, RCf), P("PF2 float-exp M 16-22", lo, HK10, RCf), P("PF3 fixed narrow (cov 32, gain 32), floating S, 1/S", fxn, HK10, RCf),
       P("PF4 fixed (F3b widths), floating S, 1/S", fxw, HK10, RCf), P("PF5 CMS widths, fine stub grid", {g: tuple(v) for g, v in CMS["spec"].items()}, HK10, dict(A=10, nr=1, nrw=20, tw=16))]
json.dump(fin, open("specs_final_prior.json", "w"))

# final_prior2: narrower candidates
g1 = {"in": ("fl", 24), "cov": ("fl", 24), "S": ("fl", 24), "inv": ("fl", 24), "gain": ("fl", 24), "state": ("fl", 18), "proc": ("fl", 18), "smo": ("fl", 24), "ep": ("fl", 20)}
g2 = {"in": ("fx", 28), "proc": ("fx", 24), "state": ("fx", 20), "cov": ("fx", 28), "S": ("fl", 22), "inv": ("fl", 22), "gain": ("fx", 28), "smo": ("fx", 32), "ep": ("fx", 32)}
g3 = {"in": ("fx", 28), "proc": ("fx", 24), "state": ("fx", 24), "cov": ("fx", 32), "S": ("fl", 20), "inv": ("fl", 20), "gain": ("fx", 32), "smo": ("fx", 36), "ep": ("fx", 40)}
json.dump([FLT, F0, P("PG1 float-exp M 18-24", g1, HK10, RCf), P("PG2 fixed (cov 28, gain 28), floating S, 1/S M 22", g2, HK10, RCf), P("PG3 fixed (cov 32, gain 32), floating S, 1/S M 20", g3, HK10, RCf)], open("specs_final_prior2.json", "w"))
