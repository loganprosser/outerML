"""write the scan spec files"""
import json
G = ["in", "proc", "state", "cov", "S", "inv", "gain", "smo", "ep"]
HK = [-5, -15, -5]  # CMS-like lsb exponents of r [cm], phi [rad], z [cm]
FLOAT = dict(name="float", spec={}, hk=None)


def cfg(name, spec, hk=None, rc=None):
    return dict(name=name, spec={g: list(v) for g, v in spec.items()}, hk=hk, rc=rc or {})


s1 = [FLOAT] + [cfg(f"all float-exp M={M}", {g: ("fl", M) for g in G}) for M in (8, 10, 12, 14, 16, 20)]
s1 += [cfg(f"hits only lsb 2^{a}/2^{b}/2^{c}", {}, [a, b, c]) for a, b, c in ([-5, -15, -5], [-6, -16, -6], [-7, -17, -7], [-8, -18, -8], [-4, -14, -4], [-9, -19, -9], [-10, -20, -10])]
json.dump(s1, open("specs_s1.json", "w"))
# phase 2: one group fixed (per-element integer bits from the calibration), others float
s2 = [FLOAT]
for g in G:
    for W in (24, 32, 40, 48):
        s2.append(cfg(f"{g} fx W={W}", {g: ("fx", W)}))
json.dump(s2, open("specs_s2.json", "w"))

s3 = [FLOAT]
for g in G:
    for M in (12, 16, 20, 24):
        s3.append(cfg(f"{g} fl M={M}", {g: ("fl", M)}))
json.dump(s3, open("specs_s3.json", "w"))

# CMS-width start (KalmanFilterFormats_cfi: C 20 b, R 20 b, x/K/r 18 b = DSP B port, S 27 b = DSP A port, 1/R by table + Newton), hits in the DTC widths r 12 b, phi 15 b, z 14 b
CMS = cfg("CMS widths start", {"in": ("fx", 20), "proc": ("fx", 18), "state": ("fx", 18), "cov": ("fx", 20), "S": ("fx", 27), "inv": ("fl", 18), "gain": ("fx", 18), "smo": ("fx", 20), "ep": ("fx", 18)}, HK, dict(A=10, nr=1, nrw=20, tw=16))
json.dump([FLOAT, CMS], open("specs_cms.json", "w"))

# s4: float-exponent baseline M=24 everywhere, one group reduced; hits at 2^-9/2^-19/2^-9
HK9 = [-9, -19, -9]
base24 = {g: ("fl", 24) for g in G}
s4 = [cfg("all M=24 hits 2^-9", base24, HK9), cfg("all M=28 hits 2^-9", {g: ("fl", 28) for g in G}, HK9)]
for g in G:
    for M in (14, 16, 18, 20, 22):
        s4.append(cfg(f"{g} M={M}, rest 24", dict(base24, **{g: ("fl", M)}), HK9))
json.dump([FLOAT] + s4, open("specs_s4.json", "w"))
# s5: fixed point per element (calibrated integer bits), one group fixed W, rest float M=24
s5 = []
for g in ["in", "proc", "state", "cov", "S", "gain", "smo"]:
    for W in (28, 32, 36, 40, 44):
        s5.append(cfg(f"{g} fx W={W}, rest fl24", dict(base24, **{g: ("fx", W)}), HK9))
json.dump([FLOAT] + s5, open("specs_s5.json", "w"))

# s6: combined floating-exponent configs (hits 2^-10/2^-20/2^-10) and reciprocal-table variants
HK10 = [-10, -20, -10]
mkM = lambda **k: {g: ("fl", k.get(g, 24)) for g in G}
LOW = dict(inn=20, cov=22, S=22, inv=22, gain=22, state=16, proc=14, smo=16, ep=14)
low = {"in": ("fl", 20), "cov": ("fl", 22), "S": ("fl", 22), "inv": ("fl", 22), "gain": ("fl", 22), "state": ("fl", 16), "proc": ("fl", 14), "smo": ("fl", 16), "ep": ("fl", 14)}
safe = {"in": ("fl", 22), "cov": ("fl", 24), "S": ("fl", 24), "inv": ("fl", 24), "gain": ("fl", 24), "state": ("fl", 18), "proc": ("fl", 16), "smo": ("fl", 18), "ep": ("fl", 16)}
s6 = [cfg("combo low (M 14-22)", low, HK10), cfg("combo safe (M 16-24)", safe, HK10), cfg("all M=28", {g: ("fl", 28) for g in G}, HK10), cfg("all M=32", {g: ("fl", 32) for g in G}, HK10)]
for A, nr, nrw in ((6, 2, 28), (8, 2, 28), (8, 1, 28), (11, 1, 28), (12, 1, 28), (12, 1, 24), (10, 2, 24)):
    s6.append(cfg(f"safe + 1/x table A={A} nr={nr} nrw={nrw}", safe, HK10, dict(A=A, nr=nr, nrw=nrw, tw=18)))
json.dump([FLOAT] + s6, open("specs_s6.json", "w"))

# final candidates (hits 2^-10/2^-20/2^-10 cm/rad/cm, 1/x table A=8 nr=2 nrw=28 tw=18)
RC = dict(A=8, nr=2, nrw=28, tw=18)
F1 = cfg("F1 float-exp M 14-24", {"in": ("fl", 22), "cov": ("fl", 24), "S": ("fl", 24), "inv": ("fl", 24), "gain": ("fl", 24), "state": ("fl", 16), "proc": ("fl", 14), "smo": ("fl", 24), "ep": ("fl", 14)}, HK10, RC)
F2 = cfg("F2 float-exp M=28", {g: ("fl", 28) for g in G}, HK10, RC)
F3 = cfg("F3 fixed per element, floating S/inv", {"in": ("fx", 32), "proc": ("fx", 24), "state": ("fx", 28), "cov": ("fx", 40), "S": ("fl", 24), "inv": ("fl", 24), "gain": ("fx", 36), "smo": ("fx", 36), "ep": ("fx", 40)}, HK10, RC)
json.dump([FLOAT, F1, F2, F3], open("specs_final.json", "w"))
json.dump([FLOAT, F1, F2, F3], open("specs_s7.json", "w"))

# s8: the K4 RTS output is the smoothed state itself: smoother / state widths
f1 = dict(F1["spec"]); f1 = {g: tuple(v) for g, v in f1.items()}
s8 = [FLOAT]
for sm, st in ((18, 16), (20, 16), (22, 16), (24, 16), (20, 20), (24, 20), (24, 24)):
    s8.append(cfg(f"F1 smo {sm} state {st}", dict(f1, smo=("fl", sm), state=("fl", st)), HK10, RC))
f3 = {g: tuple(v) for g, v in F3["spec"].items()}
for sm, st in ((36, 28), (44, 28), (44, 36)):
    s8.append(cfg(f"F3 smo fx {sm} state fx {st}", dict(f3, smo=("fx", sm), state=("fx", st)), HK10, RC))
json.dump(s8, open("specs_s8.json", "w"))

# final2: F1 / F3 widened where the first round showed a +0.4 % (statistically significant) 1 sigma shift in one cell
F1b = cfg("F1b float-exp M 16-24", {"in": ("fl", 24), "cov": ("fl", 24), "S": ("fl", 24), "inv": ("fl", 24), "gain": ("fl", 24), "state": ("fl", 18), "proc": ("fl", 16), "smo": ("fl", 24), "ep": ("fl", 20)}, HK10, RC)
F1c = cfg("F1c float-exp M 20-26", {"in": ("fl", 26), "cov": ("fl", 26), "S": ("fl", 26), "inv": ("fl", 26), "gain": ("fl", 26), "state": ("fl", 20), "proc": ("fl", 20), "smo": ("fl", 26), "ep": ("fl", 22)}, HK10, RC)
F3b = cfg("F3b fixed per element, floating S/inv", {"in": ("fx", 36), "proc": ("fx", 28), "state": ("fx", 32), "cov": ("fx", 44), "S": ("fl", 26), "inv": ("fl", 26), "gain": ("fx", 40), "smo": ("fx", 40), "ep": ("fx", 44)}, HK10, RC)
json.dump([FLOAT, F1b, F1c, F3b], open("specs_final2.json", "w"))
