import sys
sys.path.insert(0, "fixedpoint")
import numpy as np, fx, lib
C = lib.Ctx("beam", nprof=2000)
T = {k: v[:20000] for k, v in C.T.items()}
fine = dict(A_trig=16, F_trig=40, A_rcp=16, F_rcp=40, nr=2, interp=True)
acc = {}
Ee = fx.Emu({}, None, False, {})
Ef = fx.Emu({"lut": fine}, None, False, {})
h = fx.hits(Ee, T)
p, s = fx.seed(h, T["mk"])
mk = T["mk"]
P0, J0, S0 = Ee.helix(p, s, mk)
P1, J1, S1 = Ef.helix(p, s, mk)
for n, a, b in (("P", P0, P1), ("Jp", J0, J1), ("Js", S0, S1)):
    d = np.abs(a - b) * mk.reshape(mk.shape + (1,) * (a.ndim - 2))
    print(n, "max abs diff", d.max(), "rel to max", d.max() / np.abs(a).max(), "p99.9", np.percentile(d[mk > 0], 99.9))
    for j in range(a.shape[-1] if a.ndim == 3 else 1):
        pass
print("Jp per entry max abs diff / max abs:", (np.abs(J0 - J1).max((0, 1)) / np.maximum(np.abs(J0).max((0, 1)), 1e-30)).round(9))
u = p[:, :1] * s / 2
print("max |u|", np.abs(u[mk > 0]).max(), "frac |u|>0.8", (np.abs(u[mk > 0]) > 0.8).mean())
# rcp check
x = np.abs(np.random.default_rng(1).lognormal(5, 5, 100000))
print("rcp rel err LUT fine", np.abs(Ef.rcp(x) * x - 1).max(), " default", np.abs(fx.Emu({"lut": lib.LUT0}, None, False, {}).rcp(x) * x - 1).max())
# normal / solve with exact vs lut helix: compare dp
W = T["W"]
for name, E in (("exact", Ee), ("lut", Ef)):
    Np, bp, Nps, bs, inv = E.normal(p, s, h, W, mk, True)
    dp = E.solve(Np, bp)
    print(name, "dp median abs", np.median(np.abs(dp), 0), "bp", np.median(np.abs(bp), 0))
    if name == "exact":
        dp0, Np0, bp0 = dp, Np, bp
    else:
        print("dp diff max", np.abs(dp - dp0).max(0), " rel (median ratio to |dp|)", np.median(np.abs(dp - dp0) / np.abs(dp0).clip(1e-30), 0))
        print("Np rel diff max", (np.abs(Np - Np0).max(0) / np.abs(Np0).max(0)).round(9))
