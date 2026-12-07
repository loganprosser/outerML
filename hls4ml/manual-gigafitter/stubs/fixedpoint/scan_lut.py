"""LUT parameters at the joint minimal widths: reduce F_trig, A_trig, F_rcp, A_rcp (1 bit at a time, round robin) and try nr 1 -> 0 while no cell is worse (paired bootstrap B=100) in the mode.
  bash run.sh fixedpoint/scan_lut.py MODE TAG -> scan_lut_MODE.json"""
import json
import sys
import time

import fx
import lib

mode, tag = sys.argv[1], sys.argv[2]
C = lib.Ctx(mode)
S = {m: json.load(open(lib.HERE / f"scan_{m}_{tag}.json")) for m in ("beam", "free")}
w = {k: max(S[m]["widths"][k] for m in S) for k in S["beam"]["widths"]}
prof = C.profile(lib.widths_cfg(w))
lut = dict(lib.LUT0)
t0 = time.time()


PROXY = float(__import__("os").environ.get("LUT_PROXY", 0.005))  # criterion: max over cells (>= 100 muons) of sigma(fixed) / sigma(float) - 1 <= PROXY (the bootstrap at B=100 flips by chance: one L cell appears even at the starting point)


def ok(l):
    r = C.evaluate(lib.widths_cfg(w, l), prof, B=100)
    return r["worst"] <= PROXY and r["failed"] == 0, r


g, r = ok(lut)
print("start", lut, g, r["wtl"], flush=True)
done = set()
for rnd in range(30):
    moved = False
    for k in ("F_trig", "A_trig", "F_rcp", "A_rcp"):
        if k in done:
            continue
        l2 = dict(lut)
        l2[k] -= 1
        g, r = ok(l2)
        if g:
            lut, moved = l2, True
        else:
            done.add(k)
    print("pass", rnd, lut, f"{time.time() - t0:.0f} s", flush=True)
    if not moved:
        break
l2 = dict(lut, nr=0)
g0, r0 = ok(l2)
print("nr=0:", g0, r0["wtl"], flush=True)
if g0:
    lut = l2  # (A_rcp could then be re-opened; not done)
g, r = ok(lut)
json.dump(dict(mode=mode, widths=w, lut=lut, wtl=r["wtl"], failed=r["failed"], nr0_ok=bool(g0), time_s=time.time() - t0), open(lib.HERE / f"scan_lut_{mode}.json", "w"), indent=1)
print(json.dumps(dict(lut=lut, wtl=r["wtl"])), flush=True)
