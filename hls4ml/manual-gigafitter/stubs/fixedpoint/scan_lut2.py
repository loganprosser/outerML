"""LUT parameters (F_trig, A_trig, F_rcp, A_rcp, then nr) at the joint widths of a scan tag, criterion = 0 worse cells in the paired bootstrap B=400 (pool WTL_PROCS), round robin, a parameter is frozen at its first failure.
  bash run.sh fixedpoint/scan_lut2.py MODE SCANTAG FMT [LUTSTART=A_trig,F_trig,A_rcp,F_rcp,nr] -> scan_lut2_MODE_SCANTAG.json"""
import json
import sys
import time

import lib

mode, tag, fmt = sys.argv[1:4]
C = lib.Ctx(mode)
S = {m: json.load(open(lib.HERE / f"scan_{m}_{tag}.json")) for m in ("beam", "free")}
w = {k: max(S[m]["widths"][k] for m in S) for k in S["beam"]["widths"]}
prof = C.profile(lib.widths_cfg(w))
lut = dict(lib.LUT0)
if len(sys.argv) > 4:
    lut.update(dict(zip(("A_trig", "F_trig", "A_rcp", "F_rcp", "nr"), map(int, sys.argv[4].split(",")))))
t0 = time.time()


def ok(l):
    r = C.evaluate(lib.widths_cfg(w, l, fmt=fmt), prof, B=400)
    return r["wtl"]["L"] == 0 and r["failed"] == 0, r


g, r = ok(lut)
print("start", lut, g, r["wtl"], flush=True)
done = set()
for rnd in range(40):
    moved = False
    for k in ("F_trig", "A_trig", "F_rcp", "A_rcp"):
        if k in done or lut[k] <= 3:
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
g0, r0 = ok(dict(lut, nr=0))
print("nr=0:", g0, r0["wtl"], flush=True)
if g0:
    lut["nr"] = 0
g, r = ok(lut)
A, Ft, Ar, Fr = lut["A_trig"], lut["F_trig"], lut["A_rcp"], lut["F_rcp"]
bits = dict(cos_sin=2 * (2 ** A + 1) * (Ft + 2), sinc=(2 ** A + 1) * (Ft + 2), g=(2 ** A + 1) * (Ft + 2), rcp=(2 ** Ar + 1) * (Fr + 1))
bits["total"] = sum(bits.values())
json.dump(dict(mode=mode, fmt=fmt, widths=w, lut=lut, wtl=r["wtl"], failed=r["failed"], table_bits=bits, nr0_ok=bool(g0), time_s=time.time() - t0), open(lib.HERE / f"scan_lut2_{mode}_{tag}.json", "w"), indent=1)
print(json.dumps(dict(lut=lut, wtl=r["wtl"], bits=bits)), flush=True)
