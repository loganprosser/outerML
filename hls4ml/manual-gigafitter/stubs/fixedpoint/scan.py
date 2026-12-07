"""greedy width descent: start every class at W0 bits, reduce one class at a time (steps 4, 2, 1) while the proxy holds
(max over cells with >= 100 muons of 1 sigma(fixed + LUT) / 1 sigma(float + LUT) - 1 <= TOL, every parameter of the mode), repeat rounds until nothing moves.
  bash run.sh fixedpoint/scan.py MODE [TOL=0.002] [W0=40] [tag]      MODE beam | free -> scan_MODE_TAG.json"""
import json
import sys
import time

import fx
import lib

mode = sys.argv[1]
tol = float(sys.argv[2]) if len(sys.argv) > 2 else 0.002
W0 = int(sys.argv[3]) if len(sys.argv) > 3 else 40
tag = sys.argv[4] if len(sys.argv) > 4 else ""
FMT = __import__("os").environ.get("SCAN_FMT", "fixed")
BOOT = int(__import__("os").environ.get("SCAN_B", 0))  # > 0: criterion = no worse cell in the paired bootstrap with BOOT resamples (else the max-cell-ratio proxy <= TOL)
FAILTOL = 5  # tracks of ~39,500 the fixed fit may lose (NaN after a saturation / negative pivot) beyond the float fit
t0 = time.time()
C = lib.Ctx(mode)
print("ctx", f"{time.time() - t0:.0f} s", flush=True)
w = {k: W0 for k in fx.CLASSES if k != "out"}
w.update({k: W0 for k in lib.IN}, lor=W0)
prof = C.profile(lib.widths_cfg(w))
hist = []


def ok(w, lut=None):
    r = C.evaluate(lib.widths_cfg(w, lut, fmt=FMT), prof, B=BOOT)
    hist.append((dict(w), r["worst"], r["failed"]))
    good = (r["wtl"]["L"] == 0) if BOOT else (r["worst"] <= tol)
    return good and r["failed"] <= C.base_failed + FAILTOL, r


nw = {k: None for k in w}
nw["lor"] = None
base = C.evaluate(lib.widths_cfg(nw, inp=None), prof)  # LUT only (widths float, exact inputs, no Lorentz rounding)
C.base_failed = base["failed"]
print("LUT only, widths float: worst", base["worst"], base["maxratio"], "failed", base["failed"], f"{time.time() - t0:.0f} s", flush=True)
good, r0 = ok(w)
print("start all", W0, good, r0["worst"], r0["maxratio"], flush=True)
RR = "rr" in tag  # round robin: every class loses at most 1 bit per pass (balanced allocation); else greedy class by class (steps 4, 2, 1)
if RR:
    done = set()
    for rnd_ in range(60):
        moved = False
        for k in list(w):
            if k in done or w[k] - 1 < 6:
                continue
            w2 = dict(w)
            w2[k] -= 1
            g, r = ok(w2)
            if g:
                w, moved = w2, True
            else:
                done.add(k)  # a class that failed once is frozen (a later failure cannot be undone by others' bits)
        print("pass", rnd_, w, f"{time.time() - t0:.0f} s", flush=True)
        if not moved:
            break
else:
  for rnd_ in range(4):
    moved = False
    for k in list(w):
        for st in (4, 2, 1):
            while w[k] - st >= 6:
                w2 = dict(w)
                w2[k] -= st
                g, r = ok(w2)
                if not g:
                    break
                w, moved = w2, True
        print(rnd_, k, w[k], f"{time.time() - t0:.0f} s", flush=True)
    print("round", rnd_, w, flush=True)
    if not moved:
        break
g, r = ok(w)
res = dict(mode=mode, tol=tol, boot_B=BOOT, fmt=FMT, FX_PQ=fx.PQ, wtl=r.get("wtl"), W0=W0, widths=w, worst=r["worst"], maxratio=r["maxratio"], failed=r["failed"], base_failed=C.base_failed, sat={k: v for k, v in r["acc"].items() if k != "flags"}, lut=lib.LUT0, time_s=time.time() - t0)
json.dump(res, open(lib.HERE / f"scan_{mode}{tag}.json", "w"), indent=1, default=float)
print(json.dumps(res, default=float), flush=True)
