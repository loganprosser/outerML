import sys, time, json
sys.path.insert(0, "fixedpoint")
import lib, fx
mode = sys.argv[1]
C = lib.Ctx(mode)
def mk(v):
    w = {k: v for k in fx.CLASSES if k != "out"}
    w.update({k: v for k in lib.IN}, lor=v)
    return w
fine = dict(A_trig=16, F_trig=40, A_rcp=16, F_rcp=40, nr=2, interp=True)
def run(name, w, lut=None, guard=2):
    fx.GUARD = guard
    cfg = lib.widths_cfg(w, lut)
    prof = C.profile(cfg)
    r = C.evaluate(cfg, prof)
    a = r["acc"]
    print(f"{name:40s} worst {r['worst']:+.4f} failed {r['failed']:4d} sat_trk {a['trk']:5d}", r["where"], {k: v for k, v in a["cls"].items() if v}, flush=True)
for g in (2, 4, 8):
    run(f"W48 guard{g}", mk(48), guard=g)
run("W48 guard4 LUTfine", mk(48), fine, guard=4)
run("W60 guard4 LUTfine", mk(60), fine, guard=4)
w = mk(48)
for k in list(w):
    w2 = dict(w); w2[k] = 30
    run(f"W48 but {k}=30 guard4", w2, guard=4)
