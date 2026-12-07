"""DSP48E2 count of K4c and B1 from operand widths (cost.py every-multiply model, items assigned to class pairs) + latency estimate.
Rule: one signed 27 x 18 multiplier per DSP48E2; a w_a x w_b product needs min over operand order of ceil(w_a/27) * ceil(w_b/18) slices (wider operands tiled, partial products summed in the 48-bit post-adder / cascade, additions free).
Total DSP = ceil( sum(mults x slices) x 22 / 108 )  (22 tracks per 108 clocks, one multiply per DSP per clock, as cost.md).  Reciprocal = 1 x (S, r) + 3 x (r, r) with r = nrw + 1 bits.
usage: python3 dsp.py  -> writes dsp.json"""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
KI = HERE.parent.parent / "kf-improve"
ST = json.load(open(KI / "stubstats.json"))
NB, F2S = ST["beam"]["mean_stubs"], ST["beam"]["frac_2S_disk"]
slices = lambda a, b: min(math.ceil(a / 27) * math.ceil(b / 18), math.ceil(b / 27) * math.ceil(a / 18))


def items(w, nrw):
    """-> dict name -> list of (count, class A, class B); classes via width function w(name); 'r' = reciprocal word"""
    rc = lambda cnt: [(cnt / 4, "S", "r"), (cnt * 3 / 4, "r", "r")]
    row = lambda u: [(5 * u, "C", "Hm"), (u, "Hm", "W")] + rc(4) + [(5, "W", "Sinv"), (u, "Hm", "x"), (5, "K", "res"), (15, "K", "W")]
    upd = row(2) + row(1) + row(1) + [(2, "x", "m"), (11 + 7 * F2S, "x", "m"), (2, "R", "R"), (4, "R", "Hm"), (14, "th2", "GG")]
    pre = [(14, "th2", "PGG")] + rc(4) + [(5, "W", "Sinv"), (5, "K", "res"), (15, "K", "W")]
    smo = [(80, "Cp", "Cpinv"), (10, "A", "dxs")]
    ep = [(4, "isv", "Hm"), (2, "isv", "res"), (5, "Hm", "xs"), (1, "zres", "isg"), (1, "zres", "cav"), (1, "zc", "isg"), (6, "ifr", "tq"), (1, "isg", "tqi"), (1, "trhoi", "icav"), (2, "mt", "icav")] \
        + rc(4) + [(1, "lsn", "iln"), (2, "sv", "sn"), (7, "ilam", "sv2"), (1, "e", "isg")]
    return dict(upd=upd, pre=pre, smo=smo, ep=ep, const=[(5, "x", "x")])


def total(w, nrw=20):
    W = lambda c: w("rw") if c == "r" else w(c)
    it = items(w, nrw)
    mult = lambda L: sum(c for c, _, _ in L)
    sl = lambda L: sum(c * slices(W(a), W(b)) for c, a, b in L)
    upd, pre, smo, ep, const = (it[k] for k in ("upd", "pre", "smo", "ep", "const"))
    K3a = dict(m=mult(upd) * NB + mult(const), s=sl(upd) * NB + sl(const))
    K4p = dict(m=mult(upd) * NB + mult(pre) + mult(const), s=sl(upd) * NB + sl(pre) + sl(const))
    K4r = dict(m=mult(upd) * NB + mult(smo) * (NB + 1) + mult(pre) + mult(const), s=sl(upd) * NB + sl(smo) * (NB + 1) + sl(pre) + sl(const))
    B1 = dict(m=K4r["m"] + K4p["m"] + mult(ep) * NB, s=K4r["s"] + K4p["s"] + sl(ep) * NB)
    K4c = dict(m=K3a["m"] + K4p["m"], s=K3a["s"] + K4p["s"])
    f = lambda d: dict(mults=round(d["m"], 1), slices=round(d["s"], 1), dsp=math.ceil(d["s"] * 22 / 108), dsp_if_one_slice_per_mult=math.ceil(d["m"] * 22 / 108))
    return dict(K4c=f(K4c), K4_RTS=f(K4r), B1=f(B1))


def latency(mult=4):
    """clock cycles at 360 MHz, one shared update datapath per track, DSP multiply 4 cycles, add 1, LUT 2; chain of one 2-row update:
    W = C Hm^T (4 + 3 adder levels) -> S = R + Hm W (4 + 3) -> det (4 + 1) -> reciprocal (LUT 2 + 2 NR steps x 2 mults x 4 = 18) -> Sinv (4) -> K = W Sinv (4 + 1) -> x, C update (4 + 1, parallel) -> C + Q (1)"""
    add, lut = 1, 2
    chain = (mult + 3 * add) + (mult + 3 * add) + (mult + add) + (lut + 2 * 2 * mult) + mult + (mult + add) + (mult + add) + add
    per_module = 2 * chain  # real hit + bend pseudo-hit, sequential
    smoother = (80 // 8) * 4 + 2 * mult + 2 * add + 40  # 5x5 LDL solve (depth ~ 40 + 10 mult levels) + A product + state update
    ep = (mult + 3 * add) + mult + (lut + 3 * mult + 2 * add) + 2 * mult + (lut + 2 * 2 * mult) + 2 * mult  # z, zc, table lookup + interpolation, site, 1/lam, apply (hits in parallel)
    pre = chain
    k4c = (NB + (NB + 1)) * per_module + 2 * chain
    b1 = (NB + 1) * per_module + (NB + 1) * smoother + ep + (NB + 1) * per_module + chain
    return dict(chain_cycles_one_update=chain, per_module=per_module, K4c_cycles=round(k4c), K4c_ns=round(k4c / 0.36), B1_cycles=round(b1), B1_ns=round(b1 / 0.36), smoother_step=smoother, ep=ep)


def widths_of(cfg):
    """class -> operand width in bits from a spec dict ({group: [kind, W]}): fixed W bits; floating exponent M mantissa bits + sign (exponent handled by shifters / LUT, no DSP)"""
    import specs as SP
    w = {}
    for g, cl in SP.GROUPS.items():
        for c in cl:
            k = cfg["spec"].get(g)
            w[c] = 64 if k is None else (k[1] if k[0] == "fx" else k[1] + 1)
    w["rw"] = cfg.get("rc", {}).get("nrw", 20) + 1
    return w


def run_specs():
    out = {}
    for c in json.load(open(HERE / "specs_final.json")) + json.load(open(HERE / "specs_final2.json"))[1:] + json.load(open(HERE / "specs_cms.json")):
        if c["name"] == "float":
            continue
        w = widths_of(c)
        t = total(lambda k: w[k])
        mw = max(w[k] for k in ("C", "S", "K", "Hm", "x"))
        out[c["name"]] = dict(dsp=t, latency=latency(mult=4 if mw <= 18 else 6), widths={k: w[k] for k in sorted(w)})
    out["cost.md (one slice per multiply)"] = dict(dsp=total(lambda k: 18), latency=latency())
    json.dump(out, open(HERE / "dsp.json", "w"), indent=1)
    for k, v in out.items():
        print(k, {m: (d["dsp"], d["dsp_if_one_slice_per_mult"]) for m, d in v["dsp"].items()}, "cycles", v["latency"]["K4c_cycles"], v["latency"]["B1_cycles"])


if __name__ == "__main__":
    run_specs()
