"""DSP48E2 slices and latency of the fixed-point gigafit from the operand widths of every multiply.
Rule: a signed product wa x wb uses  f(wa, 27) * f(wb, 18)  slices (the operands may be swapped, the smaller count is taken), f(w, first) = 1 if w <= first else 1 + ceil((w - first) / (first - 1))
(a wider operand is cut into one signed first-port chunk and unsigned chunks of first-1 bits; partial products are summed in the DSP cascade, additions cost no slice).
Time multiplexing as ../cost_gf.py / kf-improve cost.md: DSP = ceil(slices per track x 22 / 108).
Multiply inventory = the dataflow of fx.py (structural zeros / unit entries of the Jacobian skipped), per hit per Gauss-Newton step, per track per step; the operand classes are the fx classes.
  python dsp.py CONFIGS.json NAME [nhits]   or imported: dsp_table(widths, lut, beam) -> dict"""
import json
import math
import sys

N_HITS = dict(beam=5.74, free=5.75)  # mean stubs per track (kf-improve/stubstats.json, as cost_gf.py)
STEPS = 2


def f(w, first):
    return 1 if w <= first else 1 + math.ceil((w - first) / (first - 1))


def slices(wa, wb):
    return min(f(wa, 27) * f(wb, 18), f(wb, 27) * f(wa, 18))


def inventory(w, lut, beam):
    """-> list of (stage, count per hit per step, count per track per step, wa, wb)"""
    Ft, Fr, nr = lut["F_trig"], lut["F_rcp"], lut["nr"]
    tw, rw = Ft + 2, Fr + 2  # LUT outputs: sin/cos/sinc in [-2, 2) -> F+2 bits; reciprocal mantissa
    par, s, pos, res, W, J, WJ, N, sch, sN, piv, L, y, dp = (w[k] for k in ("par", "s", "pos", "res", "W", "J", "WJ", "N", "schur", "sN", "piv", "L", "y", "dp"))
    H = lambda stage, n, a, b: (stage, n, 0, a, b)
    T = lambda stage, n, a, b: (stage, 0, n, a, b)
    inv = [
        H("position", 1, par, s), H("position", 1, s, tw), H("position", 2, pos, tw), H("position", 1, par, s),
        H("LUT interpolation (sinc, g, cos a, sin a, cos 2a, sin 2a)", 6, tw, 18),
        H("Jacobian", 1, s, s), H("Jacobian", 1, J, tw), H("Jacobian", 2, pos, tw), H("Jacobian", 2, pos, s),
        H("W J_p (21) + W J_s (9)", 30, W, J),
        H("normal matrix N_pp (25), N_ps (7), N_ss (3)", 35, J, WJ),
        H("gradient: W r (9), J_p^T (W r) (7), J_s . (W r) (3)", 9, W, res), H("gradient: W r (9), J_p^T (W r) (7), J_s . (W r) (3)", 10, J, WJ),
        H("1/N_ss: LUT interpolation", 1, rw, 18), H("1/N_ss: Newton", 2 * nr, rw, rw),
        H("arc-length elimination: N_ps / N_ss (5), outer product (15), gradient (5)", 25, N, sch),
        H("arc-length update", 5, N, dp), H("arc-length update", 1, N, sch),
        T("track-level d sin f, d cos f", 2, par, tw),
        T("solve LDL^T: L D (10), L (L D) (10)", 20, L, piv),
        T("solve LDL^T: off-diagonal sums (10), x 1/D (10)", 20, L, piv),
        T("solve: 5 x 1/D (LUT interpolation + Newton)", 5, rw, 18), T("solve: 5 x 1/D (LUT interpolation + Newton)", 10 * nr, rw, rw),
        T("solve: forward (10), x 1/D (5), backward (10)", 25, L, y),
    ]
    if beam:
        inv.append(T("beam-line row (d / BS^2)", 1, par, 20))
    return inv


def dsp_table(w, lut, beam, nh=None):
    nh = nh or N_HITS["beam" if beam else "free"]
    inv = inventory(w, lut, beam)
    out, tot_m, tot_s, tot_bl = {}, 0.0, 0.0, 0.0
    for st, ch, ct, wa, wb in inv:
        m = STEPS * (nh * ch + ct)
        sl = m * slices(wa, wb)
        o = out.setdefault(st, dict(mults=0.0, slices=0.0))
        o["mults"] += m
        o["slices"] += sl
        tot_m += m
        tot_s += sl
    return dict(stages=out, mults=tot_m, slices=tot_s, dsp_if_one_slice_per_multiply=math.ceil(tot_m * 22 / 108), dsp=math.ceil(tot_s * 22 / 108), n_hits=nh)


def seed_estimate(w, nh):
    """FastFit seed (not width-scanned; rough multiply count 20 per hit + 40 per track: centred Kasa sums, 2x2 solves, z line, perigee conversion, chord arc lengths), operands = 'hit' class width"""
    m = 20 * nh + 40
    return dict(mults=m, slices=m * slices(w["hit"], w["hit"]), dsp=math.ceil(m * slices(w["hit"], w["hit"]) * 22 / 108))


def latency(lut, nh, clk_mhz=360, dsp_lat=3, add=1, bram=2, nr=None):
    """one track, cycles. Assumptions: hits enter one per clock, every dependent multiply waits for its operands (DSP latency 3: input reg, product reg, output reg),
    additions 1 cycle (adder trees of up to 4 terms: 2), LUT read 2 cycles, interpolation = one more DSP; 1/x = LUT + interpolation + Newton steps (2 DSP stages each);
    GN step = hit pipeline (position -> Jacobian -> W J -> N -> Schur -> accumulate) + sequential LDL^T (5 pivots, each: D, 1/D, L column) + forward / backward substitution + update;
    no overlap of step 2 with step 1, seed = 60 cycles (assumed: sums over hits, 2x2 solves, a LUT atan2 / sqrt, conversion).  Not a synthesis result."""
    nr = lut["nr"] if nr is None else nr
    M = dsp_lat
    rcp = bram + M + nr * 2 * M
    hit = M + add + bram + M + M + M + add + add + M + 2 + M + 2 + rcp + M + M + 1  # u, arg, LUT+interp, ch, ch ca, J, P/res, W r (+sum), WJ, N, 1/N_ss, tmp, outer, accumulate
    col = (M + M + 2 + add) + rcp + (M + 2 + M)  # D_j (L D, L (L D), sum, sub), 1/D_j, L column (products, sum, x 1/D)
    solve = 4 * col + (M + M + 2 + add) + rcp + 2 * 5 * (M + 2) + M
    step = hit + (nh - 1) + solve + 2
    tot = 60 + STEPS * step + 5
    return dict(rcp=rcp, hit_pipeline=hit, solve=solve, per_step=step, total_cycles=tot, ns=tot / clk_mhz * 1e3, clk_mhz=clk_mhz)


if __name__ == "__main__":
    C = json.load(open(sys.argv[1]))[sys.argv[2]]
    for beam in (True, False):
        t = dsp_table(C["widths"], C["lut"], beam)
        print("beam" if beam else "free", t["mults"], t["slices"], t["dsp"], t["dsp_if_one_slice_per_multiply"])
        print(latency(C["lut"], t["n_hits"]))
