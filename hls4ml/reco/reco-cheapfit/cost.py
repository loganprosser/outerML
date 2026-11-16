"""Multiply count of the fit code path (what is counted, in one place).  Unit: one multiplication = one DSP slot; DSP = ceil(mults * 22 / 108)
(22 tracks per 108 clocks, fpga-config/train.py dsp()).  Sized for the maximum of 12 hits (6 modules x 2 sensors), not the mean 10.4.
Counted:  every multiply of the Gauss-Newton path with dense-but-structured algebra (symmetry of 5x5 and 3x3 matrices used, the zero z-column
entries of the (k, phi0, d) Jacobian columns and the unit columns of (z0, tanl) used).
          division / reciprocal = DIV mults (LUT seed + 2 Newton steps), sqrt = DIV.
Not counted (0 DSP): sin/cos/sinc and their derivative function by lookup table; the per-hit 3x3 information matrix W_i = (C_i+eps)^-1 (read from a
          table indexed by module/class, 0 DSP, memory only); additions; comparators (argmax of chi2); the seed (Kasa circle + z line, shared by all
          variants and the same algebra as FastFit); the bias lookup table (LUT).  Fixed-point widths are not modelled.
Per hit, one Gauss-Newton linearisation (build):
  P(p, s_i): x = k s (1), c = s sinc(x) (1), c cos a, c sin a (2), tanl s (1)                                         5
  Jacobian extra: dc/dk = s^2 T(x) (2), c s (1), k-column x/y entries (4)                                              7
  s elimination: W js (9), js.W js (3), 1/Hss (DIV), W js / Hss (3), W_eff = W - q (Wjs)^T, 6 unique (6)               21 + DIV
  normal matrix J^T W_eff J: the (k,f,d) block 6 entries: W_xy J (12) + dots (12); (k,f,d) x (z0,tanl): 6 + 3; z-block 2   35
  gradient J^T W_eff r: W_eff r (9), (k,f,d) 2 each (6), tanl (1)                                                      16
  total build per hit = 84 + DIV = 88
  s_i update (back-substitution): J dp (7), Wjs . (r - J dp) (3), x 1/Hss (1)                                         11
  residual pass for chi2 (P 5, W r 9, dot 3)                                                                          17
  frozen-J gradient pass (P 5, W_eff r 9, J^T r 7)                                                                    21 (+11 if s_i is updated)
Per track and solve: LDL^T of the 5x5 (35 mults + 5 DIV), forward/back (25)                                           80
"""
import math

DIV = 4
BUILD, SUPD, CHI, FGRAD = 84 + DIV, 11, 17, 21
SOLVE = 35 + 25 + 5 * DIV
N_TRK, CYCLES = 22, 108


def dsp(m):
    return math.ceil(m * N_TRK / CYCLES)


def gn(nhits, nmain=2, removal=True, frozen=False, tail="rebuild", ntail=1):
    """worst-case path (the removal happens)"""
    m = 0
    for it in range(nmain):
        m += nhits * ((BUILD if (it == 0 or not frozen) else FGRAD) + (SUPD if it + 1 < nmain or removal else 0)) + SOLVE
    if removal:
        m += nhits * (CHI + (0 if frozen else 0)) + (0)  # chi2 of every hit at the current (p, s)
        for t in range(ntail):
            if tail == "rebuild":
                m += nhits * BUILD + SOLVE
            else:  # downdate: gradient of every hit at the new residual with the stored J (frozen J: FGRAD; the chi pass already did P and W r)
                m += nhits * (FGRAD - 5) + SOLVE
    return m


def old_rough(nhits, steps, per_hit=150, solve=60):
    return (per_hit * nhits + solve) * steps


if __name__ == "__main__":
    print("old rough 2 steps + removal (3 steps), 12 hits:", old_rough(12, 3), dsp(old_rough(12, 3)))
    print("this count, baseline:", gn(12), dsp(gn(12)))
