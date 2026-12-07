| group | classes | magnitude bits 2^k, min..max over elements (calibration, 6000 muons, 2 x margin) | F1b float-exp M 16-24 | F1c float-exp M 20-26 | F3b fixed per element, floating S/inv | F2 float-exp M=28 | CMS widths start |
|---|---|---|---|---|---|---|---|
| in | m, Hm, R, isv, sv, sv2 | -1..14 | 24 b mantissa + exponent | 26 b mantissa + exponent | 36 b fixed | 28 b mantissa + exponent | 20 b fixed |
| proc | GG, PGG, th2, Q | -60..23 | 16 b mantissa + exponent | 20 b mantissa + exponent | 28 b fixed | 28 b mantissa + exponent | 18 b fixed |
| state | x, dx, xs, dxs | -10..6 | 18 b mantissa + exponent | 20 b mantissa + exponent | 32 b fixed | 28 b mantissa + exponent | 18 b fixed |
| cov | C, Cp | -21..6 | 24 b mantissa + exponent | 26 b mantissa + exponent | 44 b fixed | 28 b mantissa + exponent | 20 b fixed |
| S | W, S, det, res, Wb, Sb, resb | -16..29 | 24 b mantissa + exponent | 26 b mantissa + exponent | 26 b mantissa + exponent | 28 b mantissa + exponent | 27 b fixed |
| inv | rdet, Sinv, rdetb | 15..29 | 24 b mantissa + exponent | 26 b mantissa + exponent | 26 b mantissa + exponent | 28 b mantissa + exponent | 18 b mantissa + exponent |
| gain | K, KW, Kb | -22..11 | 24 b mantissa + exponent | 26 b mantissa + exponent | 40 b fixed | 28 b mantissa + exponent | 18 b fixed |
| smo | Cpinv, A | -39..44 | 24 b mantissa + exponent | 26 b mantissa + exponent | 40 b fixed | 28 b mantissa + exponent | 20 b fixed |
| ep | resE, zres, cav, icav, isg, zc, zz, beta, e, ifr, tqi, trhoi, mt, ln, lsn, sn, iln, ilam, mp, Rp, tq, trho | -22..24 | 20 b mantissa + exponent | 22 b mantissa + exponent | 44 b fixed | 28 b mantissa + exponent | 18 b fixed |

| item | F1b float-exp M 16-24 | F1c float-exp M 20-26 | F3b fixed per element, floating S/inv | F2 float-exp M=28 | CMS widths start |
|---|---|---|---|---|---|
| stub hit grid r / phi / z | 2^-10 cm / 2^-20 rad / 2^-10 cm | 2^-10 cm / 2^-20 rad / 2^-10 cm | 2^-10 cm / 2^-20 rad / 2^-10 cm | 2^-10 cm / 2^-20 rad / 2^-10 cm | 2^-5 cm / 2^-15 rad / 2^-5 cm |
| 1/x | table 2^7 entries (address 7 b), 18-bit words, 2 Newton steps, 28 fractional bits | table 2^7 entries (address 7 b), 18-bit words, 2 Newton steps, 28 fractional bits | table 2^7 entries (address 7 b), 18-bit words, 2 Newton steps, 28 fractional bits | table 2^7 entries (address 7 b), 18-bit words, 2 Newton steps, 28 fractional bits | table 2^9 entries (address 9 b), 16-bit words, 1 Newton steps, 20 fractional bits |

| design | K4c DSP48E2 | K4 RTS DSP48E2 | B1 DSP48E2 | K4c cycles (360 MHz) | B1 cycles | K4c ns | B1 ns |
|---|---|---|---|---|---|---|---|
| F1 float-exp M 14-24 | 683 | 583 | 996 | 1942 | 2734 | 5393 | 7595 |
| F2 float-exp M=28 | 1438 | 1231 | 2150 | 1942 | 2734 | 5393 | 7595 |
| F3 fixed per element, floating S/inv | 972 | 990 | 1696 | 1942 | 2734 | 5393 | 7595 |
| F1b float-exp M 16-24 | 727 | 619 | 1088 | 1942 | 2734 | 5393 | 7595 |
| F1c float-exp M 20-26 | 762 | 638 | 1127 | 1942 | 2734 | 5393 | 7595 |
| F3b fixed per element, floating S/inv | 1188 | 1323 | 2141 | 1942 | 2734 | 5393 | 7595 |
| CMS widths start | 495 | 487 | 796 | 1942 | 2734 | 5393 | 7595 |
| cost.md (one slice per multiply) | 360 | 308 | 538 | 1402 | 2122 | 3895 | 5894 |
