### widths (bits, signed, incl. sign; 2 headroom integer bits above the profile maximum)

| class | content | integer bits I (min..max over entries) | W beam | W free | joint |
|---|---|---|---|---|---|
| hit | stub x, y, z after Lorentz table (sector frame) | 8..11 | 31 | 20 | 31 |
| arg | angles u = kappa s / 2, phi0 + u, phi0 + 2u | 3..5 | 31 | 31 | 31 |
| pos | chord, dK/dkappa, helix point | 8..13 | 32 | 29 | 32 |
| res | residual hit - helix point | 6..10 | 25 | 32 | 32 |
| W | weight matrix entries (table) | 22..24 | 34 | 27 | 34 |
| J | Jacobians J_p, J_s | 2..15 | 34 | 32 | 34 |
| WJ | W J_p, W J_s, W r | 22..36 | 34 | 32 | 34 |
| N | N_pp, N_ps, N_ss, b_p, b_s (accumulated) | 24..47 | 36 | 33 | 36 |
| schur | 1/N_ss, N_ps/N_ss, Schur-reduced N and b | -19..46 | 31 | 30 | 31 |
| sN | Jacobi-scaled (shift by 2^k) normal matrix | 3..3 | 32 | 33 | 33 |
| piv | LDL^T pivots D, 1/D | 0..15 | 28 | 30 | 30 |
| L | LDL^T factor L | 0..8 | 29 | 33 | 33 |
| y | scaled gradient, forward / back substitution values | 9..22 | 32 | 32 | 32 |
| dp | parameter update | -2..11 | 28 | 23 | 28 |
| par | helix parameters (seed and state) | -1..11 | 30 | 29 | 30 |
| s | arc lengths (one per hit) | 9..10 | 29 | 32 | 32 |
| in_r | stub r input (CMS DTC base = range/2^w) |  | 24 | 21 | 24 |
| in_phi | stub phi input |  | 35 | 30 | 35 |
| in_z | stub z input |  | 22 | 20 | 22 |
| lor | Lorentz table (fractional bits) |  | 21 | 27 | 27 |

### 1 sigma, beam mode, config 'min (this mode)': float vs fixed (same muons), all |eta|, [units]

| parameter | 2-5 GeV | 5-10 GeV | 10-30 GeV | 30-65 GeV | 65-100 GeV | 100-135 GeV | >=135 GeV |
|---|---|---|---|---|---|---|---|
| z0 [mm] float | 2.665 | 1.721 | 1.345 | 1.287 | 1.219 | 1.249 | 1.247 |
| z0 [mm] fixed | 2.664 | 1.734 | 1.345 | 1.289 | 1.218 | 1.264 | 1.246 |
| phi [mrad] float | 1.317 | 0.5853 | 0.2463 | 0.1286 | 0.09527 | 0.08727 | 0.08108 |
| phi [mrad] fixed | 1.32 | 0.5859 | 0.2461 | 0.1295 | 0.09504 | 0.08731 | 0.08125 |
| pt [% of pT] float | 1.153 | 1.028 | 1.12 | 1.396 | 1.845 | 2.404 | 3.066 |
| pt [% of pT] fixed | 1.154 | 1.034 | 1.119 | 1.392 | 1.847 | 2.403 | 3.075 |
| eta [1e-4] float | 35.77 | 23.6 | 18 | 16.69 | 16.33 | 16.37 | 16.15 |
| eta [1e-4] fixed | 35.74 | 23.6 | 17.97 | 16.66 | 16.27 | 16.41 | 16.23 |

largest cell increases (cells >= 100 muons): eta|endcap|>=135 +1.30 %, z0|endcap|30-65 +1.20 %, z0|all|100-135 +1.18 %, eta|endcap|30-65 +1.09 %, eta|barrel|100-135 +0.99 %, z0|barrel|2-5 +0.88 %

### better / tie / worse vs float (112 cells, paired bootstrap B=400, 95 %), beam

| configuration | W/T/L | muons lost vs float | tracks with a saturation |
|---|---|---|---|
| min (this mode) | 0/112/0 | 0 | 0 / 39486 |
| min, LUT retrained on the fixed-point fit | 0/112/0 | 0 | 0 / 39486 |
| min (joint beam + free: class-wise maximum) | 0/112/0 | 0 | 0 / 39486 |
| min + CMS DTC stub input (r 12, phi 15, z 14) | 0/65/47 | 0 | 0 / 39486 |
| min + CMS TTTrack output word | 0/90/22 | 0 | 4 / 39486 |
| CMS stub input + 20-bit internal classes + CMS output word | 0/0/112 | 34817 | 11895 / 39486 |
| 20-bit internal classes, min inputs | 0/0/112 | 34946 | 9191 / 39486 |
| uniform 28 bits (all classes), min inputs | 0/4/108 | 9158 | 1 / 39486 |
| uniform 32 bits (all classes), min inputs | 0/55/57 | 0 | 0 / 39486 |
| uniform 36 bits (all classes), min inputs | 0/112/0 | 0 | 0 / 39486 |
| uniform 40 bits (all classes), min inputs | 0/112/0 | 0 | 0 / 39486 |
| uniform 44 bits (all classes), min inputs | 0/112/0 | 0 | 0 / 39486 |

### 1 sigma, free mode, config 'min (this mode)': float vs fixed (same muons), all |eta|, [units]

| parameter | 2-5 GeV | 5-10 GeV | 10-30 GeV | 30-65 GeV | 65-100 GeV | 100-135 GeV | >=135 GeV |
|---|---|---|---|---|---|---|---|
| d0 [um] float | 475.5 | 230.2 | 125.8 | 99.74 | 93.77 | 87.02 | 84.83 |
| d0 [um] fixed | 477.1 | 231.7 | 125.9 | 99.46 | 94.3 | 86.46 | 85.7 |

largest cell increases (cells >= 100 muons): d0|endcap|100-135 +4.03 %, d0|transition|65-100 +2.38 %, d0|endcap|>=135 +1.43 %, d0|endcap|65-100 +1.31 %, d0|barrel|65-100 +1.31 %, d0|transition|100-135 +1.07 %

### better / tie / worse vs float (28 cells, paired bootstrap B=400, 95 %), free

| configuration | W/T/L | muons lost vs float | tracks with a saturation |
|---|---|---|---|
| min (this mode) | 0/28/0 | 0 | 0 / 39616 |
| min, LUT retrained on the fixed-point fit | 0/28/0 | 0 | 0 / 39616 |
| min (joint beam + free: class-wise maximum) | 0/28/0 | 0 | 0 / 39616 |
| min + CMS DTC stub input (r 12, phi 15, z 14) | 0/23/5 | 0 | 0 / 39616 |
| min + CMS TTTrack output word | 2/24/2 | 0 | 8 / 39616 |
| CMS stub input + 20-bit internal classes + CMS output word | 0/0/28 | 34555 | 10214 / 39616 |
| 20-bit internal classes, min inputs | 0/0/28 | 34763 | 8449 / 39616 |
| uniform 28 bits (all classes), min inputs | 0/4/24 | 8836 | 0 / 39616 |
| uniform 32 bits (all classes), min inputs | 0/28/0 | 0 | 0 / 39616 |
| uniform 36 bits (all classes), min inputs | 0/28/0 | 0 | 0 / 39616 |
| uniform 40 bits (all classes), min inputs | 0/28/0 | 0 | 0 / 39616 |
| uniform 44 bits (all classes), min inputs | 0/28/0 | 0 | 0 / 39616 |

### DSP48E2 slices

| mode | widths | multiplies / track | multiplies as 1 slice each (DSP) | slices / track | DSP (width rule) |
|---|---|---|---|---|---|
| beam | this mode | 1716 | 350 | 6558 | 1336 |
| beam | joint | 1716 | 350 | 6764 | 1378 |
| free | this mode | 1716 | 350 | 5759 | 1174 |
| free | joint | 1716 | 350 | 6771 | 1380 |

per stage (beam, joint widths):

| stage | multiplies / track | slices / track |
|---|---|---|
| position | 57 | 230 |
| LUT interpolation (sinc, g, cos a, sin a, cos 2a, sin 2a) | 69 | 138 |
| Jacobian | 69 | 276 |
| W J_p (21) + W J_s (9) | 344 | 1378 |
| normal matrix N_pp (25), N_ps (7), N_ss (3) | 402 | 1607 |
| gradient: W r (9), J_p^T (W r) (7), J_s . (W r) (3) | 218 | 872 |
| 1/N_ss: LUT interpolation | 11 | 23 |
| 1/N_ss: Newton | 23 | 138 |
| arc-length elimination: N_ps / N_ss (5), outer product (15), gradient (5) | 287 | 1148 |
| arc-length update | 69 | 276 |
| track-level d sin f, d cos f | 4 | 16 |
| solve LDL^T: L D (10), L (L D) (10) | 40 | 160 |
| solve LDL^T: off-diagonal sums (10), x 1/D (10) | 40 | 160 |
| solve: 5 x 1/D (LUT interpolation + Newton) | 30 | 140 |
| solve: forward (10), x 1/D (5), backward (10) | 50 | 200 |
| beam-line row (d / BS^2) | 2 | 4 |

seed estimate: 155 multiplies, 619 slices, 127 DSP

latency: {"rcp": 11, "hit_pipeline": 45, "solve": 185, "per_step": 236.74, "total_cycles": 538.48, "ns": 1495.7777777777778, "clk_mhz": 360}