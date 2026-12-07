# Fixed-point feasibility of K4c and B1 (2026-12-06)

Numbers: `results_final.json`, `results_final2.json`, `results_cms.json`, `tables_*.md`, `sigma_table.md`, `widths.md`, `dsp.json`; logs in `logs/`; scan logs `logs/ana_hold_s*.txt`. Code: `fplib.py` (emulation), `run_fp.py`, `eval_fp.py` (harness bootstrap), `dsp.py`, `mkspecs.py`.
Sample: gun17 test muons (A 2-30 GeV, B 30-200 GeV, 40,000), beam mode 39,447 common muons, free mode 39,616. 1 sigma = (P84.13 - P15.87)/2 of estimate - truth. Bootstrap: paired, 95 %, 400 resamples, 7 pT bins x 4 |eta| regions = 112 beam cells (z0, phi, pT, eta), 28 free-mode d0 cells. Every row gets its own calibration LUT fitted on its own training muons (40,000 per mode).

## Result in short
- Emulation with quantisation off reproduces the float code: full test set, both modes, max |difference| to `boxcheap/out/bk_test_fin.npz`: K4c 1e-11 (c), 4e-12 (eta), 9e-13 rad (phi), 7e-12 cm (d0), 3e-10 cm (z0); K4 RTS 2e-11 / 1e-10 / 9e-13 / 7e-12 / 1.5e-9; B1 2e-8 / 1e-8 / 8e-9 / 1e-7 / 7e-7 (B1 differs from the float code only by an algebraically equal rearrangement of the EP site and the module-table basis; `logs/check_off_test.txt`). NaN patterns identical.
- The CMS firmware KF widths do not work for these filters (C 20 b, R 20 b, x/K 18 b, S 27 b, stub grid r 12 b / phi 15 b / z 14 b): 108/112 beam cells worse for K4c and B1, 28/28 free-mode d0 cells worse, 16 % more beam tracks than in float fail (NaN).
- Smallest tested widths with 0 worse cells in all of 112 + 28 cells, for K4c, K4 RTS and B1: floating exponent, **mantissa 20-26 bits** (F1c below, about single precision), stub grid 2^-10 cm (r, z) and 2^-20 rad (phi), 1/x from a 2^7-entry table + 2 Newton steps. M = 28 everywhere (F2) also passes. M 16-24 (F1b) has 1 worse cell (B1, eta, all |eta|, 10-30 GeV: 1 sigma +0.49 %). Ratio of 1 sigma fixed / float over all 140 cells: 0.982 to 1.0145 (F1c).
- Plain signed fixed point (per-element integer bits, calibrated) fails for S = R + HCH^T, det and 1/S (range 2^-16..2^29 per track, fails at W = 48): those need the floating exponent. The covariance C needs about 40 b fixed (or M = 24-26 float). With S and 1/S floating, C 44 b, gain 40 b, EP tables 44 b (F3b): K4c has 2 worse cells (pT 2-5 GeV, all |eta| +1.0 %, transition +3.9 %), K4 RTS and B1 0 worse.
- B1's z0 / eta gain over K4 RTS survives (same comparison as the report, all |eta|): z0 -1.4 / -5.1 / -7.4 %, eta -1.3 / -5.0 / -7.2 % at 2-5 / 10-30 / >=135 GeV for F1c, against -1.4 / -5.0 / -6.9 % and -0.9 / -5.2 / -6.8 % in float. Paired bootstrap B1 vs K4 RTS (beam 112 cells): float 47/65/0, F1c 48/64/0, F3b 49/63/0 (W/T/L).
- DSP48E2 (27 x 18 slices, rule below), 22 tracks per 108 clocks: F1c K4c 762, K4 RTS 638, B1 1127, against 360 / 308 / 538 in cost.md (1 slice per multiply). Latency estimate at 360 MHz: K4c 1942 cycles (5.4 us), B1 2734 cycles (7.6 us); with 1-slice multiplies 1402 / 2122 cycles (3.9 / 5.9 us).
- Synthesis not possible: `which vivado vitis_hls` finds nothing on lnx4555 and lnx7188 (no /opt/Xilinx, /tools/Xilinx).

## Widths (floating exponent: mantissa bits + sign; fixed: total bits W incl. sign, integer bits per element from the calibrated range)

Passing design F1c, plus the near passing and failing ones. Full table with all classes: `widths.md`.

| group (classes) | magnitude bits 2^k over elements | F1b (1 worse cell) | **F1c (0 worse)** | F2 (0 worse) | F3b (2 worse, fixed) | CMS widths (fails) |
|---|---|---|---|---|---|---|
| in: m, Hm, R, 1/sv, sv, sv^2 (module table, stub residual) | -1..14 | 24 | **26** | 28 | 36 fixed | 20 fixed |
| proc: GG, PGG, theta^2, Q (process noise) | -60..23 | 16 | **20** | 28 | 28 fixed | 18 fixed |
| state: x, dx, xs, dxs | -10..6 | 18 | **20** | 28 | 32 fixed | 18 fixed |
| cov: C, C + Q | -21..6 | 24 | **26** | 28 | 44 fixed | 20 fixed |
| S: C H^T, S = R + H C H^T, det, residual | -16..29 | 24 | **26** | 28 | 26 float | 27 fixed |
| inv: 1/det (1/x), S^-1 | 15..29 | 24 | **26** | 28 | 26 float | 18 float |
| gain: K, K W^T | -22..11 | 24 | **26** | 28 | 40 fixed | 18 fixed |
| smo: smoother inverse and gain (C + Q)^-1, A | -39..44 | 24 | **26** | 28 | 40 fixed | 20 fixed |
| ep: whitened residual, cavity c, 1/c, 1/sigma_c, moment-table outputs, lam', s', 1/lam', m', R' | -22..24 | 20 | **22** | 28 | 44 fixed | 18 fixed |
| stub grid r / phi / z | | 2^-10 cm / 2^-20 rad / 2^-10 cm | same | same | same | 2^-5 cm / 2^-15 rad / 2^-5 cm |
| 1/x | | 2^7-entry table (address 7 b), 18 b words, 2 Newton steps, 28 fractional bits | same | same | same | 2^9 entries, 16 b, 1 step, 20 fractional bits |

- Stub grid: the hits (cluster position incl. Lorentz shift, bend pseudo-hit) are rounded in cylinder coordinates before the module steps are built. Grid 2^-5 / 2^-8 / 2^-9 / 2^-10 cm (with the phi grid 2^-15 / -18 / -19 / -20 rad) gives up to +19 % / +3 % / +1.6 % / +1.3 % in 1 sigma in single hold-out cells (hits only, `logs/ana_hold_s1.txt`, small-cell noise included); the full test with 2^-10 cm (10 um) is clean. This is an absolute grid; module-relative firmware stub formats are finer than their bit counts suggest (not emulated).
- 1/x: Newton with 1 step needs a 2^10 to 2^11-entry table (address 11 bits: 5 worse cells in the scan), 2 steps from 2^7 entries is enough (`logs/ana_hold_s6.txt`), as the 4 multiplies per reciprocal in cost.md.
- Floating exponent was needed for: S, det, S^-1, 1/x (range 2^-16..2^29 per track, because the first updates of every track run against the weak prior: state components reach 2^5, S reaches 2^23) and, for the group scan with everything else float, C (fixed needs 40 b; fixed W = 24-32 for C fails, `logs/ana_hold_s2.txt`, `s5`), the gain (36-40 b fixed) and the EP outputs (40 b fixed; floating 14 b suffices). Per-element scaling (one fixed binary point per matrix element, calibrated) was used for every fixed class; a single <W, I> per matrix was not tried.
- Group scan (others at M = 24, hits 2^-9; `logs/ana_hold_s4.txt`): needed M (cells > 2 % worse in the hold-out scan vanish at): in 20-22, cov 22, S 22, 1/S 22-24, gain 22, state 14-16, proc 14, smo 14 for K4c / B1 but 24 for K4 RTS (its output is the smoothed state), ep 14.

## 1 sigma, float vs fixed, lowest and highest pT bin (all |eta|, with LUT)

Beam mode for pT, z0, phi, eta; free mode for d0. Columns: 2-5 GeV / >=135 GeV. Other regions: `tables_final2.md`, `tables_final.md`.

| arithmetic | algorithm | pT [% of pT] 2-5 / >=135 GeV | z0 [mm] 2-5 / >=135 | phi [mrad] 2-5 / >=135 | eta [1e-4] 2-5 / >=135 | d0 [um] 2-5 / >=135 |
|---|---|---|---|---|---|---|
| float | K4c | 1.031 / 2.491 | 1.737 / 1.098 | 1.037 / 0.06645 | 29.58 / 14.58 | 405.1 / 68.96 |
| F1c float-exp M 20-26 | K4c | 1.031 / 2.495 | 1.736 / 1.098 | 1.035 / 0.06643 | 29.64 / 14.62 | 404 / 69.01 |
| F2 float-exp M=28 | K4c | 1.029 / 2.496 | 1.734 / 1.098 | 1.036 / 0.06642 | 29.55 / 14.62 | 405.1 / 68.78 |
| F3b fixed per element, floating S/inv | K4c | 1.041 / 2.499 | 1.75 / 1.098 | 1.039 / 0.06641 | 29.66 / 14.62 | 405.8 / 68.98 |
| F1 float-exp M 14-24 | K4c | 1.04 / 2.497 | 1.738 / 1.099 | 1.034 / 0.06655 | 29.61 / 14.63 | 406.3 / 68.9 |
| float | K4 RTS | 1.043 / 2.492 | 1.728 / 1.097 | 1.04 / 0.06648 | 29.56 / 14.61 | 408.9 / 68.93 |
| F1c float-exp M 20-26 | K4 RTS | 1.045 / 2.492 | 1.724 / 1.099 | 1.038 / 0.06647 | 29.59 / 14.65 | 408.6 / 68.8 |
| F2 float-exp M=28 | K4 RTS | 1.044 / 2.491 | 1.725 / 1.098 | 1.038 / 0.06647 | 29.56 / 14.63 | 408.5 / 68.92 |
| F3b fixed per element, floating S/inv | K4 RTS | 1.044 / 2.489 | 1.724 / 1.097 | 1.038 / 0.06646 | 29.59 / 14.63 | 409.3 / 68.85 |
| F1 float-exp M 14-24 | K4 RTS | 1.048 / 2.497 | 1.728 / 1.1 | 1.039 / 0.06652 | 29.56 / 14.58 | 408.9 / 68.79 |
| float | B1 | 1.025 / 2.505 | 1.704 / 1.022 | 1.036 / 0.06596 | 29.29 / 13.61 | 409.7 / 67.24 |
| F1c float-exp M 20-26 | B1 | 1.024 / 2.503 | 1.7 / 1.018 | 1.037 / 0.06607 | 29.21 / 13.59 | 409.1 / 67.27 |
| F2 float-exp M=28 | B1 | 1.023 / 2.505 | 1.703 / 1.018 | 1.037 / 0.06605 | 29.18 / 13.61 | 409.2 / 67.19 |
| F3b fixed per element, floating S/inv | B1 | 1.022 / 2.508 | 1.7 / 1.018 | 1.038 / 0.06616 | 29.17 / 13.61 | 408.7 / 67.24 |
| F1 float-exp M 14-24 | B1 | 1.027 / 2.507 | 1.71 / 1.017 | 1.039 / 0.06598 | 29.31 / 13.63 | 408.8 / 67.11 |

F1 (M 14-24, smoother 24): 0 worse for K4c and K4 RTS, B1 1 worse cell (eta, all |eta|, 10-30 GeV, +0.38 %); F2: 0 worse for all three.

## Better / tie / worse versus float (same algorithm, both with their own LUT; W/T/L, W = fixed better)

| design | K4c beam 112 | K4 RTS beam 112 | B1 beam 112 | K4c d0 28 | K4 RTS d0 28 | B1 d0 28 |
|---|---|---|---|---|---|---|
| F1 M 14-24 | 0/112/0 | 0/112/0 | 0/111/1 | 0/28/0 | 0/28/0 | 0/28/0 |
| F1b M 16-24 | 0/112/0 | 0/112/0 | 0/111/1 | 0/28/0 | 0/28/0 | 0/28/0 |
| **F1c M 20-26** | 0/112/0 | 0/112/0 | 0/112/0 | 0/28/0 | 0/28/0 | 0/28/0 |
| F2 M = 28 | 0/112/0 | 0/112/0 | 0/112/0 | 0/28/0 | 0/28/0 | 0/28/0 |
| F3b fixed + floating S, 1/S | 0/110/2 | 0/112/0 | 0/112/0 | 0/28/0 | 0/28/0 | 0/28/0 |
| CMS widths | 0/4/108 | 2/36/74 | 0/4/108 | 0/0/28 | 0/18/10 | 0/0/28 |

(the CMS row is a separate evaluation, `tables_cms.md`.) Largest 1 sigma ratio fixed / float over the 112 + 28 cells for F1c: K4c 1.0145 (pT, transition, 2-5 GeV), K4 RTS 1.0093 (z0, transition, 65-100 GeV), B1 1.0125 (eta, transition, >=135 GeV); d0 at most 1.0088. First-round F1 / F3 with a 16 b mantissa / 28 b fixed smoother had K4 RTS 98 / 5 worse cells (K4 RTS returns the smoothed state itself; log overwritten by the second round); B1 was clean with that smoother.

## B1 gain over its base survives (B1 + LUT vs K4 RTS + LUT in the same arithmetic; change of 1 sigma, all |eta|)

| arithmetic | z0 2-5 | z0 10-30 | z0 >=135 | eta 2-5 | eta 10-30 | eta >=135 | pT 2-5 | pT 10-30 | pT >=135 |
|---|---|---|---|---|---|---|---|---|---|
| float | -1.4 % | -5.0 % | -6.9 % | -0.9 % | -5.2 % | -6.8 % | -1.7 % | -0.4 % | +0.5 % |
| F1b | -0.9 % | -5.0 % | -7.7 % | -1.6 % | -4.7 % | -6.7 % | -1.9 % | +0.0 % | +0.5 % |
| F1c | -1.4 % | -5.1 % | -7.4 % | -1.3 % | -5.0 % | -7.2 % | -2.0 % | -0.4 % | +0.4 % |
| F2 | -1.3 % | -5.0 % | -7.2 % | -1.3 % | -5.0 % | -7.0 % | -2.0 % | -0.3 % | +0.6 % |
| F3b | -1.4 % | -5.1 % | -7.2 % | -1.4 % | -5.0 % | -7.0 % | -2.1 % | -0.4 % | +0.7 % |

Bootstrap B1 vs K4 RTS, beam 112 cells W/T/L: float 47/65/0, F1b 45/67/0, F1c 48/64/0, F2 50/62/0, F3b 49/63/0; free d0 28 cells: 8/20/0, 7/21/0, 8/20/0, 8/20/0, 8/20/0.

## DSP48E2 and latency

Rule: one signed 27 x 18 multiplier per DSP48E2; a w_a x w_b product takes min over operand order of ceil(w_a / 27) x ceil(w_b / 18) slices (wider operands tiled, partial products added in the 48-bit post-adder, additions free). Floating-exponent classes count mantissa + sign as the operand width; shifters and exponent logic cost no DSP. Reciprocal = 1 x (S, r) + 3 x (r, r), r = nrw + 1 = 29 bits. Total = ceil(sum(multiplies x slices) x 22 / 108), multiplies per track from cost.py (K4c 1764, K4 RTS 1510, B1 2638, assigned to the class pairs in `dsp.py`), table lookups and additions free.

| design | K4c | K4 RTS | B1 | worse cells (beam 112 + d0 28) |
|---|---|---|---|---|
| cost.md (1 slice per multiply) | 360 | 308 | 538 | |
| F1 M 14-24 | 683 | 583 | 996 | 1 (B1) |
| F1b M 16-24 | 727 | 619 | 1088 | 1 (B1) |
| **F1c M 20-26** | **762** | **638** | **1127** | 0 |
| F2 M = 28 | 1438 | 1231 | 2150 | 0 |
| F3b fixed + floating S, 1/S | 1188 | 1323 | 2141 | 2 (K4c) |
| CMS widths (fails) | 495 | 487 | 796 | 108 |

Latency (360 MHz, assumptions): one shared update datapath per track; multiply 4 cycles (6 when the operands need 2 slices), add 1, table 2; the chain of one 2-row update is W = C H^T (mult + 3 adder levels), S, det, 1/det (table + 2 Newton steps), S^-1, K, update = 52 cycles (72 with 2-slice multiplies); real hit and bend row are sequential (2 per module). K4c = (5.74 + 6.74) modules x 2 updates + 2; B1 = RTS forward 6.74 + smoother 6.74 steps of about 90 cycles + EP chain (hits in parallel, about 61-87 cycles) + outside-in pass 6.74 + beam row. Results: cost.md widths 1402 / 2122 cycles (3.9 / 5.9 us), F1c 1942 / 2734 cycles (5.4 / 7.6 us). Throughput comes from the time multiplexing of cost.md (22 tracks per 108 clocks); this is the depth of one track only.

## Saturation (test set, fraction of quantisations clipped, ranges from 2 x the maximum on 3000 + 3000 training muons)

- Floating-exponent designs F1, F1b, F1c, F2: no saturation (exponent unbounded in the emulation; the exponent range needed is 2^-60..2^44 in the table above, about 7 bits).
- F3b (fixed): smoother gain A 4.9 % (beam) / 7.9 % (free) of its elements clipped (does not show in K4 RTS or B1 resolution; clipped elements not studied); all others <= 1e-5: zres 9e-6, KW 8e-6, K 4e-6, xs 4e-6, C 2e-6, x 4e-7 (beam); sn 6e-6, KW 5e-6, dx 4e-6, m 3e-6 (free).
- `out/sat_*_final*.json`; per-class counts for every run.

## What covariance and gain need (summary)
- C, C + Q, S, 1/S, K: floating exponent with 26 mantissa bits, or per-element fixed point with 40-44 b (C 44, K 40) plus floating S and 1/S. Ranges are wide because every track starts from the weak prior of the float code (prior 1 sigma: phi 0.0102 rad, d0 1 cm in free mode / 10 um in beam mode, z0 5 cm, tan(lambda) 0.5): the first updates use differences of large numbers. A tighter seed-based prior would change the float algorithm (not tested) and probably cut the width; not done.
- State x, process noise and EP terms are cheap: 16-20 b mantissa.

## Checked
- Emulation = float code to the differences listed above on the full test set (40,000 muons x both modes x 3 algorithms).
- Test set: bootstrap W/T/L vs float for 5 arithmetic designs + CMS widths, 3 algorithms, with refitted LUTs; B1-vs-base in float and fixed; saturation counts; scans on a 6,000-muon hold-out (beam) and 4,000 training muons (free) with 1 sigma ratios (`ana_scan.py`, 20 to 60 configs per scan, 7 pT bins x 3 regions).
- DSP counts by an explicit rule; latency by a stated chain model.

## Not checked
- Vivado / Vitis HLS synthesis, timing closure, real DSP packing, BRAM for the tables: no tools on lnx4555 / lnx7188.
- Reference helix: the linearisation point is the float LM W fit of the stub hits (as the float code); a firmware seed (tracklet / DR output format) and its quantisation were not used. The state x is the delta from it, which makes the state ranges optimistic.
- Stub formats: absolute cylinder grid, not the module-relative DTC / TM formats; Lorentz shift, bend, module tables (b, a, sv, G G^T, material) enter as float values rounded to their class widths; the module-table derivation is float.
- The 5 x 5 inverse of the smoother is a float inverse with quantised output (internal LDL arithmetic not emulated); rsqrt, theta^2 (log, sqrt of the Highland formula) and 1/c are float then quantised; the bilinear moment table (24 x 57 entries) is quantised per entry.
- Only the 1/det reciprocal is the table + Newton model; the other divisions of cost.md use the same 4 multiplies in the DSP count.
- Class widths were scanned per group, not per class; DSP counts are upper bounds (more classes could be narrower, 2-slice products could be reduced by splitting widths below 18 b).
- TTTrack output-word quantisation, pileup (no PU run), the tracklet / TM / DR front end, bias-LUT precision (the LUT is float).
- Latency is a model (no pipeline schedule); the cost.md multiply counts are used as given.

## Tighter prior (2026-12-07)

New files (suffix _prior): `prior_table.py` + `prior_table_prior.json`, `mkspecs_prior.py`, `specs_*_prior*.json`, `specs_pf.json`, `ranges_prior.json`, `eval_fp_prior.py`, `ana_scan_prior.py`, `dsp_prior.py` + `dsp_prior.json`, `results_pf.json`-style logs (`logs/eval_pf.txt`, `logs/eval_final_prior*.txt`), `results_final_prior.json`, `results_final_prior2.json`, `tables_final_prior*.md`, `sigma_table_prior.md`. Earlier results untouched.

### Prior
- Centre: the reference helix q = the converged W fit (`FL._w`, LM) that kfimp / bckf use as their seed. It is not a closed-form seed (the closed-form FastFit / Kasa seed of boxcheap part A is not used by K4c / B1); an FPGA cannot compute this LM fit, so the prior is "as tight as the seed it is centred on", centre quality not changed.
- Width: K x sigma of (seed - truth), sigma = (P84.13 - P15.87)/2 on 12,000 TRAINING muons per mode, per seed-pT bin (edges 5, 10, 30, 65, 100 GeV), per parameter: kappa relative, phi0, d, z0, tan(lambda) (`prior_table_prior.json`). Example 10-30 GeV beam: kappa 1.4 %, phi 0.26 mrad, d 8.8 um, z0 1.26 mm, tan(lambda) 0.0033 (free mode d 0.125 mm). Beam mode keeps the 10 um beam-line d prior. The old prior: phi 0.0102 rad, d0 1 cm free, z0 5 cm, tan(lambda) 0.5.
- Float check against the original prior (own LUT per row, paired bootstrap 95 %, 400 resamples, W/T/L of 112 beam cells, 28 d0 cells), `logs/eval_pf.txt`:

| K | K4c beam | K4 RTS beam | B1 beam | K4c d0 | K4 RTS d0 | B1 d0 |
|---|---|---|---|---|---|---|
| 3 | 0/108/4 | 0/106/6 | 0/100/12 | 0/28/0 | 0/28/0 | 0/26/2 |
| 5 | 0/111/1 | 0/110/2 | 0/112/0 | 0/28/0 | 0/28/0 | 0/27/1 |
| **10** | 0/112/0 (final run: 1/111/0) | 0/112/0 | 0/112/0 | 0/28/0 | 0/28/0 | 0/28/0 |

  A seed prior of 3 sigma changes the resolution (informative prior on a seed that already used the same hits); **10 sigma is the tightest tested with 0 worse** and is used below. It is not very tight: kappa and phi priors are about as wide as before at high pT, z0 5 x and tan(lambda) 15 x tighter.

### Widths with the 10 sigma prior (same scan, 0 worse of 112 + 28 vs float with the same prior, each row with its own LUT)

| design | groups (in / proc / state / cov / S / inv / gain / smo / ep) | worse beam 112 (K4c, K4 RTS, B1) | worse d0 28 | DSP48E2 K4c / K4 RTS / B1 |
|---|---|---|---|---|
| old prior, F1c | float M 26 / 20 / 20 / 26 / 26 / 26 / 26 / 26 / 22 | 0, 0, 0 | 0 | 762 / 638 / 1127 |
| **PG1 float exponent** | M 24 / 18 / 18 / 24 / 24 / 24 / 24 / 24 / 20 | 0, 0, 0 | 0, 0, 0 | 762 / 638 / 1127 |
| PF1 (F1c widths) | as F1c | 0, 0, 0 | 0 | 762 / 638 / 1127 |
| PF2 | M 22 / 16 / 16 / 22 / 22 / 22 / 22 / 22 / 18 | 0, 0, 1 | 0 | 683 / 583 / 1024 |
| old prior, F3b (fixed, 2 worse) | fixed 36 / 28 / 32 / 44 / S, 1/S float 26 / 40 / 40 / 44 | 2, 0, 0 | 0 | 1188 / 1323 / 2141 |
| **PF3 fixed, one binary point per element** | fixed 28 / 24 / 24 / **32** / S, 1/S float M 24 / **32** / 36 / 40 | 0, 0, 0 | 0, 0, 0 | 884 / 919 / 1569 |
| PG2 fixed | 28 / 24 / 20 / 28 / M 22 / 28 / 32 / 32 | 6, 0, 104 | 7 (K4c), 27 (B1) | 884 / 919 / 1534 |
| PG3 fixed | as PF3, S and 1/S M 20 | 0, 0, 4 | 4 (K4c), 5 (B1) | 884 / 919 / 1569 |
| CMS firmware widths, fine stub grid | C 20, R 20, x 18, K 18, S 27 fixed | 112, 112, 112 | 28, 28, 28 | 495 / 487 / 796 |

- Floating exponent: the minimum drops about 2 mantissa bits (K4c / K4 RTS / B1 all pass at M 18-24 instead of 20-26), from `PG1`; M 16-22 has 1 worse cell (B1).
- Fixed point (one binary point per element, calibrated ranges): now viable. C needs 32 bits (was 44, 28 fails), gain 32 (was 40), in 28 (was 36), EP terms 40 (was 44), smoother 36. S, det, S^-1 and 1/x still need the floating exponent (24 bits mantissa; 20 fails in B1 and in free-mode d0): the range of S is set by the EP sites (variance up to 2^23) and not by the prior.
- The CMS firmware widths still do not pass: 112 of 112 beam cells worse in K4c, K4 RTS and B1; the mean 1 sigma is far off (z0 +64 % at >=135 GeV for B1). Saturation: Wb 96 %, resb 83 %, xs 56 %, zres 54 %, Sb 50 %, icav / isg 37 %, Cp 33 %, KW 32 %, K 30 %, dx 29 % of quantisations clipped (ranges from calibration, no headroom at 18 to 27 b).
- Saturation for the passing designs (test set): floating exponent none; PF3 smoother gain A 9.3 % (beam) of its elements, zres 4e-6; PG3 up to 2e-5 (zres 4e-5, xs 4e-5). Same A clipping as before, no resolution effect found.
- Combined effect on DSP: the 2-slice threshold (an operand above 18 bits, 27 x 18 DSP) is crossed by C, S, K at any M > 17, so the DSP count does not fall with the 2 bits: floating 762 / 638 / 1127, fixed per element 884 / 919 / 1569, all above 360 / 308 / 538. Only one-slice products (all operands <= 18 bits, mantissa <= 17) would give those; the scan needs M >= 18 for C, S, K.

### Float vs fixed 1 sigma (all |eta|, with LUT; 2-5 GeV / >=135 GeV), `sigma_table_prior.md`

Beam: pT, z0, phi, eta; free: d0. Rows: float with the original prior, float with the 10 sigma prior, PG1, PF1, PF3.

| arithmetic | algorithm | pT [% of pT] 2-5 / >=135 GeV | z0 [mm] | phi [mrad] | eta [1e-4] | d0 [um] |
|---|---|---|---|---|---|---|
| float | K4c | 1.031 / 2.492 | 1.737 / 1.098 | 1.037 / 0.06644 | 29.58 / 14.57 | 405.1 / 68.86 |
| float prior 10x | K4c | 1.052 / 2.493 | 1.735 / 1.098 | 1.022 / 0.06644 | 29.42 / 14.57 | 403.4 / 68.86 |
| PG1 float-exp M 18-24 | K4c | 1.05 / 2.494 | 1.733 / 1.097 | 1.021 / 0.06643 | 29.41 / 14.6 | 404.6 / 68.93 |
| PF1 float-exp M 20-26 (F1c widths) | K4c | 1.051 / 2.498 | 1.734 / 1.098 | 1.021 / 0.0664 | 29.4 / 14.61 | 404.5 / 68.76 |
| PF3 fixed narrow (cov 32, gain 32), floating S, 1/S | K4c | 1.051 / 2.495 | 1.734 / 1.097 | 1.022 / 0.06645 | 29.44 / 14.61 | 408.6 / 68.77 |
| float | K4 RTS | 1.043 / 2.492 | 1.728 / 1.098 | 1.04 / 0.0665 | 29.56 / 14.6 | 408.9 / 68.91 |
| float prior 10x | K4 RTS | 1.042 / 2.493 | 1.747 / 1.098 | 1.038 / 0.06641 | 29.53 / 14.57 | 407.5 / 68.93 |
| PG1 float-exp M 18-24 | K4 RTS | 1.039 / 2.498 | 1.741 / 1.098 | 1.038 / 0.06644 | 29.55 / 14.62 | 406.5 / 68.86 |
| PF1 float-exp M 20-26 (F1c widths) | K4 RTS | 1.04 / 2.496 | 1.739 / 1.098 | 1.038 / 0.06644 | 29.55 / 14.61 | 406.4 / 68.99 |
| PF3 fixed narrow (cov 32, gain 32), floating S, 1/S | K4 RTS | 1.04 / 2.494 | 1.737 / 1.097 | 1.038 / 0.06648 | 29.57 / 14.6 | 406.6 / 68.77 |
| float | B1 | 1.025 / 2.506 | 1.704 / 1.021 | 1.036 / 0.06594 | 29.29 / 13.61 | 409.7 / 67.17 |
| float prior 10x | B1 | 1.037 / 2.494 | 1.694 / 1.02 | 1.038 / 0.0659 | 29.19 / 13.62 | 408.7 / 67.36 |
| PG1 float-exp M 18-24 | B1 | 1.038 / 2.501 | 1.698 / 1.021 | 1.038 / 0.06596 | 29.23 / 13.58 | 409 / 67.28 |
| PF1 float-exp M 20-26 (F1c widths) | B1 | 1.038 / 2.5 | 1.698 / 1.021 | 1.039 / 0.06587 | 29.24 / 13.59 | 409.2 / 67.32 |
| PF3 fixed narrow (cov 32, gain 32), floating S, 1/S | B1 | 1.038 / 2.504 | 1.692 / 1.022 | 1.039 / 0.06587 | 29.27 / 13.65 | 411 / 67.2 |

Worst ratio of 1 sigma fixed / float with the same prior over 112 + 28 cells: PG1 K4c 1.0105 (z0, transition, 30-65), K4 RTS 1.0133, B1 1.0084; d0 at most 1.0056. PF3: K4c 1.0097, K4 RTS 1.0084, B1 1.0128 (eta, transition, >=135); d0 K4c 1.0128, B1 1.0230 (barrel, 2-5 GeV; tie in the bootstrap).

### B1 gain over K4 RTS with the tighter prior (B1 + LUT vs K4 RTS + LUT, change of 1 sigma, all |eta|; `gain_table.py final_prior`)

| arithmetic | z0 2-5 | z0 10-30 | z0 >=135 | eta 2-5 | eta 10-30 | eta >=135 | pT 2-5 | pT 10-30 | pT >=135 |
|---|---|---|---|---|---|---|---|---|---|
| float, old prior | -1.4 % | -5.0 % | -6.9 % | -0.9 % | -5.2 % | -6.8 % | -1.7 % | -0.4 % | +0.5 % |
| float, 10 sigma prior | -3.0 % | -5.0 % | -7.1 % | -1.2 % | -5.0 % | -6.5 % | -0.5 % | -0.3 % | +0.0 % |
| PG1 | -2.5 % | -5.0 % | -7.0 % | -1.1 % | -5.1 % | -7.1 % | -0.1 % | -0.3 % | +0.1 % |
| PF3 fixed | -2.6 % | -5.1 % | -6.9 % | -1.0 % | -4.9 % | -6.5 % | -0.2 % | -0.5 % | +0.4 % |

Bootstrap B1 vs K4 RTS (beam 112 cells W/T/L): float old prior 47/65/0, float 10 sigma 49/63/0, PF1 48/64/0, PF2 47/65/0, PF3 47/65/0, PF4 47/65/0 (`logs/eval_final_prior.txt`); d0 28 cells 8-9 W, 0 L. The gain survives and is the same size.

### Not checked (this round)
- Seed centre is the LM W fit, not a closed-form seed; with a closed-form seed (Kasa / FastFit) the linearisation point and the prior width would be wider (not tested).
- K = 10 was the tightest of 3, 5, 10 (K = 7 or 8 not tried); per-class widths and a single <W, I> per matrix not tried; the ranges for the fixed designs come from 3000 + 3000 training muons (`ranges_prior.json`).
- Everything listed under "Not checked" above still applies (no synthesis, latency model, reference helix in float, stub formats).
