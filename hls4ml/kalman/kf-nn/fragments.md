### 1 sigma, all |eta|, gun17 (test, no pileup)

| model | pt 2-5 GeV | pt >=135 GeV | z0 2-5 GeV | z0 >=135 GeV | phi 2-5 GeV | phi >=135 GeV | eta 2-5 GeV | eta >=135 GeV | d0 2-5 GeV | d0 >=135 GeV |
|---|---|---|---|---|---|---|---|---|---|---|
| FastFit | 4.19 | 33.5 | 10.1 | 10 | 6.57 | 1.76 | 149.8 | 148.4 | 1227.9 | 379.1 |
| FastFit + LUT | 3.83 | 26.3 | 10.2 | 10 | 6.47 | 1.01 | 149.8 | 148.5 | 1217.7 | 228.8 |
| FastFit + net (old method) 8x8 | 1.9 | 10.7 | 2.08 | 1.94 | 1.5 | 0.196 | 36.6 | 26.3 | 613.3 | 204.2 |
| FastFit + net (old method) 16x16 | 1.66 | 7.81 | 2.01 | 1.77 | 1.44 | 0.183 | 32.1 | 22.2 | 556.3 | 188.6 |
| official KF | 1.41 | 4.93 | 1.93 | 1.73 | 1.22 | 0.125 | 31.0 | 21.0 | 471.1 | 133.8 |
| official KF + LUT | 1.23 | 4.69 | 1.94 | 1.73 | 1.16 | 0.122 | 31.0 | 21.0 | 462.5 | 139.9 |
| official KF + chi2 + net 8x8 | 1.2 | 4.38 | 1.93 | 1.73 | 1.18 | 0.124 | 31.3 | 21.0 | 455.3 | 135.6 |
| official KF + chi2 + net 16x16 | 1.18 | 4.35 | 1.94 | 1.72 | 1.15 | 0.119 | 30.7 | 21.0 | 434.0 | 135.5 |
| improved KF | 1.81 | 2.66 | 1.74 | 1.1 | 1.11 | 0.0664 | 29.4 | 14.5 | 471.4 | 70.0 |
| improved KF + LUT | 1.04 | 2.48 | 1.75 | 1.1 | 1.03 | 0.0664 | 29.6 | 14.6 | 405.6 | 67.7 |
| improved KF + net (KF params only) 8x8 | 1.05 | 2.4 | 1.73 | 1.1 | 1.05 | 0.0672 | 29.5 | 14.5 | 421.3 | 70.7 |
| improved KF + net (KF params only) 16x16 | 1.01 | 2.4 | 1.74 | 1.1 | 1.02 | 0.0673 | 29.4 | 14.5 | 402.3 | 70.5 |
| Frankenstein b: improved KF + cov + chi2 + layers + net 8x8 | 1.05 | 2.45 | 1.71 | 1.09 | 1.02 | 0.0669 | 29.4 | 14.5 | 391.1 | 70.7 |
| Frankenstein b: improved KF + cov + chi2 + layers + net 16x16 | 1.04 | 2.39 | 1.71 | 1.08 | 1.01 | 0.0659 | 29.5 | 14.4 | 388.8 | 60.8 |
| Frankenstein c: b + per-stub residuals + net 8x8 | 1.01 | 2.43 | 1.69 | 1.05 | 1.04 | 0.0665 | 29.7 | 14.3 | 393.2 | 60.7 |
| Frankenstein c: b + per-stub residuals + net 16x16 | 1.03 | 2.47 | 1.71 | 1.04 | 1.03 | 0.0661 | 29.5 | 13.9 | 386.9 | 65.4 |

### W/T/L, gun17 (test, no pileup)

| model | beam (112 cells) vs official KF | beam vs improved KF + LUT | d0 free (28 cells) vs official KF | d0 vs improved KF + LUT |
|---|---|---|---|---|
| FastFit | 1/1/110 | 0/0/112 | 0/6/22 | 0/0/28 |
| FastFit + LUT | 1/1/110 | 0/0/112 | 2/4/22 | 0/0/28 |
| FastFit + net (old method) 8x8 | 2/17/93 | 0/0/112 | 0/7/21 | 0/0/28 |
| FastFit + net (old method) 16x16 | 11/33/68 | 0/2/110 | 1/6/21 | 0/0/28 |
| a NN-direct-d0 8x8 | - | - | 0/7/21 | 0/0/28 |
| a NN-direct-d0 16x16 | - | - | 1/5/22 | 0/0/28 |
| official KF | - | 0/4/108 | - | 0/1/27 |
| official KF + LUT | 21/91/0 | 0/7/105 | 8/14/6 | 0/1/27 |
| official KF + chi2 + net 8x8 | 23/89/0 | 0/7/105 | 5/15/8 | 0/1/27 |
| official KF + chi2 + net 16x16 | 27/85/0 | 0/8/104 | 6/16/6 | 0/2/26 |
| improved KF | 102/8/2 | 0/85/27 | 23/4/1 | 2/13/13 |
| improved KF + LUT | 108/4/0 | - | 27/1/0 | - |
| improved KF + net (KF params only) 8x8 | 107/5/0 | 4/107/1 | 27/1/0 | 2/21/5 |
| improved KF + net (KF params only) 16x16 | 108/4/0 | 3/109/0 | 27/1/0 | 2/22/4 |
| Frankenstein b: improved KF + cov + chi2 + layers + net 8x8 | 107/5/0 | 17/95/0 | 27/1/0 | 4/20/4 |
| Frankenstein b: improved KF + cov + chi2 + layers + net 16x16 | 108/4/0 | 20/92/0 | 27/1/0 | 6/21/1 |
| Frankenstein c: b + per-stub residuals + net 8x8 | 108/4/0 | 31/80/1 | 27/1/0 | 8/19/1 |
| Frankenstein c: b + per-stub residuals + net 16x16 | 109/3/0 | 40/72/0 | 27/1/0 | 9/18/1 |

### Per-parameter W/T/L (28 cells each) vs improved KF + LUT, gun17 (test, no pileup)

| model | pT | z0 | phi | eta | d0 |
|---|---|---|---|---|---|
| FastFit | 0/0/28 | 0/0/28 | 0/0/28 | 0/0/28 | 0/0/28 |
| FastFit + LUT | 0/0/28 | 0/0/28 | 0/0/28 | 0/0/28 | 0/0/28 |
| FastFit + net (old method) 8x8 | 0/0/28 | 0/0/28 | 0/0/28 | 0/0/28 | 0/0/28 |
| FastFit + net (old method) 16x16 | 0/0/28 | 0/1/27 | 0/0/28 | 0/1/27 | 0/0/28 |
| a NN-direct-d0 8x8 | - | - | - | - | 0/0/28 |
| a NN-direct-d0 16x16 | - | - | - | - | 0/0/28 |
| official KF | 0/0/28 | 0/2/26 | 0/0/28 | 0/2/26 | 0/1/27 |
| official KF + LUT | 0/1/27 | 0/2/26 | 0/2/26 | 0/2/26 | 0/1/27 |
| official KF + chi2 + net 8x8 | 0/1/27 | 0/2/26 | 0/2/26 | 0/2/26 | 0/1/27 |
| official KF + chi2 + net 16x16 | 0/1/27 | 0/2/26 | 0/3/25 | 0/2/26 | 0/2/26 |
| improved KF | 0/13/15 | 0/28/0 | 0/16/12 | 0/28/0 | 2/13/13 |
| improved KF + net (KF params only) 8x8 | 4/24/0 | 0/28/0 | 0/27/1 | 0/28/0 | 2/21/5 |
| improved KF + net (KF params only) 16x16 | 3/25/0 | 0/28/0 | 0/28/0 | 0/28/0 | 2/22/4 |
| Frankenstein b: improved KF + cov + chi2 + layers + net 8x8 | 3/25/0 | 7/21/0 | 2/26/0 | 5/23/0 | 4/20/4 |
| Frankenstein b: improved KF + cov + chi2 + layers + net 16x16 | 6/22/0 | 6/22/0 | 2/26/0 | 6/22/0 | 6/21/1 |
| Frankenstein c: b + per-stub residuals + net 8x8 | 5/23/0 | 16/12/0 | 0/27/1 | 10/18/0 | 8/19/1 |
| Frankenstein c: b + per-stub residuals + net 16x16 | 1/27/0 | 18/10/0 | 3/25/0 | 18/10/0 | 9/18/1 |

### Best per parameter, gun17 (test, no pileup)

| parameter | best model (most cells with lowest 1 sigma) | cells | 1 sigma 2-5 GeV | improved KF + LUT 2-5 GeV | 1 sigma >=135 GeV | improved KF + LUT >=135 GeV |
|---|---|---|---|---|---|---|
| pT [% of true pT] | improved KF + net (KF params only) 16x16 | 6/28 | 1.01 | 1.04 | 2.4 | 2.48 |
| z0 [mm] | Frankenstein c: b + per-stub residuals + net 16x16 | 19/28 | 1.71 | 1.75 | 1.04 | 1.1 |
| phi [mrad] | Frankenstein b: improved KF + cov + chi2 + layers + net 16x16 | 6/28 | 1.01 | 1.03 | 0.0659 | 0.0664 |
| eta [1e-4] | Frankenstein c: b + per-stub residuals + net 16x16 | 21/28 | 29.5 | 29.6 | 13.9 | 14.6 |
| d0 [um] | Frankenstein c: b + per-stub residuals + net 16x16 | 12/28 | 386.9 | 405.6 | 65.4 | 67.7 |

### 1 sigma, all |eta|, PU200 muons (frozen)

| model | pt 2-5 GeV | pt >=135 GeV | z0 2-5 GeV | z0 >=135 GeV | phi 2-5 GeV | phi >=135 GeV | eta 2-5 GeV | eta >=135 GeV | d0 2-5 GeV | d0 >=135 GeV |
|---|---|---|---|---|---|---|---|---|---|---|
| FastFit | 4.13 | 33.5 | 10.7 | 10 | 5.51 | 1.64 | 160.9 | 150.2 | 1033.9 | 363.5 |
| FastFit + LUT | 3.96 | 26.3 | 10.7 | 9.96 | 5.66 | 0.944 | 160.3 | 150.4 | 1024.9 | 224.6 |
| FastFit + net (old method) 8x8 | 1.69 | 10.9 | 2.04 | 1.93 | 1.34 | 0.194 | 38.1 | 28.2 | 571.4 | 208.8 |
| FastFit + net (old method) 16x16 | 1.6 | 7.65 | 2.05 | 1.83 | 1.4 | 0.18 | 33.8 | 23.6 | 563.9 | 191.4 |
| official KF | 1.32 | 5.1 | 1.94 | 1.79 | 1.18 | 0.129 | 32.8 | 22.2 | 469.5 | 135.8 |
| official KF + LUT | 1.13 | 4.81 | 1.94 | 1.77 | 1.12 | 0.128 | 33.0 | 22.2 | 447.4 | 142.6 |
| official KF + chi2 + net 8x8 | 1.13 | 4.43 | 1.94 | 1.78 | 1.14 | 0.129 | 33.2 | 22.2 | 471.7 | 137.7 |
| official KF + chi2 + net 16x16 | 1.15 | 4.42 | 1.95 | 1.78 | 1.11 | 0.124 | 32.7 | 22.1 | 449.0 | 137.4 |
| improved KF | 1.59 | 2.88 | 1.85 | 1.19 | 1.04 | 0.0718 | 31.1 | 15.4 | 469.8 | 71.1 |
| improved KF + LUT | 1.01 | 2.61 | 1.82 | 1.19 | 1.04 | 0.0703 | 31.1 | 15.5 | 424.4 | 71.5 |
| improved KF + net (KF params only) 8x8 | 1.01 | 2.51 | 1.85 | 1.19 | 1.03 | 0.0708 | 31.0 | 15.4 | 435.9 | 72.1 |
| improved KF + net (KF params only) 16x16 | 0.977 | 2.53 | 1.85 | 1.19 | 1.02 | 0.0706 | 30.9 | 15.5 | 427.3 | 71.7 |
| Frankenstein b: improved KF + cov + chi2 + layers + net 8x8 | 0.989 | 2.63 | 1.81 | 1.17 | 1.05 | 0.0707 | 30.7 | 15.3 | 415.6 | 71.8 |
| Frankenstein b: improved KF + cov + chi2 + layers + net 16x16 | 0.956 | 2.54 | 1.8 | 1.17 | 1.05 | 0.0685 | 30.5 | 15.4 | 415.8 | 63.6 |
| Frankenstein c: b + per-stub residuals + net 8x8 | 0.977 | 2.57 | 1.76 | 1.14 | 1.04 | 0.0708 | 30.9 | 15.2 | 417.5 | 64.0 |
| Frankenstein c: b + per-stub residuals + net 16x16 | 0.989 | 2.62 | 1.7 | 1.13 | 1.03 | 0.0703 | 29.9 | 15.1 | 423.8 | 68.7 |

### W/T/L, PU200 muons (frozen)

| model | beam (112 cells) vs official KF | beam vs improved KF + LUT | d0 free (28 cells) vs official KF | d0 vs improved KF + LUT |
|---|---|---|---|---|
| FastFit | 0/2/110 | 0/0/112 | 0/7/21 | 0/0/28 |
| FastFit + LUT | 0/2/110 | 0/1/111 | 1/5/22 | 0/0/28 |
| FastFit + net (old method) 8x8 | 2/16/94 | 0/2/110 | 0/5/23 | 0/0/28 |
| FastFit + net (old method) 16x16 | 10/40/62 | 0/6/106 | 1/6/21 | 0/0/28 |
| a NN-direct-d0 8x8 | - | - | 0/5/23 | 0/0/28 |
| a NN-direct-d0 16x16 | - | - | 1/5/22 | 0/0/28 |
| official KF | - | 0/7/105 | - | 0/2/26 |
| official KF + LUT | 19/93/0 | 0/8/104 | 7/13/8 | 0/3/25 |
| official KF + chi2 + net 8x8 | 19/91/2 | 0/7/105 | 3/18/7 | 0/2/26 |
| official KF + chi2 + net 16x16 | 22/90/0 | 0/8/104 | 5/16/7 | 0/2/26 |
| improved KF | 100/10/2 | 0/91/21 | 23/3/2 | 2/15/11 |
| improved KF + LUT | 105/7/0 | - | 26/2/0 | - |
| improved KF + net (KF params only) 8x8 | 105/7/0 | 7/105/0 | 26/2/0 | 2/23/3 |
| improved KF + net (KF params only) 16x16 | 106/6/0 | 10/102/0 | 28/0/0 | 7/19/2 |
| Frankenstein b: improved KF + cov + chi2 + layers + net 8x8 | 106/6/0 | 12/100/0 | 28/0/0 | 5/21/2 |
| Frankenstein b: improved KF + cov + chi2 + layers + net 16x16 | 106/6/0 | 23/89/0 | 27/1/0 | 6/21/1 |
| Frankenstein c: b + per-stub residuals + net 8x8 | 106/6/0 | 31/81/0 | 27/1/0 | 6/21/1 |
| Frankenstein c: b + per-stub residuals + net 16x16 | 107/5/0 | 37/75/0 | 28/0/0 | 9/18/1 |

### Per-parameter W/T/L (28 cells each) vs improved KF + LUT, PU200 muons (frozen)

| model | pT | z0 | phi | eta | d0 |
|---|---|---|---|---|---|
| FastFit | 0/0/28 | 0/0/28 | 0/0/28 | 0/0/28 | 0/0/28 |
| FastFit + LUT | 0/1/27 | 0/0/28 | 0/0/28 | 0/0/28 | 0/0/28 |
| FastFit + net (old method) 8x8 | 0/1/27 | 0/1/27 | 0/0/28 | 0/0/28 | 0/0/28 |
| FastFit + net (old method) 16x16 | 0/1/27 | 0/2/26 | 0/2/26 | 0/1/27 | 0/0/28 |
| a NN-direct-d0 8x8 | - | - | - | - | 0/0/28 |
| a NN-direct-d0 16x16 | - | - | - | - | 0/0/28 |
| official KF | 0/1/27 | 0/2/26 | 0/2/26 | 0/2/26 | 0/2/26 |
| official KF + LUT | 0/2/26 | 0/2/26 | 0/2/26 | 0/2/26 | 0/3/25 |
| official KF + chi2 + net 8x8 | 0/1/27 | 0/2/26 | 0/2/26 | 0/2/26 | 0/2/26 |
| official KF + chi2 + net 16x16 | 0/2/26 | 0/2/26 | 0/2/26 | 0/2/26 | 0/2/26 |
| improved KF | 0/16/12 | 0/28/0 | 0/19/9 | 0/28/0 | 2/15/11 |
| improved KF + net (KF params only) 8x8 | 4/24/0 | 0/28/0 | 3/25/0 | 0/28/0 | 2/23/3 |
| improved KF + net (KF params only) 16x16 | 9/19/0 | 0/28/0 | 1/27/0 | 0/28/0 | 7/19/2 |
| Frankenstein b: improved KF + cov + chi2 + layers + net 8x8 | 4/24/0 | 4/24/0 | 0/28/0 | 4/24/0 | 5/21/2 |
| Frankenstein b: improved KF + cov + chi2 + layers + net 16x16 | 10/18/0 | 6/22/0 | 2/26/0 | 5/23/0 | 6/21/1 |
| Frankenstein c: b + per-stub residuals + net 8x8 | 7/21/0 | 13/15/0 | 2/26/0 | 9/19/0 | 6/21/1 |
| Frankenstein c: b + per-stub residuals + net 16x16 | 4/24/0 | 17/11/0 | 3/25/0 | 13/15/0 | 9/18/1 |

### Best per parameter, PU200 muons (frozen)

| parameter | best model (most cells with lowest 1 sigma) | cells | 1 sigma 2-5 GeV | improved KF + LUT 2-5 GeV | 1 sigma >=135 GeV | improved KF + LUT >=135 GeV |
|---|---|---|---|---|---|---|
| pT [% of true pT] | improved KF + net (KF params only) 16x16 | 5/28 | 0.977 | 1.01 | 2.53 | 2.61 |
| z0 [mm] | Frankenstein c: b + per-stub residuals + net 16x16 | 20/28 | 1.7 | 1.82 | 1.13 | 1.19 |
| phi [mrad] | Frankenstein c: b + per-stub residuals + net 16x16 | 6/28 | 1.03 | 1.04 | 0.0703 | 0.0703 |
| eta [1e-4] | Frankenstein c: b + per-stub residuals + net 16x16 | 15/28 | 29.9 | 31.1 | 15.1 | 15.5 |
| d0 [um] | Frankenstein b: improved KF + cov + chi2 + layers + net 16x16 | 9/28 | 415.8 | 424.4 | 63.6 | 71.5 |