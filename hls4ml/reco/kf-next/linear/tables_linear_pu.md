### 1 sigma (68 % half-width), all |eta|, test = pu

| row | pT [% of pT] 2-5 GeV | pT [% of pT] >=135 GeV | z0 [mm] 2-5 GeV | z0 [mm] >=135 GeV | phi [mrad] 2-5 GeV | phi [mrad] >=135 GeV | eta [1e-4] 2-5 GeV | eta [1e-4] >=135 GeV | d0 [um] 2-5 GeV | d0 [um] >=135 GeV |
|---|---|---|---|---|---|---|---|---|---|---|
| official KF | 1.316 | 5.095 | 1.935 | 1.79 | 1.181 | 0.1287 | 32.79 | 22.22 | 469.5 | 135.8 |
| gigafit + Lorentz + LUT | 1.081 | 3.182 | 2.734 | 1.345 | 1.247 | 0.08227 | 37.35 | 16.91 | 469.4 | 87.5 |
| improved KF + LUT | 1.014 | 2.608 | 1.818 | 1.186 | 1.036 | 0.07031 | 31.07 | 15.45 | 424.4 | 71.55 |
| kf-holistic final + test-fitted LUT | - | - | - | - | - | - | - | - | - | - |
| Cramer-Rao limit (L4m) | - | - | - | - | - | - | - | - | - | - |
| linear, pure (stage 1 + 2 corrections) | 1.533 | 5.915 | 2.333 | 1.791 | 1.304 | 0.1234 | 36.48 | 21.87 | 791.2 | 156.7 |
| linear, pure (stage 1 + 2 corrections) + LUT | 1.518 | 5.524 | 2.33 | 1.817 | 1.31 | 0.1184 | 36.78 | 22.04 | 801 | 129.6 |
| linear, pure (stage 1 + 1 correction) | 1.646 | 6.318 | 2.284 | 1.866 | 1.309 | 0.1259 | 36.2 | 22.36 | 953.4 | 173 |
| linear, pure (stage 1 + 1 correction) + LUT | 1.638 | 5.923 | 2.222 | 1.88 | 1.325 | 0.122 | 36.28 | 22.62 | 931.5 | 150 |
| linear + weighted step (1 correction) | 1.435 | 3.344 | 2.255 | 1.379 | 1.299 | 0.08818 | 36.44 | 17.73 | 808.9 | 111.2 |
| linear + weighted step (1 correction) + LUT | 1.441 | 3.37 | 2.245 | 1.38 | 1.292 | 0.08848 | 37.03 | 17.73 | 841.4 | 105.9 |
| linear + weighted step (2 corrections) | 1.412 | 3.353 | 2.255 | 1.379 | 1.325 | 0.08759 | 36.94 | 17.53 | 758.3 | 109.9 |
| linear + weighted step (2 corrections) + LUT | 1.394 | 3.355 | 2.259 | 1.378 | 1.294 | 0.08868 | 37.03 | 17.52 | 744 | 103.1 |

### W/T/L of the row + LUT vs references (paired bootstrap 95 %, B = 400): beam 112 cells (pT, z0, phi, eta), d0 28 cells

| row | vs | beam W/T/L | d0 W/T/L |
|---|---|---|---|
| linear, pure (stage 1 + 2 corrections) + LUT | improved KF + LUT | 0/2/110 | 0/0/28 |
| linear, pure (stage 1 + 2 corrections) + LUT | kf-holistic final + test-fitted LUT | - | - |
| linear, pure (stage 1 + 2 corrections) + LUT | gigafit + Lorentz + LUT | 9/15/88 | 0/0/28 |
| linear, pure (stage 1 + 2 corrections) + LUT | official KF | 17/51/44 | 7/3/18 |
| linear, pure (stage 1 + 1 correction) + LUT | improved KF + LUT | 0/2/110 | 0/0/28 |
| linear, pure (stage 1 + 1 correction) + LUT | kf-holistic final + test-fitted LUT | - | - |
| linear, pure (stage 1 + 1 correction) + LUT | gigafit + Lorentz + LUT | 9/10/93 | 0/0/28 |
| linear, pure (stage 1 + 1 correction) + LUT | official KF | 15/32/65 | 5/2/21 |
| linear + weighted step (1 correction) + LUT | improved KF + LUT | 0/3/109 | 0/0/28 |
| linear + weighted step (1 correction) + LUT | kf-holistic final + test-fitted LUT | - | - |
| linear + weighted step (1 correction) + LUT | gigafit + Lorentz + LUT | 8/26/78 | 0/0/28 |
| linear + weighted step (1 correction) + LUT | official KF | 76/21/15 | 13/4/11 |
| linear + weighted step (2 corrections) + LUT | improved KF + LUT | 0/3/109 | 0/0/28 |
| linear + weighted step (2 corrections) + LUT | kf-holistic final + test-fitted LUT | - | - |
| linear + weighted step (2 corrections) + LUT | gigafit + Lorentz + LUT | 8/30/74 | 0/0/28 |
| linear + weighted step (2 corrections) + LUT | official KF | 77/20/15 | 13/5/10 |

### DSP (mults per track counted as cost_gf.py; ceil(mults x 22/108)) and constants

| row | mults | DSP | sectors (beam: stage1, corrections) | constants beam | constants free (d0 net) | unseen-sector muons beam |
|---|---|---|---|---|---|---|
| linear, pure (stage 1 + 2 corrections) | 370.9 | 76 | [124, 581, 583] | 87440 | 81645 | 0.0135 |
| linear, pure (stage 1 + 1 correction) | 251.1 | 52 | [124, 581] | 49545 | 46155 | 0.0133 |
| linear + weighted step (1 correction) | 924.3 | 189 | [124, 581] | 64070 | 59230 | 0.0133 |
| linear + weighted step (2 corrections) | 1717.4 | 350 | [124, 581, 580] | 116270 | 107560 | 0.0137 |