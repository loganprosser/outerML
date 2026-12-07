### 1 sigma (68 % half-width), all |eta|, test = g17

| row | pT [% of pT] 2-5 GeV | pT [% of pT] >=135 GeV | z0 [mm] 2-5 GeV | z0 [mm] >=135 GeV | phi [mrad] 2-5 GeV | phi [mrad] >=135 GeV | eta [1e-4] 2-5 GeV | eta [1e-4] >=135 GeV | d0 [um] 2-5 GeV | d0 [um] >=135 GeV |
|---|---|---|---|---|---|---|---|---|---|---|
| official KF | 1.412 | 4.933 | 1.923 | 1.73 | 1.225 | 0.1246 | 31.05 | 21 | 471.1 | 133.8 |
| gigafit + Lorentz + LUT | 1.153 | 3.066 | 2.665 | 1.247 | 1.317 | 0.08108 | 35.77 | 16.15 | 475.5 | 84.83 |
| improved KF + LUT | 1.043 | 2.485 | 1.743 | 1.102 | 1.03 | 0.06637 | 29.57 | 14.57 | 405.6 | 67.68 |
| kf-holistic final + test-fitted LUT | 1.04 | 2.501 | 1.747 | 1.107 | 1.033 | 0.06649 | 29.25 | 14.69 | 404.6 | 66.94 |
| Cramer-Rao limit (L4m) | 0.7524 | 2.486 | 1.547 | 1.022 | 0.9771 | 0.06926 | 26.7 | 13.44 | 344.2 | 66.77 |
| linear, pure (stage 1 + 2 corrections) | 1.378 | 6.074 | 2.133 | 1.753 | 1.272 | 0.1226 | 34.13 | 20.92 | 704.8 | 151.4 |
| linear, pure (stage 1 + 2 corrections) + LUT | 1.382 | 5.791 | 2.159 | 1.755 | 1.251 | 0.1181 | 34.49 | 21.03 | 709 | 121.3 |
| linear, pure (stage 1 + 1 correction) | 1.491 | 6.325 | 2.113 | 1.774 | 1.291 | 0.1257 | 34.16 | 21.36 | 882.2 | 166.7 |
| linear, pure (stage 1 + 1 correction) + LUT | 1.482 | 6.007 | 2.185 | 1.778 | 1.288 | 0.1198 | 34.2 | 21.39 | 876.1 | 135.1 |
| linear + weighted step (1 correction) | 1.438 | 3.393 | 2.122 | 1.28 | 1.279 | 0.08564 | 34.74 | 16.67 | 816.8 | 106.9 |
| linear + weighted step (1 correction) + LUT | 1.427 | 3.356 | 2.181 | 1.29 | 1.294 | 0.08578 | 34.57 | 16.78 | 818.3 | 101.7 |
| linear + weighted step (2 corrections) | 1.401 | 3.352 | 2.149 | 1.275 | 1.288 | 0.0851 | 35.22 | 16.64 | 710.3 | 105.4 |
| linear + weighted step (2 corrections) + LUT | 1.39 | 3.303 | 2.194 | 1.278 | 1.299 | 0.08531 | 34.87 | 16.73 | 715 | 97.88 |

### W/T/L of the row + LUT vs references (paired bootstrap 95 %, B = 400): beam 112 cells (pT, z0, phi, eta), d0 28 cells

| row | vs | beam W/T/L | d0 W/T/L |
|---|---|---|---|
| linear, pure (stage 1 + 2 corrections) + LUT | improved KF + LUT | 0/0/112 | 0/0/28 |
| linear, pure (stage 1 + 2 corrections) + LUT | kf-holistic final + test-fitted LUT | 0/0/112 | 0/0/28 |
| linear, pure (stage 1 + 2 corrections) + LUT | gigafit + Lorentz + LUT | 8/18/86 | 0/1/27 |
| linear, pure (stage 1 + 2 corrections) + LUT | official KF | 20/52/40 | 8/1/19 |
| linear, pure (stage 1 + 1 correction) + LUT | improved KF + LUT | 0/0/112 | 0/0/28 |
| linear, pure (stage 1 + 1 correction) + LUT | kf-holistic final + test-fitted LUT | 0/0/112 | 0/0/28 |
| linear, pure (stage 1 + 1 correction) + LUT | gigafit + Lorentz + LUT | 8/13/91 | 0/0/28 |
| linear, pure (stage 1 + 1 correction) + LUT | official KF | 15/40/57 | 5/3/20 |
| linear + weighted step (1 correction) + LUT | improved KF + LUT | 0/4/108 | 0/0/28 |
| linear + weighted step (1 correction) + LUT | kf-holistic final + test-fitted LUT | 0/9/103 | 0/0/28 |
| linear + weighted step (1 correction) + LUT | gigafit + Lorentz + LUT | 7/33/72 | 0/4/24 |
| linear + weighted step (1 correction) + LUT | official KF | 78/19/15 | 13/4/11 |
| linear + weighted step (2 corrections) + LUT | improved KF + LUT | 0/6/106 | 0/0/28 |
| linear + weighted step (2 corrections) + LUT | kf-holistic final + test-fitted LUT | 0/6/106 | 0/0/28 |
| linear + weighted step (2 corrections) + LUT | gigafit + Lorentz + LUT | 8/31/73 | 0/2/26 |
| linear + weighted step (2 corrections) + LUT | official KF | 79/18/15 | 14/3/11 |

### DSP (mults per track counted as cost_gf.py; ceil(mults x 22/108)) and constants

| row | mults | DSP | sectors (beam: stage1, corrections) | constants beam | constants free (d0 net) | unseen-sector muons beam |
|---|---|---|---|---|---|---|
| linear, pure (stage 1 + 2 corrections) | 370.9 | 76 | [124, 581, 583] | 87440 | 81645 | 0.0135 |
| linear, pure (stage 1 + 1 correction) | 251.1 | 52 | [124, 581] | 49545 | 46155 | 0.0133 |
| linear + weighted step (1 correction) | 924.3 | 189 | [124, 581] | 64070 | 59230 | 0.0133 |
| linear + weighted step (2 corrections) | 1717.4 | 350 | [124, 581, 580] | 116270 | 107560 | 0.0137 |