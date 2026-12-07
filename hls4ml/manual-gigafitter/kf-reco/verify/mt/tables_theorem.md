
**test_disp, ok tracks (12097): difference of the predicted sigma, max / 99th percentile of |KF - fit| in the parameter's unit** (d0 um, z0 mm, phi mrad, pt % of pT, eta 1e-4)

| comparison | d0 | z0 | phi | pt | eta |
|---|---|---|---|---|---|
| KF, process noise off, 30 linearisations, prior x100  vs  converged fit (30 GN steps) | 0.00466 / 0.000615 | 9.34e-06 / 3.32e-06 | 2.59e-05 / 3.76e-06 | 2.15e+03 / 0.000103 | 0.000124 / 4.82e-05 |
| same, prior x1 (the rows' prior) | 45.5 / 3.72 | 0.0523 / 0.0203 | 0.251 / 0.0203 | 86 / 0.109 | 0.19 / 0.0849 |
| KF, process noise off, 2 linearisations, prior x1  vs  fit 2 (2 GN steps) | 45.5 / 4 | 0.256 / 0.0239 | 0.251 / 0.0216 | 4.97e+03 / 0.142 | 4.47 / 0.145 |
| KF, process noise off, 30 linearisations, prior x100  vs  fit 2 (2 GN steps) | 9.43 / 0.0176 | 0.0673 / 0.000166 | 0.0441 / 8.26e-05 | 8.56e+04 / 0.0165 | 0.522 / 0.000984 |
| converged fit (30 GN steps)  vs  fit 2 (2 GN steps) | 9.43 / 0.0176 | 0.0673 / 0.000166 | 0.0441 / 8.23e-05 | 8.35e+04 / 0.0152 | 0.522 / 0.000985 |
| KF with process noise (10 linearisations)  vs  converged fit (not expected equal) | 575 / 279 | 2.01 / 0.587 | 2.5 / 1.27 | 86.6 / 0.663 | 20.2 / 8.68 |

**test_disp, ok tracks: same, relative to the fit's sigma** 

| comparison | d0 | z0 | phi | pt | eta |
|---|---|---|---|---|---|
| KF, process noise off, 30 linearisations, prior x100  vs  converged fit (30 GN steps) | 1.4e-05 / 6.1e-06 | 8.3e-06 / 2.7e-06 | 2.3e-05 / 1.3e-05 | 0.022 / 2.7e-05 | 9.9e-06 / 4.1e-06 |
| same, prior x1 (the rows' prior) | 0.024 / 0.0047 | 0.013 / 0.0033 | 0.024 / 0.0046 | 0.024 / 0.0045 | 0.008 / 0.0028 |
| KF, process noise off, 2 linearisations, prior x1  vs  fit 2 (2 GN steps) | 0.21 / 0.0073 | 0.21 / 0.0059 | 0.24 / 0.0078 | 25 / 0.0099 | 0.2 / 0.0062 |
| KF, process noise off, 30 linearisations, prior x100  vs  fit 2 (2 GN steps) | 0.064 / 0.00013 | 0.043 / 0.0001 | 0.072 / 0.00013 | 27 / 0.0038 | 0.025 / 5.6e-05 |
| converged fit (30 GN steps)  vs  fit 2 (2 GN steps) | 0.064 / 0.00013 | 0.043 / 0.0001 | 0.072 / 0.00014 | 27 / 0.0038 | 0.025 / 5.5e-05 |
| KF with process noise (10 linearisations)  vs  converged fit (not expected equal) | 6.4 / 2.4 | 1.8 / 0.33 | 8.1 / 3.1 | 8.4 / 3.2 | 5.4 / 0.58 |

**test_disp, ok tracks: difference of the estimate in units of the fit's predicted sigma, max / 99th percentile of |KF - fit| / sigma**

| comparison | d0 | z0 | phi | pt | eta |
|---|---|---|---|---|---|
| KF, process noise off, 30 linearisations, prior x100  vs  converged fit (30 GN steps) | 0.0072 / 0.00015 | 0.0006 / 2.6e-05 | 0.009 / 0.00021 | 0.48 / 0.00022 | 0.00059 / 2.8e-05 |
| same, prior x1 (the rows' prior) | 3.3e-05 / 2e-06 | 2.5e-05 / 1.1e-06 | 3.8e-05 / 2.2e-06 | 0.02 / 1.7e-06 | 2.2e-05 / 1.2e-06 |
| KF, process noise off, 2 linearisations, prior x1  vs  fit 2 (2 GN steps) | 63 / 0.064 | 9.8 / 0.032 | 31 / 0.057 | 1.1e+03 / 0.073 | 5.1 / 0.032 |
| KF, process noise off, 30 linearisations, prior x100  vs  fit 2 (2 GN steps) | 52 / 0.08 | 12 / 0.042 | 13 / 0.076 | 1.3e+03 / 0.08 | 14 / 0.043 |
| converged fit (30 GN steps)  vs  fit 2 (2 GN steps) | 52 / 0.08 | 12 / 0.042 | 13 / 0.075 | 1.3e+03 / 0.08 | 14 / 0.043 |
| KF with process noise (10 linearisations)  vs  converged fit (not expected equal) | 1.2e+02 / 4.1 | 26 / 1.2 | 1.1e+02 / 3.3 | 73 / 3.4 | 28 / 1.3 |

**test_prompt, ok tracks (12097): difference of the predicted sigma, max / 99th percentile of |KF - fit| in the parameter's unit** (d0 um, z0 mm, phi mrad, pt % of pT, eta 1e-4)

| comparison | d0 | z0 | phi | pt | eta |
|---|---|---|---|---|---|
| KF, process noise off, 30 linearisations, prior x100  vs  converged fit (30 GN steps) | 0.00462 / 0.000603 | 8.48e-06 / 3.17e-06 | 2.57e-05 / 3.8e-06 | 2.99e+03 / 0.000105 | 0.000126 / 4.4e-05 |
| same, prior x1 (the rows' prior) | 45.5 / 3.73 | 0.0537 / 0.0203 | 0.251 / 0.0202 | 108 / 0.109 | 0.19 / 0.0851 |
| KF, process noise off, 2 linearisations, prior x1  vs  fit 2 (2 GN steps) | 45.5 / 4 | 0.256 / 0.0239 | 0.251 / 0.0216 | 5.49e+03 / 0.142 | 4.47 / 0.145 |
| KF, process noise off, 30 linearisations, prior x100  vs  fit 2 (2 GN steps) | 9.43 / 0.0174 | 0.0674 / 0.000166 | 0.0441 / 8.29e-05 | 9.86e+04 / 0.0152 | 0.521 / 0.000999 |
| converged fit (30 GN steps)  vs  fit 2 (2 GN steps) | 9.43 / 0.0175 | 0.0674 / 0.000166 | 0.0441 / 8.23e-05 | 9.56e+04 / 0.0152 | 0.521 / 0.000999 |
| KF with process noise (10 linearisations)  vs  converged fit (not expected equal) | 575 / 279 | 2.01 / 0.587 | 2.5 / 1.27 | 109 / 0.663 | 20.2 / 8.68 |

**test_prompt, ok tracks: same, relative to the fit's sigma** 

| comparison | d0 | z0 | phi | pt | eta |
|---|---|---|---|---|---|
| KF, process noise off, 30 linearisations, prior x100  vs  converged fit (30 GN steps) | 1.1e-05 / 6.1e-06 | 7.2e-06 / 2.5e-06 | 2.4e-05 / 1.3e-05 | 0.027 / 2.8e-05 | 1.1e-05 / 3.8e-06 |
| same, prior x1 (the rows' prior) | 0.024 / 0.0047 | 0.013 / 0.0033 | 0.024 / 0.0046 | 0.024 / 0.0046 | 0.008 / 0.0029 |
| KF, process noise off, 2 linearisations, prior x1  vs  fit 2 (2 GN steps) | 0.21 / 0.0073 | 0.21 / 0.0059 | 0.24 / 0.0078 | 25 / 0.0099 | 0.2 / 0.0062 |
| KF, process noise off, 30 linearisations, prior x100  vs  fit 2 (2 GN steps) | 0.064 / 0.00013 | 0.043 / 0.0001 | 0.072 / 0.00014 | 27 / 0.0038 | 0.025 / 5.4e-05 |
| converged fit (30 GN steps)  vs  fit 2 (2 GN steps) | 0.064 / 0.00013 | 0.043 / 0.0001 | 0.072 / 0.00014 | 27 / 0.0038 | 0.025 / 5.5e-05 |
| KF with process noise (10 linearisations)  vs  converged fit (not expected equal) | 6.4 / 2.4 | 1.8 / 0.33 | 8.2 / 3.1 | 8.4 / 3.2 | 5.4 / 0.58 |

**test_prompt, ok tracks: difference of the estimate in units of the fit's predicted sigma, max / 99th percentile of |KF - fit| / sigma**

| comparison | d0 | z0 | phi | pt | eta |
|---|---|---|---|---|---|
| KF, process noise off, 30 linearisations, prior x100  vs  converged fit (30 GN steps) | 0.0044 / 0.00018 | 0.00052 / 2.9e-05 | 0.0057 / 0.00023 | 0.59 / 0.00025 | 0.00052 / 3e-05 |
| same, prior x1 (the rows' prior) | 3.3e-05 / 2e-06 | 2.5e-05 / 1.1e-06 | 3.9e-05 / 2.2e-06 | 0.022 / 1.7e-06 | 2.2e-05 / 1.2e-06 |
| KF, process noise off, 2 linearisations, prior x1  vs  fit 2 (2 GN steps) | 63 / 0.064 | 9.9 / 0.032 | 31 / 0.057 | 1.1e+03 / 0.073 | 5 / 0.032 |
| KF, process noise off, 30 linearisations, prior x100  vs  fit 2 (2 GN steps) | 52 / 0.079 | 12 / 0.042 | 13 / 0.075 | 1.3e+03 / 0.08 | 14 / 0.043 |
| converged fit (30 GN steps)  vs  fit 2 (2 GN steps) | 52 / 0.079 | 12 / 0.042 | 13 / 0.075 | 1.3e+03 / 0.08 | 14 / 0.043 |
| KF with process noise (10 linearisations)  vs  converged fit (not expected equal) | 1.2e+02 / 4.1 | 26 / 1.2 | 1.1e+02 / 3.3 | 73 / 3.4 | 28 / 1.3 |

**test_disp, all tracks (12126): difference of the predicted sigma, max / 99th percentile of |KF - fit| in the parameter's unit** (d0 um, z0 mm, phi mrad, pt % of pT, eta 1e-4)

| comparison | d0 | z0 | phi | pt | eta |
|---|---|---|---|---|---|
| KF, process noise off, 30 linearisations, prior x100  vs  converged fit (30 GN steps) | 0.00466 / 0.000615 | 9.34e-06 / 3.31e-06 | 2.59e-05 / 3.75e-06 | 2.15e+03 / 0.000106 | 0.000124 / 4.83e-05 |
| same, prior x1 (the rows' prior) | 45.5 / 3.72 | 0.0523 / 0.0203 | 0.251 / 0.0205 | 86 / 0.109 | 0.19 / 0.0852 |
| KF, process noise off, 2 linearisations, prior x1  vs  fit 2 (2 GN steps) | 778 / 4.33 | 7.03 / 0.0247 | 7.71 / 0.0228 | 4.97e+03 / 0.159 | 27.4 / 0.162 |
| KF, process noise off, 30 linearisations, prior x100  vs  fit 2 (2 GN steps) | 956 / 0.0281 | 9.93e+03 / 0.000246 | 7.92 / 0.000127 | 8.56e+04 / 0.0245 | 109 / 0.00156 |
| converged fit (30 GN steps)  vs  fit 2 (2 GN steps) | 97.5 / 0.0251 | 0.794 / 0.000237 | 0.562 / 0.000122 | 8.35e+04 / 0.0234 | 7.39 / 0.00146 |
| KF with process noise (10 linearisations)  vs  converged fit (not expected equal) | 7.16e+03 / 288 | 1.61e+04 / 0.599 | 7.9 / 1.28 | 86.6 / 0.668 | 1.99e+05 / 8.78 |

**test_disp, all tracks: same, relative to the fit's sigma** 

| comparison | d0 | z0 | phi | pt | eta |
|---|---|---|---|---|---|
| KF, process noise off, 30 linearisations, prior x100  vs  converged fit (30 GN steps) | 1.4e-05 / 6.1e-06 | 8.3e-06 / 2.7e-06 | 2.3e-05 / 1.3e-05 | 0.022 / 2.7e-05 | 9.9e-06 / 4.1e-06 |
| same, prior x1 (the rows' prior) | 0.024 / 0.0047 | 0.013 / 0.0033 | 0.024 / 0.0046 | 0.024 / 0.0046 | 0.008 / 0.0028 |
| KF, process noise off, 2 linearisations, prior x1  vs  fit 2 (2 GN steps) | 1.1 / 0.0082 | 0.95 / 0.0065 | 1.2 / 0.0088 | 25 / 0.012 | 2 / 0.0067 |
| KF, process noise off, 30 linearisations, prior x100  vs  fit 2 (2 GN steps) | 5.4 / 0.00018 | 2.4e+03 / 0.00014 | 14 / 0.00021 | 3.3e+02 / 0.0049 | 9.1 / 8e-05 |
| converged fit (30 GN steps)  vs  fit 2 (2 GN steps) | 0.51 / 0.00017 | 0.54 / 0.00013 | 0.62 / 0.00018 | 3.3e+02 / 0.0048 | 1.8 / 7.7e-05 |
| KF with process noise (10 linearisations)  vs  converged fit (not expected equal) | 1.1e+02 / 2.5 | 2e+04 / 0.33 | 28 / 3.1 | 8.4 / 3.2 | 1e+04 / 0.58 |

**test_disp, all tracks: difference of the estimate in units of the fit's predicted sigma, max / 99th percentile of |KF - fit| / sigma**

| comparison | d0 | z0 | phi | pt | eta |
|---|---|---|---|---|---|
| KF, process noise off, 30 linearisations, prior x100  vs  converged fit (30 GN steps) | 0.0072 / 0.00017 | 0.00067 / 2.9e-05 | 0.009 / 0.00024 | 0.48 / 0.00025 | 0.00085 / 3.1e-05 |
| same, prior x1 (the rows' prior) | 3.3e-05 / 2.2e-06 | 2.5e-05 / 1.2e-06 | 3.8e-05 / 2.4e-06 | 0.02 / 1.9e-06 | 2.2e-05 / 1.3e-06 |
| KF, process noise off, 2 linearisations, prior x1  vs  fit 2 (2 GN steps) | 2.1e+04 / 0.11 | 2.5e+03 / 0.052 | 3.2e+04 / 0.098 | 1.4e+03 / 0.11 | 4.8e+03 / 0.042 |
| KF, process noise off, 30 linearisations, prior x100  vs  fit 2 (2 GN steps) | 7.7e+03 / 0.13 | 8.4e+05 / 0.06 | 6.2e+03 / 0.11 | 1.2e+04 / 0.11 | 9.3e+03 / 0.066 |
| converged fit (30 GN steps)  vs  fit 2 (2 GN steps) | 9.7e+02 / 0.12 | 4.4e+02 / 0.059 | 8.3e+02 / 0.11 | 1.2e+04 / 0.11 | 3.2e+02 / 0.061 |
| KF with process noise (10 linearisations)  vs  converged fit (not expected equal) | 1.2e+04 / 4.3 | 5.2e+03 / 1.3 | 8.9e+03 / 3.5 | 3.7e+02 / 3.6 | 6.3e+02 / 1.4 |

**test_prompt, all tracks (12126): difference of the predicted sigma, max / 99th percentile of |KF - fit| in the parameter's unit** (d0 um, z0 mm, phi mrad, pt % of pT, eta 1e-4)

| comparison | d0 | z0 | phi | pt | eta |
|---|---|---|---|---|---|
| KF, process noise off, 30 linearisations, prior x100  vs  converged fit (30 GN steps) | 0.00462 / 0.000602 | 8.48e-06 / 3.18e-06 | 2.57e-05 / 3.8e-06 | 2.99e+03 / 0.000107 | 0.000126 / 4.41e-05 |
| same, prior x1 (the rows' prior) | 45.5 / 3.73 | 0.0537 / 0.0203 | 0.251 / 0.0205 | 108 / 0.108 | 0.19 / 0.0854 |
| KF, process noise off, 2 linearisations, prior x1  vs  fit 2 (2 GN steps) | 777 / 4.33 | 7.03 / 0.0247 | 7.7 / 0.0229 | 5.49e+03 / 0.159 | 27.4 / 0.162 |
| KF, process noise off, 30 linearisations, prior x100  vs  fit 2 (2 GN steps) | 933 / 0.028 | 6.26e+03 / 0.000246 | 7.91 / 0.000126 | 9.86e+04 / 0.0242 | 46.4 / 0.00156 |
| converged fit (30 GN steps)  vs  fit 2 (2 GN steps) | 97.6 / 0.0251 | 0.803 / 0.000237 | 0.561 / 0.000122 | 9.56e+04 / 0.0234 | 7.36 / 0.00148 |
| KF with process noise (10 linearisations)  vs  converged fit (not expected equal) | 3.89e+04 / 288 | 6.95e+07 / 0.599 | 41.5 / 1.28 | 109 / 0.668 | 5.03e+05 / 8.78 |

**test_prompt, all tracks: same, relative to the fit's sigma** 

| comparison | d0 | z0 | phi | pt | eta |
|---|---|---|---|---|---|
| KF, process noise off, 30 linearisations, prior x100  vs  converged fit (30 GN steps) | 1.1e-05 / 6.1e-06 | 7.2e-06 / 2.5e-06 | 2.4e-05 / 1.3e-05 | 0.027 / 2.8e-05 | 1.1e-05 / 3.8e-06 |
| same, prior x1 (the rows' prior) | 0.024 / 0.0047 | 0.013 / 0.0033 | 0.024 / 0.0046 | 0.024 / 0.0046 | 0.008 / 0.0029 |
| KF, process noise off, 2 linearisations, prior x1  vs  fit 2 (2 GN steps) | 1.1 / 0.0082 | 0.94 / 0.0065 | 1.7 / 0.0088 | 25 / 0.012 | 2 / 0.0067 |
| KF, process noise off, 30 linearisations, prior x100  vs  fit 2 (2 GN steps) | 3.8 / 0.00018 | 1.6e+03 / 0.00014 | 12 / 0.00021 | 3.3e+02 / 0.0049 | 4 / 8e-05 |
| converged fit (30 GN steps)  vs  fit 2 (2 GN steps) | 0.52 / 0.00017 | 0.54 / 0.00013 | 0.62 / 0.00018 | 3.3e+02 / 0.0048 | 1.8 / 7.7e-05 |
| KF with process noise (10 linearisations)  vs  converged fit (not expected equal) | 6.2e+02 / 2.5 | 7.9e+07 / 0.33 | 2e+02 / 3.1 | 8.4 / 3.2 | 2.2e+04 / 0.58 |

**test_prompt, all tracks: difference of the estimate in units of the fit's predicted sigma, max / 99th percentile of |KF - fit| / sigma**

| comparison | d0 | z0 | phi | pt | eta |
|---|---|---|---|---|---|
| KF, process noise off, 30 linearisations, prior x100  vs  converged fit (30 GN steps) | 0.0044 / 0.00021 | 0.00052 / 3e-05 | 0.0057 / 0.00026 | 0.59 / 0.00027 | 0.00056 / 3.3e-05 |
| same, prior x1 (the rows' prior) | 3.3e-05 / 2.3e-06 | 2.5e-05 / 1.2e-06 | 3.9e-05 / 2.4e-06 | 0.022 / 1.9e-06 | 2.2e-05 / 1.3e-06 |
| KF, process noise off, 2 linearisations, prior x1  vs  fit 2 (2 GN steps) | 1.9e+04 / 0.11 | 2.6e+03 / 0.052 | 3.5e+04 / 0.098 | 1.3e+03 / 0.11 | 4.8e+03 / 0.042 |
| KF, process noise off, 30 linearisations, prior x100  vs  fit 2 (2 GN steps) | 8e+03 / 0.13 | 2.8e+05 / 0.061 | 6.9e+03 / 0.11 | 1.2e+04 / 0.12 | 1e+04 / 0.065 |
| converged fit (30 GN steps)  vs  fit 2 (2 GN steps) | 9.7e+02 / 0.12 | 4.4e+02 / 0.059 | 8.3e+02 / 0.11 | 1.2e+04 / 0.11 | 3.2e+02 / 0.063 |
| KF with process noise (10 linearisations)  vs  converged fit (not expected equal) | 1.5e+04 / 4.3 | 1.4e+06 / 1.3 | 3.1e+03 / 3.5 | 3.7e+02 / 3.6 | 4.2e+03 / 1.4 |