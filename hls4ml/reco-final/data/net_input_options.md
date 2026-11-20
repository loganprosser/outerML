# Net input options on the weighted fit

Test 1σ (mean prediction of the trained copies) ± the copy-to-copy std of one copy's 1σ / DSPs (net + inputs). All 12,126 test tracks (z0 prompt, others displaced). * = picked by the cheapest-within-1%-on-holdout rule over the classic sets, † = the same rule over all sets. Scattering-fit references: net DSPs only (+ G not costed). Source: eval_features.json, eval_errfeat.json in reco/reco-wnets.

## d0 [um], fit alone 146.7

| inputs (+ the fit's 5 parameters) | 4x4 | 8x8 | 16x16 |
|---|---|---|---|
| nothing else (A) | 143.4 ± 3.3 / 9 | 138.7 ± 1.7 / 25 | 136 ± 0.55 / 75 |
| error sizes + chi2/ndf (B) | 133.2 ± 1.2 / 17* | 134.7 ± 1.6 / 38 | 131.9 ± 1.2 / 100 |
| error sizes + chi2/ndf + residuals (C) | 136.8 ± 4.4 / 42 | 133.7 ± 1.1 / 82 | 131.9 ± 0.79 / 183 |
| error sizes + chi2/ndf + inner-hit fits (D) | 134.6 ± 1.7 / 26 | 133.8 ± 0.74 / 51 | 132.4 ± 1.8 / 119 |
| error sizes + chi2/ndf + residuals + inner-hit fits (E2) | 134.3 ± 1.8 / 51 | 132.5 ± 1.8 / 95 | 129.6 ± 1.6 / 203 |
| E2 + FastFit minus fit (F) | 136.3 ± 3.4 / 55 | 133 ± 1.5 / 103 | 131.4 ± 0.8 / 219 |
| error sizes + chi2/ndf + residuals and inner-hit fits measured from FastFit (O) | 133.5 ± 2.7 / 51 | 133.6 ± 3.1 / 95 | 133 ± 1.8 / 203 |
| error sizes + chi2/ndf + inner-hit fits weighted by the hit errors (D_w) | 133.3 ± 2 / 40 | 135 ± 1.2 / 65 | 133.3 ± 0.73 / 133 |
| error sizes + chi2/ndf + residuals + weighted inner-hit fits (E2_w) | 133.6 ± 2.2 / 65 | 134.3 ± 0.96 / 109 | 132.5 ± 0.8 / 217 |
| error sizes + chi2/ndf + residuals divided by the hit errors (C_p) | 133.5 ± 1.8 / 64 | 133.6 ± 0.83 / 95 | 131 ± 1.2 / 176 |
| error sizes + chi2/ndf + the fit's own 5x5 error matrix (B_cov) | 133.5 ± 1.8 / 45 | 130.6 ± 1 / 79 | 129 ± 0.88 / 165 |
| E2 + weighted inner-hit fits + divided residuals + error matrix (ALL) | 136.3 ± 6.5 / 149 | 130.7 ± 1.1 / 218 | 127.5 ± 2.5 / 377† |
| FastFit inputs + local residuals + error sizes + chi2 of W and G (reference) (ff_local_cl_eq) | 134 ± 1.4 / 39 + G | 134.7 ± 0.67 / 84 + G | 132.8 ± 0.77 / 193 + G |
| all FastFit-era inputs + W and G minus FastFit + chi2 of W and G (reference) (ff_all) | 133.8 ± 0.22 / 47 + G | 133.7 ± 0.38 / 100 + G | 131.9 ± 0.63 / 225 + G |

## z0 [mm], fit alone 1.647

| inputs (+ the fit's 5 parameters) | 4x4 | 8x8 | 16x16 |
|---|---|---|---|
| nothing else (A) | 1.653 ± 0.006 / 9 | 1.651 ± 0.005 / 25 | 1.649 ± 0.0076 / 75 |
| error sizes + chi2/ndf (B) | 1.644 ± 0.0064 / 17 | 1.642 ± 0.0042 / 38 | 1.651 ± 0.0035 / 100 |
| error sizes + chi2/ndf + residuals (C) | 1.621 ± 0.012 / 42 | 1.579 ± 0.011 / 82* | 1.552 ± 0.0071 / 183 |
| error sizes + chi2/ndf + inner-hit fits (D) | 1.64 ± 0.01 / 26 | 1.622 ± 0.0062 / 51 | 1.599 ± 0.0081 / 119 |
| error sizes + chi2/ndf + residuals + inner-hit fits (E2) | 1.597 ± 0.016 / 51 | 1.579 ± 0.0069 / 95 | 1.553 ± 0.0094 / 203 |
| E2 + FastFit minus fit (F) | 1.617 ± 0.018 / 55 | 1.588 ± 0.0083 / 103 | 1.562 ± 0.0092 / 219 |
| error sizes + chi2/ndf + residuals and inner-hit fits measured from FastFit (O) | 1.644 ± 0.003 / 51 | 1.64 ± 0.0036 / 95 | 1.638 ± 0.0054 / 203 |
| error sizes + chi2/ndf + inner-hit fits weighted by the hit errors (D_w) | 1.636 ± 0.011 / 40 | 1.612 ± 0.012 / 65 | 1.607 ± 0.0057 / 133 |
| error sizes + chi2/ndf + residuals + weighted inner-hit fits (E2_w) | 1.613 ± 0.011 / 65 | 1.577 ± 0.0072 / 109 | 1.555 ± 0.0084 / 217 |
| error sizes + chi2/ndf + residuals divided by the hit errors (C_p) | 1.652 ± 0.0097 / 64 | 1.59 ± 0.014 / 95 | 1.562 ± 0.012 / 176† |
| error sizes + chi2/ndf + the fit's own 5x5 error matrix (B_cov) | 1.642 ± 0.0018 / 45 | 1.644 ± 0.007 / 79 | 1.648 ± 0.0039 / 165 |
| E2 + weighted inner-hit fits + divided residuals + error matrix (ALL) | 1.609 ± 0.015 / 149 | 1.565 ± 0.0096 / 218 | 1.543 ± 0.013 / 377 |
| FastFit inputs + local residuals + error sizes + chi2 of W and G (reference) (ff_local_cl_eq) | 1.642 ± 0.0038 / 39 + G | 1.646 ± 0.0021 / 84 + G | 1.641 ± 0.0079 / 193 + G |
| all FastFit-era inputs + W and G minus FastFit + chi2 of W and G (reference) (ff_all) | 1.644 ± 0.015 / 47 + G | 1.602 ± 0.015 / 100 + G | 1.583 ± 0.0021 / 225 + G |

## phi [mrad], fit alone 0.6691

| inputs (+ the fit's 5 parameters) | 4x4 | 8x8 | 16x16 |
|---|---|---|---|
| nothing else (A) | 0.6463 ± 0.0083 / 9 | 0.6121 ± 0.011 / 25 | 0.6086 ± 0.0075 / 75 |
| error sizes + chi2/ndf (B) | 0.6175 ± 0.011 / 17 | 0.5974 ± 0.0082 / 38 | 0.5901 ± 0.011 / 100 |
| error sizes + chi2/ndf + residuals (C) | 0.6216 ± 0.0086 / 42 | 0.5958 ± 0.0062 / 82 | 0.5931 ± 0.0065 / 183 |
| error sizes + chi2/ndf + inner-hit fits (D) | 0.6274 ± 0.019 / 26 | 0.6091 ± 0.0067 / 51 | 0.597 ± 0.0036 / 119 |
| error sizes + chi2/ndf + residuals + inner-hit fits (E2) | 0.6259 ± 0.0085 / 51 | 0.5994 ± 0.0064 / 95 | 0.5771 ± 0.007 / 203* |
| E2 + FastFit minus fit (F) | 0.622 ± 0.011 / 55 | 0.5919 ± 0.01 / 103 | 0.5859 ± 0.0051 / 219 |
| error sizes + chi2/ndf + residuals and inner-hit fits measured from FastFit (O) | 0.6269 ± 0.012 / 51 | 0.6045 ± 0.01 / 95 | 0.5959 ± 0.0082 / 203 |
| error sizes + chi2/ndf + inner-hit fits weighted by the hit errors (D_w) | 0.6434 ± 0.0083 / 40 | 0.6003 ± 0.0056 / 65 | 0.5939 ± 0.0052 / 133 |
| error sizes + chi2/ndf + residuals + weighted inner-hit fits (E2_w) | 0.6345 ± 0.016 / 65 | 0.5923 ± 0.0078 / 109 | 0.5881 ± 0.0063 / 217 |
| error sizes + chi2/ndf + residuals divided by the hit errors (C_p) | 0.6412 ± 0.009 / 64 | 0.5957 ± 0.0076 / 95 | 0.5854 ± 0.0043 / 176 |
| error sizes + chi2/ndf + the fit's own 5x5 error matrix (B_cov) | 0.6328 ± 0.016 / 45 | 0.586 ± 0.0094 / 79 | 0.5817 ± 0.0056 / 165 |
| E2 + weighted inner-hit fits + divided residuals + error matrix (ALL) | 0.6567 ± 0.011 / 149 | 0.5879 ± 0.0052 / 218 | 0.5659 ± 0.0068 / 377† |
| FastFit inputs + local residuals + error sizes + chi2 of W and G (reference) (ff_local_cl_eq) | 0.6262 ± 0.027 / 39 + G | 0.6094 ± 0.0031 / 84 + G | 0.6004 ± 0.0044 / 193 + G |
| all FastFit-era inputs + W and G minus FastFit + chi2 of W and G (reference) (ff_all) | 0.6129 ± 0.0042 / 47 + G | 0.6002 ± 0.003 / 100 + G | 0.5993 ± 0.0071 / 225 + G |

## pt [% of pT], fit alone 3.73

| inputs (+ the fit's 5 parameters) | 4x4 | 8x8 | 16x16 |
|---|---|---|---|
| nothing else (A) | 3.61 ± 0.17 / 9 | 3.309 ± 0.11 / 25 | 3.267 ± 0.082 / 75 |
| error sizes + chi2/ndf (B) | 3.466 ± 0.033 / 17 | 3.345 ± 0.083 / 38 | 3.177 ± 0.039 / 100* |
| error sizes + chi2/ndf + residuals (C) | 3.469 ± 0.057 / 42 | 3.392 ± 0.034 / 82 | 3.242 ± 0.052 / 183 |
| error sizes + chi2/ndf + inner-hit fits (D) | 3.494 ± 0.053 / 26 | 3.342 ± 0.056 / 51 | 3.206 ± 0.025 / 119 |
| error sizes + chi2/ndf + residuals + inner-hit fits (E2) | 3.434 ± 0.055 / 51 | 3.37 ± 0.028 / 95 | 3.258 ± 0.061 / 203 |
| E2 + FastFit minus fit (F) | 3.44 ± 0.053 / 55 | 3.367 ± 0.014 / 103 | 3.219 ± 0.035 / 219 |
| error sizes + chi2/ndf + residuals and inner-hit fits measured from FastFit (O) | 3.46 ± 0.099 / 51 | 3.342 ± 0.034 / 95 | 3.245 ± 0.042 / 203 |
| error sizes + chi2/ndf + inner-hit fits weighted by the hit errors (D_w) | 3.49 ± 0.05 / 40 | 3.386 ± 0.05 / 65 | 3.2 ± 0.063 / 133 |
| error sizes + chi2/ndf + residuals + weighted inner-hit fits (E2_w) | 3.457 ± 0.061 / 65 | 3.365 ± 0.02 / 109 | 3.263 ± 0.057 / 217 |
| error sizes + chi2/ndf + residuals divided by the hit errors (C_p) | 3.512 ± 0.024 / 64 | 3.392 ± 0.063 / 95 | 3.22 ± 0.028 / 176 |
| error sizes + chi2/ndf + the fit's own 5x5 error matrix (B_cov) | 3.283 ± 0.017 / 45 | 3.274 ± 0.017 / 79 | 3.245 ± 0.03 / 165 |
| E2 + weighted inner-hit fits + divided residuals + error matrix (ALL) | 3.341 ± 0.064 / 149 | 3.288 ± 0.021 / 218 | 3.204 ± 0.021 / 377† |
| FastFit inputs + local residuals + error sizes + chi2 of W and G (reference) (ff_local_cl_eq) | 3.447 ± 0.042 / 39 + G | 3.379 ± 0.027 / 84 + G | 3.261 ± 0.086 / 193 + G |
| all FastFit-era inputs + W and G minus FastFit + chi2 of W and G (reference) (ff_all) | 3.442 ± 0.032 / 47 + G | 3.363 ± 0.0083 / 100 + G | 3.282 ± 0.045 / 225 + G |

## eta [1e-4], fit alone 21.84

| inputs (+ the fit's 5 parameters) | 4x4 | 8x8 | 16x16 |
|---|---|---|---|
| nothing else (A) | 21.82 ± 0.04 / 9 | 21.81 ± 0.034 / 25 | 21.78 ± 0.12 / 75 |
| error sizes + chi2/ndf (B) | 21.85 ± 0.043 / 17 | 21.8 ± 0.031 / 38 | 21.79 ± 0.036 / 100 |
| error sizes + chi2/ndf + residuals (C) | 21.67 ± 0.13 / 42 | 21.33 ± 0.11 / 82 | 21.12 ± 0.13 / 183* |
| error sizes + chi2/ndf + inner-hit fits (D) | 21.88 ± 0.1 / 26 | 21.68 ± 0.13 / 51 | 21.57 ± 0.078 / 119 |
| error sizes + chi2/ndf + residuals + inner-hit fits (E2) | 21.56 ± 0.082 / 51 | 21.39 ± 0.093 / 95 | 21.03 ± 0.11 / 203 |
| E2 + FastFit minus fit (F) | 21.54 ± 0.086 / 55 | 21.43 ± 0.041 / 103 | 20.88 ± 0.11 / 219 |
| error sizes + chi2/ndf + residuals and inner-hit fits measured from FastFit (O) | 21.83 ± 0.012 / 51 | 21.86 ± 0.028 / 95 | 21.87 ± 0.046 / 203 |
| error sizes + chi2/ndf + inner-hit fits weighted by the hit errors (D_w) | 21.83 ± 0.062 / 40 | 21.63 ± 0.042 / 65 | 21.44 ± 0.05 / 133 |
| error sizes + chi2/ndf + residuals + weighted inner-hit fits (E2_w) | 21.63 ± 0.082 / 65 | 21.36 ± 0.093 / 109 | 21 ± 0.1 / 217 |
| error sizes + chi2/ndf + residuals divided by the hit errors (C_p) | 21.72 ± 0.082 / 64 | 21.3 ± 0.14 / 95 | 20.88 ± 0.11 / 176† |
| error sizes + chi2/ndf + the fit's own 5x5 error matrix (B_cov) | 21.84 ± 0.012 / 45 | 21.81 ± 0.022 / 79 | 21.87 ± 0.039 / 165 |
| E2 + weighted inner-hit fits + divided residuals + error matrix (ALL) | 21.42 ± 0.12 / 149 | 21.15 ± 0.081 / 218 | 20.7 ± 0.14 / 377 |
| FastFit inputs + local residuals + error sizes + chi2 of W and G (reference) (ff_local_cl_eq) | 21.86 ± 0.012 / 39 + G | 21.83 ± 0.019 / 84 + G | 21.86 ± 0.032 / 193 + G |
| all FastFit-era inputs + W and G minus FastFit + chi2 of W and G (reference) (ff_all) | 21.81 ± 0.059 / 47 + G | 21.58 ± 0.053 / 100 + G | 21.22 ± 0.13 / 225 + G |
