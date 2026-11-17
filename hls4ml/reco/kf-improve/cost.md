| variant | mults per update | updates per track | mults per track | DSP | sequential steps |
|---|---|---|---|---|---|
| default KF, 4 par (beam) | 66.0 | 5.74 | 384 | 79 | 5.74 |
| default KF, 5 par (free) | 93.0 | 5.75 | 540 | 111 | 5.75 |
| K0 exact module covariance (4 par) [beam] | 70.0 | 5.74 | 407 | 83 | - |
| K0 exact module covariance (5 par) [free] | 97.0 | 5.75 | 563 | 115 | - |
| K1 +Lorentz (table add) [beam] | 70.0 | 5.74 | 407 | 83 | - |
| K1 +Lorentz (table add) [free] | 97.0 | 5.75 | 563 | 115 | - |
| K2 +bend (4 par) [beam] | 100.0 | 5.74 | 579 | 118 | - |
| K2 +bend (5 par) [free] | 135.0 | 5.75 | 782 | 160 | - |
| K3a +process noise, filter only (5 par both modes) | 149.0 | 5.74 | 860 | 176 | - |
| K3b +process noise + RTS smoother | 149.0 | 5.74 | 1377 | 281 | 11.483158587853923 |
| K3c inside-out default KF (stub choice, free anyway) + outside-in refit with process noise | 149.0 | 5.74 | 1239 | 253 | 11.483158587853923 |
| K3d outside-in refit only (stub list known, no combinatorics) | 149.0 | 5.74 | 860 | 176 | 5.741579293926962 |
| K4 = K3b + material before first stub + beam row | 149.0 | 5.74 | 1510 | 308 | 13.483158587853923 |
| K4' = outside-in only + pre-kink + beam row | 149.0 | 5.74 | 904 | 185 | 6.741579293926962 |
| holistic: GN without kink priors, 2 steps (W + Lorentz + bend) | - | - | 2433.665400395077 | 496 | - |
| holistic: GN with kink priors (banded), 2 steps | - | - | 3352.318087423391 | 683 | 24.966317175707847 |
| holistic: GN with kink priors (banded), 3 steps | - | - | 5028.477131135086 | 1025 | 37.44947576356177 |
| holistic: rough lin.py model, kink priors as extra measurements, 2 steps (kf-holistic report) | - | - | - | 1430 | - |
| holistic: rough lin.py model, 2 steps, 12 measurements (kf-holistic report) | - | - | - | 758 | - |
| KF + RTS in 3D-hit form | - | - | 2497 | 509 | 11.5 |