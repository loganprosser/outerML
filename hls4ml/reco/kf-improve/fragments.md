
#### beam: W/T/L over 112 cells (par x 7 pT bins x 4 regions), paired bootstrap B=300

| step | vs official KF: all | odd | even | with LUT vs official KF + LUT: all | odd | even | with LUT vs kf-holistic final + LUT: all | odd | even |
|---|---|---|---|---|---|---|---|---|---|
| port of the official KF (reproduction, quantised as the official output) | 7/105/0 | 7/104/1 | 4/108/0 | - | - | - | - | - | - |
| S0 exact stub geometry, same information as official (KF0) | 76/34/2 | 70/42/0 | 72/40/0 | 79/33/0 | 73/39/0 | 74/38/0 | 0/9/103 | 0/16/96 | 0/16/96 |
| S1 (a) + Lorentz-corrected positions | 89/22/1 | 85/27/0 | 87/25/0 | 90/22/0 | 87/25/0 | 88/24/0 | 0/11/101 | 0/21/91 | 0/24/88 |
| S2 (b) + bend as measurement | 83/13/16 | 81/18/13 | 83/16/13 | 86/12/14 | 83/16/13 | 86/15/11 | 0/66/46 | 0/71/41 | 0/71/41 |
| S3a (c) + process noise, final filtered state (outermost segment) | 89/9/14 | 87/11/14 | 85/13/14 | 94/6/12 | 90/11/11 | 90/11/11 | 0/95/17 | 0/97/15 | 0/95/17 |
| S3b (c-i) + RTS smoother to the first segment | 96/11/5 | 94/13/5 | 91/17/4 | 103/8/1 | 97/15/0 | 98/14/0 | 0/100/12 | 0/104/8 | 0/103/9 |
| S3c (c-ii) outside-in refit instead of smoother | 95/12/5 | 93/14/5 | 91/17/4 | 103/8/1 | 98/14/0 | 98/14/0 | 0/101/11 | 0/104/8 | 0/103/9 |
| S4 (d) + material before first stub + beam row (RTS) | 102/8/2 | 100/10/2 | 96/14/2 | 106/6/0 | 100/12/0 | 100/12/0 | 0/112/0 | 0/112/0 | 0/112/0 |
| S4c (d) with the outside-in refit | 102/8/2 | 100/10/2 | 97/13/2 | 108/4/0 | 102/10/0 | 100/12/0 | 0/112/0 | 0/112/0 | 0/112/0 |
| kf-holistic final (no LUT / + LUT) | - | - | - | 107/5/0 | 101/11/0 | 100/12/0 | - | - | - |

#### free: W/T/L over 140 cells (par x 7 pT bins x 4 regions), paired bootstrap B=300

| step | vs official KF: all | odd | even | with LUT vs official KF + LUT: all | odd | even | with LUT vs kf-holistic final + LUT: all | odd | even |
|---|---|---|---|---|---|---|---|---|---|
| port of the official KF (reproduction, quantised as the official output) | 9/127/4 | 3/131/6 | 5/130/5 | - | - | - | - | - | - |
| S0 exact stub geometry, same information as official (KF0) | 98/39/3 | 87/51/2 | 89/49/2 | 96/44/0 | 77/63/0 | 89/51/0 | 0/17/123 | 0/27/113 | 0/27/113 |
| S1 (a) + Lorentz-corrected positions | 118/19/3 | 111/27/2 | 111/28/1 | 122/18/0 | 113/27/0 | 116/24/0 | 0/24/116 | 0/33/107 | 0/38/102 |
| S2 (b) + bend as measurement | 113/21/6 | 112/23/5 | 109/26/5 | 118/20/2 | 115/24/1 | 115/24/1 | 0/115/25 | 0/123/17 | 0/130/10 |
| S3a (c) + process noise, final filtered state (outermost segment) | 118/7/15 | 113/13/14 | 112/19/9 | 121/12/7 | 115/17/8 | 114/22/4 | 0/121/19 | 0/122/18 | 0/124/16 |
| S3b (c-i) + RTS smoother to the first segment | 122/13/5 | 121/16/3 | 119/17/4 | 129/11/0 | 123/17/0 | 122/18/0 | 0/140/0 | 0/140/0 | 0/140/0 |
| S3c (c-ii) outside-in refit instead of smoother | 123/12/5 | 121/16/3 | 119/16/5 | 129/11/0 | 124/16/0 | 122/18/0 | 0/140/0 | 0/140/0 | 0/140/0 |
| S4 (d) + material before first stub + beam row (RTS) | 122/13/5 | 121/16/3 | 119/17/4 | 129/11/0 | 124/16/0 | 122/18/0 | 0/140/0 | 0/140/0 | 0/140/0 |
| S4c (d) with the outside-in refit | 123/12/5 | 121/16/3 | 119/16/5 | 129/11/0 | 124/16/0 | 122/18/0 | 0/140/0 | 0/140/0 | 0/140/0 |
| kf-holistic final (no LUT / + LUT) | - | - | - | 129/11/0 | 123/17/0 | 122/18/0 | - | - | - |

#### step gains: ratio of 1 sigma (step / previous step; first row: / official KF), all |eta|, pT 2-5, 10-30, >=135 GeV (no LUT); verdict of the paired bootstrap in rep.json


beam

| step | z0 0 | z0 2 | z0 6 | phi 0 | phi 2 | phi 6 | pt 0 | pt 2 | pt 6 | eta 0 | eta 2 | eta 6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K0 default info / official KF | 0.976 | 0.804 | 0.747 | 1.011 | 0.976 | 0.893 | 1.011 | 0.990 | 0.889 | 0.970 | 0.860 | 0.784 |
| K1 +Lorentz / K0 default info | 0.987 | 0.971 | 0.961 | 1.003 | 0.960 | 0.733 | 1.000 | 0.975 | 0.738 | 0.994 | 0.969 | 0.975 |
| K2 +bend / K1 +Lorentz | 1.438 | 0.945 | 0.886 | 1.132 | 1.005 | 0.814 | 1.059 | 0.992 | 0.820 | 1.201 | 0.951 | 0.905 |
| K3a +process noise, filter only / K2 +bend | 0.674 | 0.969 | 1.001 | 1.497 | 1.183 | 0.999 | 1.181 | 1.038 | 1.005 | 0.829 | 0.979 | 1.001 |
| K3b +process noise, RTS smoother / K3a +process noise, filt | 0.972 | 0.996 | 1.000 | 0.616 | 0.825 | 0.999 | 1.000 | 1.000 | 1.000 | 0.989 | 1.001 | 1.000 |
| K3c +process noise, outside-in refit / K3b +process noise, RTS  | 0.996 | 1.003 | 0.999 | 1.001 | 1.001 | 1.002 | 0.992 | 1.000 | 0.998 | 0.997 | 1.001 | 1.000 |
| K4 +material before first stub (RTS) / K3c +process noise, outs | 1.000 | 0.999 | 1.001 | 0.862 | 0.937 | 1.000 | 1.033 | 1.008 | 1.002 | 1.002 | 0.997 | 1.000 |

free

| step | d0 0 | d0 2 | d0 6 | z0 0 | z0 2 | z0 6 | phi 0 | phi 2 | phi 6 | pt 0 | pt 2 | pt 6 | eta 0 | eta 2 | eta 6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K0 default info / official KF | 1.015 | 0.944 | 0.923 | 0.967 | 0.871 | 0.865 | 1.029 | 0.963 | 0.920 | 1.033 | 0.967 | 0.926 | 0.973 | 0.893 | 0.869 |
| K1 +Lorentz / K0 default info | 0.982 | 0.849 | 0.721 | 0.997 | 0.984 | 0.970 | 0.997 | 0.914 | 0.736 | 0.986 | 0.937 | 0.755 | 1.002 | 0.984 | 0.973 |
| K2 +bend / K1 +Lorentz | 1.124 | 0.925 | 0.786 | 1.073 | 0.923 | 0.904 | 1.068 | 0.941 | 0.777 | 1.045 | 0.974 | 0.769 | 1.037 | 0.940 | 0.921 |
| K3a +process noise, filter only / K2 +bend | 1.148 | 1.021 | 0.999 | 0.920 | 0.995 | 1.000 | 1.088 | 1.021 | 1.001 | 1.046 | 1.007 | 1.001 | 0.957 | 0.994 | 1.000 |
| K3b +process noise, RTS smoother / K3a +process noise, filt | 0.774 | 0.963 | 1.001 | 0.959 | 1.000 | 1.000 | 0.886 | 0.972 | 1.000 | 1.000 | 1.000 | 1.000 | 0.987 | 1.000 | 1.000 |
| K3c +process noise, outside-in refit / K3b +process noise, RTS  | 1.004 | 1.001 | 1.000 | 1.006 | 0.998 | 1.000 | 0.997 | 1.001 | 1.001 | 0.999 | 1.003 | 0.999 | 0.999 | 1.001 | 1.000 |
| K4 +material before first stub (RTS) / K3c +process noise, outs | 0.994 | 0.999 | 1.000 | 0.994 | 1.002 | 1.000 | 1.004 | 0.999 | 0.999 | 1.001 | 0.997 | 1.001 | 1.001 | 0.999 | 1.000 |

beam | all | z0 [mm] 1 sigma (all muons)

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 1.927 | 1.814 | 1.736 | 1.754 | 1.718 | 1.681 | 1.731 |
| official KF + LUT | 1.911 | 1.839 | 1.758 | 1.767 | 1.694 | 1.674 | 1.718 |
| K0 default info | 1.881 | 1.611 | 1.396 | 1.342 | 1.292 | 1.305 | 1.293 |
| K1 +Lorentz | 1.857 | 1.595 | 1.356 | 1.29 | 1.219 | 1.255 | 1.242 |
| K2 +bend | 2.67 | 1.803 | 1.281 | 1.149 | 1.084 | 1.093 | 1.1 |
| K3b +process noise, RTS smoother | 1.749 | 1.476 | 1.237 | 1.157 | 1.086 | 1.093 | 1.102 |
| K4 +material before first stub (RTS) | 1.743 | 1.467 | 1.238 | 1.156 | 1.086 | 1.092 | 1.102 |
| K4 +material before first stub (RTS) + LUT | 1.756 | 1.477 | 1.251 | 1.164 | 1.095 | 1.091 | 1.107 |
| P2 pre-kink 0.08 at 8cm + LUT | 1.75 | 1.48 | 1.252 | 1.166 | 1.096 | 1.091 | 1.108 |

beam | all | phi [mrad] 1 sigma (all muons)

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 1.223 | 0.5666 | 0.2713 | 0.1608 | 0.138 | 0.1305 | 0.1246 |
| official KF + LUT | 1.146 | 0.5498 | 0.2601 | 0.1578 | 0.1374 | 0.1329 | 0.1219 |
| K0 default info | 1.236 | 0.5696 | 0.2646 | 0.15 | 0.1234 | 0.1157 | 0.1113 |
| K1 +Lorentz | 1.24 | 0.5638 | 0.2541 | 0.1326 | 0.09653 | 0.08797 | 0.08163 |
| K2 +bend | 1.404 | 0.6159 | 0.2553 | 0.1234 | 0.08719 | 0.07516 | 0.06644 |
| K3b +process noise, RTS smoother | 1.295 | 0.5765 | 0.2493 | 0.1232 | 0.08736 | 0.07507 | 0.06627 |
| K4 +material before first stub (RTS) | 1.117 | 0.5165 | 0.2338 | 0.1219 | 0.08643 | 0.07498 | 0.06641 |
| K4 +material before first stub (RTS) + LUT | 1.038 | 0.4967 | 0.223 | 0.1166 | 0.08411 | 0.07423 | 0.06659 |
| P2 pre-kink 0.08 at 8cm + LUT | 1.034 | 0.4977 | 0.2226 | 0.1163 | 0.08381 | 0.07424 | 0.06663 |

beam | all | pt [%] 1 sigma (all muons)

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 1.412 | 1.4 | 1.527 | 1.987 | 2.785 | 3.68 | 4.933 |
| official KF + LUT | 1.219 | 1.162 | 1.265 | 1.749 | 2.613 | 3.635 | 4.756 |
| K0 default info | 1.428 | 1.403 | 1.512 | 1.827 | 2.516 | 3.258 | 4.384 |
| K1 +Lorentz | 1.429 | 1.391 | 1.474 | 1.686 | 2.065 | 2.578 | 3.235 |
| K2 +bend | 1.514 | 1.414 | 1.462 | 1.56 | 1.835 | 2.268 | 2.653 |
| K3b +process noise, RTS smoother | 1.787 | 1.633 | 1.517 | 1.56 | 1.842 | 2.26 | 2.666 |
| K4 +material before first stub (RTS) | 1.831 | 1.67 | 1.529 | 1.571 | 1.848 | 2.254 | 2.665 |
| K4 +material before first stub (RTS) + LUT | 1.04 | 0.9984 | 1.068 | 1.28 | 1.586 | 1.971 | 2.505 |
| P2 pre-kink 0.08 at 8cm + LUT | 1.041 | 0.9926 | 1.065 | 1.263 | 1.582 | 1.967 | 2.501 |

beam | all | eta [1e-4] 1 sigma (all muons)

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 30.99 | 24.66 | 21.64 | 21.29 | 21.04 | 20.97 | 21.01 |
| official KF + LUT | 30.95 | 24.94 | 21.74 | 21.45 | 21.02 | 21.11 | 21.12 |
| K0 default info | 30.06 | 22.77 | 18.62 | 17.49 | 16.78 | 16.64 | 16.46 |
| K1 +Lorentz | 29.88 | 22.55 | 18.05 | 16.82 | 16.4 | 16.36 | 16.06 |
| K2 +bend | 35.89 | 24.37 | 17.16 | 14.98 | 14.68 | 14.62 | 14.54 |
| K3b +process noise, RTS smoother | 29.41 | 21.69 | 16.8 | 15.04 | 14.75 | 14.64 | 14.55 |
| K4 +material before first stub (RTS) | 29.39 | 21.59 | 16.77 | 15.02 | 14.75 | 14.64 | 14.55 |
| K4 +material before first stub (RTS) + LUT | 29.13 | 21.77 | 16.82 | 15.01 | 14.86 | 14.72 | 14.7 |
| P2 pre-kink 0.08 at 8cm + LUT | 29.23 | 21.69 | 16.82 | 15 | 14.87 | 14.72 | 14.69 |

beam | endcap | z0 [mm] 1 sigma (all muons)

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 3.589 | 3.129 | 3.081 | 2.923 | 2.973 | 2.963 | 3.071 |
| official KF + LUT | 3.634 | 3.176 | 3.088 | 2.945 | 3.052 | 2.973 | 3.074 |
| K0 default info | 3.514 | 2.887 | 2.378 | 2.246 | 2.155 | 2.184 | 2.192 |
| K1 +Lorentz | 3.511 | 2.877 | 2.347 | 2.194 | 2.136 | 2.192 | 2.132 |
| K2 +bend | 5.443 | 3.267 | 2.16 | 1.846 | 1.807 | 1.816 | 1.824 |
| K3b +process noise, RTS smoother | 3.387 | 2.597 | 2.069 | 1.839 | 1.817 | 1.823 | 1.825 |
| K4 +material before first stub (RTS) | 3.411 | 2.586 | 2.073 | 1.838 | 1.815 | 1.822 | 1.826 |
| K4 +material before first stub (RTS) + LUT | 3.435 | 2.635 | 2.107 | 1.842 | 1.816 | 1.8 | 1.832 |
| P2 pre-kink 0.08 at 8cm + LUT | 3.454 | 2.629 | 2.11 | 1.839 | 1.813 | 1.798 | 1.834 |

beam | endcap | phi [mrad] 1 sigma (all muons)

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 1.712 | 0.8527 | 0.373 | 0.2153 | 0.176 | 0.1706 | 0.1561 |
| official KF + LUT | 1.537 | 0.7487 | 0.3326 | 0.2001 | 0.176 | 0.1779 | 0.1526 |
| K0 default info | 1.783 | 0.8529 | 0.3701 | 0.1901 | 0.1442 | 0.1345 | 0.1267 |
| K1 +Lorentz | 1.772 | 0.8593 | 0.3675 | 0.1921 | 0.1403 | 0.1278 | 0.1229 |
| K2 +bend | 1.925 | 0.9317 | 0.3656 | 0.1781 | 0.1228 | 0.1101 | 0.09787 |
| K3b +process noise, RTS smoother | 1.988 | 0.9553 | 0.3642 | 0.1776 | 0.1226 | 0.1102 | 0.09765 |
| K4 +material before first stub (RTS) | 1.62 | 0.7954 | 0.3463 | 0.1742 | 0.1236 | 0.1101 | 0.09788 |
| K4 +material before first stub (RTS) + LUT | 1.457 | 0.7146 | 0.3011 | 0.1586 | 0.1128 | 0.1124 | 0.09353 |
| P2 pre-kink 0.08 at 8cm + LUT | 1.44 | 0.7148 | 0.3018 | 0.1591 | 0.1128 | 0.1123 | 0.09347 |

beam | endcap | pt [%] 1 sigma (all muons)

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 1.908 | 1.885 | 2.097 | 2.887 | 4.664 | 6.288 | 8.147 |
| official KF + LUT | 1.823 | 1.837 | 2.018 | 2.824 | 4.532 | 6.349 | 7.781 |
| K0 default info | 1.916 | 1.898 | 1.964 | 2.462 | 3.678 | 4.779 | 6.546 |
| K1 +Lorentz | 1.915 | 1.883 | 1.965 | 2.463 | 3.641 | 4.594 | 6.384 |
| K2 +bend | 1.847 | 1.781 | 1.869 | 2.218 | 3.053 | 3.931 | 4.798 |
| K3b +process noise, RTS smoother | 1.77 | 1.731 | 1.83 | 2.195 | 3.002 | 3.93 | 4.803 |
| K4 +material before first stub (RTS) | 1.827 | 1.745 | 1.835 | 2.191 | 2.991 | 3.951 | 4.798 |
| K4 +material before first stub (RTS) + LUT | 1.681 | 1.721 | 1.776 | 2.212 | 2.911 | 3.88 | 4.719 |
| P2 pre-kink 0.08 at 8cm + LUT | 1.654 | 1.725 | 1.766 | 2.211 | 2.908 | 3.861 | 4.738 |

beam | endcap | eta [1e-4] 1 sigma (all muons)

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 34.88 | 24.22 | 19.48 | 18.96 | 18.22 | 18.24 | 19.27 |
| official KF + LUT | 34 | 24.8 | 19.68 | 19.2 | 18.54 | 18.64 | 19.33 |
| K0 default info | 33.59 | 22.55 | 16.41 | 14.53 | 13.82 | 13.98 | 14 |
| K1 +Lorentz | 33.93 | 22.54 | 16.31 | 14.33 | 14.05 | 14.01 | 13.88 |
| K2 +bend | 42.37 | 24.61 | 15.12 | 12.24 | 12.03 | 11.67 | 12.1 |
| K3b +process noise, RTS smoother | 33.5 | 21.18 | 14.76 | 12.24 | 12.1 | 11.7 | 12.09 |
| K4 +material before first stub (RTS) | 33.32 | 21.15 | 14.76 | 12.27 | 12.11 | 11.7 | 12.08 |
| K4 +material before first stub (RTS) + LUT | 33.7 | 21.47 | 14.77 | 12.31 | 12.2 | 11.76 | 11.98 |
| P2 pre-kink 0.08 at 8cm + LUT | 33.85 | 21.39 | 14.75 | 12.21 | 12.2 | 11.77 | 11.97 |

free | all | d0 [um] 1 sigma (all muons)

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 471.1 | 262.2 | 166.8 | 139.1 | 136.2 | 133.4 | 133.8 |
| official KF + LUT | 437.2 | 247 | 162 | 141.7 | 141.1 | 126.2 | 123.8 |
| K0 default info | 478.4 | 262.1 | 157.4 | 131.7 | 125 | 123.7 | 123.5 |
| K1 +Lorentz | 469.8 | 246.5 | 133.7 | 101.9 | 90.19 | 89.71 | 89.09 |
| K2 +bend | 528.2 | 257.4 | 123.7 | 82.51 | 73.84 | 73.1 | 70.05 |
| K3b +process noise, RTS smoother | 469.5 | 240.2 | 121.6 | 82.58 | 73.97 | 72.9 | 70.02 |
| K4 +material before first stub (RTS) | 468.6 | 240.3 | 121.6 | 82.58 | 73.97 | 72.9 | 70.02 |
| K4 +material before first stub (RTS) + LUT | 404.1 | 210.5 | 111.8 | 81.4 | 75.05 | 72.78 | 66.85 |
| P2 pre-kink 0.08 at 8cm + LUT | 404.6 | 210.9 | 111.5 | 81.37 | 74.96 | 72.84 | 66.94 |

free | all | z0 [mm] 1 sigma (all muons)

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 1.916 | 1.824 | 1.754 | 1.767 | 1.734 | 1.698 | 1.753 |
| official KF + LUT | 1.899 | 1.846 | 1.779 | 1.791 | 1.717 | 1.694 | 1.758 |
| K0 default info | 1.852 | 1.679 | 1.529 | 1.573 | 1.468 | 1.499 | 1.516 |
| K1 +Lorentz | 1.847 | 1.659 | 1.504 | 1.496 | 1.434 | 1.472 | 1.47 |
| K2 +bend | 1.982 | 1.575 | 1.389 | 1.365 | 1.318 | 1.357 | 1.33 |
| K3b +process noise, RTS smoother | 1.749 | 1.554 | 1.383 | 1.367 | 1.316 | 1.357 | 1.33 |
| K4 +material before first stub (RTS) | 1.749 | 1.554 | 1.383 | 1.367 | 1.316 | 1.357 | 1.33 |
| K4 +material before first stub (RTS) + LUT | 1.782 | 1.568 | 1.391 | 1.373 | 1.306 | 1.367 | 1.357 |
| P2 pre-kink 0.08 at 8cm + LUT | 1.776 | 1.569 | 1.393 | 1.372 | 1.306 | 1.367 | 1.358 |

free | all | phi [mrad] 1 sigma (all muons)

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 2.853 | 1.427 | 0.7592 | 0.5578 | 0.5209 | 0.4973 | 0.4994 |
| official KF + LUT | 2.548 | 1.315 | 0.72 | 0.5509 | 0.5455 | 0.4731 | 0.4608 |
| K0 default info | 2.935 | 1.431 | 0.7311 | 0.5228 | 0.4845 | 0.4621 | 0.4596 |
| K1 +Lorentz | 2.927 | 1.384 | 0.6684 | 0.4211 | 0.3486 | 0.3316 | 0.3382 |
| K2 +bend | 3.126 | 1.421 | 0.6292 | 0.3599 | 0.2902 | 0.2806 | 0.2626 |
| K3b +process noise, RTS smoother | 3.012 | 1.405 | 0.624 | 0.3583 | 0.2903 | 0.2807 | 0.263 |
| K4 +material before first stub (RTS) | 3.018 | 1.406 | 0.6241 | 0.3583 | 0.2903 | 0.2807 | 0.263 |
| K4 +material before first stub (RTS) + LUT | 2.5 | 1.218 | 0.5579 | 0.3449 | 0.2924 | 0.2747 | 0.2547 |
| P2 pre-kink 0.08 at 8cm + LUT | 2.505 | 1.213 | 0.5581 | 0.3446 | 0.2932 | 0.2742 | 0.2546 |

free | all | pt [%] 1 sigma (all muons)

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 1.965 | 1.962 | 2.448 | 3.978 | 6.482 | 8.901 | 12.77 |
| official KF + LUT | 1.295 | 1.287 | 1.947 | 3.752 | 6.761 | 8.606 | 11.02 |
| K0 default info | 2.031 | 1.945 | 2.368 | 3.784 | 5.901 | 8.277 | 11.83 |
| K1 +Lorentz | 2.002 | 1.899 | 2.219 | 3.169 | 4.644 | 6.283 | 8.93 |
| K2 +bend | 2.091 | 1.965 | 2.161 | 2.79 | 3.891 | 5.206 | 6.863 |
| K3b +process noise, RTS smoother | 2.188 | 2.059 | 2.175 | 2.769 | 3.88 | 5.187 | 6.872 |
| K4 +material before first stub (RTS) | 2.188 | 2.059 | 2.175 | 2.769 | 3.88 | 5.187 | 6.872 |
| K4 +material before first stub (RTS) + LUT | 1.149 | 1.113 | 1.413 | 2.187 | 3.503 | 4.921 | 6.262 |
| P2 pre-kink 0.08 at 8cm + LUT | 1.149 | 1.118 | 1.414 | 2.18 | 3.491 | 4.94 | 6.274 |

free | all | eta [1e-4] 1 sigma (all muons)

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 30.66 | 24.92 | 21.86 | 21.46 | 21.15 | 21.01 | 21.29 |
| official KF + LUT | 30.73 | 25.14 | 21.94 | 21.59 | 21.31 | 21.46 | 21.34 |
| K0 default info | 29.84 | 23.29 | 19.51 | 18.91 | 18.63 | 18.15 | 18.49 |
| K1 +Lorentz | 29.91 | 23.24 | 19.21 | 18.27 | 18.2 | 17.75 | 17.99 |
| K2 +bend | 31.01 | 22.58 | 18.06 | 16.96 | 16.58 | 16.39 | 16.57 |
| K3b +process noise, RTS smoother | 29.3 | 21.91 | 17.95 | 16.96 | 16.57 | 16.41 | 16.56 |
| K4 +material before first stub (RTS) | 29.3 | 21.91 | 17.95 | 16.96 | 16.57 | 16.41 | 16.56 |
| K4 +material before first stub (RTS) + LUT | 29.15 | 22.24 | 18.11 | 17.14 | 16.63 | 16.45 | 16.69 |
| P2 pre-kink 0.08 at 8cm + LUT | 29.3 | 22.28 | 18.12 | 17.13 | 16.62 | 16.44 | 16.7 |

free | endcap | d0 [um] 1 sigma (all muons)

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 671.9 | 390 | 246.7 | 202.8 | 206.7 | 200.8 | 198 |
| official KF + LUT | 526.4 | 346.2 | 232.1 | 205 | 224.7 | 158.6 | 162.8 |
| K0 default info | 747.2 | 390.1 | 219.2 | 177.1 | 165.6 | 168.7 | 167.8 |
| K1 +Lorentz | 733.9 | 381.3 | 218.6 | 175.2 | 160.7 | 159 | 162 |
| K2 +bend | 803.9 | 389 | 200.5 | 138.2 | 132.3 | 127.8 | 124.4 |
| K3b +process noise, RTS smoother | 747.3 | 380 | 195.7 | 138.8 | 132.5 | 127.9 | 124.1 |
| K4 +material before first stub (RTS) | 746.3 | 380 | 195.7 | 138.8 | 132.5 | 127.9 | 124.1 |
| K4 +material before first stub (RTS) + LUT | 562.1 | 292.5 | 171 | 133.5 | 141.2 | 122 | 112 |
| P2 pre-kink 0.08 at 8cm + LUT | 560.3 | 293.7 | 171 | 133.2 | 141.4 | 122 | 112.1 |

free | endcap | z0 [mm] 1 sigma (all muons)

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 3.559 | 3.17 | 3.109 | 2.992 | 2.982 | 2.995 | 3.102 |
| official KF + LUT | 3.613 | 3.208 | 3.132 | 2.992 | 3.051 | 3.118 | 3.112 |
| K0 default info | 3.46 | 2.94 | 2.694 | 2.543 | 2.511 | 2.529 | 2.634 |
| K1 +Lorentz | 3.467 | 2.947 | 2.689 | 2.562 | 2.507 | 2.506 | 2.582 |
| K2 +bend | 3.645 | 2.767 | 2.43 | 2.366 | 2.257 | 2.257 | 2.328 |
| K3b +process noise, RTS smoother | 3.388 | 2.79 | 2.419 | 2.335 | 2.26 | 2.258 | 2.325 |
| K4 +material before first stub (RTS) | 3.388 | 2.79 | 2.419 | 2.335 | 2.26 | 2.258 | 2.325 |
| K4 +material before first stub (RTS) + LUT | 3.459 | 2.795 | 2.432 | 2.347 | 2.218 | 2.224 | 2.346 |
| P2 pre-kink 0.08 at 8cm + LUT | 3.456 | 2.798 | 2.431 | 2.357 | 2.219 | 2.224 | 2.349 |

free | endcap | phi [mrad] 1 sigma (all muons)

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 4.394 | 2.355 | 1.272 | 0.9365 | 0.9144 | 0.8984 | 0.8786 |
| official KF + LUT | 3.414 | 1.993 | 1.147 | 0.9333 | 1.039 | 0.6861 | 0.729 |
| K0 default info | 4.714 | 2.364 | 1.167 | 0.8361 | 0.7492 | 0.7352 | 0.7384 |
| K1 +Lorentz | 4.746 | 2.365 | 1.156 | 0.8308 | 0.7418 | 0.7195 | 0.7119 |
| K2 +bend | 4.918 | 2.444 | 1.096 | 0.6729 | 0.597 | 0.5623 | 0.5507 |
| K3b +process noise, RTS smoother | 4.896 | 2.401 | 1.088 | 0.6732 | 0.5953 | 0.5646 | 0.5503 |
| K4 +material before first stub (RTS) | 4.904 | 2.404 | 1.088 | 0.6732 | 0.5953 | 0.5646 | 0.5503 |
| K4 +material before first stub (RTS) + LUT | 3.523 | 1.813 | 0.8786 | 0.6158 | 0.6509 | 0.5378 | 0.4868 |
| P2 pre-kink 0.08 at 8cm + LUT | 3.538 | 1.803 | 0.8787 | 0.6155 | 0.6507 | 0.5356 | 0.487 |

free | endcap | pt [%] 1 sigma (all muons)

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 2.193 | 2.591 | 4 | 7.719 | 15.13 | 21.54 | 29.95 |
| official KF + LUT | 1.954 | 2.407 | 3.845 | 7.789 | 17.04 | 15.86 | 19.84 |
| K0 default info | 2.223 | 2.401 | 3.466 | 6.857 | 11.89 | 17.39 | 24.13 |
| K1 +Lorentz | 2.258 | 2.345 | 3.485 | 6.673 | 11.45 | 16.96 | 23.86 |
| K2 +bend | 2.187 | 2.21 | 2.992 | 5.21 | 9.333 | 12.95 | 18.29 |
| K3b +process noise, RTS smoother | 2.027 | 2.124 | 2.964 | 5.168 | 9.329 | 12.91 | 18.31 |
| K4 +material before first stub (RTS) | 2.027 | 2.124 | 2.964 | 5.168 | 9.329 | 12.91 | 18.31 |
| K4 +material before first stub (RTS) + LUT | 1.883 | 1.996 | 2.77 | 4.992 | 9.954 | 11.82 | 14.06 |
| P2 pre-kink 0.08 at 8cm + LUT | 1.91 | 1.994 | 2.768 | 4.99 | 9.935 | 11.82 | 14.07 |

free | endcap | eta [1e-4] 1 sigma (all muons)

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 34.2 | 24.25 | 19.82 | 19.22 | 18.38 | 18.82 | 19.4 |
| official KF + LUT | 33.22 | 25.03 | 19.87 | 19.49 | 18.37 | 19.34 | 19.62 |
| K0 default info | 33.68 | 22.8 | 17.86 | 16.25 | 16.1 | 15.92 | 16.5 |
| K1 +Lorentz | 33.66 | 22.68 | 17.83 | 16.23 | 15.77 | 15.7 | 16.46 |
| K2 +bend | 35.21 | 22.19 | 16.36 | 14.94 | 14.14 | 14.08 | 14.69 |
| K3b +process noise, RTS smoother | 32.82 | 21.48 | 16.3 | 14.73 | 14.15 | 14.07 | 14.69 |
| K4 +material before first stub (RTS) | 32.83 | 21.48 | 16.3 | 14.73 | 14.15 | 14.07 | 14.69 |
| K4 +material before first stub (RTS) + LUT | 33.24 | 22.08 | 16.34 | 14.96 | 14.15 | 14.07 | 14.59 |
| P2 pre-kink 0.08 at 8cm + LUT | 33.1 | 22.24 | 16.34 | 14.93 | 14.15 | 14.03 | 14.6 |

#### ratio of 1 sigma, ours / kf-holistic final, over all cells (all muons)

| mode | row | vs | min | median | max | mean abs deviation from 1 |
|---|---|---|---|---|---|---|
| beam | K4 +material before first stub (RTS) + LUT | P2 pre-kink 0.08 at 8cm + LUT | 0.984 | 1.000 | 1.016 | 0.0030 |
| beam | K4 +material before first stub (RTS) | P2 pre-kink 0.08 at 8cm | 0.989 | 1.000 | 1.008 | 0.0023 |
| beam | K3b +process noise, RTS smoother | P2 pre-kink 0.08 at 8cm | 0.974 | 1.000 | 1.225 | 0.0152 |
| free | K4 +material before first stub (RTS) + LUT | P2 pre-kink 0.08 at 8cm + LUT | 0.986 | 1.000 | 1.023 | 0.0020 |
| free | K4 +material before first stub (RTS) | P2 pre-kink 0.08 at 8cm | 0.987 | 1.000 | 1.009 | 0.0017 |
| free | K3b +process noise, RTS smoother | P2 pre-kink 0.08 at 8cm | 0.985 | 1.000 | 1.011 | 0.0016 |

#### other ideas (with LUT unless stated): W/T/L vs K4 + LUT (rows with LUT) and vs kf-holistic final + LUT; tuned on even, scored on odd = compare the odd and even columns


beam

| variant | vs K4 + LUT: all | odd | even | vs kf-holistic final + LUT: all | odd | even | vs official KF + LUT: all | odd | even |
|---|---|---|---|---|---|---|---|---|---|
| scale 0.5 | - | - | - | 0/104/8 | 0/108/4 | 0/110/2 | 104/8/0 | 96/16/0 | 98/14/0 |
| scale 2 | - | - | - | 0/109/3 | 0/112/0 | 0/112/0 | 106/6/0 | 102/10/0 | 99/13/0 |
| Q with the fixed seed pT instead of the state pT | - | - | - | 0/112/0 | 0/112/0 | 0/112/0 | 107/5/0 | 101/11/0 | 100/12/0 |
| no bend | - | - | - | 0/31/81 | 0/37/75 | 0/40/72 | 107/5/0 | 100/12/0 | 99/13/0 |
| K3b + official uncorrelated phi term kept | - | - | - | 0/100/12 | 0/104/8 | 0/104/8 | 103/8/1 | 97/15/0 | 95/16/1 |
| seed prior variance x0.01 | - | - | - | 0/99/13 | 0/106/6 | 0/108/4 | 101/10/1 | 97/15/0 | 96/16/0 |
| seed prior variance x100 | - | - | - | 0/76/36 | 0/90/22 | 0/87/25 | 103/9/0 | 100/12/0 | 100/12/0 |
| seed prior variance x1e4 | - | - | - | 0/64/48 | 0/80/32 | 0/79/33 | 98/14/0 | 94/18/0 | 97/15/0 |
| K4 linearised at the official KF output (instead of our W fit) | 0/112/0 | 0/112/0 | 0/112/0 | 0/112/0 | 0/112/0 | 0/112/0 | 106/6/0 | 101/11/0 | 100/12/0 |
| S0 + one re-linearisation | 0/112/0 | 0/112/0 | 0/112/0 | 0/112/0 | 0/112/0 | 0/112/0 | 106/6/0 | 101/11/0 | 100/12/0 |
| K0 linearised at the official KF output | 0/9/103 | 0/16/96 | 0/15/97 | 0/9/103 | 0/15/97 | 0/16/96 | 79/33/0 | 72/40/0 | 74/38/0 |

free

| variant | vs K4 + LUT: all | odd | even | vs kf-holistic final + LUT: all | odd | even | vs official KF + LUT: all | odd | even |
|---|---|---|---|---|---|---|---|---|---|
| scale 0.5 | - | - | - | 0/140/0 | 0/140/0 | 0/140/0 | 128/12/0 | 121/19/0 | 121/19/0 |
| scale 2 | - | - | - | 0/137/3 | 1/138/1 | 0/138/2 | 129/11/0 | 124/16/0 | 121/19/0 |
| Q with the fixed seed pT instead of the state pT | - | - | - | 0/140/0 | 0/140/0 | 0/140/0 | 129/11/0 | 123/17/0 | 122/18/0 |
| no bend | - | - | - | 0/34/106 | 0/41/99 | 0/46/94 | 129/10/1 | 118/21/1 | 118/22/0 |
| K3b + official uncorrelated phi term kept | - | - | - | 0/131/9 | 0/137/3 | 0/137/3 | 127/13/0 | 123/17/0 | 119/21/0 |
| seed prior variance x0.01 | - | - | - | 0/137/3 | 0/139/1 | 0/140/0 | 125/15/0 | 119/21/0 | 119/21/0 |
| seed prior variance x100 | - | - | - | 0/103/37 | 0/119/21 | 0/123/17 | 129/11/0 | 123/17/0 | 120/20/0 |
| seed prior variance x1e4 | - | - | - | 0/46/94 | 0/64/76 | 0/63/77 | 128/12/0 | 121/19/0 | 117/23/0 |
| K4 linearised at the official KF output (instead of our W fit) | 0/140/0 | 0/140/0 | 0/140/0 | 0/140/0 | 0/140/0 | 0/140/0 | 130/10/0 | 124/16/0 | 123/17/0 |
| S0 + one re-linearisation | 0/140/0 | 0/140/0 | 0/140/0 | 0/140/0 | 0/140/0 | 0/140/0 | 129/11/0 | 123/17/0 | 121/19/0 |
| K0 linearised at the official KF output | 0/14/126 | 0/25/115 | 0/27/113 | 0/15/125 | 0/25/115 | 0/27/113 | 94/46/0 | 77/63/0 | 89/50/1 |

#### port of the official KF vs official output, W/T/L

| mode | row | all | odd | even |
|---|---|---|---|---|
| beam | P0 port float vs official KF | 16/96/0 | 7/105/0 | 6/106/0 |
| beam | P0 port quantised vs official KF | 7/105/0 | 7/104/1 | 4/108/0 |
| beam | P1 port quantised vs official KF | 5/105/2 | 6/104/2 | 5/107/0 |
| beam | P4 port float vs official KF | 78/33/1 | 71/41/0 | 71/41/0 |
| beam | P4 port quantised vs official KF | 75/36/1 | 70/42/0 | 70/42/0 |
| beam | P4 port float vs K0 default info | 0/108/4 | 0/110/2 | 0/110/2 |
| beam | P4 port quantised vs K0 default info | 0/94/18 | 0/100/12 | 0/103/9 |
| free | P0 port float vs official KF | 19/116/5 | 7/129/4 | 8/128/4 |
| free | P0 port quantised vs official KF | 9/127/4 | 3/131/6 | 5/130/5 |
| free | P1 port quantised vs official KF | 13/122/5 | 7/129/4 | 7/131/2 |
| free | P4 port float vs official KF | 98/39/3 | 88/50/2 | 86/53/1 |
| free | P4 port quantised vs official KF | 92/45/3 | 84/54/2 | 85/53/2 |
| free | P4 port float vs K0 default info | 1/137/2 | 2/138/0 | 1/138/1 |
| free | P4 port quantised vs K0 default info | 0/128/12 | 0/135/5 | 0/137/3 |