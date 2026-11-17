
### mode beam, |eta| all, sel all: muons per bin 2-5: 2171, 5-10: 3548, 10-30: 14014, 30-65: 4170, 65-100: 4148, 100-135: 3910, >=135: 7525


z0 [mm] 1 sigma

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 1.927 | 1.814 | 1.736 | 1.754 | 1.718 | 1.681 | 1.731 |
| official KF + LUT | 1.911 | 1.839 | 1.758 | 1.767 | 1.694 | 1.674 | 1.718 |
| P0 port float | 1.944 | 1.803 | 1.724 | 1.751 | 1.679 | 1.67 | 1.712 |
| P0 port quantised | 1.934 | 1.815 | 1.732 | 1.749 | 1.715 | 1.682 | 1.728 |
| P1 port float | 1.942 | 1.803 | 1.725 | 1.754 | 1.679 | 1.67 | 1.713 |
| P1 port quantised | 1.934 | 1.816 | 1.733 | 1.753 | 1.717 | 1.681 | 1.732 |
| P4 port float | 1.875 | 1.625 | 1.404 | 1.346 | 1.305 | 1.308 | 1.298 |
| P4 port quantised | 1.9 | 1.621 | 1.422 | 1.361 | 1.318 | 1.312 | 1.318 |
| K0 default info | 1.881 | 1.611 | 1.396 | 1.342 | 1.292 | 1.305 | 1.293 |
| K1 +Lorentz | 1.857 | 1.595 | 1.356 | 1.29 | 1.219 | 1.255 | 1.242 |
| K2 +bend | 2.67 | 1.803 | 1.281 | 1.149 | 1.084 | 1.093 | 1.1 |
| K3a +process noise, filter only | 1.799 | 1.478 | 1.241 | 1.157 | 1.086 | 1.093 | 1.102 |
| K3b +process noise, RTS smoother | 1.749 | 1.476 | 1.237 | 1.157 | 1.086 | 1.093 | 1.102 |
| K3c +process noise, outside-in refit | 1.743 | 1.474 | 1.24 | 1.159 | 1.086 | 1.092 | 1.101 |
| K4 +material before first stub (RTS) | 1.743 | 1.467 | 1.238 | 1.156 | 1.086 | 1.092 | 1.102 |
| K4c material before first stub (outside-in) | 1.736 | 1.47 | 1.24 | 1.157 | 1.085 | 1.092 | 1.101 |
| X1 K4 scattering scale 0.5 | 1.762 | 1.492 | 1.245 | 1.158 | 1.086 | 1.092 | 1.1 |
| X2 K4 scattering scale 2 | 1.736 | 1.476 | 1.247 | 1.157 | 1.086 | 1.093 | 1.103 |
| X3 K4 with fixed seed pT in Q | 1.74 | 1.47 | 1.239 | 1.157 | 1.085 | 1.092 | 1.101 |
| X4 K4 seed prior 100x wider (variance) | 1.732 | 1.463 | 1.262 | 1.219 | 1.169 | 1.196 | 1.184 |
| X5 K4 no bend | 1.741 | 1.526 | 1.325 | 1.294 | 1.22 | 1.256 | 1.242 |
| X6 K3b no material before first stub, official unc. term kept | 1.75 | 1.492 | 1.249 | 1.154 | 1.085 | 1.093 | 1.102 |
| X4b K4 seed prior variance x100 | 1.734 | 1.456 | 1.243 | 1.162 | 1.094 | 1.116 | 1.116 |
| X4c K4 seed prior variance x0.01 | 1.876 | 1.48 | 1.239 | 1.158 | 1.085 | 1.091 | 1.101 |
| X4d K4 seed prior variance x1e4 | 1.728 | 1.462 | 1.247 | 1.168 | 1.098 | 1.131 | 1.122 |
| Z0 official-style stub covariance (phi,z diagonal) everywhere | 1.931 | 1.809 | 1.726 | 1.751 | 1.679 | 1.673 | 1.713 |
| Z1 official-style covariance for tilted barrel modules only | 1.91 | 1.738 | 1.61 | 1.608 | 1.518 | 1.544 | 1.542 |
| Z2 official-style covariance for disk modules only | 2.085 | 1.95 | 1.802 | 1.822 | 1.795 | 1.784 | 1.784 |
| S0 K4 linearised at the official KF output | 1.733 | 1.469 | 1.238 | 1.156 | 1.087 | 1.093 | 1.102 |
| S1 K0 default info linearised at the official KF output | 1.88 | 1.614 | 1.397 | 1.341 | 1.292 | 1.304 | 1.293 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result | 1.732 | 1.466 | 1.238 | 1.156 | 1.086 | 1.092 | 1.102 |
| P2 pre-kink 0.08 at 8cm | 1.729 | 1.469 | 1.239 | 1.158 | 1.087 | 1.092 | 1.102 |
| K0 default info + LUT | 1.889 | 1.65 | 1.413 | 1.353 | 1.301 | 1.31 | 1.307 |
| K1 +Lorentz + LUT | 1.86 | 1.63 | 1.367 | 1.308 | 1.238 | 1.251 | 1.252 |
| K2 +bend + LUT | 2.669 | 1.801 | 1.292 | 1.159 | 1.092 | 1.091 | 1.107 |
| K3a +process noise, filter only + LUT | 1.833 | 1.49 | 1.256 | 1.165 | 1.096 | 1.093 | 1.107 |
| K3b +process noise, RTS smoother + LUT | 1.75 | 1.481 | 1.254 | 1.165 | 1.096 | 1.093 | 1.107 |
| K3c +process noise, outside-in refit + LUT | 1.753 | 1.486 | 1.253 | 1.163 | 1.095 | 1.091 | 1.108 |
| K4 +material before first stub (RTS) + LUT | 1.756 | 1.477 | 1.251 | 1.164 | 1.095 | 1.091 | 1.107 |
| K4c material before first stub (outside-in) + LUT | 1.759 | 1.478 | 1.25 | 1.165 | 1.096 | 1.091 | 1.108 |
| X1 K4 scattering scale 0.5 + LUT | 1.768 | 1.496 | 1.257 | 1.162 | 1.093 | 1.092 | 1.109 |
| X2 K4 scattering scale 2 + LUT | 1.724 | 1.491 | 1.258 | 1.163 | 1.1 | 1.093 | 1.108 |
| X3 K4 with fixed seed pT in Q + LUT | 1.758 | 1.476 | 1.25 | 1.165 | 1.096 | 1.091 | 1.108 |
| X4 K4 seed prior 100x wider (variance) + LUT | 1.733 | 1.475 | 1.273 | 1.226 | 1.171 | 1.207 | 1.2 |
| X5 K4 no bend + LUT | 1.755 | 1.549 | 1.344 | 1.306 | 1.241 | 1.247 | 1.253 |
| X6 K3b no material before first stub, official unc. term kept + LUT | 1.738 | 1.509 | 1.26 | 1.165 | 1.098 | 1.093 | 1.107 |
| X4b K4 seed prior variance x100 + LUT | 1.745 | 1.469 | 1.254 | 1.174 | 1.113 | 1.121 | 1.126 |
| X4c K4 seed prior variance x0.01 + LUT | 1.887 | 1.488 | 1.251 | 1.164 | 1.095 | 1.092 | 1.108 |
| X4d K4 seed prior variance x1e4 + LUT | 1.738 | 1.463 | 1.262 | 1.179 | 1.113 | 1.134 | 1.125 |
| S0 K4 linearised at the official KF output + LUT | 1.742 | 1.471 | 1.25 | 1.164 | 1.098 | 1.091 | 1.108 |
| S1 K0 default info linearised at the official KF output + LUT | 1.877 | 1.654 | 1.413 | 1.353 | 1.301 | 1.311 | 1.309 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result + LUT | 1.745 | 1.474 | 1.252 | 1.164 | 1.095 | 1.091 | 1.107 |
| P2 pre-kink 0.08 at 8cm + LUT | 1.75 | 1.48 | 1.252 | 1.166 | 1.096 | 1.091 | 1.108 |

phi [mrad] 1 sigma

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 1.223 | 0.5666 | 0.2713 | 0.1608 | 0.138 | 0.1305 | 0.1246 |
| official KF + LUT | 1.146 | 0.5498 | 0.2601 | 0.1578 | 0.1374 | 0.1329 | 0.1219 |
| P0 port float | 1.224 | 0.5681 | 0.2705 | 0.1608 | 0.1365 | 0.129 | 0.1221 |
| P0 port quantised | 1.224 | 0.5681 | 0.2705 | 0.1608 | 0.1365 | 0.129 | 0.1221 |
| P1 port float | 1.222 | 0.5688 | 0.2705 | 0.1607 | 0.1366 | 0.129 | 0.1221 |
| P1 port quantised | 1.222 | 0.5688 | 0.2705 | 0.1607 | 0.1366 | 0.129 | 0.1221 |
| P4 port float | 1.241 | 0.5692 | 0.2645 | 0.1493 | 0.123 | 0.1159 | 0.1107 |
| P4 port quantised | 1.241 | 0.5692 | 0.2645 | 0.1493 | 0.123 | 0.1159 | 0.1107 |
| K0 default info | 1.236 | 0.5696 | 0.2646 | 0.15 | 0.1234 | 0.1157 | 0.1113 |
| K1 +Lorentz | 1.24 | 0.5638 | 0.2541 | 0.1326 | 0.09653 | 0.08797 | 0.08163 |
| K2 +bend | 1.404 | 0.6159 | 0.2553 | 0.1234 | 0.08719 | 0.07516 | 0.06644 |
| K3a +process noise, filter only | 2.101 | 0.8718 | 0.302 | 0.13 | 0.08752 | 0.07516 | 0.06636 |
| K3b +process noise, RTS smoother | 1.295 | 0.5765 | 0.2493 | 0.1232 | 0.08736 | 0.07507 | 0.06627 |
| K3c +process noise, outside-in refit | 1.296 | 0.5768 | 0.2495 | 0.1237 | 0.08717 | 0.07491 | 0.06643 |
| K4 +material before first stub (RTS) | 1.117 | 0.5165 | 0.2338 | 0.1219 | 0.08643 | 0.07498 | 0.06641 |
| K4c material before first stub (outside-in) | 1.113 | 0.5158 | 0.2342 | 0.1221 | 0.08648 | 0.07497 | 0.06641 |
| X1 K4 scattering scale 0.5 | 1.13 | 0.5239 | 0.2412 | 0.123 | 0.08687 | 0.07494 | 0.06632 |
| X2 K4 scattering scale 2 | 1.101 | 0.5138 | 0.2321 | 0.1217 | 0.08567 | 0.07517 | 0.0665 |
| X3 K4 with fixed seed pT in Q | 1.114 | 0.5162 | 0.2341 | 0.122 | 0.08648 | 0.07497 | 0.06641 |
| X4 K4 seed prior 100x wider (variance) | 1.178 | 0.6378 | 0.3496 | 0.2025 | 0.154 | 0.1427 | 0.1347 |
| X5 K4 no bend | 1.111 | 0.5263 | 0.2465 | 0.1315 | 0.09642 | 0.08807 | 0.08155 |
| X6 K3b no material before first stub, official unc. term kept | 1.297 | 0.5792 | 0.2472 | 0.1235 | 0.08712 | 0.0751 | 0.06631 |
| X4b K4 seed prior variance x100 | 1.122 | 0.5208 | 0.2359 | 0.1228 | 0.08825 | 0.07623 | 0.06863 |
| X4c K4 seed prior variance x0.01 | 1.214 | 0.5262 | 0.2349 | 0.1219 | 0.08654 | 0.07495 | 0.06641 |
| X4d K4 seed prior variance x1e4 | 1.131 | 0.5284 | 0.2389 | 0.1252 | 0.08931 | 0.07737 | 0.06958 |
| Z0 official-style stub covariance (phi,z diagonal) everywhere | 1.481 | 0.7148 | 0.3702 | 0.2666 | 0.2247 | 0.2272 | 0.2277 |
| Z1 official-style covariance for tilted barrel modules only | 1.217 | 0.5671 | 0.2647 | 0.1585 | 0.1325 | 0.1247 | 0.1181 |
| Z2 official-style covariance for disk modules only | 1.523 | 0.7396 | 0.3834 | 0.2809 | 0.2345 | 0.2373 | 0.24 |
| S0 K4 linearised at the official KF output | 1.117 | 0.5166 | 0.2339 | 0.1219 | 0.0864 | 0.07498 | 0.06641 |
| S1 K0 default info linearised at the official KF output | 1.237 | 0.5688 | 0.2647 | 0.15 | 0.1234 | 0.1158 | 0.1113 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result | 1.12 | 0.5159 | 0.2338 | 0.1219 | 0.08643 | 0.07498 | 0.06641 |
| P2 pre-kink 0.08 at 8cm | 1.11 | 0.5161 | 0.2346 | 0.1224 | 0.08644 | 0.07506 | 0.06643 |
| K0 default info + LUT | 1.161 | 0.5528 | 0.2536 | 0.146 | 0.1224 | 0.1168 | 0.1096 |
| K1 +Lorentz + LUT | 1.162 | 0.5405 | 0.2431 | 0.1288 | 0.09636 | 0.08766 | 0.08092 |
| K2 +bend + LUT | 1.266 | 0.5809 | 0.2389 | 0.1191 | 0.08383 | 0.07419 | 0.06672 |
| K3a +process noise, filter only + LUT | 1.788 | 0.776 | 0.2712 | 0.1234 | 0.08461 | 0.07436 | 0.06681 |
| K3b +process noise, RTS smoother + LUT | 1.177 | 0.5375 | 0.2307 | 0.1179 | 0.08364 | 0.07435 | 0.06657 |
| K3c +process noise, outside-in refit + LUT | 1.175 | 0.5384 | 0.2306 | 0.1178 | 0.08363 | 0.0742 | 0.06663 |
| K4 +material before first stub (RTS) + LUT | 1.038 | 0.4967 | 0.223 | 0.1166 | 0.08411 | 0.07423 | 0.06659 |
| K4c material before first stub (outside-in) + LUT | 1.031 | 0.4954 | 0.2225 | 0.1165 | 0.08374 | 0.07429 | 0.06669 |
| X1 K4 scattering scale 0.5 + LUT | 1.045 | 0.5095 | 0.2274 | 0.1175 | 0.08358 | 0.07424 | 0.06654 |
| X2 K4 scattering scale 2 + LUT | 1.024 | 0.4923 | 0.2222 | 0.1165 | 0.08387 | 0.07408 | 0.0668 |
| X3 K4 with fixed seed pT in Q + LUT | 1.037 | 0.4959 | 0.2226 | 0.1164 | 0.08376 | 0.07432 | 0.06669 |
| X4 K4 seed prior 100x wider (variance) + LUT | 1.083 | 0.5908 | 0.3146 | 0.1869 | 0.1529 | 0.1407 | 0.13 |
| X5 K4 no bend + LUT | 1.052 | 0.5048 | 0.2351 | 0.1288 | 0.09576 | 0.08746 | 0.08096 |
| X6 K3b no material before first stub, official unc. term kept + LUT | 1.173 | 0.5367 | 0.2298 | 0.1178 | 0.08379 | 0.07418 | 0.06656 |
| X4b K4 seed prior variance x100 + LUT | 1.051 | 0.507 | 0.2242 | 0.1177 | 0.08464 | 0.07637 | 0.06834 |
| X4c K4 seed prior variance x0.01 + LUT | 1.135 | 0.5075 | 0.2238 | 0.1163 | 0.08379 | 0.07438 | 0.06669 |
| X4d K4 seed prior variance x1e4 + LUT | 1.06 | 0.5101 | 0.2259 | 0.119 | 0.08593 | 0.07711 | 0.06902 |
| S0 K4 linearised at the official KF output + LUT | 1.034 | 0.499 | 0.2228 | 0.1167 | 0.0842 | 0.07406 | 0.06677 |
| S1 K0 default info linearised at the official KF output + LUT | 1.161 | 0.5526 | 0.2536 | 0.1461 | 0.1224 | 0.1169 | 0.1095 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result + LUT | 1.035 | 0.4978 | 0.223 | 0.1166 | 0.08411 | 0.07423 | 0.06659 |
| P2 pre-kink 0.08 at 8cm + LUT | 1.034 | 0.4977 | 0.2226 | 0.1163 | 0.08381 | 0.07424 | 0.06663 |

pt [%] 1 sigma

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 1.412 | 1.4 | 1.527 | 1.987 | 2.785 | 3.68 | 4.933 |
| official KF + LUT | 1.219 | 1.162 | 1.265 | 1.749 | 2.613 | 3.635 | 4.756 |
| P0 port float | 1.416 | 1.402 | 1.524 | 1.962 | 2.718 | 3.636 | 4.856 |
| P0 port quantised | 1.417 | 1.396 | 1.528 | 1.98 | 2.738 | 3.629 | 4.872 |
| P1 port float | 1.415 | 1.402 | 1.526 | 1.96 | 2.719 | 3.638 | 4.858 |
| P1 port quantised | 1.417 | 1.395 | 1.527 | 1.978 | 2.739 | 3.628 | 4.857 |
| P4 port float | 1.429 | 1.403 | 1.502 | 1.824 | 2.509 | 3.26 | 4.405 |
| P4 port quantised | 1.428 | 1.404 | 1.504 | 1.835 | 2.553 | 3.297 | 4.453 |
| K0 default info | 1.428 | 1.403 | 1.512 | 1.827 | 2.516 | 3.258 | 4.384 |
| K1 +Lorentz | 1.429 | 1.391 | 1.474 | 1.686 | 2.065 | 2.578 | 3.235 |
| K2 +bend | 1.514 | 1.414 | 1.462 | 1.56 | 1.835 | 2.268 | 2.653 |
| K3a +process noise, filter only | 1.787 | 1.633 | 1.517 | 1.56 | 1.842 | 2.26 | 2.666 |
| K3b +process noise, RTS smoother | 1.787 | 1.633 | 1.517 | 1.56 | 1.842 | 2.26 | 2.666 |
| K3c +process noise, outside-in refit | 1.773 | 1.636 | 1.517 | 1.576 | 1.847 | 2.258 | 2.661 |
| K4 +material before first stub (RTS) | 1.831 | 1.67 | 1.529 | 1.571 | 1.848 | 2.254 | 2.665 |
| K4c material before first stub (outside-in) | 1.811 | 1.678 | 1.529 | 1.581 | 1.846 | 2.262 | 2.663 |
| X1 K4 scattering scale 0.5 | 1.789 | 1.612 | 1.497 | 1.559 | 1.839 | 2.257 | 2.66 |
| X2 K4 scattering scale 2 | 1.86 | 1.73 | 1.589 | 1.6 | 1.85 | 2.257 | 2.671 |
| X3 K4 with fixed seed pT in Q | 1.831 | 1.687 | 1.531 | 1.581 | 1.846 | 2.262 | 2.663 |
| X4 K4 seed prior 100x wider (variance) | 1.834 | 1.715 | 1.716 | 2.039 | 2.651 | 3.4 | 4.356 |
| X5 K4 no bend | 1.805 | 1.602 | 1.525 | 1.682 | 2.065 | 2.571 | 3.229 |
| X6 K3b no material before first stub, official unc. term kept | 1.765 | 1.614 | 1.51 | 1.571 | 1.851 | 2.253 | 2.665 |
| X4b K4 seed prior variance x100 | 1.819 | 1.648 | 1.586 | 1.75 | 2.099 | 2.547 | 2.975 |
| X4c K4 seed prior variance x0.01 | 1.633 | 1.603 | 1.524 | 1.578 | 1.844 | 2.255 | 2.663 |
| X4d K4 seed prior variance x1e4 | 1.813 | 1.665 | 1.631 | 1.827 | 2.19 | 2.684 | 3.16 |
| Z0 official-style stub covariance (phi,z diagonal) everywhere | 1.905 | 1.962 | 2.301 | 3.759 | 5.627 | 7.681 | 11.37 |
| Z1 official-style covariance for tilted barrel modules only | 1.42 | 1.418 | 1.527 | 1.905 | 2.648 | 3.544 | 4.723 |
| Z2 official-style covariance for disk modules only | 1.935 | 2.012 | 2.349 | 3.889 | 5.797 | 8.021 | 11.94 |
| S0 K4 linearised at the official KF output | 1.83 | 1.674 | 1.53 | 1.571 | 1.848 | 2.257 | 2.663 |
| S1 K0 default info linearised at the official KF output | 1.427 | 1.404 | 1.511 | 1.827 | 2.515 | 3.26 | 4.386 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result | 1.835 | 1.67 | 1.529 | 1.57 | 1.848 | 2.254 | 2.665 |
| P2 pre-kink 0.08 at 8cm | 1.834 | 1.674 | 1.529 | 1.576 | 1.848 | 2.259 | 2.656 |
| K0 default info + LUT | 1.227 | 1.149 | 1.215 | 1.607 | 2.326 | 3.086 | 4.159 |
| K1 +Lorentz + LUT | 1.215 | 1.113 | 1.167 | 1.423 | 1.844 | 2.389 | 3.1 |
| K2 +bend + LUT | 1.173 | 1.065 | 1.104 | 1.299 | 1.597 | 1.967 | 2.507 |
| K3a +process noise, filter only + LUT | 1.043 | 1.006 | 1.066 | 1.279 | 1.583 | 1.96 | 2.507 |
| K3b +process noise, RTS smoother + LUT | 1.042 | 1.006 | 1.066 | 1.279 | 1.583 | 1.96 | 2.507 |
| K3c +process noise, outside-in refit + LUT | 1.041 | 1.007 | 1.064 | 1.275 | 1.582 | 1.97 | 2.504 |
| K4 +material before first stub (RTS) + LUT | 1.04 | 0.9984 | 1.068 | 1.28 | 1.586 | 1.971 | 2.505 |
| K4c material before first stub (outside-in) + LUT | 1.036 | 1.001 | 1.063 | 1.271 | 1.578 | 1.975 | 2.506 |
| X1 K4 scattering scale 0.5 + LUT | 1.041 | 1 | 1.069 | 1.277 | 1.58 | 1.961 | 2.508 |
| X2 K4 scattering scale 2 + LUT | 1.051 | 1.004 | 1.076 | 1.283 | 1.6 | 1.976 | 2.496 |
| X3 K4 with fixed seed pT in Q + LUT | 1.038 | 0.9951 | 1.064 | 1.271 | 1.577 | 1.975 | 2.506 |
| X4 K4 seed prior 100x wider (variance) + LUT | 1.059 | 1.016 | 1.14 | 1.578 | 2.264 | 3.089 | 3.961 |
| X5 K4 no bend + LUT | 1.058 | 1.007 | 1.101 | 1.384 | 1.84 | 2.386 | 3.098 |
| X6 K3b no material before first stub, official unc. term kept + LUT | 1.062 | 1.012 | 1.078 | 1.287 | 1.586 | 1.959 | 2.508 |
| X4b K4 seed prior variance x100 + LUT | 1.061 | 1.023 | 1.096 | 1.377 | 1.737 | 2.208 | 2.771 |
| X4c K4 seed prior variance x0.01 + LUT | 1.089 | 1.004 | 1.065 | 1.272 | 1.574 | 1.966 | 2.503 |
| X4d K4 seed prior variance x1e4 + LUT | 1.07 | 1.024 | 1.107 | 1.406 | 1.82 | 2.362 | 2.909 |
| S0 K4 linearised at the official KF output + LUT | 1.043 | 1 | 1.068 | 1.275 | 1.586 | 1.963 | 2.507 |
| S1 K0 default info linearised at the official KF output + LUT | 1.23 | 1.148 | 1.215 | 1.607 | 2.327 | 3.087 | 4.157 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result + LUT | 1.038 | 0.9982 | 1.068 | 1.28 | 1.586 | 1.971 | 2.505 |
| P2 pre-kink 0.08 at 8cm + LUT | 1.041 | 0.9926 | 1.065 | 1.263 | 1.582 | 1.967 | 2.501 |

eta [1e-4] 1 sigma

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 30.99 | 24.66 | 21.64 | 21.29 | 21.04 | 20.97 | 21.01 |
| official KF + LUT | 30.95 | 24.94 | 21.74 | 21.45 | 21.02 | 21.11 | 21.12 |
| P0 port float | 30.12 | 24.65 | 21.36 | 20.9 | 20.73 | 20.71 | 20.73 |
| P0 port quantised | 30.77 | 24.66 | 21.63 | 21.23 | 21.13 | 20.98 | 20.96 |
| P1 port float | 30.13 | 24.69 | 21.36 | 20.91 | 20.75 | 20.73 | 20.75 |
| P1 port quantised | 30.87 | 24.7 | 21.66 | 21.26 | 21.15 | 21.02 | 20.97 |
| P4 port float | 30.05 | 22.8 | 18.62 | 17.49 | 16.92 | 16.79 | 16.59 |
| P4 port quantised | 30.26 | 22.86 | 18.99 | 17.76 | 17.34 | 17 | 17.04 |
| K0 default info | 30.06 | 22.77 | 18.62 | 17.49 | 16.78 | 16.64 | 16.46 |
| K1 +Lorentz | 29.88 | 22.55 | 18.05 | 16.82 | 16.4 | 16.36 | 16.06 |
| K2 +bend | 35.89 | 24.37 | 17.16 | 14.98 | 14.68 | 14.62 | 14.54 |
| K3a +process noise, filter only | 29.74 | 21.63 | 16.79 | 15.04 | 14.75 | 14.64 | 14.55 |
| K3b +process noise, RTS smoother | 29.41 | 21.69 | 16.8 | 15.04 | 14.75 | 14.64 | 14.55 |
| K3c +process noise, outside-in refit | 29.33 | 21.59 | 16.83 | 15.01 | 14.72 | 14.62 | 14.55 |
| K4 +material before first stub (RTS) | 29.39 | 21.59 | 16.77 | 15.02 | 14.75 | 14.64 | 14.55 |
| K4c material before first stub (outside-in) | 29.42 | 21.59 | 16.8 | 14.99 | 14.72 | 14.62 | 14.55 |
| X1 K4 scattering scale 0.5 | 29.61 | 21.94 | 16.87 | 15.02 | 14.71 | 14.63 | 14.55 |
| X2 K4 scattering scale 2 | 29.7 | 21.35 | 16.73 | 15.04 | 14.77 | 14.65 | 14.55 |
| X3 K4 with fixed seed pT in Q | 29.37 | 21.59 | 16.8 | 14.99 | 14.72 | 14.62 | 14.55 |
| X4 K4 seed prior 100x wider (variance) | 29.32 | 21.64 | 16.95 | 15.6 | 15.24 | 15.16 | 15.26 |
| X5 K4 no bend | 29.43 | 21.76 | 17.81 | 16.79 | 16.34 | 16.35 | 16.06 |
| X6 K3b no material before first stub, official unc. term kept | 29.45 | 21.81 | 16.85 | 15.03 | 14.75 | 14.64 | 14.55 |
| X4b K4 seed prior variance x100 | 29.34 | 21.67 | 16.78 | 15.12 | 14.87 | 14.79 | 14.75 |
| X4c K4 seed prior variance x0.01 | 30.61 | 21.83 | 16.83 | 15.01 | 14.71 | 14.63 | 14.55 |
| X4d K4 seed prior variance x1e4 | 29.32 | 21.67 | 16.83 | 15.21 | 14.91 | 14.83 | 14.8 |
| Z0 official-style stub covariance (phi,z diagonal) everywhere | 30.35 | 24.68 | 21.36 | 20.91 | 20.73 | 20.73 | 20.73 |
| Z1 official-style covariance for tilted barrel modules only | 30.27 | 24.34 | 19.99 | 19.06 | 18.76 | 18.38 | 18.57 |
| Z2 official-style covariance for disk modules only | 31.95 | 25.55 | 22.47 | 22.41 | 22.09 | 21.89 | 21.9 |
| S0 K4 linearised at the official KF output | 29.4 | 21.58 | 16.78 | 15.01 | 14.75 | 14.63 | 14.55 |
| S1 K0 default info linearised at the official KF output | 30.01 | 22.78 | 18.64 | 17.5 | 16.78 | 16.64 | 16.46 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result | 29.45 | 21.62 | 16.78 | 15.02 | 14.75 | 14.64 | 14.55 |
| P2 pre-kink 0.08 at 8cm | 29.45 | 21.64 | 16.8 | 15.01 | 14.72 | 14.62 | 14.56 |
| K0 default info + LUT | 29.94 | 22.89 | 18.84 | 17.58 | 16.9 | 16.94 | 16.64 |
| K1 +Lorentz + LUT | 29.61 | 22.67 | 18.22 | 16.84 | 16.41 | 16.33 | 16.13 |
| K2 +bend + LUT | 35.8 | 24.22 | 17.27 | 14.99 | 14.89 | 14.74 | 14.66 |
| K3a +process noise, filter only + LUT | 29.79 | 21.9 | 16.82 | 15.01 | 14.88 | 14.69 | 14.7 |
| K3b +process noise, RTS smoother + LUT | 29.15 | 21.81 | 16.83 | 15.02 | 14.88 | 14.7 | 14.7 |
| K3c +process noise, outside-in refit + LUT | 29.18 | 21.91 | 16.82 | 15.02 | 14.88 | 14.72 | 14.68 |
| K4 +material before first stub (RTS) + LUT | 29.13 | 21.77 | 16.82 | 15.01 | 14.86 | 14.72 | 14.7 |
| K4c material before first stub (outside-in) + LUT | 29.18 | 21.72 | 16.82 | 15.01 | 14.88 | 14.72 | 14.68 |
| X1 K4 scattering scale 0.5 + LUT | 29.35 | 22.05 | 16.91 | 14.98 | 14.85 | 14.71 | 14.67 |
| X2 K4 scattering scale 2 + LUT | 29.58 | 21.68 | 16.86 | 15.04 | 14.94 | 14.74 | 14.72 |
| X3 K4 with fixed seed pT in Q + LUT | 29.16 | 21.72 | 16.82 | 15.01 | 14.88 | 14.72 | 14.68 |
| X4 K4 seed prior 100x wider (variance) + LUT | 29.07 | 21.82 | 17.06 | 15.75 | 15.54 | 15.46 | 15.39 |
| X5 K4 no bend + LUT | 29.29 | 21.99 | 17.85 | 16.81 | 16.42 | 16.34 | 16.13 |
| X6 K3b no material before first stub, official unc. term kept + LUT | 29.17 | 22.11 | 16.9 | 15.08 | 14.85 | 14.75 | 14.69 |
| X4b K4 seed prior variance x100 + LUT | 29.11 | 21.92 | 16.83 | 15.12 | 14.95 | 15.02 | 14.86 |
| X4c K4 seed prior variance x0.01 + LUT | 30.52 | 22.14 | 16.84 | 15.01 | 14.88 | 14.71 | 14.68 |
| X4d K4 seed prior variance x1e4 + LUT | 29.17 | 21.86 | 16.91 | 15.23 | 15.06 | 15.01 | 14.93 |
| S0 K4 linearised at the official KF output + LUT | 29.09 | 21.74 | 16.82 | 15.01 | 14.9 | 14.7 | 14.7 |
| S1 K0 default info linearised at the official KF output + LUT | 29.92 | 22.84 | 18.87 | 17.57 | 16.86 | 16.92 | 16.63 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result + LUT | 29.09 | 21.75 | 16.82 | 15.01 | 14.86 | 14.72 | 14.7 |
| P2 pre-kink 0.08 at 8cm + LUT | 29.23 | 21.69 | 16.82 | 15 | 14.87 | 14.72 | 14.69 |

### mode beam, |eta| barrel, sel all: muons per bin 2-5: 803, 5-10: 1331, 10-30: 5206, 30-65: 1521, 65-100: 1563, 100-135: 1458, >=135: 2788


z0 [mm] 1 sigma

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 1.039 | 1.034 | 1.005 | 1.018 | 1.045 | 1.028 | 0.9786 |
| official KF + LUT | 1.078 | 1.024 | 1.014 | 1.033 | 1.048 | 1.018 | 1.002 |
| P0 port float | 1.031 | 1.028 | 0.9954 | 1.011 | 1.009 | 0.9923 | 0.9796 |
| P0 port quantised | 1.051 | 1.035 | 1.005 | 1.019 | 1.045 | 1.025 | 0.9786 |
| P1 port float | 1.031 | 1.028 | 0.9954 | 1.011 | 1.009 | 0.9924 | 0.9798 |
| P1 port quantised | 1.046 | 1.035 | 1.005 | 1.019 | 1.045 | 1.025 | 0.9786 |
| P4 port float | 1.026 | 0.9859 | 0.9608 | 0.9497 | 0.9349 | 0.9668 | 0.9283 |
| P4 port quantised | 1.059 | 1.004 | 0.9728 | 0.975 | 0.9798 | 0.9783 | 0.9371 |
| K0 default info | 1.021 | 0.9861 | 0.96 | 0.9475 | 0.934 | 0.9668 | 0.9258 |
| K1 +Lorentz | 1.015 | 0.9881 | 0.9283 | 0.9186 | 0.915 | 0.9269 | 0.8761 |
| K2 +bend | 1.211 | 1.042 | 0.8977 | 0.8791 | 0.88 | 0.8718 | 0.8597 |
| K3a +process noise, filter only | 0.992 | 0.9618 | 0.8908 | 0.8801 | 0.8803 | 0.8725 | 0.86 |
| K3b +process noise, RTS smoother | 0.9967 | 0.9567 | 0.8909 | 0.8801 | 0.8803 | 0.8725 | 0.8601 |
| K3c +process noise, outside-in refit | 0.9984 | 0.9551 | 0.8903 | 0.8799 | 0.8805 | 0.8723 | 0.8599 |
| K4 +material before first stub (RTS) | 1.003 | 0.9541 | 0.8901 | 0.8812 | 0.8802 | 0.8726 | 0.86 |
| K4c material before first stub (outside-in) | 0.9992 | 0.9549 | 0.8905 | 0.8811 | 0.8804 | 0.8724 | 0.86 |
| X1 K4 scattering scale 0.5 | 1.031 | 0.9521 | 0.8934 | 0.8785 | 0.8803 | 0.8723 | 0.8601 |
| X2 K4 scattering scale 2 | 0.9894 | 0.9551 | 0.8934 | 0.8902 | 0.8807 | 0.8729 | 0.8599 |
| X3 K4 with fixed seed pT in Q | 0.9998 | 0.9545 | 0.8907 | 0.8812 | 0.8804 | 0.8724 | 0.86 |
| X4 K4 seed prior 100x wider (variance) | 1.005 | 0.957 | 0.9018 | 0.9104 | 0.9138 | 0.9137 | 0.8821 |
| X5 K4 no bend | 0.9934 | 0.9699 | 0.9267 | 0.9198 | 0.915 | 0.9271 | 0.8765 |
| X6 K3b no material before first stub, official unc. term kept | 1.007 | 0.9711 | 0.8945 | 0.8849 | 0.8804 | 0.8725 | 0.8597 |
| X4b K4 seed prior variance x100 | 1.001 | 0.9536 | 0.8901 | 0.8878 | 0.8788 | 0.8742 | 0.8591 |
| X4c K4 seed prior variance x0.01 | 1.014 | 0.9516 | 0.8905 | 0.8801 | 0.8804 | 0.8724 | 0.86 |
| X4d K4 seed prior variance x1e4 | 1.001 | 0.953 | 0.89 | 0.888 | 0.88 | 0.8743 | 0.8607 |
| Z0 official-style stub covariance (phi,z diagonal) everywhere | 1.028 | 1.028 | 0.9955 | 1.011 | 1.009 | 0.9923 | 0.9796 |
| Z1 official-style covariance for tilted barrel modules only | 1.028 | 1.028 | 0.9957 | 1.011 | 1.011 | 0.9925 | 0.9798 |
| Z2 official-style covariance for disk modules only | 1.021 | 0.9861 | 0.96 | 0.9475 | 0.934 | 0.9668 | 0.9258 |
| S0 K4 linearised at the official KF output | 0.9998 | 0.9564 | 0.8899 | 0.8809 | 0.8801 | 0.8725 | 0.8598 |
| S1 K0 default info linearised at the official KF output | 1.022 | 0.9859 | 0.96 | 0.9474 | 0.9336 | 0.9667 | 0.9259 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result | 1.001 | 0.9549 | 0.8898 | 0.8812 | 0.8802 | 0.8726 | 0.86 |
| P2 pre-kink 0.08 at 8cm | 0.997 | 0.9585 | 0.8909 | 0.881 | 0.8804 | 0.8724 | 0.8599 |
| K0 default info + LUT | 1.029 | 1.008 | 0.966 | 0.9547 | 0.9427 | 0.96 | 0.936 |
| K1 +Lorentz + LUT | 1.018 | 0.992 | 0.9252 | 0.9093 | 0.9173 | 0.9116 | 0.8964 |
| K2 +bend + LUT | 1.224 | 1.048 | 0.9087 | 0.8778 | 0.8781 | 0.8681 | 0.8762 |
| K3a +process noise, filter only + LUT | 1.015 | 0.9702 | 0.8989 | 0.8793 | 0.8785 | 0.8695 | 0.8743 |
| K3b +process noise, RTS smoother + LUT | 1.009 | 0.9686 | 0.8997 | 0.8795 | 0.8785 | 0.8695 | 0.8743 |
| K3c +process noise, outside-in refit + LUT | 1.008 | 0.9718 | 0.9008 | 0.8779 | 0.8815 | 0.8724 | 0.8748 |
| K4 +material before first stub (RTS) + LUT | 1.008 | 0.968 | 0.9011 | 0.8796 | 0.8794 | 0.8703 | 0.8744 |
| K4c material before first stub (outside-in) + LUT | 1.006 | 0.9682 | 0.9018 | 0.8788 | 0.8813 | 0.8726 | 0.8748 |
| X1 K4 scattering scale 0.5 + LUT | 1.029 | 0.9737 | 0.901 | 0.8796 | 0.8777 | 0.8715 | 0.8747 |
| X2 K4 scattering scale 2 + LUT | 1.006 | 0.9699 | 0.9034 | 0.8858 | 0.8858 | 0.8697 | 0.8763 |
| X3 K4 with fixed seed pT in Q + LUT | 1.006 | 0.9681 | 0.902 | 0.8787 | 0.8813 | 0.8726 | 0.8748 |
| X4 K4 seed prior 100x wider (variance) + LUT | 1.009 | 0.971 | 0.9166 | 0.9131 | 0.9241 | 0.9107 | 0.903 |
| X5 K4 no bend + LUT | 1.014 | 0.9783 | 0.9249 | 0.9054 | 0.9196 | 0.911 | 0.8949 |
| X6 K3b no material before first stub, official unc. term kept + LUT | 0.9965 | 0.976 | 0.9032 | 0.8816 | 0.8794 | 0.8692 | 0.8745 |
| X4b K4 seed prior variance x100 + LUT | 1.015 | 0.9672 | 0.9017 | 0.8797 | 0.8793 | 0.8703 | 0.8811 |
| X4c K4 seed prior variance x0.01 + LUT | 0.9976 | 0.971 | 0.9015 | 0.8774 | 0.8822 | 0.8727 | 0.8748 |
| X4d K4 seed prior variance x1e4 + LUT | 1.013 | 0.9681 | 0.9026 | 0.8778 | 0.8786 | 0.8722 | 0.8829 |
| S0 K4 linearised at the official KF output + LUT | 1.009 | 0.9698 | 0.9009 | 0.8791 | 0.8798 | 0.8701 | 0.8743 |
| S1 K0 default info linearised at the official KF output + LUT | 1.028 | 1.007 | 0.9653 | 0.9547 | 0.9426 | 0.958 | 0.936 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result + LUT | 1.01 | 0.971 | 0.9012 | 0.8796 | 0.8794 | 0.8703 | 0.8744 |
| P2 pre-kink 0.08 at 8cm + LUT | 1.008 | 0.9697 | 0.902 | 0.8792 | 0.8813 | 0.8725 | 0.8748 |

phi [mrad] 1 sigma

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 0.8516 | 0.421 | 0.2 | 0.1267 | 0.1123 | 0.1082 | 0.1046 |
| official KF + LUT | 0.8536 | 0.423 | 0.2032 | 0.1257 | 0.1127 | 0.1079 | 0.1037 |
| P0 port float | 0.8524 | 0.4198 | 0.2007 | 0.1262 | 0.1119 | 0.1078 | 0.1042 |
| P0 port quantised | 0.8524 | 0.4198 | 0.2007 | 0.1262 | 0.1119 | 0.1078 | 0.1042 |
| P1 port float | 0.849 | 0.4197 | 0.2008 | 0.1262 | 0.1119 | 0.1078 | 0.1042 |
| P1 port quantised | 0.849 | 0.4197 | 0.2008 | 0.1262 | 0.1119 | 0.1078 | 0.1042 |
| P4 port float | 0.856 | 0.4252 | 0.2027 | 0.126 | 0.1117 | 0.1071 | 0.1042 |
| P4 port quantised | 0.856 | 0.4252 | 0.2027 | 0.126 | 0.1117 | 0.1071 | 0.1042 |
| K0 default info | 0.8512 | 0.4253 | 0.2034 | 0.1259 | 0.1128 | 0.1069 | 0.1051 |
| K1 +Lorentz | 0.8463 | 0.4142 | 0.1801 | 0.09125 | 0.06677 | 0.05614 | 0.05327 |
| K2 +bend | 1.001 | 0.4546 | 0.181 | 0.08886 | 0.06242 | 0.05052 | 0.0462 |
| K3a +process noise, filter only | 1.391 | 0.5867 | 0.2146 | 0.08941 | 0.06228 | 0.05037 | 0.04575 |
| K3b +process noise, RTS smoother | 0.7874 | 0.3918 | 0.1717 | 0.086 | 0.0625 | 0.05049 | 0.04638 |
| K3c +process noise, outside-in refit | 0.7892 | 0.3926 | 0.1717 | 0.08584 | 0.0625 | 0.05043 | 0.04635 |
| K4 +material before first stub (RTS) | 0.7645 | 0.3528 | 0.1629 | 0.08602 | 0.06229 | 0.05083 | 0.04617 |
| K4c material before first stub (outside-in) | 0.7632 | 0.3517 | 0.1627 | 0.08613 | 0.06207 | 0.05094 | 0.04616 |
| X1 K4 scattering scale 0.5 | 0.7462 | 0.3619 | 0.1678 | 0.08635 | 0.06245 | 0.05048 | 0.0464 |
| X2 K4 scattering scale 2 | 0.77 | 0.3482 | 0.1605 | 0.08595 | 0.06175 | 0.05075 | 0.0466 |
| X3 K4 with fixed seed pT in Q | 0.7614 | 0.352 | 0.1627 | 0.08609 | 0.06207 | 0.05094 | 0.04616 |
| X4 K4 seed prior 100x wider (variance) | 0.7929 | 0.4787 | 0.2611 | 0.1422 | 0.108 | 0.09512 | 0.0881 |
| X5 K4 no bend | 0.759 | 0.3668 | 0.1707 | 0.08951 | 0.06666 | 0.0563 | 0.05326 |
| X6 K3b no material before first stub, official unc. term kept | 0.7854 | 0.3886 | 0.1725 | 0.08616 | 0.06248 | 0.05055 | 0.04634 |
| X4b K4 seed prior variance x100 | 0.7738 | 0.3619 | 0.1624 | 0.08604 | 0.06236 | 0.05341 | 0.04785 |
| X4c K4 seed prior variance x0.01 | 0.7707 | 0.3523 | 0.1625 | 0.08616 | 0.06209 | 0.05095 | 0.04616 |
| X4d K4 seed prior variance x1e4 | 0.7773 | 0.3635 | 0.1629 | 0.08628 | 0.06318 | 0.05389 | 0.04821 |
| Z0 official-style stub covariance (phi,z diagonal) everywhere | 0.8468 | 0.4233 | 0.2023 | 0.1263 | 0.1131 | 0.1077 | 0.1048 |
| Z1 official-style covariance for tilted barrel modules only | 0.8466 | 0.4232 | 0.2022 | 0.1263 | 0.1131 | 0.1076 | 0.1049 |
| Z2 official-style covariance for disk modules only | 0.8512 | 0.4253 | 0.2034 | 0.1259 | 0.1128 | 0.1069 | 0.1051 |
| S0 K4 linearised at the official KF output | 0.7641 | 0.353 | 0.1629 | 0.08596 | 0.06225 | 0.05089 | 0.04613 |
| S1 K0 default info linearised at the official KF output | 0.8508 | 0.4253 | 0.2034 | 0.126 | 0.1128 | 0.1069 | 0.1051 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result | 0.7646 | 0.3528 | 0.1629 | 0.08602 | 0.0623 | 0.05083 | 0.04617 |
| P2 pre-kink 0.08 at 8cm | 0.7626 | 0.3518 | 0.1628 | 0.0862 | 0.06214 | 0.05091 | 0.04621 |
| K0 default info + LUT | 0.8477 | 0.4202 | 0.2061 | 0.1282 | 0.1118 | 0.1081 | 0.1031 |
| K1 +Lorentz + LUT | 0.8225 | 0.422 | 0.1808 | 0.09269 | 0.06702 | 0.05708 | 0.05398 |
| K2 +bend + LUT | 0.9636 | 0.4598 | 0.1838 | 0.08903 | 0.06279 | 0.05215 | 0.04596 |
| K3a +process noise, filter only + LUT | 1.352 | 0.6042 | 0.2166 | 0.09153 | 0.06316 | 0.0524 | 0.04618 |
| K3b +process noise, RTS smoother + LUT | 0.7463 | 0.3917 | 0.1726 | 0.08689 | 0.06282 | 0.05198 | 0.04623 |
| K3c +process noise, outside-in refit + LUT | 0.7419 | 0.3913 | 0.1724 | 0.08679 | 0.06301 | 0.05203 | 0.04616 |
| K4 +material before first stub (RTS) + LUT | 0.733 | 0.3549 | 0.1652 | 0.08519 | 0.06247 | 0.05208 | 0.04645 |
| K4c material before first stub (outside-in) + LUT | 0.7325 | 0.3534 | 0.1656 | 0.085 | 0.06245 | 0.05187 | 0.04632 |
| X1 K4 scattering scale 0.5 + LUT | 0.7327 | 0.3679 | 0.169 | 0.08679 | 0.06296 | 0.05188 | 0.04624 |
| X2 K4 scattering scale 2 + LUT | 0.7373 | 0.3556 | 0.1628 | 0.08807 | 0.06306 | 0.05173 | 0.04672 |
| X3 K4 with fixed seed pT in Q + LUT | 0.734 | 0.3541 | 0.1655 | 0.08501 | 0.06245 | 0.05187 | 0.04632 |
| X4 K4 seed prior 100x wider (variance) + LUT | 0.7572 | 0.4776 | 0.263 | 0.1444 | 0.1105 | 0.09691 | 0.08889 |
| X5 K4 no bend + LUT | 0.7377 | 0.3713 | 0.1716 | 0.09209 | 0.06683 | 0.05716 | 0.05404 |
| X6 K3b no material before first stub, official unc. term kept + LUT | 0.7446 | 0.3923 | 0.1727 | 0.08643 | 0.06264 | 0.05202 | 0.04618 |
| X4b K4 seed prior variance x100 + LUT | 0.7537 | 0.3654 | 0.166 | 0.08695 | 0.06309 | 0.05449 | 0.04854 |
| X4c K4 seed prior variance x0.01 + LUT | 0.7499 | 0.3615 | 0.1653 | 0.08499 | 0.06255 | 0.05193 | 0.04632 |
| X4d K4 seed prior variance x1e4 + LUT | 0.7575 | 0.3674 | 0.1655 | 0.08716 | 0.06402 | 0.05426 | 0.04896 |
| S0 K4 linearised at the official KF output + LUT | 0.7294 | 0.356 | 0.1655 | 0.08497 | 0.06254 | 0.05215 | 0.04647 |
| S1 K0 default info linearised at the official KF output + LUT | 0.8479 | 0.4201 | 0.2061 | 0.1283 | 0.1118 | 0.1081 | 0.103 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result + LUT | 0.728 | 0.3561 | 0.1651 | 0.08519 | 0.06248 | 0.05208 | 0.04645 |
| P2 pre-kink 0.08 at 8cm + LUT | 0.7305 | 0.3543 | 0.1654 | 0.08501 | 0.06259 | 0.05187 | 0.04633 |

pt [%] 1 sigma

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 0.8454 | 0.7833 | 0.88 | 1.218 | 1.781 | 2.513 | 3.497 |
| official KF + LUT | 0.8434 | 0.7725 | 0.8724 | 1.223 | 1.818 | 2.516 | 3.405 |
| P0 port float | 0.8648 | 0.7818 | 0.8775 | 1.234 | 1.787 | 2.499 | 3.474 |
| P0 port quantised | 0.8623 | 0.7827 | 0.8762 | 1.224 | 1.791 | 2.506 | 3.484 |
| P1 port float | 0.8609 | 0.7811 | 0.8774 | 1.233 | 1.786 | 2.5 | 3.472 |
| P1 port quantised | 0.86 | 0.7827 | 0.8762 | 1.224 | 1.791 | 2.509 | 3.484 |
| P4 port float | 0.8551 | 0.7749 | 0.8678 | 1.23 | 1.783 | 2.479 | 3.448 |
| P4 port quantised | 0.854 | 0.7794 | 0.8723 | 1.226 | 1.805 | 2.497 | 3.486 |
| K0 default info | 0.8529 | 0.7709 | 0.8632 | 1.231 | 1.773 | 2.477 | 3.462 |
| K1 +Lorentz | 0.8566 | 0.7586 | 0.7804 | 0.8761 | 1.039 | 1.229 | 1.666 |
| K2 +bend | 0.7776 | 0.6935 | 0.7512 | 0.8318 | 0.9604 | 1.139 | 1.387 |
| K3a +process noise, filter only | 0.703 | 0.6285 | 0.6909 | 0.8083 | 0.9502 | 1.12 | 1.383 |
| K3b +process noise, RTS smoother | 0.703 | 0.6285 | 0.6909 | 0.8083 | 0.9502 | 1.12 | 1.383 |
| K3c +process noise, outside-in refit | 0.7113 | 0.636 | 0.693 | 0.8089 | 0.9452 | 1.122 | 1.384 |
| K4 +material before first stub (RTS) | 0.6998 | 0.6332 | 0.6904 | 0.8033 | 0.9457 | 1.12 | 1.383 |
| K4c material before first stub (outside-in) | 0.7032 | 0.6331 | 0.6893 | 0.8069 | 0.9459 | 1.121 | 1.383 |
| X1 K4 scattering scale 0.5 | 0.6993 | 0.6373 | 0.6984 | 0.817 | 0.9516 | 1.124 | 1.385 |
| X2 K4 scattering scale 2 | 0.6972 | 0.6424 | 0.6889 | 0.8005 | 0.9355 | 1.12 | 1.38 |
| X3 K4 with fixed seed pT in Q | 0.7024 | 0.6331 | 0.689 | 0.8071 | 0.9459 | 1.121 | 1.383 |
| X4 K4 seed prior 100x wider (variance) | 0.6973 | 0.6391 | 0.7212 | 0.9161 | 1.197 | 1.588 | 2.112 |
| X5 K4 no bend | 0.7026 | 0.6353 | 0.7205 | 0.837 | 1.025 | 1.219 | 1.668 |
| X6 K3b no material before first stub, official unc. term kept | 0.7133 | 0.6364 | 0.7055 | 0.8149 | 0.948 | 1.129 | 1.387 |
| X4b K4 seed prior variance x100 | 0.7018 | 0.6281 | 0.7009 | 0.8275 | 0.985 | 1.181 | 1.47 |
| X4c K4 seed prior variance x0.01 | 0.7103 | 0.6328 | 0.6899 | 0.8059 | 0.9478 | 1.12 | 1.383 |
| X4d K4 seed prior variance x1e4 | 0.7008 | 0.6283 | 0.7035 | 0.8302 | 0.9949 | 1.204 | 1.504 |
| Z0 official-style stub covariance (phi,z diagonal) everywhere | 0.8514 | 0.7789 | 0.8751 | 1.243 | 1.789 | 2.496 | 3.491 |
| Z1 official-style covariance for tilted barrel modules only | 0.8514 | 0.7789 | 0.875 | 1.243 | 1.788 | 2.498 | 3.485 |
| Z2 official-style covariance for disk modules only | 0.8529 | 0.7709 | 0.8632 | 1.231 | 1.773 | 2.477 | 3.462 |
| S0 K4 linearised at the official KF output | 0.7003 | 0.6326 | 0.6905 | 0.8048 | 0.946 | 1.12 | 1.382 |
| S1 K0 default info linearised at the official KF output | 0.8527 | 0.7709 | 0.8631 | 1.231 | 1.773 | 2.477 | 3.462 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result | 0.7005 | 0.6334 | 0.6904 | 0.8033 | 0.9457 | 1.12 | 1.383 |
| P2 pre-kink 0.08 at 8cm | 0.6947 | 0.6362 | 0.69 | 0.8055 | 0.9453 | 1.121 | 1.383 |
| K0 default info + LUT | 0.8567 | 0.7707 | 0.8685 | 1.233 | 1.796 | 2.504 | 3.382 |
| K1 +Lorentz + LUT | 0.8462 | 0.7591 | 0.7788 | 0.8845 | 1.047 | 1.222 | 1.639 |
| K2 +bend + LUT | 0.7637 | 0.6995 | 0.7456 | 0.8353 | 0.9637 | 1.122 | 1.367 |
| K3a +process noise, filter only + LUT | 0.6778 | 0.6274 | 0.6834 | 0.8007 | 0.9492 | 1.116 | 1.364 |
| K3b +process noise, RTS smoother + LUT | 0.6778 | 0.6269 | 0.6834 | 0.8007 | 0.9492 | 1.116 | 1.364 |
| K3c +process noise, outside-in refit + LUT | 0.672 | 0.6261 | 0.6808 | 0.8018 | 0.9493 | 1.123 | 1.363 |
| K4 +material before first stub (RTS) + LUT | 0.6748 | 0.6286 | 0.6813 | 0.7981 | 0.9503 | 1.115 | 1.365 |
| K4c material before first stub (outside-in) + LUT | 0.6749 | 0.626 | 0.6816 | 0.801 | 0.9484 | 1.12 | 1.361 |
| X1 K4 scattering scale 0.5 + LUT | 0.68 | 0.6226 | 0.6879 | 0.8127 | 0.9553 | 1.125 | 1.366 |
| X2 K4 scattering scale 2 + LUT | 0.6766 | 0.6279 | 0.6763 | 0.7884 | 0.9365 | 1.114 | 1.359 |
| X3 K4 with fixed seed pT in Q + LUT | 0.6718 | 0.6267 | 0.682 | 0.801 | 0.9484 | 1.12 | 1.361 |
| X4 K4 seed prior 100x wider (variance) + LUT | 0.6725 | 0.6274 | 0.7042 | 0.8987 | 1.21 | 1.626 | 2.108 |
| X5 K4 no bend + LUT | 0.6667 | 0.6331 | 0.7135 | 0.8555 | 1.043 | 1.217 | 1.633 |
| X6 K3b no material before first stub, official unc. term kept + LUT | 0.6924 | 0.6404 | 0.6944 | 0.8075 | 0.9494 | 1.124 | 1.363 |
| X4b K4 seed prior variance x100 + LUT | 0.6826 | 0.6249 | 0.6909 | 0.804 | 0.9947 | 1.17 | 1.446 |
| X4c K4 seed prior variance x0.01 + LUT | 0.6767 | 0.6292 | 0.6827 | 0.8027 | 0.9434 | 1.121 | 1.365 |
| X4d K4 seed prior variance x1e4 + LUT | 0.6839 | 0.6272 | 0.6926 | 0.8176 | 1.006 | 1.208 | 1.483 |
| S0 K4 linearised at the official KF output + LUT | 0.6744 | 0.629 | 0.6809 | 0.7986 | 0.9506 | 1.115 | 1.366 |
| S1 K0 default info linearised at the official KF output + LUT | 0.8566 | 0.7707 | 0.8686 | 1.233 | 1.797 | 2.504 | 3.383 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result + LUT | 0.674 | 0.6279 | 0.6812 | 0.798 | 0.9504 | 1.115 | 1.365 |
| P2 pre-kink 0.08 at 8cm + LUT | 0.6823 | 0.6229 | 0.6815 | 0.8005 | 0.9477 | 1.121 | 1.361 |

eta [1e-4] 1 sigma

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 27.76 | 24.47 | 22.66 | 23.07 | 22.66 | 23.22 | 22.38 |
| official KF + LUT | 27.91 | 24.41 | 22.93 | 23.01 | 22.57 | 23.32 | 22.52 |
| P0 port float | 27.71 | 24.34 | 21.93 | 22.25 | 21.78 | 22.55 | 21.57 |
| P0 port quantised | 27.68 | 24.46 | 22.65 | 23.07 | 22.71 | 23.25 | 22.38 |
| P1 port float | 27.66 | 24.34 | 21.93 | 22.25 | 21.78 | 22.55 | 21.57 |
| P1 port quantised | 27.72 | 24.46 | 22.65 | 23.07 | 22.71 | 23.26 | 22.38 |
| P4 port float | 26.96 | 23.32 | 21.45 | 21.23 | 20.91 | 21.69 | 20.95 |
| P4 port quantised | 27.59 | 23.76 | 22.15 | 22.1 | 21.86 | 22.31 | 21.53 |
| K0 default info | 27.06 | 23.38 | 21.46 | 21.21 | 20.92 | 21.7 | 20.94 |
| K1 +Lorentz | 26.8 | 22.97 | 20.85 | 20.73 | 20.51 | 20.74 | 20.19 |
| K2 +bend | 29.31 | 24.63 | 20.38 | 20.18 | 20.23 | 19.74 | 19.64 |
| K3a +process noise, filter only | 26.4 | 22.96 | 20.27 | 20.11 | 20.21 | 19.76 | 19.64 |
| K3b +process noise, RTS smoother | 26.61 | 22.98 | 20.29 | 20.11 | 20.21 | 19.76 | 19.64 |
| K3c +process noise, outside-in refit | 26.65 | 22.97 | 20.29 | 20.13 | 20.19 | 19.75 | 19.64 |
| K4 +material before first stub (RTS) | 26.79 | 23.07 | 20.27 | 20.11 | 20.21 | 19.77 | 19.64 |
| K4c material before first stub (outside-in) | 26.79 | 23.02 | 20.26 | 20.13 | 20.2 | 19.76 | 19.64 |
| X1 K4 scattering scale 0.5 | 26.27 | 23.2 | 20.35 | 20.16 | 20.21 | 19.75 | 19.63 |
| X2 K4 scattering scale 2 | 26.75 | 22.88 | 20.33 | 20.25 | 20.23 | 19.82 | 19.66 |
| X3 K4 with fixed seed pT in Q | 26.79 | 23.02 | 20.26 | 20.13 | 20.2 | 19.76 | 19.64 |
| X4 K4 seed prior 100x wider (variance) | 26.64 | 22.86 | 20.51 | 20.28 | 20.47 | 20.56 | 20.07 |
| X5 K4 no bend | 26.56 | 22.75 | 20.73 | 20.61 | 20.54 | 20.75 | 20.18 |
| X6 K3b no material before first stub, official unc. term kept | 27.12 | 22.93 | 20.28 | 20.11 | 20.22 | 19.74 | 19.65 |
| X4b K4 seed prior variance x100 | 26.79 | 23 | 20.3 | 20.2 | 20.2 | 19.82 | 19.68 |
| X4c K4 seed prior variance x0.01 | 26.71 | 22.93 | 20.27 | 20.13 | 20.2 | 19.75 | 19.64 |
| X4d K4 seed prior variance x1e4 | 26.8 | 23 | 20.36 | 20.22 | 20.17 | 19.81 | 19.7 |
| Z0 official-style stub covariance (phi,z diagonal) everywhere | 27.59 | 24.32 | 21.93 | 22.25 | 21.78 | 22.55 | 21.57 |
| Z1 official-style covariance for tilted barrel modules only | 27.6 | 24.32 | 21.92 | 22.25 | 21.82 | 22.57 | 21.58 |
| Z2 official-style covariance for disk modules only | 27.06 | 23.38 | 21.46 | 21.21 | 20.92 | 21.7 | 20.94 |
| S0 K4 linearised at the official KF output | 26.74 | 23.1 | 20.26 | 20.12 | 20.21 | 19.76 | 19.65 |
| S1 K0 default info linearised at the official KF output | 26.96 | 23.32 | 21.46 | 21.21 | 20.91 | 21.69 | 20.94 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result | 26.69 | 23.08 | 20.27 | 20.11 | 20.21 | 19.77 | 19.65 |
| P2 pre-kink 0.08 at 8cm | 26.65 | 22.97 | 20.27 | 20.13 | 20.2 | 19.75 | 19.65 |
| K0 default info + LUT | 27.1 | 23.41 | 21.59 | 21.33 | 21.27 | 22.1 | 21 |
| K1 +Lorentz + LUT | 27.17 | 22.75 | 20.92 | 20.82 | 20.52 | 20.98 | 20.3 |
| K2 +bend + LUT | 29.19 | 24.72 | 20.51 | 20.39 | 20.25 | 20.38 | 19.91 |
| K3a +process noise, filter only + LUT | 26.38 | 22.61 | 20.4 | 20.32 | 20.22 | 20.32 | 19.87 |
| K3b +process noise, RTS smoother + LUT | 26.54 | 22.74 | 20.41 | 20.31 | 20.23 | 20.32 | 19.87 |
| K3c +process noise, outside-in refit + LUT | 26.44 | 22.81 | 20.41 | 20.35 | 20.24 | 20.37 | 19.9 |
| K4 +material before first stub (RTS) + LUT | 26.52 | 22.65 | 20.41 | 20.31 | 20.24 | 20.39 | 19.9 |
| K4c material before first stub (outside-in) + LUT | 26.41 | 22.61 | 20.36 | 20.32 | 20.25 | 20.37 | 19.91 |
| X1 K4 scattering scale 0.5 + LUT | 26.77 | 22.86 | 20.47 | 20.41 | 20.17 | 20.39 | 19.89 |
| X2 K4 scattering scale 2 + LUT | 26.94 | 22.68 | 20.45 | 20.3 | 20.25 | 20.31 | 19.87 |
| X3 K4 with fixed seed pT in Q + LUT | 26.42 | 22.63 | 20.36 | 20.32 | 20.25 | 20.37 | 19.91 |
| X4 K4 seed prior 100x wider (variance) + LUT | 26.6 | 22.73 | 20.63 | 20.42 | 20.68 | 20.82 | 20.14 |
| X5 K4 no bend + LUT | 26.63 | 22.76 | 20.91 | 20.7 | 20.38 | 20.95 | 20.31 |
| X6 K3b no material before first stub, official unc. term kept + LUT | 26.99 | 22.93 | 20.5 | 20.4 | 20.22 | 20.38 | 19.91 |
| X4b K4 seed prior variance x100 + LUT | 26.66 | 22.61 | 20.4 | 20.32 | 20.36 | 20.26 | 19.87 |
| X4c K4 seed prior variance x0.01 + LUT | 26.66 | 22.73 | 20.41 | 20.35 | 20.26 | 20.35 | 19.91 |
| X4d K4 seed prior variance x1e4 + LUT | 26.66 | 22.59 | 20.4 | 20.3 | 20.39 | 20.28 | 19.8 |
| S0 K4 linearised at the official KF output + LUT | 26.4 | 22.65 | 20.41 | 20.31 | 20.25 | 20.35 | 19.87 |
| S1 K0 default info linearised at the official KF output + LUT | 27.01 | 23.34 | 21.59 | 21.33 | 21.27 | 22.1 | 20.98 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result + LUT | 26.43 | 22.69 | 20.41 | 20.31 | 20.24 | 20.39 | 19.9 |
| P2 pre-kink 0.08 at 8cm + LUT | 26.41 | 22.58 | 20.37 | 20.32 | 20.25 | 20.36 | 19.91 |

### mode beam, |eta| transition, sel all: muons per bin 2-5: 611, 5-10: 1046, 10-30: 4083, 30-65: 1213, 65-100: 1236, 100-135: 1143, >=135: 2192


z0 [mm] 1 sigma

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 1.829 | 1.892 | 1.782 | 1.776 | 1.722 | 1.697 | 1.703 |
| official KF + LUT | 1.866 | 1.904 | 1.8 | 1.775 | 1.747 | 1.69 | 1.712 |
| P0 port float | 1.82 | 1.867 | 1.77 | 1.753 | 1.708 | 1.678 | 1.707 |
| P0 port quantised | 1.818 | 1.9 | 1.779 | 1.772 | 1.725 | 1.699 | 1.703 |
| P1 port float | 1.813 | 1.869 | 1.772 | 1.754 | 1.709 | 1.678 | 1.708 |
| P1 port quantised | 1.838 | 1.9 | 1.779 | 1.772 | 1.725 | 1.699 | 1.704 |
| P4 port float | 1.804 | 1.614 | 1.352 | 1.245 | 1.228 | 1.14 | 1.195 |
| P4 port quantised | 1.852 | 1.612 | 1.342 | 1.251 | 1.205 | 1.133 | 1.187 |
| K0 default info | 1.814 | 1.587 | 1.339 | 1.248 | 1.207 | 1.153 | 1.168 |
| K1 +Lorentz | 1.787 | 1.598 | 1.27 | 1.107 | 1.097 | 1.071 | 1.092 |
| K2 +bend | 2.572 | 1.769 | 1.178 | 0.9649 | 0.8971 | 0.9007 | 0.8849 |
| K3a +process noise, filter only | 1.707 | 1.406 | 1.119 | 0.9636 | 0.9027 | 0.9028 | 0.8842 |
| K3b +process noise, RTS smoother | 1.612 | 1.407 | 1.126 | 0.9631 | 0.903 | 0.9024 | 0.8843 |
| K3c +process noise, outside-in refit | 1.602 | 1.417 | 1.123 | 0.9653 | 0.9042 | 0.9029 | 0.8841 |
| K4 +material before first stub (RTS) | 1.578 | 1.409 | 1.119 | 0.9613 | 0.9037 | 0.9033 | 0.8839 |
| K4c material before first stub (outside-in) | 1.573 | 1.416 | 1.116 | 0.9645 | 0.9039 | 0.9038 | 0.884 |
| X1 K4 scattering scale 0.5 | 1.662 | 1.4 | 1.133 | 0.9661 | 0.9003 | 0.9015 | 0.8854 |
| X2 K4 scattering scale 2 | 1.632 | 1.419 | 1.13 | 0.9601 | 0.9191 | 0.9046 | 0.8849 |
| X3 K4 with fixed seed pT in Q | 1.568 | 1.415 | 1.116 | 0.9644 | 0.904 | 0.9038 | 0.884 |
| X4 K4 seed prior 100x wider (variance) | 1.601 | 1.427 | 1.147 | 1.068 | 1.022 | 1.004 | 1.001 |
| X5 K4 no bend | 1.553 | 1.462 | 1.237 | 1.115 | 1.104 | 1.074 | 1.092 |
| X6 K3b no material before first stub, official unc. term kept | 1.655 | 1.454 | 1.122 | 0.967 | 0.9048 | 0.9052 | 0.8832 |
| X4b K4 seed prior variance x100 | 1.598 | 1.411 | 1.121 | 0.9675 | 0.9274 | 0.8989 | 0.8857 |
| X4c K4 seed prior variance x0.01 | 1.667 | 1.424 | 1.118 | 0.9653 | 0.9028 | 0.9035 | 0.884 |
| X4d K4 seed prior variance x1e4 | 1.599 | 1.412 | 1.122 | 0.9735 | 0.9336 | 0.9091 | 0.8944 |
| Z0 official-style stub covariance (phi,z diagonal) everywhere | 1.816 | 1.869 | 1.771 | 1.753 | 1.708 | 1.678 | 1.706 |
| Z1 official-style covariance for tilted barrel modules only | 1.802 | 1.79 | 1.599 | 1.584 | 1.482 | 1.47 | 1.469 |
| Z2 official-style covariance for disk modules only | 2.135 | 2.086 | 1.922 | 2.07 | 1.963 | 1.958 | 1.867 |
| S0 K4 linearised at the official KF output | 1.579 | 1.413 | 1.117 | 0.9619 | 0.905 | 0.903 | 0.8855 |
| S1 K0 default info linearised at the official KF output | 1.818 | 1.592 | 1.338 | 1.247 | 1.207 | 1.153 | 1.168 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result | 1.588 | 1.411 | 1.119 | 0.9614 | 0.9036 | 0.9033 | 0.8838 |
| P2 pre-kink 0.08 at 8cm | 1.574 | 1.417 | 1.117 | 0.9651 | 0.904 | 0.9034 | 0.8838 |
| K0 default info + LUT | 1.839 | 1.66 | 1.357 | 1.251 | 1.177 | 1.175 | 1.173 |
| K1 +Lorentz + LUT | 1.798 | 1.619 | 1.281 | 1.137 | 1.095 | 1.075 | 1.091 |
| K2 +bend + LUT | 2.621 | 1.79 | 1.188 | 0.9864 | 0.9305 | 0.9114 | 0.8962 |
| K3a +process noise, filter only + LUT | 1.723 | 1.416 | 1.123 | 0.9759 | 0.9344 | 0.909 | 0.8984 |
| K3b +process noise, RTS smoother + LUT | 1.6 | 1.407 | 1.129 | 0.9731 | 0.935 | 0.9092 | 0.8985 |
| K3c +process noise, outside-in refit + LUT | 1.601 | 1.412 | 1.127 | 0.9639 | 0.934 | 0.9053 | 0.8971 |
| K4 +material before first stub (RTS) + LUT | 1.589 | 1.413 | 1.125 | 0.9663 | 0.9359 | 0.9091 | 0.8983 |
| K4c material before first stub (outside-in) + LUT | 1.581 | 1.413 | 1.125 | 0.964 | 0.9342 | 0.9066 | 0.8972 |
| X1 K4 scattering scale 0.5 + LUT | 1.636 | 1.416 | 1.139 | 0.9722 | 0.9341 | 0.9123 | 0.8977 |
| X2 K4 scattering scale 2 + LUT | 1.594 | 1.465 | 1.133 | 0.9661 | 0.9305 | 0.9124 | 0.8983 |
| X3 K4 with fixed seed pT in Q + LUT | 1.586 | 1.419 | 1.125 | 0.9639 | 0.9343 | 0.9066 | 0.8972 |
| X4 K4 seed prior 100x wider (variance) + LUT | 1.585 | 1.44 | 1.155 | 1.076 | 1.043 | 1.033 | 1.012 |
| X5 K4 no bend + LUT | 1.586 | 1.476 | 1.254 | 1.12 | 1.093 | 1.078 | 1.091 |
| X6 K3b no material before first stub, official unc. term kept + LUT | 1.628 | 1.459 | 1.138 | 0.9619 | 0.9353 | 0.9099 | 0.8998 |
| X4b K4 seed prior variance x100 + LUT | 1.602 | 1.395 | 1.125 | 0.9817 | 0.9464 | 0.9257 | 0.9169 |
| X4c K4 seed prior variance x0.01 + LUT | 1.688 | 1.415 | 1.129 | 0.9632 | 0.9343 | 0.9096 | 0.8977 |
| X4d K4 seed prior variance x1e4 + LUT | 1.604 | 1.396 | 1.124 | 0.9817 | 0.9513 | 0.9304 | 0.9175 |
| S0 K4 linearised at the official KF output + LUT | 1.586 | 1.411 | 1.125 | 0.9644 | 0.938 | 0.9093 | 0.9005 |
| S1 K0 default info linearised at the official KF output + LUT | 1.84 | 1.66 | 1.355 | 1.25 | 1.174 | 1.173 | 1.174 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result + LUT | 1.575 | 1.409 | 1.123 | 0.9661 | 0.936 | 0.9091 | 0.8983 |
| P2 pre-kink 0.08 at 8cm + LUT | 1.572 | 1.419 | 1.124 | 0.9659 | 0.9342 | 0.9066 | 0.8972 |

phi [mrad] 1 sigma

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 1.162 | 0.5485 | 0.2592 | 0.1579 | 0.1373 | 0.1223 | 0.1199 |
| official KF + LUT | 1.145 | 0.5391 | 0.2563 | 0.1547 | 0.1369 | 0.1248 | 0.1168 |
| P0 port float | 1.161 | 0.5463 | 0.2569 | 0.1605 | 0.1358 | 0.1203 | 0.118 |
| P0 port quantised | 1.161 | 0.5463 | 0.2569 | 0.1605 | 0.1358 | 0.1203 | 0.118 |
| P1 port float | 1.162 | 0.5464 | 0.2574 | 0.1601 | 0.1355 | 0.1196 | 0.1178 |
| P1 port quantised | 1.162 | 0.5464 | 0.2574 | 0.1601 | 0.1355 | 0.1196 | 0.1178 |
| P4 port float | 1.173 | 0.5284 | 0.2532 | 0.1364 | 0.1182 | 0.1084 | 0.1037 |
| P4 port quantised | 1.173 | 0.5284 | 0.2532 | 0.1364 | 0.1182 | 0.1084 | 0.1037 |
| K0 default info | 1.164 | 0.5313 | 0.2544 | 0.1371 | 0.1197 | 0.1082 | 0.1035 |
| K1 +Lorentz | 1.161 | 0.5365 | 0.2455 | 0.1292 | 0.1006 | 0.09115 | 0.08381 |
| K2 +bend | 1.306 | 0.5833 | 0.2477 | 0.1192 | 0.08759 | 0.07698 | 0.06851 |
| K3a +process noise, filter only | 1.972 | 0.8372 | 0.2944 | 0.1286 | 0.08811 | 0.07769 | 0.06847 |
| K3b +process noise, RTS smoother | 1.209 | 0.5476 | 0.2442 | 0.1193 | 0.08805 | 0.07699 | 0.06857 |
| K3c +process noise, outside-in refit | 1.202 | 0.5454 | 0.2446 | 0.1192 | 0.08782 | 0.07713 | 0.06859 |
| K4 +material before first stub (RTS) | 1.071 | 0.4981 | 0.23 | 0.1188 | 0.08737 | 0.07727 | 0.0686 |
| K4c material before first stub (outside-in) | 1.067 | 0.5018 | 0.2302 | 0.1186 | 0.08738 | 0.07716 | 0.06859 |
| X1 K4 scattering scale 0.5 | 1.074 | 0.5011 | 0.236 | 0.1189 | 0.08781 | 0.07703 | 0.06853 |
| X2 K4 scattering scale 2 | 1.062 | 0.4881 | 0.2293 | 0.1158 | 0.08748 | 0.07738 | 0.06905 |
| X3 K4 with fixed seed pT in Q | 1.067 | 0.5015 | 0.2304 | 0.1186 | 0.08738 | 0.07716 | 0.06859 |
| X4 K4 seed prior 100x wider (variance) | 1.138 | 0.5898 | 0.3439 | 0.207 | 0.1663 | 0.154 | 0.1486 |
| X5 K4 no bend | 1.089 | 0.5087 | 0.2399 | 0.1292 | 0.1004 | 0.09124 | 0.08372 |
| X6 K3b no material before first stub, official unc. term kept | 1.203 | 0.5393 | 0.2416 | 0.1199 | 0.08719 | 0.07689 | 0.06886 |
| X4b K4 seed prior variance x100 | 1.088 | 0.5016 | 0.2313 | 0.1187 | 0.08772 | 0.07725 | 0.06908 |
| X4c K4 seed prior variance x0.01 | 1.135 | 0.5098 | 0.2303 | 0.1187 | 0.08748 | 0.07726 | 0.06863 |
| X4d K4 seed prior variance x1e4 | 1.089 | 0.501 | 0.2313 | 0.1182 | 0.08755 | 0.07718 | 0.06898 |
| Z0 official-style stub covariance (phi,z diagonal) everywhere | 1.643 | 0.7807 | 0.433 | 0.3643 | 0.3392 | 0.3212 | 0.344 |
| Z1 official-style covariance for tilted barrel modules only | 1.136 | 0.5418 | 0.2539 | 0.152 | 0.132 | 0.1183 | 0.116 |
| Z2 official-style covariance for disk modules only | 1.685 | 0.8238 | 0.4587 | 0.3993 | 0.3768 | 0.3681 | 0.379 |
| S0 K4 linearised at the official KF output | 1.069 | 0.4986 | 0.2298 | 0.1188 | 0.08732 | 0.07732 | 0.06862 |
| S1 K0 default info linearised at the official KF output | 1.165 | 0.5311 | 0.2544 | 0.1371 | 0.1195 | 0.1082 | 0.1036 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result | 1.075 | 0.4994 | 0.2302 | 0.1188 | 0.08737 | 0.07728 | 0.0686 |
| P2 pre-kink 0.08 at 8cm | 1.071 | 0.5012 | 0.2303 | 0.1184 | 0.08731 | 0.07703 | 0.06863 |
| K0 default info + LUT | 1.138 | 0.5337 | 0.2484 | 0.1376 | 0.1189 | 0.1096 | 0.1039 |
| K1 +Lorentz + LUT | 1.13 | 0.5194 | 0.2389 | 0.128 | 0.0989 | 0.08898 | 0.08331 |
| K2 +bend + LUT | 1.284 | 0.5621 | 0.2356 | 0.1179 | 0.08643 | 0.07631 | 0.07011 |
| K3a +process noise, filter only + LUT | 1.746 | 0.7546 | 0.2676 | 0.1225 | 0.08748 | 0.07803 | 0.0702 |
| K3b +process noise, RTS smoother + LUT | 1.169 | 0.5345 | 0.2275 | 0.1168 | 0.0868 | 0.07643 | 0.07008 |
| K3c +process noise, outside-in refit + LUT | 1.162 | 0.5394 | 0.2273 | 0.1171 | 0.08678 | 0.07627 | 0.07006 |
| K4 +material before first stub (RTS) + LUT | 1.044 | 0.5063 | 0.2198 | 0.1146 | 0.08702 | 0.07661 | 0.07017 |
| K4c material before first stub (outside-in) + LUT | 1.041 | 0.5036 | 0.2193 | 0.1147 | 0.08691 | 0.07662 | 0.07031 |
| X1 K4 scattering scale 0.5 + LUT | 1.07 | 0.5061 | 0.2247 | 0.1168 | 0.08682 | 0.07624 | 0.07006 |
| X2 K4 scattering scale 2 + LUT | 1.024 | 0.5021 | 0.2204 | 0.115 | 0.08623 | 0.07639 | 0.07017 |
| X3 K4 with fixed seed pT in Q + LUT | 1.048 | 0.5033 | 0.2195 | 0.1147 | 0.08691 | 0.07662 | 0.07031 |
| X4 K4 seed prior 100x wider (variance) + LUT | 1.121 | 0.5717 | 0.317 | 0.1973 | 0.1669 | 0.15 | 0.147 |
| X5 K4 no bend + LUT | 1.092 | 0.5105 | 0.2336 | 0.128 | 0.09857 | 0.08845 | 0.08377 |
| X6 K3b no material before first stub, official unc. term kept + LUT | 1.195 | 0.5267 | 0.2233 | 0.1157 | 0.08719 | 0.07717 | 0.0701 |
| X4b K4 seed prior variance x100 + LUT | 1.068 | 0.5095 | 0.2204 | 0.1153 | 0.08654 | 0.07609 | 0.07023 |
| X4c K4 seed prior variance x0.01 + LUT | 1.125 | 0.5032 | 0.2202 | 0.115 | 0.08689 | 0.07641 | 0.07024 |
| X4d K4 seed prior variance x1e4 + LUT | 1.078 | 0.5116 | 0.2211 | 0.1155 | 0.08646 | 0.07613 | 0.07003 |
| S0 K4 linearised at the official KF output + LUT | 1.043 | 0.5044 | 0.2194 | 0.1147 | 0.08684 | 0.07662 | 0.07038 |
| S1 K0 default info linearised at the official KF output + LUT | 1.138 | 0.5295 | 0.2483 | 0.1376 | 0.1189 | 0.1099 | 0.1038 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result + LUT | 1.042 | 0.5074 | 0.2198 | 0.1146 | 0.08703 | 0.0766 | 0.07017 |
| P2 pre-kink 0.08 at 8cm + LUT | 1.049 | 0.5027 | 0.2193 | 0.1147 | 0.08697 | 0.07651 | 0.07025 |

pt [%] 1 sigma

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 1.122 | 1.16 | 1.236 | 1.669 | 2.557 | 3.272 | 4.655 |
| official KF + LUT | 1.091 | 1.088 | 1.19 | 1.629 | 2.517 | 3.241 | 4.532 |
| P0 port float | 1.11 | 1.154 | 1.236 | 1.605 | 2.44 | 3.17 | 4.575 |
| P0 port quantised | 1.109 | 1.152 | 1.228 | 1.647 | 2.465 | 3.172 | 4.57 |
| P1 port float | 1.114 | 1.155 | 1.236 | 1.621 | 2.44 | 3.17 | 4.58 |
| P1 port quantised | 1.113 | 1.151 | 1.225 | 1.647 | 2.446 | 3.154 | 4.547 |
| P4 port float | 1.137 | 1.129 | 1.167 | 1.503 | 2.156 | 2.692 | 3.861 |
| P4 port quantised | 1.14 | 1.132 | 1.16 | 1.494 | 2.15 | 2.793 | 3.861 |
| K0 default info | 1.135 | 1.127 | 1.167 | 1.5 | 2.12 | 2.712 | 3.834 |
| K1 +Lorentz | 1.144 | 1.113 | 1.124 | 1.382 | 1.801 | 2.272 | 3.047 |
| K2 +bend | 1.136 | 1.095 | 1.092 | 1.262 | 1.558 | 1.965 | 2.524 |
| K3a +process noise, filter only | 1.165 | 1.131 | 1.101 | 1.265 | 1.547 | 1.962 | 2.531 |
| K3b +process noise, RTS smoother | 1.165 | 1.131 | 1.101 | 1.265 | 1.547 | 1.962 | 2.531 |
| K3c +process noise, outside-in refit | 1.158 | 1.135 | 1.095 | 1.269 | 1.545 | 1.96 | 2.534 |
| K4 +material before first stub (RTS) | 1.195 | 1.145 | 1.106 | 1.26 | 1.55 | 1.96 | 2.531 |
| K4c material before first stub (outside-in) | 1.183 | 1.136 | 1.099 | 1.264 | 1.546 | 1.959 | 2.532 |
| X1 K4 scattering scale 0.5 | 1.167 | 1.111 | 1.083 | 1.263 | 1.542 | 1.959 | 2.536 |
| X2 K4 scattering scale 2 | 1.197 | 1.157 | 1.155 | 1.272 | 1.564 | 1.95 | 2.533 |
| X3 K4 with fixed seed pT in Q | 1.194 | 1.139 | 1.099 | 1.264 | 1.546 | 1.959 | 2.532 |
| X4 K4 seed prior 100x wider (variance) | 1.177 | 1.123 | 1.193 | 1.6 | 2.234 | 2.97 | 4.051 |
| X5 K4 no bend | 1.175 | 1.129 | 1.112 | 1.369 | 1.812 | 2.294 | 3.025 |
| X6 K3b no material before first stub, official unc. term kept | 1.175 | 1.129 | 1.097 | 1.263 | 1.546 | 1.977 | 2.532 |
| X4b K4 seed prior variance x100 | 1.18 | 1.135 | 1.119 | 1.315 | 1.622 | 2.13 | 2.643 |
| X4c K4 seed prior variance x0.01 | 1.143 | 1.118 | 1.096 | 1.263 | 1.549 | 1.958 | 2.535 |
| X4d K4 seed prior variance x1e4 | 1.179 | 1.138 | 1.117 | 1.337 | 1.648 | 2.185 | 2.684 |
| Z0 official-style stub covariance (phi,z diagonal) everywhere | 1.771 | 1.949 | 2.286 | 4.645 | 7.495 | 9.763 | 14.54 |
| Z1 official-style covariance for tilted barrel modules only | 1.133 | 1.166 | 1.222 | 1.624 | 2.287 | 3.133 | 4.32 |
| Z2 official-style covariance for disk modules only | 1.867 | 2.027 | 2.353 | 4.88 | 8.348 | 10.71 | 16.08 |
| S0 K4 linearised at the official KF output | 1.187 | 1.143 | 1.106 | 1.26 | 1.551 | 1.959 | 2.533 |
| S1 K0 default info linearised at the official KF output | 1.134 | 1.126 | 1.166 | 1.503 | 2.118 | 2.714 | 3.831 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result | 1.19 | 1.145 | 1.105 | 1.26 | 1.55 | 1.96 | 2.531 |
| P2 pre-kink 0.08 at 8cm | 1.187 | 1.138 | 1.097 | 1.263 | 1.546 | 1.959 | 2.534 |
| K0 default info + LUT | 1.109 | 1.076 | 1.126 | 1.443 | 2.096 | 2.769 | 3.752 |
| K1 +Lorentz + LUT | 1.116 | 1.072 | 1.096 | 1.321 | 1.758 | 2.319 | 3.039 |
| K2 +bend + LUT | 1.126 | 1.032 | 1.05 | 1.211 | 1.51 | 1.873 | 2.486 |
| K3a +process noise, filter only + LUT | 1.042 | 1.021 | 1.029 | 1.218 | 1.52 | 1.88 | 2.471 |
| K3b +process noise, RTS smoother + LUT | 1.044 | 1.02 | 1.029 | 1.218 | 1.52 | 1.88 | 2.471 |
| K3c +process noise, outside-in refit + LUT | 1.041 | 1.021 | 1.036 | 1.214 | 1.518 | 1.878 | 2.49 |
| K4 +material before first stub (RTS) + LUT | 1.048 | 1.024 | 1.032 | 1.212 | 1.521 | 1.883 | 2.467 |
| K4c material before first stub (outside-in) + LUT | 1.031 | 1.028 | 1.029 | 1.217 | 1.509 | 1.876 | 2.494 |
| X1 K4 scattering scale 0.5 + LUT | 1.043 | 1.014 | 1.025 | 1.191 | 1.502 | 1.884 | 2.484 |
| X2 K4 scattering scale 2 + LUT | 1.071 | 1.046 | 1.05 | 1.235 | 1.532 | 1.909 | 2.488 |
| X3 K4 with fixed seed pT in Q + LUT | 1.042 | 1.031 | 1.029 | 1.215 | 1.509 | 1.876 | 2.494 |
| X4 K4 seed prior 100x wider (variance) + LUT | 1.046 | 1.014 | 1.087 | 1.518 | 2.224 | 2.901 | 3.971 |
| X5 K4 no bend + LUT | 1.041 | 1.008 | 1.074 | 1.318 | 1.757 | 2.33 | 3.04 |
| X6 K3b no material before first stub, official unc. term kept + LUT | 1.085 | 1.023 | 1.032 | 1.206 | 1.506 | 1.888 | 2.479 |
| X4b K4 seed prior variance x100 + LUT | 1.047 | 1.047 | 1.035 | 1.275 | 1.571 | 2.072 | 2.667 |
| X4c K4 seed prior variance x0.01 + LUT | 1.084 | 1.015 | 1.028 | 1.219 | 1.511 | 1.88 | 2.481 |
| X4d K4 seed prior variance x1e4 + LUT | 1.055 | 1.04 | 1.034 | 1.294 | 1.604 | 2.102 | 2.693 |
| S0 K4 linearised at the official KF output + LUT | 1.046 | 1.03 | 1.033 | 1.211 | 1.509 | 1.898 | 2.474 |
| S1 K0 default info linearised at the official KF output + LUT | 1.108 | 1.073 | 1.126 | 1.442 | 2.1 | 2.765 | 3.749 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result + LUT | 1.045 | 1.027 | 1.033 | 1.212 | 1.521 | 1.883 | 2.467 |
| P2 pre-kink 0.08 at 8cm + LUT | 1.065 | 1.024 | 1.032 | 1.22 | 1.512 | 1.875 | 2.493 |

eta [1e-4] 1 sigma

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 31 | 25.36 | 23.14 | 21.93 | 22.07 | 21.5 | 21.74 |
| official KF + LUT | 30.48 | 25.25 | 23.13 | 22.17 | 21.9 | 21.62 | 21.91 |
| P0 port float | 30.79 | 25.28 | 22.68 | 21.85 | 22.07 | 21.15 | 21.44 |
| P0 port quantised | 31.19 | 25.52 | 23.05 | 21.84 | 21.96 | 21.54 | 21.73 |
| P1 port float | 30.6 | 25.31 | 22.7 | 21.88 | 22.08 | 21.17 | 21.45 |
| P1 port quantised | 31.18 | 25.52 | 23.07 | 21.84 | 21.96 | 21.55 | 21.73 |
| P4 port float | 30.77 | 22.45 | 17.98 | 16.3 | 15.54 | 14.58 | 15.28 |
| P4 port quantised | 30.14 | 21.81 | 18.42 | 16.65 | 15.42 | 15 | 15.5 |
| K0 default info | 30.66 | 22.44 | 17.84 | 16.41 | 15.32 | 14.47 | 14.95 |
| K1 +Lorentz | 30.21 | 21.91 | 16.68 | 14.93 | 14.42 | 14.06 | 13.89 |
| K2 +bend | 37.42 | 23.7 | 15.49 | 12.21 | 12.03 | 11.88 | 11.82 |
| K3a +process noise, filter only | 28.21 | 20.48 | 14.82 | 12.3 | 11.97 | 11.89 | 11.85 |
| K3b +process noise, RTS smoother | 27.68 | 20.63 | 14.81 | 12.31 | 11.97 | 11.89 | 11.85 |
| K3c +process noise, outside-in refit | 27.68 | 20.67 | 14.83 | 12.33 | 11.96 | 11.89 | 11.84 |
| K4 +material before first stub (RTS) | 27.2 | 20.58 | 14.8 | 12.32 | 11.97 | 11.89 | 11.85 |
| K4c material before first stub (outside-in) | 27.15 | 20.65 | 14.81 | 12.31 | 11.96 | 11.88 | 11.84 |
| X1 K4 scattering scale 0.5 | 27.97 | 20.27 | 14.85 | 12.33 | 12.01 | 11.89 | 11.85 |
| X2 K4 scattering scale 2 | 27.72 | 20.34 | 14.84 | 12.52 | 11.94 | 11.88 | 11.87 |
| X3 K4 with fixed seed pT in Q | 27.15 | 20.63 | 14.81 | 12.31 | 11.96 | 11.88 | 11.84 |
| X4 K4 seed prior 100x wider (variance) | 27.12 | 20.4 | 15.05 | 13.24 | 12.39 | 12.7 | 12.99 |
| X5 K4 no bend | 27.78 | 20.64 | 15.95 | 14.8 | 14.33 | 14.07 | 13.87 |
| X6 K3b no material before first stub, official unc. term kept | 27.78 | 20.71 | 14.82 | 12.38 | 12 | 11.9 | 11.85 |
| X4b K4 seed prior variance x100 | 27.36 | 20.23 | 14.82 | 12.31 | 11.99 | 11.89 | 12.08 |
| X4c K4 seed prior variance x0.01 | 28.4 | 20.45 | 14.81 | 12.31 | 11.97 | 11.88 | 11.84 |
| X4d K4 seed prior variance x1e4 | 27.39 | 20.25 | 14.81 | 12.36 | 12 | 11.89 | 12.1 |
| Z0 official-style stub covariance (phi,z diagonal) everywhere | 30.76 | 25.3 | 22.68 | 21.84 | 22.08 | 21.15 | 21.44 |
| Z1 official-style covariance for tilted barrel modules only | 29.7 | 24.65 | 20.07 | 17.99 | 17.89 | 17.36 | 17.67 |
| Z2 official-style covariance for disk modules only | 34.5 | 26.81 | 24.69 | 25.29 | 25.8 | 24.19 | 24.21 |
| S0 K4 linearised at the official KF output | 27.22 | 20.57 | 14.84 | 12.33 | 11.97 | 11.88 | 11.85 |
| S1 K0 default info linearised at the official KF output | 30.59 | 22.48 | 17.84 | 16.4 | 15.33 | 14.47 | 14.95 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result | 27.22 | 20.62 | 14.8 | 12.32 | 11.97 | 11.89 | 11.85 |
| P2 pre-kink 0.08 at 8cm | 27.27 | 20.74 | 14.81 | 12.34 | 11.97 | 11.88 | 11.84 |
| K0 default info + LUT | 30.05 | 22.12 | 17.98 | 16.56 | 15.4 | 14.63 | 14.84 |
| K1 +Lorentz + LUT | 29.71 | 21.87 | 16.78 | 14.8 | 14.71 | 14.11 | 13.93 |
| K2 +bend + LUT | 37.42 | 23.62 | 15.53 | 12.35 | 11.93 | 12.01 | 11.6 |
| K3a +process noise, filter only + LUT | 28.92 | 20.34 | 14.8 | 12.55 | 11.91 | 12.01 | 11.62 |
| K3b +process noise, RTS smoother + LUT | 27.82 | 20.55 | 14.84 | 12.54 | 11.92 | 12.02 | 11.62 |
| K3c +process noise, outside-in refit + LUT | 27.82 | 20.55 | 14.84 | 12.56 | 11.87 | 12.07 | 11.63 |
| K4 +material before first stub (RTS) + LUT | 27.81 | 20.59 | 14.8 | 12.53 | 11.91 | 12.02 | 11.63 |
| K4c material before first stub (outside-in) + LUT | 27.81 | 20.45 | 14.81 | 12.55 | 11.87 | 12.07 | 11.63 |
| X1 K4 scattering scale 0.5 + LUT | 28.54 | 20.69 | 14.95 | 12.48 | 11.88 | 12.03 | 11.59 |
| X2 K4 scattering scale 2 + LUT | 28.29 | 20.53 | 14.93 | 12.73 | 11.95 | 12.09 | 11.67 |
| X3 K4 with fixed seed pT in Q + LUT | 27.79 | 20.55 | 14.8 | 12.55 | 11.87 | 12.07 | 11.63 |
| X4 K4 seed prior 100x wider (variance) + LUT | 27.86 | 20.13 | 15.06 | 13.45 | 12.68 | 12.93 | 12.76 |
| X5 K4 no bend + LUT | 27.57 | 20.73 | 16.22 | 14.65 | 14.79 | 14.1 | 13.92 |
| X6 K3b no material before first stub, official unc. term kept + LUT | 27.79 | 20.67 | 14.85 | 12.48 | 11.96 | 12.02 | 11.63 |
| X4b K4 seed prior variance x100 + LUT | 28.03 | 20.36 | 14.81 | 12.61 | 11.94 | 12.16 | 11.87 |
| X4c K4 seed prior variance x0.01 + LUT | 28.71 | 20.64 | 14.82 | 12.53 | 11.94 | 12.08 | 11.63 |
| X4d K4 seed prior variance x1e4 + LUT | 28.02 | 20.32 | 14.84 | 12.65 | 11.97 | 12.15 | 11.93 |
| S0 K4 linearised at the official KF output + LUT | 27.82 | 20.61 | 14.81 | 12.5 | 11.89 | 12.01 | 11.62 |
| S1 K0 default info linearised at the official KF output + LUT | 29.94 | 22.15 | 18.01 | 16.56 | 15.37 | 14.65 | 14.9 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result + LUT | 27.78 | 20.52 | 14.8 | 12.53 | 11.91 | 12.02 | 11.63 |
| P2 pre-kink 0.08 at 8cm + LUT | 27.91 | 20.45 | 14.77 | 12.57 | 11.85 | 12.07 | 11.63 |

### mode beam, |eta| endcap, sel all: muons per bin 2-5: 757, 5-10: 1171, 10-30: 4725, 30-65: 1436, 65-100: 1349, 100-135: 1309, >=135: 2545


z0 [mm] 1 sigma

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 3.589 | 3.129 | 3.081 | 2.923 | 2.973 | 2.963 | 3.071 |
| official KF + LUT | 3.634 | 3.176 | 3.088 | 2.945 | 3.052 | 2.973 | 3.074 |
| P0 port float | 3.592 | 3.164 | 3.058 | 2.947 | 2.943 | 2.96 | 3.026 |
| P0 port quantised | 3.601 | 3.127 | 3.071 | 2.92 | 2.955 | 2.967 | 3.071 |
| P1 port float | 3.591 | 3.176 | 3.062 | 2.955 | 2.951 | 2.96 | 3.029 |
| P1 port quantised | 3.612 | 3.14 | 3.074 | 2.928 | 2.966 | 2.967 | 3.071 |
| P4 port float | 3.504 | 2.882 | 2.369 | 2.243 | 2.164 | 2.202 | 2.202 |
| P4 port quantised | 3.48 | 2.878 | 2.371 | 2.251 | 2.166 | 2.206 | 2.208 |
| K0 default info | 3.514 | 2.887 | 2.378 | 2.246 | 2.155 | 2.184 | 2.192 |
| K1 +Lorentz | 3.511 | 2.877 | 2.347 | 2.194 | 2.136 | 2.192 | 2.132 |
| K2 +bend | 5.443 | 3.267 | 2.16 | 1.846 | 1.807 | 1.816 | 1.824 |
| K3a +process noise, filter only | 3.522 | 2.638 | 2.079 | 1.839 | 1.816 | 1.823 | 1.825 |
| K3b +process noise, RTS smoother | 3.387 | 2.597 | 2.069 | 1.839 | 1.817 | 1.823 | 1.825 |
| K3c +process noise, outside-in refit | 3.402 | 2.604 | 2.07 | 1.839 | 1.81 | 1.821 | 1.825 |
| K4 +material before first stub (RTS) | 3.411 | 2.586 | 2.073 | 1.838 | 1.815 | 1.822 | 1.826 |
| K4c material before first stub (outside-in) | 3.407 | 2.586 | 2.075 | 1.837 | 1.809 | 1.821 | 1.825 |
| X1 K4 scattering scale 0.5 | 3.415 | 2.669 | 2.099 | 1.838 | 1.812 | 1.82 | 1.824 |
| X2 K4 scattering scale 2 | 3.493 | 2.565 | 2.08 | 1.82 | 1.821 | 1.824 | 1.826 |
| X3 K4 with fixed seed pT in Q | 3.413 | 2.584 | 2.076 | 1.837 | 1.809 | 1.821 | 1.825 |
| X4 K4 seed prior 100x wider (variance) | 3.405 | 2.577 | 2.099 | 1.927 | 1.927 | 1.955 | 1.984 |
| X5 K4 no bend | 3.482 | 2.678 | 2.326 | 2.186 | 2.136 | 2.178 | 2.131 |
| X6 K3b no material before first stub, official unc. term kept | 3.31 | 2.67 | 2.076 | 1.833 | 1.815 | 1.824 | 1.825 |
| X4b K4 seed prior variance x100 | 3.339 | 2.616 | 2.092 | 1.873 | 1.904 | 1.873 | 1.897 |
| X4c K4 seed prior variance x0.01 | 3.797 | 2.735 | 2.077 | 1.84 | 1.811 | 1.821 | 1.825 |
| X4d K4 seed prior variance x1e4 | 3.342 | 2.623 | 2.1 | 1.898 | 1.896 | 1.904 | 1.954 |
| Z0 official-style stub covariance (phi,z diagonal) everywhere | 3.629 | 3.164 | 3.053 | 2.949 | 2.944 | 2.966 | 3.027 |
| Z1 official-style covariance for tilted barrel modules only | 3.596 | 3.062 | 2.77 | 2.658 | 2.563 | 2.648 | 2.694 |
| Z2 official-style covariance for disk modules only | 3.879 | 3.524 | 3.453 | 3.372 | 3.407 | 3.377 | 3.533 |
| S0 K4 linearised at the official KF output | 3.407 | 2.587 | 2.075 | 1.835 | 1.823 | 1.819 | 1.826 |
| S1 K0 default info linearised at the official KF output | 3.524 | 2.881 | 2.379 | 2.253 | 2.157 | 2.188 | 2.194 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result | 3.393 | 2.587 | 2.073 | 1.838 | 1.815 | 1.822 | 1.826 |
| P2 pre-kink 0.08 at 8cm | 3.386 | 2.581 | 2.076 | 1.838 | 1.814 | 1.82 | 1.825 |
| K0 default info + LUT | 3.523 | 2.883 | 2.396 | 2.286 | 2.17 | 2.217 | 2.213 |
| K1 +Lorentz + LUT | 3.523 | 2.905 | 2.359 | 2.209 | 2.098 | 2.22 | 2.144 |
| K2 +bend + LUT | 5.455 | 3.285 | 2.187 | 1.855 | 1.819 | 1.799 | 1.833 |
| K3a +process noise, filter only + LUT | 3.541 | 2.65 | 2.117 | 1.841 | 1.821 | 1.797 | 1.833 |
| K3b +process noise, RTS smoother + LUT | 3.455 | 2.642 | 2.117 | 1.839 | 1.821 | 1.797 | 1.833 |
| K3c +process noise, outside-in refit + LUT | 3.439 | 2.643 | 2.114 | 1.836 | 1.815 | 1.793 | 1.832 |
| K4 +material before first stub (RTS) + LUT | 3.435 | 2.635 | 2.107 | 1.842 | 1.816 | 1.8 | 1.832 |
| K4c material before first stub (outside-in) + LUT | 3.447 | 2.629 | 2.105 | 1.834 | 1.814 | 1.795 | 1.832 |
| X1 K4 scattering scale 0.5 + LUT | 3.493 | 2.715 | 2.129 | 1.842 | 1.824 | 1.794 | 1.833 |
| X2 K4 scattering scale 2 + LUT | 3.397 | 2.643 | 2.096 | 1.83 | 1.804 | 1.804 | 1.832 |
| X3 K4 with fixed seed pT in Q + LUT | 3.438 | 2.635 | 2.105 | 1.834 | 1.814 | 1.796 | 1.832 |
| X4 K4 seed prior 100x wider (variance) + LUT | 3.394 | 2.646 | 2.116 | 1.972 | 1.92 | 1.979 | 2.004 |
| X5 K4 no bend + LUT | 3.499 | 2.68 | 2.32 | 2.209 | 2.105 | 2.233 | 2.143 |
| X6 K3b no material before first stub, official unc. term kept + LUT | 3.353 | 2.699 | 2.098 | 1.841 | 1.817 | 1.804 | 1.83 |
| X4b K4 seed prior variance x100 + LUT | 3.397 | 2.658 | 2.11 | 1.886 | 1.874 | 1.88 | 1.9 |
| X4c K4 seed prior variance x0.01 + LUT | 3.799 | 2.736 | 2.12 | 1.832 | 1.817 | 1.793 | 1.832 |
| X4d K4 seed prior variance x1e4 + LUT | 3.37 | 2.653 | 2.123 | 1.898 | 1.896 | 1.899 | 1.947 |
| S0 K4 linearised at the official KF output + LUT | 3.439 | 2.632 | 2.106 | 1.845 | 1.825 | 1.798 | 1.834 |
| S1 K0 default info linearised at the official KF output + LUT | 3.524 | 2.882 | 2.401 | 2.279 | 2.175 | 2.222 | 2.22 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result + LUT | 3.451 | 2.632 | 2.107 | 1.842 | 1.816 | 1.8 | 1.832 |
| P2 pre-kink 0.08 at 8cm + LUT | 3.454 | 2.629 | 2.11 | 1.839 | 1.813 | 1.798 | 1.834 |

phi [mrad] 1 sigma

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 1.712 | 0.8527 | 0.373 | 0.2153 | 0.176 | 0.1706 | 0.1561 |
| official KF + LUT | 1.537 | 0.7487 | 0.3326 | 0.2001 | 0.176 | 0.1779 | 0.1526 |
| P0 port float | 1.707 | 0.8549 | 0.3737 | 0.2127 | 0.174 | 0.1666 | 0.1531 |
| P0 port quantised | 1.707 | 0.8549 | 0.3737 | 0.2127 | 0.174 | 0.1666 | 0.1531 |
| P1 port float | 1.708 | 0.8557 | 0.3731 | 0.2114 | 0.1747 | 0.1666 | 0.154 |
| P1 port quantised | 1.708 | 0.8557 | 0.3731 | 0.2114 | 0.1747 | 0.1666 | 0.154 |
| P4 port float | 1.786 | 0.8582 | 0.3691 | 0.1901 | 0.1449 | 0.1332 | 0.1264 |
| P4 port quantised | 1.786 | 0.8582 | 0.3691 | 0.1901 | 0.1449 | 0.1332 | 0.1264 |
| K0 default info | 1.783 | 0.8529 | 0.3701 | 0.1901 | 0.1442 | 0.1345 | 0.1267 |
| K1 +Lorentz | 1.772 | 0.8593 | 0.3675 | 0.1921 | 0.1403 | 0.1278 | 0.1229 |
| K2 +bend | 1.925 | 0.9317 | 0.3656 | 0.1781 | 0.1228 | 0.1101 | 0.09787 |
| K3a +process noise, filter only | 3.238 | 1.353 | 0.4295 | 0.1846 | 0.1231 | 0.1099 | 0.0976 |
| K3b +process noise, RTS smoother | 1.988 | 0.9553 | 0.3642 | 0.1776 | 0.1226 | 0.1102 | 0.09765 |
| K3c +process noise, outside-in refit | 1.99 | 0.9544 | 0.3646 | 0.1783 | 0.1223 | 0.1101 | 0.09779 |
| K4 +material before first stub (RTS) | 1.62 | 0.7954 | 0.3463 | 0.1742 | 0.1236 | 0.1101 | 0.09788 |
| K4c material before first stub (outside-in) | 1.629 | 0.7988 | 0.3471 | 0.174 | 0.1238 | 0.1099 | 0.09801 |
| X1 K4 scattering scale 0.5 | 1.646 | 0.8185 | 0.3526 | 0.1757 | 0.1231 | 0.1103 | 0.09777 |
| X2 K4 scattering scale 2 | 1.601 | 0.7947 | 0.3384 | 0.1736 | 0.1245 | 0.1094 | 0.09794 |
| X3 K4 with fixed seed pT in Q | 1.63 | 0.7976 | 0.347 | 0.174 | 0.1238 | 0.1099 | 0.09801 |
| X4 K4 seed prior 100x wider (variance) | 1.672 | 0.9263 | 0.4692 | 0.2667 | 0.2108 | 0.1974 | 0.1874 |
| X5 K4 no bend | 1.623 | 0.8173 | 0.3602 | 0.1902 | 0.1407 | 0.1275 | 0.1227 |
| X6 K3b no material before first stub, official unc. term kept | 1.942 | 0.9357 | 0.3634 | 0.1778 | 0.1232 | 0.1098 | 0.09762 |
| X4b K4 seed prior variance x100 | 1.598 | 0.8116 | 0.3536 | 0.1794 | 0.1277 | 0.1157 | 0.1005 |
| X4c K4 seed prior variance x0.01 | 1.767 | 0.8411 | 0.3482 | 0.1739 | 0.1239 | 0.1099 | 0.09798 |
| X4d K4 seed prior variance x1e4 | 1.633 | 0.8207 | 0.3628 | 0.1822 | 0.1298 | 0.1217 | 0.1042 |
| Z0 official-style stub covariance (phi,z diagonal) everywhere | 2.204 | 1.118 | 0.6032 | 0.482 | 0.4561 | 0.4632 | 0.4525 |
| Z1 official-style covariance for tilted barrel modules only | 1.709 | 0.835 | 0.3697 | 0.2013 | 0.1617 | 0.1539 | 0.1403 |
| Z2 official-style covariance for disk modules only | 2.28 | 1.197 | 0.6379 | 0.5176 | 0.5018 | 0.4835 | 0.477 |
| S0 K4 linearised at the official KF output | 1.623 | 0.795 | 0.3462 | 0.1739 | 0.1236 | 0.1102 | 0.09796 |
| S1 K0 default info linearised at the official KF output | 1.781 | 0.8528 | 0.3702 | 0.1901 | 0.1442 | 0.1346 | 0.1267 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result | 1.624 | 0.7952 | 0.3464 | 0.1742 | 0.1236 | 0.1101 | 0.09788 |
| P2 pre-kink 0.08 at 8cm | 1.622 | 0.8027 | 0.3489 | 0.1749 | 0.1238 | 0.1101 | 0.098 |
| K0 default info + LUT | 1.526 | 0.7524 | 0.3211 | 0.1782 | 0.1349 | 0.1332 | 0.1223 |
| K1 +Lorentz + LUT | 1.535 | 0.7377 | 0.3198 | 0.1811 | 0.1356 | 0.1325 | 0.1208 |
| K2 +bend + LUT | 1.662 | 0.8 | 0.3117 | 0.158 | 0.114 | 0.1114 | 0.09357 |
| K3a +process noise, filter only + LUT | 2.248 | 1.047 | 0.3486 | 0.1611 | 0.1149 | 0.1115 | 0.09353 |
| K3b +process noise, RTS smoother + LUT | 1.612 | 0.7801 | 0.31 | 0.159 | 0.1131 | 0.1119 | 0.0935 |
| K3c +process noise, outside-in refit + LUT | 1.606 | 0.7783 | 0.3108 | 0.1597 | 0.1129 | 0.1119 | 0.09348 |
| K4 +material before first stub (RTS) + LUT | 1.457 | 0.7146 | 0.3011 | 0.1586 | 0.1128 | 0.1124 | 0.09353 |
| K4c material before first stub (outside-in) + LUT | 1.43 | 0.7159 | 0.3016 | 0.1591 | 0.1128 | 0.112 | 0.09333 |
| X1 K4 scattering scale 0.5 + LUT | 1.457 | 0.7305 | 0.3055 | 0.1594 | 0.1134 | 0.112 | 0.09352 |
| X2 K4 scattering scale 2 + LUT | 1.463 | 0.7119 | 0.3014 | 0.1566 | 0.1127 | 0.1112 | 0.09311 |
| X3 K4 with fixed seed pT in Q + LUT | 1.453 | 0.7177 | 0.3016 | 0.1591 | 0.1128 | 0.112 | 0.09332 |
| X4 K4 seed prior 100x wider (variance) + LUT | 1.439 | 0.7766 | 0.3734 | 0.2317 | 0.2063 | 0.2016 | 0.1738 |
| X5 K4 no bend + LUT | 1.441 | 0.7018 | 0.3173 | 0.1783 | 0.1352 | 0.1321 | 0.12 |
| X6 K3b no material before first stub, official unc. term kept + LUT | 1.609 | 0.7853 | 0.3111 | 0.1594 | 0.1136 | 0.1118 | 0.09355 |
| X4b K4 seed prior variance x100 + LUT | 1.454 | 0.7417 | 0.3039 | 0.1633 | 0.1191 | 0.1149 | 0.09738 |
| X4c K4 seed prior variance x0.01 + LUT | 1.558 | 0.7388 | 0.3037 | 0.1592 | 0.1129 | 0.1121 | 0.09342 |
| X4d K4 seed prior variance x1e4 + LUT | 1.454 | 0.7371 | 0.3131 | 0.1656 | 0.1247 | 0.1206 | 0.1001 |
| S0 K4 linearised at the official KF output + LUT | 1.435 | 0.7102 | 0.3012 | 0.1584 | 0.1128 | 0.1124 | 0.09341 |
| S1 K0 default info linearised at the official KF output + LUT | 1.525 | 0.7528 | 0.3209 | 0.1782 | 0.1354 | 0.1333 | 0.1225 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result + LUT | 1.438 | 0.7095 | 0.301 | 0.1585 | 0.1128 | 0.1124 | 0.09353 |
| P2 pre-kink 0.08 at 8cm + LUT | 1.44 | 0.7148 | 0.3018 | 0.1591 | 0.1128 | 0.1123 | 0.09347 |

pt [%] 1 sigma

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 1.908 | 1.885 | 2.097 | 2.887 | 4.664 | 6.288 | 8.147 |
| official KF + LUT | 1.823 | 1.837 | 2.018 | 2.824 | 4.532 | 6.349 | 7.781 |
| P0 port float | 1.898 | 1.885 | 2.068 | 2.813 | 4.526 | 5.992 | 7.875 |
| P0 port quantised | 1.897 | 1.884 | 2.064 | 2.848 | 4.478 | 5.947 | 8.015 |
| P1 port float | 1.903 | 1.884 | 2.068 | 2.818 | 4.542 | 5.91 | 7.881 |
| P1 port quantised | 1.908 | 1.882 | 2.068 | 2.868 | 4.495 | 5.995 | 8.016 |
| P4 port float | 1.918 | 1.899 | 1.966 | 2.516 | 3.761 | 4.867 | 6.576 |
| P4 port quantised | 1.917 | 1.9 | 1.965 | 2.488 | 3.78 | 4.952 | 6.604 |
| K0 default info | 1.916 | 1.898 | 1.964 | 2.462 | 3.678 | 4.779 | 6.546 |
| K1 +Lorentz | 1.915 | 1.883 | 1.965 | 2.463 | 3.641 | 4.594 | 6.384 |
| K2 +bend | 1.847 | 1.781 | 1.869 | 2.218 | 3.053 | 3.931 | 4.798 |
| K3a +process noise, filter only | 1.77 | 1.731 | 1.83 | 2.195 | 3.002 | 3.93 | 4.803 |
| K3b +process noise, RTS smoother | 1.77 | 1.731 | 1.83 | 2.195 | 3.002 | 3.93 | 4.803 |
| K3c +process noise, outside-in refit | 1.776 | 1.73 | 1.825 | 2.199 | 3.004 | 3.95 | 4.802 |
| K4 +material before first stub (RTS) | 1.827 | 1.745 | 1.835 | 2.191 | 2.991 | 3.951 | 4.798 |
| K4c material before first stub (outside-in) | 1.795 | 1.748 | 1.832 | 2.206 | 3.006 | 3.961 | 4.802 |
| X1 K4 scattering scale 0.5 | 1.808 | 1.759 | 1.823 | 2.204 | 3.033 | 3.93 | 4.813 |
| X2 K4 scattering scale 2 | 1.811 | 1.774 | 1.853 | 2.201 | 2.996 | 4.018 | 4.807 |
| X3 K4 with fixed seed pT in Q | 1.83 | 1.743 | 1.831 | 2.206 | 3.005 | 3.961 | 4.802 |
| X4 K4 seed prior 100x wider (variance) | 1.787 | 1.786 | 2.022 | 2.943 | 4.803 | 6.222 | 8.383 |
| X5 K4 no bend | 1.81 | 1.775 | 1.905 | 2.464 | 3.65 | 4.622 | 6.398 |
| X6 K3b no material before first stub, official unc. term kept | 1.805 | 1.754 | 1.842 | 2.193 | 3.028 | 3.929 | 4.807 |
| X4b K4 seed prior variance x100 | 1.78 | 1.808 | 1.969 | 2.534 | 3.767 | 4.971 | 6.204 |
| X4c K4 seed prior variance x0.01 | 1.786 | 1.745 | 1.827 | 2.21 | 3.007 | 3.962 | 4.81 |
| X4d K4 seed prior variance x1e4 | 1.824 | 1.821 | 2.078 | 2.738 | 4.262 | 5.84 | 7.137 |
| Z0 official-style stub covariance (phi,z diagonal) everywhere | 2.724 | 3.056 | 4.08 | 8.325 | 14.35 | 19.69 | 29.59 |
| Z1 official-style covariance for tilted barrel modules only | 1.9 | 1.924 | 2.049 | 2.732 | 4.07 | 5.393 | 7.312 |
| Z2 official-style covariance for disk modules only | 2.803 | 3.13 | 4.209 | 8.45 | 15.07 | 20.39 | 31.09 |
| S0 K4 linearised at the official KF output | 1.822 | 1.744 | 1.832 | 2.189 | 2.995 | 3.958 | 4.807 |
| S1 K0 default info linearised at the official KF output | 1.921 | 1.897 | 1.965 | 2.462 | 3.685 | 4.784 | 6.545 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result | 1.824 | 1.738 | 1.836 | 2.191 | 2.991 | 3.95 | 4.798 |
| P2 pre-kink 0.08 at 8cm | 1.814 | 1.752 | 1.828 | 2.199 | 3.003 | 3.944 | 4.79 |
| K0 default info + LUT | 1.836 | 1.853 | 1.898 | 2.417 | 3.632 | 4.651 | 6.096 |
| K1 +Lorentz + LUT | 1.818 | 1.822 | 1.906 | 2.412 | 3.553 | 4.601 | 6.007 |
| K2 +bend + LUT | 1.827 | 1.755 | 1.821 | 2.225 | 2.916 | 3.853 | 4.733 |
| K3a +process noise, filter only + LUT | 1.687 | 1.712 | 1.781 | 2.19 | 2.913 | 3.891 | 4.718 |
| K3b +process noise, RTS smoother + LUT | 1.689 | 1.713 | 1.781 | 2.19 | 2.913 | 3.891 | 4.718 |
| K3c +process noise, outside-in refit + LUT | 1.699 | 1.7 | 1.772 | 2.196 | 2.918 | 3.866 | 4.724 |
| K4 +material before first stub (RTS) + LUT | 1.681 | 1.721 | 1.776 | 2.212 | 2.911 | 3.88 | 4.719 |
| K4c material before first stub (outside-in) + LUT | 1.687 | 1.711 | 1.771 | 2.224 | 2.911 | 3.872 | 4.732 |
| X1 K4 scattering scale 0.5 + LUT | 1.688 | 1.679 | 1.763 | 2.196 | 2.904 | 3.855 | 4.728 |
| X2 K4 scattering scale 2 + LUT | 1.664 | 1.729 | 1.798 | 2.208 | 2.937 | 3.9 | 4.72 |
| X3 K4 with fixed seed pT in Q + LUT | 1.671 | 1.714 | 1.77 | 2.223 | 2.91 | 3.872 | 4.732 |
| X4 K4 seed prior 100x wider (variance) + LUT | 1.711 | 1.744 | 1.947 | 2.781 | 4.55 | 6.442 | 7.495 |
| X5 K4 no bend + LUT | 1.679 | 1.687 | 1.848 | 2.441 | 3.565 | 4.623 | 6.008 |
| X6 K3b no material before first stub, official unc. term kept + LUT | 1.683 | 1.686 | 1.791 | 2.2 | 2.915 | 3.888 | 4.727 |
| X4b K4 seed prior variance x100 + LUT | 1.733 | 1.779 | 1.905 | 2.407 | 3.688 | 4.88 | 5.717 |
| X4c K4 seed prior variance x0.01 + LUT | 1.714 | 1.683 | 1.773 | 2.225 | 2.915 | 3.88 | 4.735 |
| X4d K4 seed prior variance x1e4 + LUT | 1.712 | 1.783 | 2 | 2.632 | 4.228 | 5.835 | 6.506 |
| S0 K4 linearised at the official KF output + LUT | 1.678 | 1.723 | 1.776 | 2.211 | 2.913 | 3.894 | 4.721 |
| S1 K0 default info linearised at the official KF output + LUT | 1.836 | 1.858 | 1.899 | 2.415 | 3.632 | 4.654 | 6.099 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result + LUT | 1.663 | 1.72 | 1.774 | 2.21 | 2.911 | 3.88 | 4.719 |
| P2 pre-kink 0.08 at 8cm + LUT | 1.654 | 1.725 | 1.766 | 2.211 | 2.908 | 3.861 | 4.738 |

eta [1e-4] 1 sigma

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 34.88 | 24.22 | 19.48 | 18.96 | 18.22 | 18.24 | 19.27 |
| official KF + LUT | 34 | 24.8 | 19.68 | 19.2 | 18.54 | 18.64 | 19.33 |
| P0 port float | 34.9 | 24.13 | 19.53 | 18.87 | 18.57 | 18.56 | 19.23 |
| P0 port quantised | 34.69 | 24.2 | 19.53 | 18.92 | 18.34 | 18.29 | 19.11 |
| P1 port float | 34.9 | 24.15 | 19.56 | 18.88 | 18.58 | 18.59 | 19.29 |
| P1 port quantised | 34.67 | 24.26 | 19.57 | 18.92 | 18.34 | 18.37 | 19.21 |
| P4 port float | 33.78 | 22.45 | 16.44 | 14.65 | 13.91 | 14.21 | 14.28 |
| P4 port quantised | 33.47 | 22.74 | 16.45 | 14.61 | 14.3 | 14.28 | 14.23 |
| K0 default info | 33.59 | 22.55 | 16.41 | 14.53 | 13.82 | 13.98 | 14 |
| K1 +Lorentz | 33.93 | 22.54 | 16.31 | 14.33 | 14.05 | 14.01 | 13.88 |
| K2 +bend | 42.37 | 24.61 | 15.12 | 12.24 | 12.03 | 11.67 | 12.1 |
| K3a +process noise, filter only | 34.18 | 21.3 | 14.75 | 12.23 | 12.09 | 11.7 | 12.09 |
| K3b +process noise, RTS smoother | 33.5 | 21.18 | 14.76 | 12.24 | 12.1 | 11.7 | 12.09 |
| K3c +process noise, outside-in refit | 33.66 | 21.17 | 14.72 | 12.25 | 12.06 | 11.7 | 12.1 |
| K4 +material before first stub (RTS) | 33.32 | 21.15 | 14.76 | 12.27 | 12.11 | 11.7 | 12.08 |
| K4c material before first stub (outside-in) | 33.23 | 21.18 | 14.74 | 12.27 | 12.06 | 11.7 | 12.09 |
| X1 K4 scattering scale 0.5 | 35.11 | 21.63 | 14.83 | 12.17 | 12.04 | 11.69 | 12.11 |
| X2 K4 scattering scale 2 | 33.19 | 21.13 | 14.76 | 12.38 | 12.15 | 11.7 | 12.1 |
| X3 K4 with fixed seed pT in Q | 33.4 | 21.16 | 14.71 | 12.27 | 12.06 | 11.7 | 12.09 |
| X4 K4 seed prior 100x wider (variance) | 33.75 | 21.24 | 14.83 | 12.77 | 12.79 | 12.56 | 12.97 |
| X5 K4 no bend | 34.16 | 21.63 | 16.09 | 14.44 | 14.09 | 14.02 | 13.88 |
| X6 K3b no material before first stub, official unc. term kept | 33.42 | 21.56 | 14.67 | 12.26 | 12.08 | 11.68 | 12.12 |
| X4b K4 seed prior variance x100 | 33.58 | 21.39 | 14.8 | 12.42 | 12.35 | 12.31 | 12.44 |
| X4c K4 seed prior variance x0.01 | 37.48 | 21.88 | 14.84 | 12.27 | 12.06 | 11.68 | 12.09 |
| X4d K4 seed prior variance x1e4 | 33.61 | 21.55 | 14.82 | 12.5 | 12.5 | 12.41 | 12.73 |
| Z0 official-style stub covariance (phi,z diagonal) everywhere | 34.79 | 24.15 | 19.54 | 18.87 | 18.59 | 18.55 | 19.23 |
| Z1 official-style covariance for tilted barrel modules only | 34.37 | 23.94 | 17.79 | 16.49 | 15.91 | 16.26 | 16.18 |
| Z2 official-style covariance for disk modules only | 35.57 | 26.88 | 22.06 | 20.83 | 20.38 | 20.8 | 21.48 |
| S0 K4 linearised at the official KF output | 33.15 | 21.12 | 14.75 | 12.28 | 12.1 | 11.69 | 12.08 |
| S1 K0 default info linearised at the official KF output | 33.63 | 22.56 | 16.43 | 14.56 | 13.82 | 13.98 | 13.99 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result | 33.18 | 21.17 | 14.75 | 12.27 | 12.11 | 11.7 | 12.08 |
| P2 pre-kink 0.08 at 8cm | 33.7 | 21.18 | 14.76 | 12.26 | 12.06 | 11.69 | 12.1 |
| K0 default info + LUT | 34.13 | 22.69 | 16.37 | 14.47 | 14.07 | 14.29 | 14.21 |
| K1 +Lorentz + LUT | 33.7 | 23.07 | 16.4 | 14.38 | 14.06 | 14.02 | 13.79 |
| K2 +bend + LUT | 42.99 | 24.47 | 15.19 | 12.28 | 12.12 | 11.7 | 11.94 |
| K3a +process noise, filter only + LUT | 34.32 | 21.64 | 14.84 | 12.31 | 12.23 | 11.75 | 11.95 |
| K3b +process noise, RTS smoother + LUT | 33.98 | 21.42 | 14.84 | 12.32 | 12.18 | 11.75 | 11.95 |
| K3c +process noise, outside-in refit + LUT | 34 | 21.55 | 14.82 | 12.22 | 12.21 | 11.78 | 11.98 |
| K4 +material before first stub (RTS) + LUT | 33.7 | 21.47 | 14.77 | 12.31 | 12.2 | 11.76 | 11.98 |
| K4c material before first stub (outside-in) + LUT | 33.8 | 21.45 | 14.78 | 12.25 | 12.19 | 11.79 | 11.98 |
| X1 K4 scattering scale 0.5 + LUT | 34.52 | 21.91 | 14.88 | 12.3 | 12.21 | 11.73 | 11.95 |
| X2 K4 scattering scale 2 + LUT | 33.08 | 21.54 | 14.64 | 12.32 | 12.2 | 11.78 | 11.97 |
| X3 K4 with fixed seed pT in Q + LUT | 33.72 | 21.44 | 14.79 | 12.25 | 12.19 | 11.79 | 11.98 |
| X4 K4 seed prior 100x wider (variance) + LUT | 34.2 | 21.74 | 14.86 | 12.76 | 12.92 | 12.66 | 13.02 |
| X5 K4 no bend + LUT | 34.1 | 21.97 | 16.25 | 14.46 | 14.07 | 14.02 | 13.78 |
| X6 K3b no material before first stub, official unc. term kept + LUT | 33.36 | 22.06 | 14.73 | 12.25 | 12.16 | 11.77 | 11.97 |
| X4b K4 seed prior variance x100 + LUT | 33.9 | 21.85 | 14.72 | 12.44 | 12.59 | 12.42 | 12.42 |
| X4c K4 seed prior variance x0.01 + LUT | 37.49 | 21.92 | 14.86 | 12.25 | 12.19 | 11.79 | 11.98 |
| X4d K4 seed prior variance x1e4 + LUT | 33.29 | 21.91 | 14.78 | 12.65 | 12.73 | 12.49 | 12.75 |
| S0 K4 linearised at the official KF output + LUT | 33.79 | 21.5 | 14.77 | 12.31 | 12.18 | 11.75 | 11.97 |
| S1 K0 default info linearised at the official KF output + LUT | 34.06 | 22.66 | 16.39 | 14.47 | 13.95 | 14.32 | 14.24 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result + LUT | 33.78 | 21.5 | 14.76 | 12.31 | 12.2 | 11.76 | 11.98 |
| P2 pre-kink 0.08 at 8cm + LUT | 33.85 | 21.39 | 14.75 | 12.21 | 12.2 | 11.77 | 11.97 |

### mode free, |eta| all, sel all: muons per bin 2-5: 2183, 5-10: 3558, 10-30: 14071, 30-65: 4178, 65-100: 4158, 100-135: 3918, >=135: 7550


d0 [um] 1 sigma

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 471.1 | 262.2 | 166.8 | 139.1 | 136.2 | 133.4 | 133.8 |
| official KF + LUT | 437.2 | 247 | 162 | 141.7 | 141.1 | 126.2 | 123.8 |
| P0 port float | 489.2 | 263.5 | 166.6 | 140.3 | 134.9 | 132.1 | 131.5 |
| P0 port quantised | 490.8 | 263.3 | 166.6 | 139.4 | 135.5 | 132.5 | 132.6 |
| P1 port float | 488.7 | 264.2 | 166.6 | 140.1 | 135.4 | 131.9 | 131 |
| P1 port quantised | 491.1 | 263.6 | 166.4 | 138.7 | 135.5 | 132.1 | 132.3 |
| P4 port float | 483.1 | 261.2 | 157.4 | 131.9 | 125.4 | 123.8 | 124.2 |
| P4 port quantised | 486.6 | 261.3 | 158.2 | 132.2 | 125.6 | 124.3 | 125.6 |
| K0 default info | 478.4 | 262.1 | 157.4 | 131.7 | 125 | 123.7 | 123.5 |
| K1 +Lorentz | 469.8 | 246.5 | 133.7 | 101.9 | 90.19 | 89.71 | 89.09 |
| K2 +bend | 528.2 | 257.4 | 123.7 | 82.51 | 73.84 | 73.1 | 70.05 |
| K3a +process noise, filter only | 606.3 | 280.1 | 126.4 | 82.52 | 73.61 | 72.77 | 69.97 |
| K3b +process noise, RTS smoother | 469.5 | 240.2 | 121.6 | 82.58 | 73.97 | 72.9 | 70.02 |
| K3c +process noise, outside-in refit | 471.4 | 240.5 | 121.8 | 82.71 | 74.11 | 72.92 | 70.05 |
| K4 +material before first stub (RTS) | 468.6 | 240.3 | 121.6 | 82.58 | 73.97 | 72.9 | 70.02 |
| K4c material before first stub (outside-in) | 471.4 | 240.5 | 121.8 | 82.71 | 74.11 | 72.92 | 70.05 |
| X1 K4 scattering scale 0.5 | 478.4 | 244.4 | 122.7 | 82.76 | 73.84 | 72.9 | 69.99 |
| X2 K4 scattering scale 2 | 475.7 | 237.2 | 121.5 | 82.72 | 73.9 | 73.08 | 70.09 |
| X3 K4 with fixed seed pT in Q | 469.9 | 240.8 | 121.8 | 82.71 | 74.1 | 72.92 | 70.05 |
| X4 K4 seed prior 100x wider (variance) | 468.5 | 241.5 | 122.8 | 83.91 | 75.16 | 76.29 | 72.83 |
| X5 K4 no bend | 478.1 | 250.3 | 134.3 | 101.1 | 90.38 | 90 | 89.01 |
| X6 K3b no material before first stub, official unc. term kept | 478.3 | 240 | 122.3 | 82.21 | 73.77 | 73.12 | 70.11 |
| X4b K4 seed prior variance x100 | 468.5 | 241.5 | 122.8 | 83.91 | 75.16 | 76.29 | 72.83 |
| X4c K4 seed prior variance x0.01 | 483.5 | 241.4 | 121.8 | 82.73 | 74.05 | 72.93 | 70.03 |
| X4d K4 seed prior variance x1e4 | 467.9 | 242.9 | 126.6 | 89.69 | 82.35 | 84.48 | 79.24 |
| Z0 official-style stub covariance (phi,z diagonal) everywhere | 840.5 | 411.3 | 268.7 | 273.8 | 249.7 | 256.3 | 264 |
| Z1 official-style covariance for tilted barrel modules only | 480.2 | 262.3 | 164.1 | 139.3 | 131 | 130.7 | 128.4 |
| Z2 official-style covariance for disk modules only | 842 | 426.4 | 289 | 304.3 | 268.7 | 275.3 | 282.5 |
| S0 K4 linearised at the official KF output | 468.2 | 239.6 | 121.6 | 82.46 | 74.06 | 72.9 | 70.32 |
| S1 K0 default info linearised at the official KF output | 477.6 | 261 | 157.7 | 132.1 | 125.1 | 124.2 | 123.6 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result | 473.1 | 240 | 121.7 | 82.58 | 73.96 | 72.9 | 70.02 |
| P2 pre-kink 0.08 at 8cm | 469.5 | 240.2 | 121.7 | 82.69 | 74.09 | 72.91 | 70.04 |
| K0 default info + LUT | 431 | 239.1 | 150.5 | 132.1 | 130.3 | 121.4 | 113 |
| K1 +Lorentz + LUT | 426.2 | 226.8 | 125.7 | 99.06 | 92.18 | 87.79 | 84.95 |
| K2 +bend + LUT | 457.5 | 221.7 | 113.7 | 81.35 | 75.33 | 72.61 | 66.92 |
| K3a +process noise, filter only + LUT | 507.9 | 241.4 | 115.4 | 81.27 | 74.87 | 72.48 | 66.9 |
| K3b +process noise, RTS smoother + LUT | 404.1 | 210.5 | 111.8 | 81.4 | 75.05 | 72.78 | 66.85 |
| K3c +process noise, outside-in refit + LUT | 402.2 | 210.4 | 111.5 | 81.45 | 74.97 | 72.84 | 66.94 |
| K4 +material before first stub (RTS) + LUT | 404.1 | 210.5 | 111.8 | 81.4 | 75.05 | 72.78 | 66.85 |
| K4c material before first stub (outside-in) + LUT | 402.2 | 210.4 | 111.5 | 81.45 | 74.97 | 72.84 | 66.94 |
| X1 K4 scattering scale 0.5 + LUT | 409.4 | 211.9 | 111.9 | 81.2 | 74.79 | 72.76 | 66.85 |
| X2 K4 scattering scale 2 + LUT | 405.6 | 210.5 | 112.1 | 81.34 | 75.25 | 72.86 | 66.89 |
| X3 K4 with fixed seed pT in Q + LUT | 403.9 | 210.2 | 111.6 | 81.45 | 74.97 | 72.84 | 66.94 |
| X4 K4 seed prior 100x wider (variance) + LUT | 406.4 | 210.6 | 112.6 | 83.49 | 76.58 | 76.07 | 69.71 |
| X5 K4 no bend + LUT | 415.6 | 223.3 | 125.8 | 99.12 | 92.42 | 87.89 | 85.03 |
| X6 K3b no material before first stub, official unc. term kept + LUT | 409.5 | 211.3 | 112.9 | 81.57 | 75.5 | 72.63 | 66.92 |
| X4b K4 seed prior variance x100 + LUT | 406.4 | 210.6 | 112.6 | 83.49 | 76.58 | 76.07 | 69.71 |
| X4c K4 seed prior variance x0.01 + LUT | 418.2 | 212.7 | 111.9 | 81.18 | 74.91 | 72.81 | 66.93 |
| X4d K4 seed prior variance x1e4 + LUT | 406.9 | 213.5 | 117.3 | 89.67 | 82.5 | 83.24 | 78.03 |
| S0 K4 linearised at the official KF output + LUT | 403.8 | 210.5 | 111.7 | 81.47 | 74.99 | 72.87 | 66.99 |
| S1 K0 default info linearised at the official KF output + LUT | 425.6 | 240.3 | 150.9 | 132.7 | 130 | 122.2 | 113.1 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result + LUT | 402.3 | 210.5 | 111.8 | 81.4 | 75.05 | 72.76 | 66.94 |
| P2 pre-kink 0.08 at 8cm + LUT | 404.6 | 210.9 | 111.5 | 81.37 | 74.96 | 72.84 | 66.94 |

z0 [mm] 1 sigma

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 1.916 | 1.824 | 1.754 | 1.767 | 1.734 | 1.698 | 1.753 |
| official KF + LUT | 1.899 | 1.846 | 1.779 | 1.791 | 1.717 | 1.694 | 1.758 |
| P0 port float | 1.912 | 1.817 | 1.745 | 1.766 | 1.697 | 1.685 | 1.727 |
| P0 port quantised | 1.919 | 1.827 | 1.752 | 1.765 | 1.732 | 1.695 | 1.75 |
| P1 port float | 1.899 | 1.819 | 1.746 | 1.766 | 1.697 | 1.684 | 1.728 |
| P1 port quantised | 1.922 | 1.829 | 1.752 | 1.767 | 1.734 | 1.695 | 1.752 |
| P4 port float | 1.855 | 1.684 | 1.525 | 1.572 | 1.485 | 1.498 | 1.517 |
| P4 port quantised | 1.861 | 1.712 | 1.547 | 1.562 | 1.491 | 1.524 | 1.523 |
| K0 default info | 1.852 | 1.679 | 1.529 | 1.573 | 1.468 | 1.499 | 1.516 |
| K1 +Lorentz | 1.847 | 1.659 | 1.504 | 1.496 | 1.434 | 1.472 | 1.47 |
| K2 +bend | 1.982 | 1.575 | 1.389 | 1.365 | 1.318 | 1.357 | 1.33 |
| K3a +process noise, filter only | 1.824 | 1.545 | 1.382 | 1.367 | 1.317 | 1.358 | 1.329 |
| K3b +process noise, RTS smoother | 1.749 | 1.554 | 1.383 | 1.367 | 1.316 | 1.357 | 1.33 |
| K3c +process noise, outside-in refit | 1.76 | 1.555 | 1.38 | 1.37 | 1.317 | 1.358 | 1.33 |
| K4 +material before first stub (RTS) | 1.749 | 1.554 | 1.383 | 1.367 | 1.316 | 1.357 | 1.33 |
| K4c material before first stub (outside-in) | 1.76 | 1.555 | 1.38 | 1.37 | 1.317 | 1.358 | 1.33 |
| X1 K4 scattering scale 0.5 | 1.764 | 1.552 | 1.381 | 1.366 | 1.315 | 1.358 | 1.33 |
| X2 K4 scattering scale 2 | 1.784 | 1.57 | 1.396 | 1.37 | 1.317 | 1.358 | 1.33 |
| X3 K4 with fixed seed pT in Q | 1.763 | 1.552 | 1.38 | 1.37 | 1.317 | 1.358 | 1.33 |
| X4 K4 seed prior 100x wider (variance) | 1.77 | 1.549 | 1.401 | 1.388 | 1.328 | 1.371 | 1.354 |
| X5 K4 no bend | 1.754 | 1.615 | 1.478 | 1.487 | 1.431 | 1.471 | 1.472 |
| X6 K3b no material before first stub, official unc. term kept | 1.77 | 1.568 | 1.396 | 1.371 | 1.32 | 1.357 | 1.329 |
| X4b K4 seed prior variance x100 | 1.77 | 1.549 | 1.401 | 1.388 | 1.328 | 1.371 | 1.354 |
| X4c K4 seed prior variance x0.01 | 1.789 | 1.545 | 1.382 | 1.367 | 1.317 | 1.357 | 1.33 |
| X4d K4 seed prior variance x1e4 | 1.802 | 1.574 | 1.45 | 1.471 | 1.375 | 1.423 | 1.418 |
| Z0 official-style stub covariance (phi,z diagonal) everywhere | 1.914 | 1.818 | 1.747 | 1.765 | 1.696 | 1.683 | 1.729 |
| Z1 official-style covariance for tilted barrel modules only | 1.853 | 1.738 | 1.638 | 1.636 | 1.557 | 1.615 | 1.614 |
| Z2 official-style covariance for disk modules only | 2.001 | 1.91 | 1.936 | 2.1 | 2.061 | 1.995 | 2.073 |
| S0 K4 linearised at the official KF output | 1.749 | 1.549 | 1.382 | 1.366 | 1.318 | 1.358 | 1.331 |
| S1 K0 default info linearised at the official KF output | 1.846 | 1.682 | 1.529 | 1.574 | 1.471 | 1.499 | 1.518 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result | 1.751 | 1.553 | 1.383 | 1.367 | 1.316 | 1.357 | 1.329 |
| P2 pre-kink 0.08 at 8cm | 1.762 | 1.554 | 1.38 | 1.37 | 1.317 | 1.358 | 1.33 |
| K0 default info + LUT | 1.821 | 1.697 | 1.542 | 1.561 | 1.475 | 1.527 | 1.534 |
| K1 +Lorentz + LUT | 1.864 | 1.678 | 1.513 | 1.509 | 1.431 | 1.474 | 1.49 |
| K2 +bend + LUT | 1.981 | 1.589 | 1.402 | 1.367 | 1.309 | 1.365 | 1.356 |
| K3a +process noise, filter only + LUT | 1.806 | 1.558 | 1.392 | 1.373 | 1.306 | 1.367 | 1.357 |
| K3b +process noise, RTS smoother + LUT | 1.782 | 1.568 | 1.391 | 1.373 | 1.306 | 1.367 | 1.357 |
| K3c +process noise, outside-in refit + LUT | 1.777 | 1.565 | 1.393 | 1.372 | 1.306 | 1.367 | 1.358 |
| K4 +material before first stub (RTS) + LUT | 1.782 | 1.568 | 1.391 | 1.373 | 1.306 | 1.367 | 1.357 |
| K4c material before first stub (outside-in) + LUT | 1.777 | 1.565 | 1.393 | 1.372 | 1.306 | 1.367 | 1.358 |
| X1 K4 scattering scale 0.5 + LUT | 1.78 | 1.559 | 1.388 | 1.371 | 1.306 | 1.366 | 1.357 |
| X2 K4 scattering scale 2 + LUT | 1.785 | 1.585 | 1.406 | 1.374 | 1.31 | 1.367 | 1.36 |
| X3 K4 with fixed seed pT in Q + LUT | 1.783 | 1.565 | 1.393 | 1.372 | 1.306 | 1.367 | 1.358 |
| X4 K4 seed prior 100x wider (variance) + LUT | 1.779 | 1.58 | 1.415 | 1.39 | 1.324 | 1.375 | 1.379 |
| X5 K4 no bend + LUT | 1.778 | 1.611 | 1.481 | 1.5 | 1.429 | 1.474 | 1.489 |
| X6 K3b no material before first stub, official unc. term kept + LUT | 1.78 | 1.591 | 1.411 | 1.372 | 1.309 | 1.363 | 1.359 |
| X4b K4 seed prior variance x100 + LUT | 1.779 | 1.58 | 1.415 | 1.39 | 1.324 | 1.375 | 1.379 |
| X4c K4 seed prior variance x0.01 + LUT | 1.806 | 1.564 | 1.389 | 1.372 | 1.306 | 1.366 | 1.358 |
| X4d K4 seed prior variance x1e4 + LUT | 1.8 | 1.595 | 1.463 | 1.456 | 1.388 | 1.436 | 1.42 |
| S0 K4 linearised at the official KF output + LUT | 1.781 | 1.567 | 1.392 | 1.372 | 1.308 | 1.36 | 1.359 |
| S1 K0 default info linearised at the official KF output + LUT | 1.828 | 1.693 | 1.541 | 1.561 | 1.472 | 1.526 | 1.534 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result + LUT | 1.779 | 1.566 | 1.391 | 1.373 | 1.306 | 1.367 | 1.357 |
| P2 pre-kink 0.08 at 8cm + LUT | 1.776 | 1.569 | 1.393 | 1.372 | 1.306 | 1.367 | 1.358 |

phi [mrad] 1 sigma

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 2.853 | 1.427 | 0.7592 | 0.5578 | 0.5209 | 0.4973 | 0.4994 |
| official KF + LUT | 2.548 | 1.315 | 0.72 | 0.5509 | 0.5455 | 0.4731 | 0.4608 |
| P0 port float | 2.921 | 1.437 | 0.7579 | 0.5592 | 0.5179 | 0.4957 | 0.4909 |
| P0 port quantised | 2.921 | 1.437 | 0.7579 | 0.5592 | 0.5179 | 0.4957 | 0.4909 |
| P1 port float | 2.906 | 1.439 | 0.7566 | 0.555 | 0.5146 | 0.4911 | 0.491 |
| P1 port quantised | 2.906 | 1.439 | 0.7566 | 0.555 | 0.5146 | 0.4911 | 0.491 |
| P4 port float | 2.917 | 1.431 | 0.7342 | 0.5212 | 0.486 | 0.4589 | 0.4634 |
| P4 port quantised | 2.917 | 1.431 | 0.7342 | 0.5212 | 0.486 | 0.4589 | 0.4634 |
| K0 default info | 2.935 | 1.431 | 0.7311 | 0.5228 | 0.4845 | 0.4621 | 0.4596 |
| K1 +Lorentz | 2.927 | 1.384 | 0.6684 | 0.4211 | 0.3486 | 0.3316 | 0.3382 |
| K2 +bend | 3.126 | 1.421 | 0.6292 | 0.3599 | 0.2902 | 0.2806 | 0.2626 |
| K3a +process noise, filter only | 3.401 | 1.502 | 0.6422 | 0.361 | 0.2899 | 0.2801 | 0.263 |
| K3b +process noise, RTS smoother | 3.012 | 1.405 | 0.624 | 0.3583 | 0.2903 | 0.2807 | 0.263 |
| K3c +process noise, outside-in refit | 3.004 | 1.409 | 0.6246 | 0.3589 | 0.2902 | 0.2804 | 0.2632 |
| K4 +material before first stub (RTS) | 3.018 | 1.406 | 0.6241 | 0.3583 | 0.2903 | 0.2807 | 0.263 |
| K4c material before first stub (outside-in) | 3.004 | 1.409 | 0.6246 | 0.3589 | 0.2902 | 0.2804 | 0.2632 |
| X1 K4 scattering scale 0.5 | 3.041 | 1.399 | 0.6271 | 0.3599 | 0.2897 | 0.2801 | 0.2633 |
| X2 K4 scattering scale 2 | 3.023 | 1.397 | 0.6251 | 0.3582 | 0.2907 | 0.2805 | 0.2628 |
| X3 K4 with fixed seed pT in Q | 3.016 | 1.411 | 0.6248 | 0.3589 | 0.2902 | 0.2804 | 0.2632 |
| X4 K4 seed prior 100x wider (variance) | 3.013 | 1.401 | 0.6284 | 0.3604 | 0.2919 | 0.2865 | 0.2714 |
| X5 K4 no bend | 3.001 | 1.427 | 0.6686 | 0.4272 | 0.3463 | 0.3315 | 0.3378 |
| X6 K3b no material before first stub, official unc. term kept | 3.03 | 1.405 | 0.6238 | 0.3582 | 0.2899 | 0.281 | 0.2625 |
| X4b K4 seed prior variance x100 | 3.013 | 1.401 | 0.6284 | 0.3604 | 0.2919 | 0.2865 | 0.2714 |
| X4c K4 seed prior variance x0.01 | 3.088 | 1.405 | 0.6259 | 0.3601 | 0.2901 | 0.2803 | 0.2632 |
| X4d K4 seed prior variance x1e4 | 2.988 | 1.404 | 0.6329 | 0.3755 | 0.3028 | 0.3011 | 0.2879 |
| Z0 official-style stub covariance (phi,z diagonal) everywhere | 4.671 | 2.19 | 1.291 | 1.218 | 1.118 | 1.149 | 1.204 |
| Z1 official-style covariance for tilted barrel modules only | 2.902 | 1.421 | 0.746 | 0.5459 | 0.498 | 0.482 | 0.4818 |
| Z2 official-style covariance for disk modules only | 4.733 | 2.273 | 1.366 | 1.358 | 1.17 | 1.231 | 1.289 |
| S0 K4 linearised at the official KF output | 3.013 | 1.401 | 0.6244 | 0.3592 | 0.2907 | 0.2808 | 0.2635 |
| S1 K0 default info linearised at the official KF output | 2.926 | 1.43 | 0.732 | 0.5226 | 0.4853 | 0.464 | 0.461 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result | 2.998 | 1.404 | 0.624 | 0.3583 | 0.2903 | 0.2807 | 0.263 |
| P2 pre-kink 0.08 at 8cm | 3.007 | 1.409 | 0.6244 | 0.3588 | 0.2903 | 0.2804 | 0.2632 |
| K0 default info + LUT | 2.551 | 1.286 | 0.6753 | 0.5159 | 0.5048 | 0.4587 | 0.427 |
| K1 +Lorentz + LUT | 2.511 | 1.234 | 0.6114 | 0.4121 | 0.3637 | 0.3281 | 0.3151 |
| K2 +bend + LUT | 2.562 | 1.237 | 0.5625 | 0.3428 | 0.2922 | 0.2752 | 0.2542 |
| K3a +process noise, filter only + LUT | 2.77 | 1.302 | 0.5678 | 0.3442 | 0.2922 | 0.2741 | 0.2546 |
| K3b +process noise, RTS smoother + LUT | 2.5 | 1.218 | 0.5579 | 0.3449 | 0.2924 | 0.2747 | 0.2547 |
| K3c +process noise, outside-in refit + LUT | 2.497 | 1.218 | 0.5574 | 0.3442 | 0.293 | 0.2742 | 0.2546 |
| K4 +material before first stub (RTS) + LUT | 2.5 | 1.218 | 0.5579 | 0.3449 | 0.2924 | 0.2747 | 0.2547 |
| K4c material before first stub (outside-in) + LUT | 2.497 | 1.218 | 0.5574 | 0.3442 | 0.293 | 0.2742 | 0.2546 |
| X1 K4 scattering scale 0.5 + LUT | 2.528 | 1.219 | 0.5596 | 0.3445 | 0.2928 | 0.2746 | 0.2548 |
| X2 K4 scattering scale 2 + LUT | 2.51 | 1.224 | 0.5588 | 0.3442 | 0.2915 | 0.2753 | 0.2548 |
| X3 K4 with fixed seed pT in Q + LUT | 2.502 | 1.218 | 0.557 | 0.3443 | 0.293 | 0.2742 | 0.2546 |
| X4 K4 seed prior 100x wider (variance) + LUT | 2.529 | 1.219 | 0.5597 | 0.3449 | 0.299 | 0.2822 | 0.2619 |
| X5 K4 no bend + LUT | 2.513 | 1.241 | 0.6073 | 0.4107 | 0.3611 | 0.3262 | 0.3143 |
| X6 K3b no material before first stub, official unc. term kept + LUT | 2.542 | 1.234 | 0.5591 | 0.3443 | 0.2916 | 0.276 | 0.2547 |
| X4b K4 seed prior variance x100 + LUT | 2.529 | 1.219 | 0.5597 | 0.3449 | 0.299 | 0.2822 | 0.2619 |
| X4c K4 seed prior variance x0.01 + LUT | 2.583 | 1.229 | 0.559 | 0.3441 | 0.2929 | 0.2742 | 0.2548 |
| X4d K4 seed prior variance x1e4 + LUT | 2.508 | 1.229 | 0.5686 | 0.3612 | 0.309 | 0.2982 | 0.2771 |
| S0 K4 linearised at the official KF output + LUT | 2.481 | 1.223 | 0.5574 | 0.3455 | 0.2928 | 0.2747 | 0.2551 |
| S1 K0 default info linearised at the official KF output + LUT | 2.549 | 1.296 | 0.676 | 0.5168 | 0.5052 | 0.463 | 0.4264 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result + LUT | 2.488 | 1.219 | 0.5579 | 0.3449 | 0.2924 | 0.2746 | 0.2546 |
| P2 pre-kink 0.08 at 8cm + LUT | 2.505 | 1.213 | 0.5581 | 0.3446 | 0.2932 | 0.2742 | 0.2546 |

pt [%] 1 sigma

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 1.965 | 1.962 | 2.448 | 3.978 | 6.482 | 8.901 | 12.77 |
| official KF + LUT | 1.295 | 1.287 | 1.947 | 3.752 | 6.761 | 8.606 | 11.02 |
| P0 port float | 1.999 | 1.953 | 2.429 | 3.969 | 6.323 | 8.833 | 12.57 |
| P0 port quantised | 1.995 | 1.944 | 2.431 | 3.98 | 6.35 | 8.824 | 12.57 |
| P1 port float | 1.961 | 1.944 | 2.421 | 3.961 | 6.277 | 8.742 | 12.49 |
| P1 port quantised | 1.965 | 1.948 | 2.421 | 3.963 | 6.288 | 8.736 | 12.46 |
| P4 port float | 2.021 | 1.948 | 2.361 | 3.774 | 5.949 | 8.136 | 11.8 |
| P4 port quantised | 2.022 | 1.945 | 2.352 | 3.778 | 5.937 | 8.218 | 11.84 |
| K0 default info | 2.031 | 1.945 | 2.368 | 3.784 | 5.901 | 8.277 | 11.83 |
| K1 +Lorentz | 2.002 | 1.899 | 2.219 | 3.169 | 4.644 | 6.283 | 8.93 |
| K2 +bend | 2.091 | 1.965 | 2.161 | 2.79 | 3.891 | 5.206 | 6.863 |
| K3a +process noise, filter only | 2.188 | 2.059 | 2.175 | 2.769 | 3.88 | 5.187 | 6.872 |
| K3b +process noise, RTS smoother | 2.188 | 2.059 | 2.175 | 2.769 | 3.88 | 5.187 | 6.872 |
| K3c +process noise, outside-in refit | 2.186 | 2.059 | 2.182 | 2.774 | 3.876 | 5.189 | 6.865 |
| K4 +material before first stub (RTS) | 2.188 | 2.059 | 2.175 | 2.769 | 3.88 | 5.187 | 6.872 |
| K4c material before first stub (outside-in) | 2.186 | 2.059 | 2.182 | 2.774 | 3.876 | 5.189 | 6.865 |
| X1 K4 scattering scale 0.5 | 2.161 | 2.038 | 2.165 | 2.771 | 3.883 | 5.193 | 6.87 |
| X2 K4 scattering scale 2 | 2.217 | 2.084 | 2.181 | 2.766 | 3.869 | 5.164 | 6.87 |
| X3 K4 with fixed seed pT in Q | 2.189 | 2.065 | 2.182 | 2.774 | 3.876 | 5.189 | 6.865 |
| X4 K4 seed prior 100x wider (variance) | 2.186 | 2.066 | 2.203 | 2.789 | 4.011 | 5.323 | 7.097 |
| X5 K4 no bend | 2.169 | 2.02 | 2.23 | 3.172 | 4.607 | 6.226 | 8.933 |
| X6 K3b no material before first stub, official unc. term kept | 2.209 | 2.023 | 2.173 | 2.793 | 3.892 | 5.198 | 6.861 |
| X4b K4 seed prior variance x100 | 2.186 | 2.066 | 2.203 | 2.789 | 4.011 | 5.323 | 7.097 |
| X4c K4 seed prior variance x0.01 | 2.122 | 2.046 | 2.177 | 2.775 | 3.878 | 5.188 | 6.874 |
| X4d K4 seed prior variance x1e4 | 2.211 | 2.13 | 2.305 | 2.964 | 4.271 | 5.65 | 7.94 |
| Z0 official-style stub covariance (phi,z diagonal) everywhere | 3.448 | 3.315 | 4.529 | 10.43 | 16.56 | 24.42 | 34.14 |
| Z1 official-style covariance for tilted barrel modules only | 2.005 | 1.948 | 2.406 | 3.881 | 6.059 | 8.5 | 12.26 |
| Z2 official-style covariance for disk modules only | 3.539 | 3.33 | 4.772 | 11.17 | 17.42 | 26.18 | 35.53 |
| S0 K4 linearised at the official KF output | 2.173 | 2.06 | 2.174 | 2.775 | 3.883 | 5.203 | 6.881 |
| S1 K0 default info linearised at the official KF output | 2.018 | 1.946 | 2.37 | 3.811 | 5.908 | 8.257 | 11.85 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result | 2.186 | 2.058 | 2.176 | 2.769 | 3.882 | 5.187 | 6.866 |
| P2 pre-kink 0.08 at 8cm | 2.182 | 2.059 | 2.182 | 2.774 | 3.876 | 5.189 | 6.867 |
| K0 default info + LUT | 1.256 | 1.248 | 1.815 | 3.459 | 6.079 | 8.118 | 10.15 |
| K1 +Lorentz + LUT | 1.237 | 1.183 | 1.578 | 2.71 | 4.585 | 6.004 | 7.841 |
| K2 +bend + LUT | 1.175 | 1.16 | 1.424 | 2.185 | 3.47 | 4.897 | 6.281 |
| K3a +process noise, filter only + LUT | 1.15 | 1.111 | 1.413 | 2.187 | 3.503 | 4.921 | 6.262 |
| K3b +process noise, RTS smoother + LUT | 1.15 | 1.113 | 1.413 | 2.187 | 3.503 | 4.921 | 6.262 |
| K3c +process noise, outside-in refit + LUT | 1.146 | 1.115 | 1.413 | 2.179 | 3.49 | 4.94 | 6.274 |
| K4 +material before first stub (RTS) + LUT | 1.149 | 1.113 | 1.413 | 2.187 | 3.503 | 4.921 | 6.262 |
| K4c material before first stub (outside-in) + LUT | 1.146 | 1.115 | 1.413 | 2.179 | 3.49 | 4.94 | 6.274 |
| X1 K4 scattering scale 0.5 + LUT | 1.154 | 1.101 | 1.409 | 2.186 | 3.49 | 4.93 | 6.27 |
| X2 K4 scattering scale 2 + LUT | 1.165 | 1.125 | 1.419 | 2.205 | 3.51 | 4.884 | 6.282 |
| X3 K4 with fixed seed pT in Q + LUT | 1.15 | 1.116 | 1.413 | 2.179 | 3.49 | 4.94 | 6.274 |
| X4 K4 seed prior 100x wider (variance) + LUT | 1.157 | 1.127 | 1.427 | 2.262 | 3.596 | 5.086 | 6.428 |
| X5 K4 no bend + LUT | 1.185 | 1.143 | 1.537 | 2.707 | 4.569 | 6.024 | 7.838 |
| X6 K3b no material before first stub, official unc. term kept + LUT | 1.146 | 1.135 | 1.426 | 2.168 | 3.489 | 4.881 | 6.279 |
| X4b K4 seed prior variance x100 + LUT | 1.157 | 1.127 | 1.427 | 2.262 | 3.596 | 5.086 | 6.428 |
| X4c K4 seed prior variance x0.01 + LUT | 1.16 | 1.117 | 1.41 | 2.182 | 3.495 | 4.931 | 6.275 |
| X4d K4 seed prior variance x1e4 + LUT | 1.189 | 1.162 | 1.498 | 2.483 | 4.032 | 5.616 | 7.007 |
| S0 K4 linearised at the official KF output + LUT | 1.147 | 1.114 | 1.415 | 2.194 | 3.524 | 4.872 | 6.267 |
| S1 K0 default info linearised at the official KF output + LUT | 1.256 | 1.245 | 1.817 | 3.467 | 6.061 | 8.131 | 10.15 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result + LUT | 1.151 | 1.112 | 1.413 | 2.187 | 3.518 | 4.921 | 6.268 |
| P2 pre-kink 0.08 at 8cm + LUT | 1.149 | 1.118 | 1.414 | 2.18 | 3.491 | 4.94 | 6.274 |

eta [1e-4] 1 sigma

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 30.66 | 24.92 | 21.86 | 21.46 | 21.15 | 21.01 | 21.29 |
| official KF + LUT | 30.73 | 25.14 | 21.94 | 21.59 | 21.31 | 21.46 | 21.34 |
| P0 port float | 30.02 | 24.81 | 21.56 | 21.18 | 20.85 | 20.86 | 20.87 |
| P0 port quantised | 30.68 | 24.9 | 21.88 | 21.4 | 21.19 | 21.03 | 21.24 |
| P1 port float | 29.89 | 24.88 | 21.56 | 21.2 | 20.86 | 20.88 | 20.89 |
| P1 port quantised | 30.46 | 24.93 | 21.88 | 21.45 | 21.19 | 21.03 | 21.24 |
| P4 port float | 29.84 | 23.25 | 19.55 | 19.01 | 18.73 | 18.46 | 18.54 |
| P4 port quantised | 30.34 | 23.54 | 19.72 | 19.19 | 19.06 | 18.59 | 18.97 |
| K0 default info | 29.84 | 23.29 | 19.51 | 18.91 | 18.63 | 18.15 | 18.49 |
| K1 +Lorentz | 29.91 | 23.24 | 19.21 | 18.27 | 18.2 | 17.75 | 17.99 |
| K2 +bend | 31.01 | 22.58 | 18.06 | 16.96 | 16.58 | 16.39 | 16.57 |
| K3a +process noise, filter only | 29.68 | 22.05 | 17.95 | 16.97 | 16.57 | 16.41 | 16.56 |
| K3b +process noise, RTS smoother | 29.3 | 21.91 | 17.95 | 16.96 | 16.57 | 16.41 | 16.56 |
| K3c +process noise, outside-in refit | 29.28 | 21.91 | 17.97 | 16.97 | 16.57 | 16.41 | 16.57 |
| K4 +material before first stub (RTS) | 29.3 | 21.91 | 17.95 | 16.96 | 16.57 | 16.41 | 16.56 |
| K4c material before first stub (outside-in) | 29.28 | 21.91 | 17.97 | 16.97 | 16.57 | 16.41 | 16.57 |
| X1 K4 scattering scale 0.5 | 29.38 | 22.17 | 17.9 | 16.95 | 16.58 | 16.41 | 16.57 |
| X2 K4 scattering scale 2 | 29.58 | 22.15 | 17.99 | 17.04 | 16.55 | 16.4 | 16.57 |
| X3 K4 with fixed seed pT in Q | 29.3 | 21.9 | 17.96 | 16.97 | 16.57 | 16.41 | 16.57 |
| X4 K4 seed prior 100x wider (variance) | 29.39 | 22.07 | 18.02 | 17.08 | 16.69 | 16.51 | 16.75 |
| X5 K4 no bend | 29.58 | 22.48 | 18.9 | 18.16 | 18.17 | 17.74 | 17.98 |
| X6 K3b no material before first stub, official unc. term kept | 29.26 | 22.41 | 18.07 | 17.01 | 16.58 | 16.4 | 16.57 |
| X4b K4 seed prior variance x100 | 29.39 | 22.07 | 18.02 | 17.08 | 16.69 | 16.51 | 16.75 |
| X4c K4 seed prior variance x0.01 | 29.83 | 22.07 | 17.93 | 16.96 | 16.57 | 16.41 | 16.57 |
| X4d K4 seed prior variance x1e4 | 29.57 | 22.42 | 18.38 | 17.56 | 17.41 | 17.36 | 17.32 |
| Z0 official-style stub covariance (phi,z diagonal) everywhere | 30 | 24.93 | 21.57 | 21.18 | 20.84 | 20.85 | 20.88 |
| Z1 official-style covariance for tilted barrel modules only | 30.03 | 24.01 | 20.29 | 19.47 | 19.4 | 18.97 | 19.27 |
| Z2 official-style covariance for disk modules only | 30.69 | 25.62 | 23.63 | 24.72 | 24.3 | 23.77 | 24.07 |
| S0 K4 linearised at the official KF output | 29.28 | 21.91 | 17.96 | 16.97 | 16.57 | 16.41 | 16.56 |
| S1 K0 default info linearised at the official KF output | 29.88 | 23.3 | 19.52 | 18.9 | 18.66 | 18.14 | 18.48 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result | 29.25 | 21.91 | 17.96 | 16.96 | 16.57 | 16.41 | 16.56 |
| P2 pre-kink 0.08 at 8cm | 29.36 | 21.9 | 17.96 | 16.96 | 16.57 | 16.41 | 16.57 |
| K0 default info + LUT | 29.98 | 23.42 | 19.64 | 19.09 | 18.7 | 18.59 | 18.73 |
| K1 +Lorentz + LUT | 29.79 | 23.25 | 19.33 | 18.35 | 17.98 | 18.13 | 18.01 |
| K2 +bend + LUT | 31.55 | 22.9 | 18.2 | 17.13 | 16.61 | 16.48 | 16.7 |
| K3a +process noise, filter only + LUT | 29.46 | 22.26 | 18.14 | 17.13 | 16.64 | 16.45 | 16.69 |
| K3b +process noise, RTS smoother + LUT | 29.14 | 22.24 | 18.11 | 17.14 | 16.63 | 16.45 | 16.69 |
| K3c +process noise, outside-in refit + LUT | 29.27 | 22.27 | 18.12 | 17.13 | 16.62 | 16.44 | 16.7 |
| K4 +material before first stub (RTS) + LUT | 29.15 | 22.24 | 18.11 | 17.14 | 16.63 | 16.45 | 16.69 |
| K4c material before first stub (outside-in) + LUT | 29.27 | 22.27 | 18.12 | 17.13 | 16.62 | 16.44 | 16.7 |
| X1 K4 scattering scale 0.5 + LUT | 29.43 | 22.27 | 18.1 | 17.12 | 16.64 | 16.45 | 16.69 |
| X2 K4 scattering scale 2 + LUT | 29.72 | 22.45 | 18.23 | 17.11 | 16.67 | 16.44 | 16.7 |
| X3 K4 with fixed seed pT in Q + LUT | 29.3 | 22.28 | 18.11 | 17.13 | 16.62 | 16.44 | 16.7 |
| X4 K4 seed prior 100x wider (variance) + LUT | 29.22 | 22.33 | 18.21 | 17.2 | 16.76 | 16.56 | 16.83 |
| X5 K4 no bend + LUT | 29.24 | 22.76 | 18.98 | 18.27 | 17.98 | 18.12 | 17.99 |
| X6 K3b no material before first stub, official unc. term kept + LUT | 29.49 | 22.76 | 18.23 | 17.21 | 16.66 | 16.49 | 16.7 |
| X4b K4 seed prior variance x100 + LUT | 29.22 | 22.33 | 18.21 | 17.2 | 16.76 | 16.56 | 16.83 |
| X4c K4 seed prior variance x0.01 + LUT | 29.92 | 22.27 | 18.13 | 17.12 | 16.62 | 16.44 | 16.69 |
| X4d K4 seed prior variance x1e4 + LUT | 29.27 | 22.79 | 18.54 | 17.74 | 17.36 | 17.47 | 17.4 |
| S0 K4 linearised at the official KF output + LUT | 29.21 | 22.29 | 18.12 | 17.11 | 16.65 | 16.51 | 16.69 |
| S1 K0 default info linearised at the official KF output + LUT | 29.95 | 23.48 | 19.65 | 19.08 | 18.73 | 18.63 | 18.74 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result + LUT | 29.17 | 22.22 | 18.11 | 17.14 | 16.64 | 16.43 | 16.69 |
| P2 pre-kink 0.08 at 8cm + LUT | 29.3 | 22.28 | 18.12 | 17.13 | 16.62 | 16.44 | 16.7 |

### mode free, |eta| barrel, sel all: muons per bin 2-5: 805, 5-10: 1335, 10-30: 5230, 30-65: 1524, 65-100: 1572, 100-135: 1466, >=135: 2807


d0 [um] 1 sigma

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 343 | 186 | 123.5 | 107.6 | 104.2 | 104.5 | 102.6 |
| official KF + LUT | 339.4 | 183.8 | 123.5 | 107.8 | 103 | 105.8 | 98.66 |
| P0 port float | 336.6 | 184.3 | 123.3 | 105.8 | 103.9 | 105 | 102.1 |
| P0 port quantised | 334.5 | 185.6 | 123.2 | 107.3 | 104.1 | 104.7 | 102.5 |
| P1 port float | 336.2 | 184.4 | 123.4 | 106 | 103.9 | 105.2 | 102.1 |
| P1 port quantised | 334.5 | 185.6 | 123.3 | 107.3 | 104.1 | 104.7 | 102.6 |
| P4 port float | 331.1 | 185.1 | 121.8 | 105.3 | 103.3 | 105.6 | 102.5 |
| P4 port quantised | 330.7 | 184.7 | 122.6 | 107.4 | 104.4 | 104.7 | 101.8 |
| K0 default info | 332.2 | 184.8 | 121.8 | 105.3 | 103.4 | 105.5 | 102.6 |
| K1 +Lorentz | 315.3 | 160.6 | 80.51 | 55.59 | 51.18 | 46.79 | 48.03 |
| K2 +bend | 361.4 | 160 | 75.62 | 46.56 | 40.49 | 36.93 | 35.78 |
| K3a +process noise, filter only | 385.6 | 172 | 76.26 | 45.95 | 40.41 | 36.92 | 35.93 |
| K3b +process noise, RTS smoother | 301.9 | 149.6 | 72.89 | 46.4 | 40.27 | 36.84 | 35.85 |
| K3c +process noise, outside-in refit | 300.9 | 149.7 | 72.79 | 46.44 | 40.25 | 36.85 | 35.89 |
| K4 +material before first stub (RTS) | 301.6 | 149.6 | 72.89 | 46.4 | 40.27 | 36.84 | 35.85 |
| K4c material before first stub (outside-in) | 300.9 | 149.7 | 72.79 | 46.44 | 40.25 | 36.85 | 35.89 |
| X1 K4 scattering scale 0.5 | 311.1 | 154.3 | 73.47 | 46.17 | 40.3 | 36.9 | 35.87 |
| X2 K4 scattering scale 2 | 296.9 | 147.5 | 73.14 | 46.74 | 40.14 | 36.94 | 35.94 |
| X3 K4 with fixed seed pT in Q | 301.2 | 149.6 | 72.8 | 46.44 | 40.25 | 36.85 | 35.89 |
| X4 K4 seed prior 100x wider (variance) | 300.2 | 149.8 | 73.52 | 47.5 | 41.18 | 38.75 | 37.09 |
| X5 K4 no bend | 312.6 | 156.9 | 81.91 | 55.29 | 51.07 | 46.89 | 48.1 |
| X6 K3b no material before first stub, official unc. term kept | 306.8 | 151.7 | 74.33 | 46.91 | 40.3 | 36.85 | 35.76 |
| X4b K4 seed prior variance x100 | 300.2 | 149.8 | 73.52 | 47.5 | 41.18 | 38.75 | 37.09 |
| X4c K4 seed prior variance x0.01 | 318.4 | 154 | 72.93 | 46.37 | 40.25 | 36.84 | 35.88 |
| X4d K4 seed prior variance x1e4 | 299.4 | 150.2 | 74.95 | 50.7 | 43.59 | 41.98 | 40.38 |
| Z0 official-style stub covariance (phi,z diagonal) everywhere | 334.7 | 184.7 | 123.4 | 105.9 | 104 | 105.2 | 102.2 |
| Z1 official-style covariance for tilted barrel modules only | 334.7 | 184.6 | 123.5 | 105.6 | 104 | 105.5 | 102.3 |
| Z2 official-style covariance for disk modules only | 332.2 | 184.8 | 121.8 | 105.3 | 103.4 | 105.5 | 102.6 |
| S0 K4 linearised at the official KF output | 302.7 | 150 | 72.97 | 46.38 | 40.26 | 36.82 | 35.86 |
| S1 K0 default info linearised at the official KF output | 331.8 | 184.9 | 121.9 | 105.4 | 103.4 | 105.5 | 102.6 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result | 301.9 | 149.6 | 72.89 | 46.4 | 40.27 | 36.84 | 35.85 |
| P2 pre-kink 0.08 at 8cm | 302.3 | 149.3 | 72.81 | 46.46 | 40.26 | 36.85 | 35.89 |
| K0 default info + LUT | 335.2 | 183.7 | 123.7 | 106.1 | 103.8 | 106.9 | 96.53 |
| K1 +Lorentz + LUT | 313.4 | 159 | 81.67 | 56.3 | 52.48 | 46.93 | 48.04 |
| K2 +bend + LUT | 352.1 | 163 | 75.29 | 46.83 | 41.62 | 37.76 | 35.68 |
| K3a +process noise, filter only + LUT | 392.1 | 171.7 | 76.77 | 47.32 | 41.35 | 37.51 | 35.6 |
| K3b +process noise, RTS smoother + LUT | 302.8 | 149.5 | 73.23 | 47.09 | 41.34 | 37.36 | 35.83 |
| K3c +process noise, outside-in refit + LUT | 301 | 149.2 | 73.26 | 47.17 | 41.34 | 37.45 | 35.81 |
| K4 +material before first stub (RTS) + LUT | 302.8 | 149.3 | 73.23 | 47.09 | 41.34 | 37.36 | 35.83 |
| K4c material before first stub (outside-in) + LUT | 301 | 149.2 | 73.26 | 47.17 | 41.34 | 37.45 | 35.81 |
| X1 K4 scattering scale 0.5 + LUT | 312.9 | 152.6 | 73.96 | 47.03 | 41.48 | 37.41 | 35.8 |
| X2 K4 scattering scale 2 + LUT | 302.6 | 147.3 | 72.56 | 47.01 | 41.35 | 37.42 | 35.75 |
| X3 K4 with fixed seed pT in Q + LUT | 302.7 | 149 | 73.27 | 47.17 | 41.34 | 37.45 | 35.81 |
| X4 K4 seed prior 100x wider (variance) + LUT | 302.8 | 149.8 | 73.02 | 48.51 | 42.28 | 39.74 | 37 |
| X5 K4 no bend + LUT | 314.8 | 155.3 | 82.04 | 56.23 | 52.48 | 47.58 | 47.99 |
| X6 K3b no material before first stub, official unc. term kept + LUT | 307.5 | 151.8 | 74.44 | 46.96 | 41.48 | 37.88 | 35.81 |
| X4b K4 seed prior variance x100 + LUT | 302.8 | 149.8 | 73.02 | 48.51 | 42.28 | 39.74 | 37 |
| X4c K4 seed prior variance x0.01 + LUT | 318.8 | 150.5 | 73.39 | 47.09 | 41.35 | 37.39 | 35.77 |
| X4d K4 seed prior variance x1e4 + LUT | 302.1 | 151.6 | 74.97 | 51.41 | 44.35 | 43.29 | 40.78 |
| S0 K4 linearised at the official KF output + LUT | 302.1 | 149.5 | 73.15 | 47.16 | 41.2 | 37.46 | 35.85 |
| S1 K0 default info linearised at the official KF output + LUT | 337.9 | 184.7 | 123.9 | 106.2 | 103.9 | 106.8 | 96.58 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result + LUT | 301.4 | 149.7 | 73.24 | 47.09 | 41.34 | 37.36 | 35.83 |
| P2 pre-kink 0.08 at 8cm + LUT | 304.5 | 148.4 | 73.12 | 47.13 | 41.36 | 37.44 | 35.81 |

z0 [mm] 1 sigma

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 1.047 | 1.047 | 1.016 | 1.014 | 1.048 | 1.031 | 0.9884 |
| official KF + LUT | 1.081 | 1.04 | 1.023 | 1.024 | 1.047 | 1.017 | 1.017 |
| P0 port float | 1.034 | 1.047 | 1.004 | 1.012 | 1.017 | 0.9972 | 0.995 |
| P0 port quantised | 1.048 | 1.047 | 1.016 | 1.017 | 1.045 | 1.03 | 0.9884 |
| P1 port float | 1.034 | 1.047 | 1.004 | 1.012 | 1.017 | 0.9972 | 0.995 |
| P1 port quantised | 1.048 | 1.047 | 1.016 | 1.017 | 1.045 | 1.03 | 0.9884 |
| P4 port float | 1.038 | 1.014 | 0.9809 | 0.973 | 1.005 | 0.989 | 0.9616 |
| P4 port quantised | 1.036 | 1.029 | 0.9914 | 0.9784 | 1.017 | 1.023 | 0.9588 |
| K0 default info | 1.036 | 1.014 | 0.981 | 0.9725 | 1.005 | 0.989 | 0.9616 |
| K1 +Lorentz | 1.032 | 1.02 | 0.9689 | 0.9618 | 0.9668 | 0.976 | 0.9496 |
| K2 +bend | 1.063 | 1.021 | 0.9395 | 0.9317 | 0.9644 | 0.9347 | 0.9298 |
| K3a +process noise, filter only | 1.016 | 1.001 | 0.9385 | 0.9302 | 0.9628 | 0.9352 | 0.9301 |
| K3b +process noise, RTS smoother | 1.021 | 1.006 | 0.9389 | 0.9301 | 0.9629 | 0.9352 | 0.9301 |
| K3c +process noise, outside-in refit | 1.021 | 1.007 | 0.9394 | 0.9306 | 0.9628 | 0.9352 | 0.9301 |
| K4 +material before first stub (RTS) | 1.021 | 1.006 | 0.9389 | 0.9301 | 0.9629 | 0.9352 | 0.9301 |
| K4c material before first stub (outside-in) | 1.021 | 1.007 | 0.9394 | 0.9306 | 0.9628 | 0.9352 | 0.9301 |
| X1 K4 scattering scale 0.5 | 1.037 | 1.01 | 0.9375 | 0.9307 | 0.9654 | 0.9351 | 0.9299 |
| X2 K4 scattering scale 2 | 1.027 | 1.011 | 0.9439 | 0.934 | 0.9626 | 0.936 | 0.9306 |
| X3 K4 with fixed seed pT in Q | 1.021 | 1.007 | 0.9394 | 0.9306 | 0.9628 | 0.9352 | 0.9301 |
| X4 K4 seed prior 100x wider (variance) | 1.028 | 1.011 | 0.9471 | 0.9427 | 0.9659 | 0.9558 | 0.9279 |
| X5 K4 no bend | 1.02 | 1.009 | 0.965 | 0.9606 | 0.9683 | 0.9749 | 0.9495 |
| X6 K3b no material before first stub, official unc. term kept | 1.034 | 1.019 | 0.943 | 0.9348 | 0.9631 | 0.9353 | 0.9303 |
| X4b K4 seed prior variance x100 | 1.028 | 1.011 | 0.9471 | 0.9427 | 0.9659 | 0.9558 | 0.9279 |
| X4c K4 seed prior variance x0.01 | 1.033 | 1.008 | 0.9391 | 0.9298 | 0.9631 | 0.9352 | 0.93 |
| X4d K4 seed prior variance x1e4 | 1.035 | 1.014 | 0.9536 | 0.9626 | 0.9708 | 0.9624 | 0.939 |
| Z0 official-style stub covariance (phi,z diagonal) everywhere | 1.034 | 1.047 | 1.004 | 1.012 | 1.017 | 0.9972 | 0.995 |
| Z1 official-style covariance for tilted barrel modules only | 1.033 | 1.047 | 1.004 | 1.012 | 1.016 | 0.9972 | 0.9945 |
| Z2 official-style covariance for disk modules only | 1.036 | 1.014 | 0.981 | 0.9725 | 1.005 | 0.989 | 0.9616 |
| S0 K4 linearised at the official KF output | 1.021 | 1.006 | 0.9395 | 0.9293 | 0.9625 | 0.9352 | 0.9305 |
| S1 K0 default info linearised at the official KF output | 1.036 | 1.014 | 0.9811 | 0.9728 | 1.005 | 0.9891 | 0.9613 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result | 1.021 | 1.006 | 0.939 | 0.9301 | 0.9629 | 0.9352 | 0.9301 |
| P2 pre-kink 0.08 at 8cm | 1.017 | 1.005 | 0.9393 | 0.931 | 0.9628 | 0.9352 | 0.9298 |
| K0 default info + LUT | 1.019 | 1.034 | 0.9839 | 0.9909 | 0.9927 | 0.9873 | 0.9716 |
| K1 +Lorentz + LUT | 1.017 | 1.019 | 0.9775 | 0.9741 | 0.9716 | 0.9587 | 0.9522 |
| K2 +bend + LUT | 1.089 | 1.017 | 0.9557 | 0.9457 | 0.9582 | 0.9257 | 0.927 |
| K3a +process noise, filter only + LUT | 1.023 | 1.027 | 0.9552 | 0.9445 | 0.9598 | 0.9278 | 0.9271 |
| K3b +process noise, RTS smoother + LUT | 1.014 | 1.018 | 0.9558 | 0.9444 | 0.9598 | 0.9278 | 0.9271 |
| K3c +process noise, outside-in refit + LUT | 1.012 | 1.019 | 0.9559 | 0.9444 | 0.9599 | 0.9251 | 0.927 |
| K4 +material before first stub (RTS) + LUT | 1.014 | 1.018 | 0.9558 | 0.9444 | 0.9598 | 0.9278 | 0.9271 |
| K4c material before first stub (outside-in) + LUT | 1.012 | 1.019 | 0.9559 | 0.9444 | 0.9599 | 0.9251 | 0.927 |
| X1 K4 scattering scale 0.5 + LUT | 1.025 | 1.018 | 0.9527 | 0.9428 | 0.9598 | 0.9276 | 0.9271 |
| X2 K4 scattering scale 2 + LUT | 1.017 | 1.025 | 0.9596 | 0.9465 | 0.9629 | 0.9251 | 0.9291 |
| X3 K4 with fixed seed pT in Q + LUT | 1.013 | 1.019 | 0.9559 | 0.9444 | 0.9599 | 0.9251 | 0.927 |
| X4 K4 seed prior 100x wider (variance) + LUT | 1.024 | 1.012 | 0.9602 | 0.9555 | 0.9652 | 0.9387 | 0.937 |
| X5 K4 no bend + LUT | 1.007 | 1.01 | 0.9734 | 0.9715 | 0.969 | 0.9589 | 0.953 |
| X6 K3b no material before first stub, official unc. term kept + LUT | 1.032 | 1.025 | 0.9568 | 0.9451 | 0.9603 | 0.9263 | 0.9269 |
| X4b K4 seed prior variance x100 + LUT | 1.024 | 1.012 | 0.9602 | 0.9555 | 0.9652 | 0.9387 | 0.937 |
| X4c K4 seed prior variance x0.01 + LUT | 1.031 | 1.017 | 0.9538 | 0.9443 | 0.9599 | 0.9269 | 0.927 |
| X4d K4 seed prior variance x1e4 + LUT | 1.034 | 1.018 | 0.9643 | 0.974 | 0.9671 | 0.9488 | 0.9456 |
| S0 K4 linearised at the official KF output + LUT | 1.007 | 1.018 | 0.9545 | 0.9441 | 0.9613 | 0.9293 | 0.9272 |
| S1 K0 default info linearised at the official KF output + LUT | 1.019 | 1.034 | 0.9834 | 0.9913 | 0.9927 | 0.9904 | 0.9703 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result + LUT | 1.009 | 1.018 | 0.9556 | 0.9444 | 0.9598 | 0.9278 | 0.9271 |
| P2 pre-kink 0.08 at 8cm + LUT | 1.014 | 1.019 | 0.9559 | 0.9444 | 0.9599 | 0.9251 | 0.927 |

phi [mrad] 1 sigma

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 1.936 | 0.9439 | 0.5051 | 0.3791 | 0.3598 | 0.3523 | 0.3443 |
| official KF + LUT | 1.928 | 0.93 | 0.5065 | 0.3813 | 0.3622 | 0.3544 | 0.3332 |
| P0 port float | 1.894 | 0.9384 | 0.5051 | 0.3823 | 0.359 | 0.352 | 0.3435 |
| P0 port quantised | 1.894 | 0.9384 | 0.5051 | 0.3823 | 0.359 | 0.352 | 0.3435 |
| P1 port float | 1.894 | 0.9388 | 0.5047 | 0.3819 | 0.3589 | 0.3522 | 0.3434 |
| P1 port quantised | 1.894 | 0.9388 | 0.5047 | 0.3819 | 0.3589 | 0.3522 | 0.3434 |
| P4 port float | 1.899 | 0.9276 | 0.4998 | 0.3811 | 0.356 | 0.3504 | 0.3422 |
| P4 port quantised | 1.899 | 0.9276 | 0.4998 | 0.3811 | 0.356 | 0.3504 | 0.3422 |
| K0 default info | 1.875 | 0.9286 | 0.4996 | 0.3811 | 0.356 | 0.3504 | 0.3422 |
| K1 +Lorentz | 1.866 | 0.8632 | 0.3808 | 0.2133 | 0.1751 | 0.1624 | 0.1618 |
| K2 +bend | 1.907 | 0.8822 | 0.3711 | 0.1891 | 0.1475 | 0.1322 | 0.1185 |
| K3a +process noise, filter only | 2.042 | 0.9259 | 0.3699 | 0.1891 | 0.1476 | 0.1317 | 0.1186 |
| K3b +process noise, RTS smoother | 1.822 | 0.8385 | 0.3637 | 0.1872 | 0.1473 | 0.1314 | 0.1187 |
| K3c +process noise, outside-in refit | 1.826 | 0.8352 | 0.364 | 0.1873 | 0.1475 | 0.1315 | 0.1187 |
| K4 +material before first stub (RTS) | 1.824 | 0.8382 | 0.3637 | 0.1872 | 0.1473 | 0.1314 | 0.1187 |
| K4c material before first stub (outside-in) | 1.826 | 0.8352 | 0.364 | 0.1873 | 0.1475 | 0.1315 | 0.1187 |
| X1 K4 scattering scale 0.5 | 1.849 | 0.8374 | 0.3659 | 0.1875 | 0.1474 | 0.1313 | 0.1187 |
| X2 K4 scattering scale 2 | 1.825 | 0.8272 | 0.3619 | 0.1877 | 0.1468 | 0.1318 | 0.1187 |
| X3 K4 with fixed seed pT in Q | 1.828 | 0.8356 | 0.3639 | 0.1873 | 0.1475 | 0.1315 | 0.1187 |
| X4 K4 seed prior 100x wider (variance) | 1.832 | 0.83 | 0.3652 | 0.1893 | 0.1499 | 0.1401 | 0.1257 |
| X5 K4 no bend | 1.87 | 0.8565 | 0.3803 | 0.2116 | 0.1753 | 0.1629 | 0.1619 |
| X6 K3b no material before first stub, official unc. term kept | 1.846 | 0.8499 | 0.3677 | 0.1902 | 0.1475 | 0.1319 | 0.1185 |
| X4b K4 seed prior variance x100 | 1.832 | 0.83 | 0.3652 | 0.1893 | 0.1499 | 0.1401 | 0.1257 |
| X4c K4 seed prior variance x0.01 | 1.903 | 0.8465 | 0.3643 | 0.1874 | 0.1474 | 0.1315 | 0.1188 |
| X4d K4 seed prior variance x1e4 | 1.829 | 0.8449 | 0.3696 | 0.1994 | 0.1548 | 0.1448 | 0.1332 |
| Z0 official-style stub covariance (phi,z diagonal) everywhere | 1.874 | 0.9383 | 0.5046 | 0.3821 | 0.3592 | 0.352 | 0.3435 |
| Z1 official-style covariance for tilted barrel modules only | 1.873 | 0.9385 | 0.5045 | 0.3828 | 0.359 | 0.3518 | 0.3432 |
| Z2 official-style covariance for disk modules only | 1.875 | 0.9286 | 0.4996 | 0.3811 | 0.356 | 0.3504 | 0.3422 |
| S0 K4 linearised at the official KF output | 1.836 | 0.8375 | 0.3639 | 0.1866 | 0.1473 | 0.1314 | 0.1186 |
| S1 K0 default info linearised at the official KF output | 1.874 | 0.9283 | 0.4999 | 0.3814 | 0.3561 | 0.3505 | 0.3424 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result | 1.822 | 0.8388 | 0.3637 | 0.1872 | 0.1473 | 0.1314 | 0.1187 |
| P2 pre-kink 0.08 at 8cm | 1.839 | 0.8335 | 0.3637 | 0.1874 | 0.1475 | 0.1315 | 0.1187 |
| K0 default info + LUT | 1.862 | 0.9297 | 0.5036 | 0.3837 | 0.3681 | 0.3553 | 0.3315 |
| K1 +Lorentz + LUT | 1.827 | 0.852 | 0.3838 | 0.2167 | 0.1777 | 0.1638 | 0.1579 |
| K2 +bend + LUT | 1.921 | 0.8859 | 0.3687 | 0.1887 | 0.1504 | 0.1373 | 0.1202 |
| K3a +process noise, filter only + LUT | 2.064 | 0.8947 | 0.3697 | 0.188 | 0.1496 | 0.1356 | 0.1201 |
| K3b +process noise, RTS smoother + LUT | 1.799 | 0.8311 | 0.3658 | 0.1887 | 0.1495 | 0.1356 | 0.1201 |
| K3c +process noise, outside-in refit + LUT | 1.806 | 0.8302 | 0.3656 | 0.1887 | 0.1496 | 0.1355 | 0.1201 |
| K4 +material before first stub (RTS) + LUT | 1.8 | 0.8302 | 0.3658 | 0.1887 | 0.1495 | 0.1356 | 0.1201 |
| K4c material before first stub (outside-in) + LUT | 1.806 | 0.8302 | 0.3656 | 0.1887 | 0.1496 | 0.1355 | 0.1201 |
| X1 K4 scattering scale 0.5 + LUT | 1.813 | 0.8339 | 0.3682 | 0.1888 | 0.1488 | 0.1356 | 0.1202 |
| X2 K4 scattering scale 2 + LUT | 1.791 | 0.8301 | 0.3655 | 0.1876 | 0.1498 | 0.1367 | 0.1199 |
| X3 K4 with fixed seed pT in Q + LUT | 1.8 | 0.8304 | 0.3655 | 0.1887 | 0.1496 | 0.1355 | 0.1201 |
| X4 K4 seed prior 100x wider (variance) + LUT | 1.785 | 0.8293 | 0.3645 | 0.1915 | 0.1485 | 0.1407 | 0.1257 |
| X5 K4 no bend + LUT | 1.841 | 0.8453 | 0.381 | 0.2141 | 0.1782 | 0.1635 | 0.1581 |
| X6 K3b no material before first stub, official unc. term kept + LUT | 1.795 | 0.8508 | 0.3665 | 0.191 | 0.151 | 0.1385 | 0.1202 |
| X4b K4 seed prior variance x100 + LUT | 1.785 | 0.8293 | 0.3645 | 0.1915 | 0.1485 | 0.1407 | 0.1257 |
| X4c K4 seed prior variance x0.01 + LUT | 1.894 | 0.8386 | 0.3657 | 0.1889 | 0.1496 | 0.1356 | 0.1201 |
| X4d K4 seed prior variance x1e4 + LUT | 1.77 | 0.825 | 0.3693 | 0.1993 | 0.1572 | 0.148 | 0.1316 |
| S0 K4 linearised at the official KF output + LUT | 1.805 | 0.8279 | 0.3664 | 0.1887 | 0.1492 | 0.1362 | 0.1198 |
| S1 K0 default info linearised at the official KF output + LUT | 1.866 | 0.9292 | 0.504 | 0.3839 | 0.3683 | 0.3554 | 0.3319 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result + LUT | 1.799 | 0.8313 | 0.3658 | 0.1887 | 0.1495 | 0.1356 | 0.1201 |
| P2 pre-kink 0.08 at 8cm + LUT | 1.798 | 0.8297 | 0.3652 | 0.1888 | 0.1496 | 0.1355 | 0.1201 |

pt [%] 1 sigma

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 0.8499 | 0.83 | 1.178 | 2.171 | 3.736 | 5.32 | 7.563 |
| official KF + LUT | 0.8485 | 0.8138 | 1.189 | 2.199 | 3.798 | 5.363 | 6.979 |
| P0 port float | 0.8178 | 0.8149 | 1.178 | 2.196 | 3.743 | 5.296 | 7.567 |
| P0 port quantised | 0.8174 | 0.8216 | 1.172 | 2.161 | 3.743 | 5.24 | 7.563 |
| P1 port float | 0.8158 | 0.8143 | 1.178 | 2.2 | 3.745 | 5.304 | 7.571 |
| P1 port quantised | 0.8169 | 0.821 | 1.172 | 2.159 | 3.743 | 5.249 | 7.564 |
| P4 port float | 0.8058 | 0.8145 | 1.159 | 2.189 | 3.726 | 5.3 | 7.572 |
| P4 port quantised | 0.8074 | 0.8195 | 1.158 | 2.168 | 3.75 | 5.195 | 7.548 |
| K0 default info | 0.8081 | 0.8144 | 1.16 | 2.188 | 3.727 | 5.3 | 7.577 |
| K1 +Lorentz | 0.7746 | 0.7541 | 0.8602 | 1.151 | 1.785 | 2.337 | 3.317 |
| K2 +bend | 0.7773 | 0.7229 | 0.7983 | 1.031 | 1.433 | 1.854 | 2.486 |
| K3a +process noise, filter only | 0.7145 | 0.6873 | 0.7698 | 1.021 | 1.43 | 1.861 | 2.478 |
| K3b +process noise, RTS smoother | 0.7145 | 0.6873 | 0.7698 | 1.021 | 1.43 | 1.861 | 2.478 |
| K3c +process noise, outside-in refit | 0.7178 | 0.6888 | 0.7693 | 1.019 | 1.43 | 1.856 | 2.479 |
| K4 +material before first stub (RTS) | 0.7145 | 0.6873 | 0.7698 | 1.021 | 1.43 | 1.861 | 2.478 |
| K4c material before first stub (outside-in) | 0.7178 | 0.6888 | 0.7693 | 1.019 | 1.43 | 1.856 | 2.479 |
| X1 K4 scattering scale 0.5 | 0.7187 | 0.6935 | 0.7722 | 1.03 | 1.432 | 1.86 | 2.477 |
| X2 K4 scattering scale 2 | 0.7149 | 0.6885 | 0.7729 | 1.021 | 1.429 | 1.857 | 2.48 |
| X3 K4 with fixed seed pT in Q | 0.7168 | 0.6888 | 0.7692 | 1.019 | 1.43 | 1.856 | 2.479 |
| X4 K4 seed prior 100x wider (variance) | 0.7176 | 0.6947 | 0.7742 | 1.033 | 1.446 | 1.912 | 2.521 |
| X5 K4 no bend | 0.7166 | 0.6898 | 0.8194 | 1.132 | 1.777 | 2.336 | 3.313 |
| X6 K3b no material before first stub, official unc. term kept | 0.7443 | 0.7005 | 0.7884 | 1.027 | 1.429 | 1.851 | 2.482 |
| X4b K4 seed prior variance x100 | 0.7176 | 0.6947 | 0.7742 | 1.033 | 1.446 | 1.912 | 2.521 |
| X4c K4 seed prior variance x0.01 | 0.7198 | 0.6872 | 0.7693 | 1.019 | 1.43 | 1.857 | 2.478 |
| X4d K4 seed prior variance x1e4 | 0.71 | 0.6979 | 0.7775 | 1.056 | 1.468 | 1.984 | 2.633 |
| Z0 official-style stub covariance (phi,z diagonal) everywhere | 0.8152 | 0.8159 | 1.177 | 2.198 | 3.743 | 5.295 | 7.578 |
| Z1 official-style covariance for tilted barrel modules only | 0.815 | 0.8158 | 1.178 | 2.198 | 3.747 | 5.286 | 7.579 |
| Z2 official-style covariance for disk modules only | 0.8081 | 0.8144 | 1.16 | 2.188 | 3.727 | 5.3 | 7.577 |
| S0 K4 linearised at the official KF output | 0.7142 | 0.688 | 0.7684 | 1.021 | 1.43 | 1.861 | 2.477 |
| S1 K0 default info linearised at the official KF output | 0.8067 | 0.8144 | 1.16 | 2.19 | 3.73 | 5.303 | 7.58 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result | 0.7144 | 0.6873 | 0.7697 | 1.021 | 1.43 | 1.861 | 2.478 |
| P2 pre-kink 0.08 at 8cm | 0.7231 | 0.6882 | 0.7698 | 1.019 | 1.43 | 1.856 | 2.479 |
| K0 default info + LUT | 0.8031 | 0.8052 | 1.164 | 2.223 | 3.827 | 5.396 | 6.895 |
| K1 +Lorentz + LUT | 0.7669 | 0.7399 | 0.8499 | 1.186 | 1.761 | 2.333 | 3.266 |
| K2 +bend + LUT | 0.7451 | 0.7177 | 0.7818 | 1.023 | 1.454 | 1.945 | 2.516 |
| K3a +process noise, filter only + LUT | 0.7057 | 0.6647 | 0.75 | 1.017 | 1.458 | 1.944 | 2.509 |
| K3b +process noise, RTS smoother + LUT | 0.7057 | 0.6647 | 0.75 | 1.017 | 1.458 | 1.944 | 2.509 |
| K3c +process noise, outside-in refit + LUT | 0.7097 | 0.6649 | 0.7488 | 1.017 | 1.456 | 1.944 | 2.509 |
| K4 +material before first stub (RTS) + LUT | 0.7057 | 0.6647 | 0.75 | 1.017 | 1.458 | 1.944 | 2.509 |
| K4c material before first stub (outside-in) + LUT | 0.7097 | 0.6649 | 0.7488 | 1.017 | 1.456 | 1.944 | 2.509 |
| X1 K4 scattering scale 0.5 + LUT | 0.7173 | 0.6656 | 0.7553 | 1.013 | 1.454 | 1.943 | 2.51 |
| X2 K4 scattering scale 2 + LUT | 0.7087 | 0.6634 | 0.7465 | 1.016 | 1.463 | 1.938 | 2.505 |
| X3 K4 with fixed seed pT in Q + LUT | 0.7062 | 0.6636 | 0.7487 | 1.017 | 1.456 | 1.944 | 2.509 |
| X4 K4 seed prior 100x wider (variance) + LUT | 0.7128 | 0.6669 | 0.7508 | 1.018 | 1.467 | 1.931 | 2.531 |
| X5 K4 no bend + LUT | 0.7291 | 0.67 | 0.8064 | 1.16 | 1.754 | 2.339 | 3.261 |
| X6 K3b no material before first stub, official unc. term kept + LUT | 0.7276 | 0.691 | 0.7726 | 1.013 | 1.459 | 1.942 | 2.519 |
| X4b K4 seed prior variance x100 + LUT | 0.7128 | 0.6669 | 0.7508 | 1.018 | 1.467 | 1.931 | 2.531 |
| X4c K4 seed prior variance x0.01 + LUT | 0.7135 | 0.6663 | 0.7484 | 1.016 | 1.455 | 1.942 | 2.509 |
| X4d K4 seed prior variance x1e4 + LUT | 0.7218 | 0.6751 | 0.7543 | 1.063 | 1.483 | 1.962 | 2.621 |
| S0 K4 linearised at the official KF output + LUT | 0.7049 | 0.6644 | 0.7483 | 1.017 | 1.453 | 1.943 | 2.509 |
| S1 K0 default info linearised at the official KF output + LUT | 0.8084 | 0.8036 | 1.164 | 2.224 | 3.83 | 5.398 | 6.898 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result + LUT | 0.7046 | 0.6635 | 0.749 | 1.017 | 1.458 | 1.944 | 2.509 |
| P2 pre-kink 0.08 at 8cm + LUT | 0.7014 | 0.6655 | 0.7486 | 1.018 | 1.456 | 1.945 | 2.509 |

eta [1e-4] 1 sigma

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 27.8 | 24.64 | 22.78 | 22.94 | 22.84 | 23.11 | 22.57 |
| official KF + LUT | 27.88 | 24.47 | 23.15 | 22.64 | 22.61 | 23.01 | 22.55 |
| P0 port float | 27.78 | 24.52 | 22.06 | 22.36 | 21.9 | 22.66 | 21.82 |
| P0 port quantised | 27.8 | 24.64 | 22.79 | 22.88 | 22.88 | 23.11 | 22.57 |
| P1 port float | 27.81 | 24.52 | 22.06 | 22.36 | 21.9 | 22.66 | 21.83 |
| P1 port quantised | 27.77 | 24.66 | 22.79 | 22.88 | 22.88 | 23.12 | 22.57 |
| P4 port float | 27.43 | 23.54 | 21.77 | 21.5 | 21.91 | 22.41 | 21.49 |
| P4 port quantised | 27.7 | 24.32 | 22.33 | 22.47 | 22.76 | 22.6 | 21.99 |
| K0 default info | 27.56 | 23.52 | 21.77 | 21.48 | 21.92 | 22.41 | 21.49 |
| K1 +Lorentz | 27.46 | 23.57 | 21.58 | 21.33 | 21.14 | 21.38 | 20.95 |
| K2 +bend | 27.5 | 23.47 | 21.01 | 20.6 | 20.85 | 20.97 | 20.69 |
| K3a +process noise, filter only | 26.46 | 22.99 | 21.02 | 20.59 | 20.8 | 20.97 | 20.68 |
| K3b +process noise, RTS smoother | 26.73 | 22.94 | 20.99 | 20.59 | 20.8 | 20.97 | 20.68 |
| K3c +process noise, outside-in refit | 26.73 | 22.92 | 20.98 | 20.6 | 20.8 | 20.97 | 20.68 |
| K4 +material before first stub (RTS) | 26.73 | 22.94 | 20.99 | 20.59 | 20.8 | 20.97 | 20.68 |
| K4c material before first stub (outside-in) | 26.73 | 22.92 | 20.98 | 20.6 | 20.8 | 20.97 | 20.68 |
| X1 K4 scattering scale 0.5 | 26.54 | 22.98 | 20.93 | 20.58 | 20.81 | 20.97 | 20.68 |
| X2 K4 scattering scale 2 | 26.68 | 23.03 | 21.04 | 20.64 | 20.78 | 20.97 | 20.68 |
| X3 K4 with fixed seed pT in Q | 26.73 | 22.92 | 20.98 | 20.6 | 20.8 | 20.97 | 20.68 |
| X4 K4 seed prior 100x wider (variance) | 26.58 | 22.87 | 21.04 | 20.74 | 20.77 | 21.32 | 20.77 |
| X5 K4 no bend | 26.64 | 23.18 | 21.39 | 21.23 | 21.16 | 21.35 | 20.95 |
| X6 K3b no material before first stub, official unc. term kept | 27.17 | 23.2 | 21.16 | 20.63 | 20.83 | 20.97 | 20.69 |
| X4b K4 seed prior variance x100 | 26.58 | 22.87 | 21.04 | 20.74 | 20.77 | 21.32 | 20.77 |
| X4c K4 seed prior variance x0.01 | 26.49 | 22.86 | 20.98 | 20.6 | 20.8 | 20.97 | 20.68 |
| X4d K4 seed prior variance x1e4 | 26.8 | 22.74 | 21.11 | 21 | 20.91 | 21.49 | 21.05 |
| Z0 official-style stub covariance (phi,z diagonal) everywhere | 27.67 | 24.52 | 22.04 | 22.36 | 21.9 | 22.67 | 21.82 |
| Z1 official-style covariance for tilted barrel modules only | 27.67 | 24.52 | 22.06 | 22.34 | 21.9 | 22.67 | 21.8 |
| Z2 official-style covariance for disk modules only | 27.56 | 23.52 | 21.77 | 21.48 | 21.92 | 22.41 | 21.49 |
| S0 K4 linearised at the official KF output | 26.73 | 22.93 | 21 | 20.59 | 20.8 | 20.97 | 20.69 |
| S1 K0 default info linearised at the official KF output | 27.56 | 23.52 | 21.77 | 21.49 | 21.92 | 22.41 | 21.5 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result | 26.73 | 22.94 | 20.99 | 20.59 | 20.8 | 20.97 | 20.68 |
| P2 pre-kink 0.08 at 8cm | 26.71 | 22.92 | 20.97 | 20.6 | 20.8 | 20.97 | 20.68 |
| K0 default info + LUT | 27.03 | 23.74 | 22.09 | 21.59 | 22.33 | 22.62 | 21.6 |
| K1 +Lorentz + LUT | 27.39 | 23.6 | 21.71 | 21.51 | 21.27 | 21.62 | 21.13 |
| K2 +bend + LUT | 28.11 | 23.16 | 21.1 | 20.84 | 21.18 | 21.22 | 20.46 |
| K3a +process noise, filter only + LUT | 26.9 | 22.82 | 21.14 | 20.99 | 21.16 | 21.2 | 20.46 |
| K3b +process noise, RTS smoother + LUT | 26.94 | 22.81 | 21.14 | 20.98 | 21.16 | 21.2 | 20.46 |
| K3c +process noise, outside-in refit + LUT | 26.88 | 22.76 | 21.14 | 20.99 | 21.23 | 21.21 | 20.51 |
| K4 +material before first stub (RTS) + LUT | 26.94 | 22.81 | 21.14 | 20.98 | 21.16 | 21.2 | 20.46 |
| K4c material before first stub (outside-in) + LUT | 26.88 | 22.76 | 21.14 | 20.99 | 21.23 | 21.21 | 20.51 |
| X1 K4 scattering scale 0.5 + LUT | 26.42 | 22.67 | 21.04 | 20.95 | 21.15 | 21.2 | 20.46 |
| X2 K4 scattering scale 2 + LUT | 27 | 23.15 | 21.22 | 21.01 | 21.18 | 21.23 | 20.46 |
| X3 K4 with fixed seed pT in Q + LUT | 26.95 | 22.81 | 21.14 | 20.99 | 21.23 | 21.21 | 20.51 |
| X4 K4 seed prior 100x wider (variance) + LUT | 26.58 | 22.86 | 21.18 | 21.16 | 21.24 | 21.36 | 20.61 |
| X5 K4 no bend + LUT | 26.68 | 23.36 | 21.58 | 21.57 | 21.35 | 21.64 | 21.1 |
| X6 K3b no material before first stub, official unc. term kept + LUT | 27.32 | 23.14 | 21.29 | 20.89 | 21.2 | 21.21 | 20.46 |
| X4b K4 seed prior variance x100 + LUT | 26.58 | 22.86 | 21.18 | 21.16 | 21.24 | 21.36 | 20.61 |
| X4c K4 seed prior variance x0.01 + LUT | 26.54 | 22.87 | 21.14 | 20.98 | 21.23 | 21.23 | 20.51 |
| X4d K4 seed prior variance x1e4 + LUT | 26.95 | 23.09 | 21.26 | 21.53 | 21.35 | 21.5 | 20.73 |
| S0 K4 linearised at the official KF output + LUT | 26.93 | 22.79 | 21.14 | 20.98 | 21.21 | 21.22 | 20.5 |
| S1 K0 default info linearised at the official KF output + LUT | 27.04 | 23.73 | 22.09 | 21.59 | 22.33 | 22.63 | 21.65 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result + LUT | 26.94 | 22.82 | 21.14 | 20.98 | 21.16 | 21.2 | 20.46 |
| P2 pre-kink 0.08 at 8cm + LUT | 26.8 | 22.81 | 21.14 | 20.99 | 21.23 | 21.21 | 20.51 |

### mode free, |eta| transition, sel all: muons per bin 2-5: 622, 5-10: 1050, 10-30: 4104, 30-65: 1216, 65-100: 1237, 100-135: 1144, >=135: 2196


d0 [um] 1 sigma

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 448.4 | 255 | 159.3 | 137.7 | 128.9 | 121.2 | 126.9 |
| official KF + LUT | 449.6 | 237.6 | 156 | 139.3 | 132.5 | 124.5 | 121.8 |
| P0 port float | 458.3 | 258.1 | 157.6 | 137.3 | 125.7 | 121.7 | 124 |
| P0 port quantised | 458.7 | 255 | 158 | 138.6 | 126.7 | 122.8 | 126.6 |
| P1 port float | 454.7 | 256.1 | 157 | 136.7 | 124.9 | 121.2 | 123.4 |
| P1 port quantised | 453.5 | 255.5 | 157 | 137.4 | 126.3 | 122.6 | 124.6 |
| P4 port float | 454 | 252.9 | 150.1 | 126.7 | 119.2 | 113 | 115.7 |
| P4 port quantised | 457.8 | 251.6 | 151.5 | 126.7 | 117.7 | 113.8 | 115.2 |
| K0 default info | 456.7 | 253.8 | 149.6 | 128.1 | 118.3 | 112 | 114.8 |
| K1 +Lorentz | 445.3 | 245.9 | 134 | 99.69 | 92.81 | 92.01 | 90.36 |
| K2 +bend | 501.5 | 254.2 | 124.9 | 84.17 | 75.78 | 75.38 | 74.23 |
| K3a +process noise, filter only | 602.9 | 296.2 | 129.5 | 85.32 | 75.13 | 75.36 | 74.54 |
| K3b +process noise, RTS smoother | 456.7 | 242.9 | 122.5 | 84.62 | 75.15 | 75.29 | 74.27 |
| K3c +process noise, outside-in refit | 456.5 | 243.5 | 122.7 | 84.66 | 75.15 | 75.19 | 74.14 |
| K4 +material before first stub (RTS) | 456 | 243.1 | 122.5 | 84.62 | 75.15 | 75.29 | 74.27 |
| K4c material before first stub (outside-in) | 456.5 | 243.5 | 122.7 | 84.66 | 75.15 | 75.19 | 74.14 |
| X1 K4 scattering scale 0.5 | 457.8 | 247.2 | 123.8 | 85 | 75.31 | 75.2 | 74.19 |
| X2 K4 scattering scale 2 | 462.9 | 241.2 | 122.8 | 83.98 | 75.57 | 75.42 | 74.4 |
| X3 K4 with fixed seed pT in Q | 457.8 | 243.8 | 122.7 | 84.67 | 75.15 | 75.19 | 74.14 |
| X4 K4 seed prior 100x wider (variance) | 447 | 245.3 | 123.1 | 85.14 | 75.7 | 80.25 | 77.71 |
| X5 K4 no bend | 459.4 | 251.6 | 134.8 | 99.99 | 93.1 | 92.29 | 90.24 |
| X6 K3b no material before first stub, official unc. term kept | 464.4 | 244.6 | 123.2 | 84.26 | 75.89 | 75.41 | 74.22 |
| X4b K4 seed prior variance x100 | 447 | 245.3 | 123.1 | 85.14 | 75.7 | 80.25 | 77.71 |
| X4c K4 seed prior variance x0.01 | 471.7 | 243.5 | 122.4 | 84.7 | 75.16 | 75.2 | 74.17 |
| X4d K4 seed prior variance x1e4 | 445.2 | 245.2 | 126.5 | 90.77 | 82.23 | 86.92 | 83.27 |
| Z0 official-style stub covariance (phi,z diagonal) everywhere | 1047 | 558.6 | 352.1 | 365.2 | 358.5 | 351.8 | 369.1 |
| Z1 official-style covariance for tilted barrel modules only | 448.9 | 254.2 | 156.2 | 135.6 | 121.9 | 120.9 | 123.3 |
| Z2 official-style covariance for disk modules only | 1090 | 618.5 | 404.7 | 445.7 | 423.4 | 436.8 | 433.1 |
| S0 K4 linearised at the official KF output | 456.3 | 243.8 | 122.5 | 84.81 | 75.24 | 75.34 | 74.31 |
| S1 K0 default info linearised at the official KF output | 458.3 | 253.5 | 149.8 | 128.1 | 118.3 | 112.3 | 114.8 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result | 456.6 | 243.1 | 122.4 | 84.62 | 75.15 | 75.29 | 74.27 |
| P2 pre-kink 0.08 at 8cm | 451.8 | 243.2 | 122.6 | 84.6 | 75.15 | 75.19 | 74.14 |
| K0 default info + LUT | 435 | 231.8 | 145 | 126.5 | 121.3 | 115.9 | 110.3 |
| K1 +Lorentz + LUT | 437.4 | 228.7 | 127.4 | 99.27 | 93.35 | 95.6 | 88.72 |
| K2 +bend + LUT | 476.7 | 230 | 114.6 | 85.8 | 76.13 | 77.59 | 70.49 |
| K3a +process noise, filter only + LUT | 565.7 | 256.5 | 119.7 | 85.89 | 76.31 | 77.17 | 70.58 |
| K3b +process noise, RTS smoother + LUT | 431.2 | 221.3 | 114.3 | 85.72 | 75.55 | 77.34 | 70.46 |
| K3c +process noise, outside-in refit + LUT | 432.1 | 221.3 | 114 | 85.84 | 75.62 | 77.2 | 70.53 |
| K4 +material before first stub (RTS) + LUT | 431.8 | 221.3 | 114.3 | 85.72 | 75.55 | 77.34 | 70.46 |
| K4c material before first stub (outside-in) + LUT | 432.1 | 221.3 | 114 | 85.84 | 75.62 | 77.2 | 70.53 |
| X1 K4 scattering scale 0.5 + LUT | 425.4 | 225.9 | 113.8 | 85.57 | 75.68 | 77.3 | 70.54 |
| X2 K4 scattering scale 2 + LUT | 430 | 221.4 | 113.8 | 84.96 | 76.22 | 77.43 | 70.53 |
| X3 K4 with fixed seed pT in Q + LUT | 430.9 | 222.4 | 114 | 85.85 | 75.63 | 77.2 | 70.53 |
| X4 K4 seed prior 100x wider (variance) + LUT | 432.6 | 220.9 | 115.7 | 87.55 | 76.99 | 81.6 | 74.46 |
| X5 K4 no bend + LUT | 423 | 226.7 | 126.1 | 99.39 | 93.39 | 95.17 | 88.53 |
| X6 K3b no material before first stub, official unc. term kept + LUT | 435.4 | 221.8 | 115.1 | 86.41 | 75.86 | 77.76 | 70.59 |
| X4b K4 seed prior variance x100 + LUT | 432.6 | 220.9 | 115.7 | 87.55 | 76.99 | 81.6 | 74.46 |
| X4c K4 seed prior variance x0.01 + LUT | 434.2 | 221.3 | 114.3 | 85.53 | 75.65 | 77.2 | 70.48 |
| X4d K4 seed prior variance x1e4 + LUT | 427.9 | 222.3 | 119.5 | 91.44 | 82.49 | 88.95 | 83.22 |
| S0 K4 linearised at the official KF output + LUT | 436.8 | 220.7 | 114.2 | 85.71 | 75.84 | 77.38 | 70.31 |
| S1 K0 default info linearised at the official KF output + LUT | 435.5 | 234.9 | 145.1 | 126.6 | 121.7 | 116.5 | 110.2 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result + LUT | 432.3 | 221.4 | 114.3 | 85.72 | 75.56 | 77.29 | 70.46 |
| P2 pre-kink 0.08 at 8cm + LUT | 432.7 | 222.4 | 113.8 | 85.83 | 75.65 | 77.2 | 70.53 |

z0 [mm] 1 sigma

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 1.802 | 1.903 | 1.795 | 1.8 | 1.729 | 1.686 | 1.724 |
| official KF + LUT | 1.84 | 1.92 | 1.809 | 1.817 | 1.737 | 1.689 | 1.721 |
| P0 port float | 1.798 | 1.886 | 1.786 | 1.78 | 1.723 | 1.677 | 1.726 |
| P0 port quantised | 1.859 | 1.914 | 1.794 | 1.798 | 1.726 | 1.686 | 1.723 |
| P1 port float | 1.8 | 1.887 | 1.788 | 1.782 | 1.724 | 1.678 | 1.726 |
| P1 port quantised | 1.859 | 1.918 | 1.794 | 1.798 | 1.726 | 1.686 | 1.726 |
| P4 port float | 1.688 | 1.71 | 1.475 | 1.513 | 1.443 | 1.436 | 1.447 |
| P4 port quantised | 1.75 | 1.738 | 1.489 | 1.525 | 1.432 | 1.436 | 1.458 |
| K0 default info | 1.696 | 1.706 | 1.478 | 1.528 | 1.429 | 1.427 | 1.455 |
| K1 +Lorentz | 1.694 | 1.671 | 1.442 | 1.41 | 1.381 | 1.396 | 1.376 |
| K2 +bend | 1.891 | 1.595 | 1.311 | 1.238 | 1.171 | 1.23 | 1.185 |
| K3a +process noise, filter only | 1.679 | 1.508 | 1.301 | 1.245 | 1.179 | 1.227 | 1.184 |
| K3b +process noise, RTS smoother | 1.597 | 1.526 | 1.307 | 1.245 | 1.179 | 1.227 | 1.184 |
| K3c +process noise, outside-in refit | 1.595 | 1.529 | 1.303 | 1.242 | 1.18 | 1.227 | 1.184 |
| K4 +material before first stub (RTS) | 1.597 | 1.526 | 1.307 | 1.245 | 1.179 | 1.227 | 1.184 |
| K4c material before first stub (outside-in) | 1.595 | 1.529 | 1.303 | 1.242 | 1.18 | 1.227 | 1.184 |
| X1 K4 scattering scale 0.5 | 1.615 | 1.514 | 1.294 | 1.247 | 1.178 | 1.227 | 1.185 |
| X2 K4 scattering scale 2 | 1.623 | 1.569 | 1.318 | 1.247 | 1.177 | 1.229 | 1.182 |
| X3 K4 with fixed seed pT in Q | 1.595 | 1.527 | 1.303 | 1.242 | 1.18 | 1.227 | 1.184 |
| X4 K4 seed prior 100x wider (variance) | 1.607 | 1.522 | 1.329 | 1.278 | 1.223 | 1.263 | 1.219 |
| X5 K4 no bend | 1.581 | 1.601 | 1.387 | 1.398 | 1.375 | 1.388 | 1.377 |
| X6 K3b no material before first stub, official unc. term kept | 1.625 | 1.558 | 1.325 | 1.246 | 1.174 | 1.229 | 1.184 |
| X4b K4 seed prior variance x100 | 1.607 | 1.522 | 1.329 | 1.278 | 1.223 | 1.263 | 1.219 |
| X4c K4 seed prior variance x0.01 | 1.617 | 1.531 | 1.301 | 1.245 | 1.179 | 1.227 | 1.184 |
| X4d K4 seed prior variance x1e4 | 1.635 | 1.57 | 1.369 | 1.335 | 1.274 | 1.318 | 1.291 |
| Z0 official-style stub covariance (phi,z diagonal) everywhere | 1.787 | 1.881 | 1.786 | 1.779 | 1.724 | 1.677 | 1.726 |
| Z1 official-style covariance for tilted barrel modules only | 1.734 | 1.761 | 1.634 | 1.61 | 1.512 | 1.563 | 1.571 |
| Z2 official-style covariance for disk modules only | 2.03 | 2.015 | 2.054 | 2.304 | 2.317 | 2.181 | 2.257 |
| S0 K4 linearised at the official KF output | 1.594 | 1.525 | 1.305 | 1.246 | 1.178 | 1.228 | 1.182 |
| S1 K0 default info linearised at the official KF output | 1.697 | 1.705 | 1.48 | 1.527 | 1.43 | 1.432 | 1.456 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result | 1.6 | 1.524 | 1.307 | 1.245 | 1.179 | 1.227 | 1.184 |
| P2 pre-kink 0.08 at 8cm | 1.598 | 1.528 | 1.301 | 1.242 | 1.18 | 1.227 | 1.184 |
| K0 default info + LUT | 1.728 | 1.702 | 1.483 | 1.531 | 1.433 | 1.484 | 1.459 |
| K1 +Lorentz + LUT | 1.688 | 1.673 | 1.442 | 1.417 | 1.389 | 1.39 | 1.378 |
| K2 +bend + LUT | 1.884 | 1.598 | 1.317 | 1.262 | 1.196 | 1.256 | 1.205 |
| K3a +process noise, filter only + LUT | 1.665 | 1.528 | 1.304 | 1.243 | 1.193 | 1.257 | 1.205 |
| K3b +process noise, RTS smoother + LUT | 1.587 | 1.529 | 1.303 | 1.242 | 1.193 | 1.257 | 1.205 |
| K3c +process noise, outside-in refit + LUT | 1.592 | 1.529 | 1.302 | 1.242 | 1.193 | 1.255 | 1.204 |
| K4 +material before first stub (RTS) + LUT | 1.587 | 1.529 | 1.303 | 1.242 | 1.193 | 1.257 | 1.205 |
| K4c material before first stub (outside-in) + LUT | 1.592 | 1.529 | 1.302 | 1.242 | 1.193 | 1.255 | 1.204 |
| X1 K4 scattering scale 0.5 + LUT | 1.627 | 1.531 | 1.3 | 1.242 | 1.19 | 1.257 | 1.204 |
| X2 K4 scattering scale 2 + LUT | 1.601 | 1.564 | 1.321 | 1.257 | 1.197 | 1.252 | 1.205 |
| X3 K4 with fixed seed pT in Q + LUT | 1.592 | 1.53 | 1.302 | 1.242 | 1.193 | 1.255 | 1.204 |
| X4 K4 seed prior 100x wider (variance) + LUT | 1.56 | 1.55 | 1.334 | 1.302 | 1.228 | 1.275 | 1.235 |
| X5 K4 no bend + LUT | 1.624 | 1.581 | 1.388 | 1.407 | 1.382 | 1.393 | 1.377 |
| X6 K3b no material before first stub, official unc. term kept + LUT | 1.649 | 1.598 | 1.33 | 1.268 | 1.196 | 1.261 | 1.206 |
| X4b K4 seed prior variance x100 + LUT | 1.56 | 1.55 | 1.334 | 1.302 | 1.228 | 1.275 | 1.235 |
| X4c K4 seed prior variance x0.01 + LUT | 1.641 | 1.531 | 1.301 | 1.242 | 1.193 | 1.255 | 1.204 |
| X4d K4 seed prior variance x1e4 + LUT | 1.592 | 1.563 | 1.391 | 1.366 | 1.279 | 1.307 | 1.311 |
| S0 K4 linearised at the official KF output + LUT | 1.589 | 1.524 | 1.302 | 1.241 | 1.194 | 1.257 | 1.207 |
| S1 K0 default info linearised at the official KF output + LUT | 1.716 | 1.696 | 1.484 | 1.522 | 1.431 | 1.491 | 1.461 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result + LUT | 1.597 | 1.527 | 1.303 | 1.242 | 1.193 | 1.257 | 1.205 |
| P2 pre-kink 0.08 at 8cm + LUT | 1.591 | 1.52 | 1.302 | 1.242 | 1.193 | 1.255 | 1.204 |

phi [mrad] 1 sigma

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 2.68 | 1.311 | 0.7158 | 0.5275 | 0.4793 | 0.4414 | 0.4607 |
| official KF + LUT | 2.58 | 1.275 | 0.6755 | 0.5149 | 0.5029 | 0.4474 | 0.4388 |
| P0 port float | 2.741 | 1.319 | 0.7041 | 0.5171 | 0.475 | 0.4349 | 0.4581 |
| P0 port quantised | 2.741 | 1.319 | 0.7041 | 0.5171 | 0.475 | 0.4349 | 0.4581 |
| P1 port float | 2.738 | 1.322 | 0.7024 | 0.5174 | 0.4684 | 0.4325 | 0.4532 |
| P1 port quantised | 2.738 | 1.322 | 0.7024 | 0.5174 | 0.4684 | 0.4325 | 0.4532 |
| P4 port float | 2.711 | 1.29 | 0.6797 | 0.4819 | 0.4597 | 0.411 | 0.4259 |
| P4 port quantised | 2.711 | 1.29 | 0.6797 | 0.4819 | 0.4597 | 0.411 | 0.4259 |
| K0 default info | 2.699 | 1.301 | 0.683 | 0.4772 | 0.4598 | 0.4154 | 0.4199 |
| K1 +Lorentz | 2.7 | 1.276 | 0.6257 | 0.4101 | 0.3474 | 0.3276 | 0.3266 |
| K2 +bend | 2.819 | 1.361 | 0.6047 | 0.3542 | 0.2779 | 0.2849 | 0.2659 |
| K3a +process noise, filter only | 3.142 | 1.439 | 0.619 | 0.3596 | 0.2808 | 0.2828 | 0.2659 |
| K3b +process noise, RTS smoother | 2.785 | 1.292 | 0.596 | 0.3596 | 0.2801 | 0.2842 | 0.2662 |
| K3c +process noise, outside-in refit | 2.774 | 1.294 | 0.5965 | 0.3588 | 0.2795 | 0.2843 | 0.2663 |
| K4 +material before first stub (RTS) | 2.778 | 1.292 | 0.596 | 0.3596 | 0.2801 | 0.2842 | 0.2662 |
| K4c material before first stub (outside-in) | 2.774 | 1.294 | 0.5965 | 0.3588 | 0.2795 | 0.2843 | 0.2663 |
| X1 K4 scattering scale 0.5 | 2.764 | 1.3 | 0.599 | 0.3582 | 0.2794 | 0.284 | 0.2661 |
| X2 K4 scattering scale 2 | 2.807 | 1.294 | 0.597 | 0.3567 | 0.2802 | 0.2844 | 0.266 |
| X3 K4 with fixed seed pT in Q | 2.776 | 1.295 | 0.5966 | 0.3588 | 0.2795 | 0.2843 | 0.2663 |
| X4 K4 seed prior 100x wider (variance) | 2.777 | 1.289 | 0.5979 | 0.357 | 0.2831 | 0.2896 | 0.271 |
| X5 K4 no bend | 2.765 | 1.321 | 0.6326 | 0.4087 | 0.3468 | 0.3271 | 0.3258 |
| X6 K3b no material before first stub, official unc. term kept | 2.837 | 1.292 | 0.5964 | 0.3546 | 0.2783 | 0.2853 | 0.2661 |
| X4b K4 seed prior variance x100 | 2.777 | 1.289 | 0.5979 | 0.357 | 0.2831 | 0.2896 | 0.271 |
| X4c K4 seed prior variance x0.01 | 2.863 | 1.308 | 0.597 | 0.3583 | 0.2796 | 0.2842 | 0.2662 |
| X4d K4 seed prior variance x1e4 | 2.753 | 1.302 | 0.5995 | 0.3564 | 0.2929 | 0.2995 | 0.2863 |
| Z0 official-style stub covariance (phi,z diagonal) everywhere | 5.484 | 2.829 | 1.629 | 1.615 | 1.558 | 1.531 | 1.591 |
| Z1 official-style covariance for tilted barrel modules only | 2.734 | 1.271 | 0.6922 | 0.5026 | 0.4568 | 0.4298 | 0.4383 |
| Z2 official-style covariance for disk modules only | 5.652 | 3.035 | 1.789 | 1.921 | 1.767 | 1.777 | 1.826 |
| S0 K4 linearised at the official KF output | 2.772 | 1.291 | 0.5961 | 0.3574 | 0.2805 | 0.2846 | 0.2662 |
| S1 K0 default info linearised at the official KF output | 2.721 | 1.3 | 0.6834 | 0.4783 | 0.4598 | 0.416 | 0.4204 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result | 2.79 | 1.292 | 0.5959 | 0.3596 | 0.2801 | 0.2842 | 0.2662 |
| P2 pre-kink 0.08 at 8cm | 2.787 | 1.292 | 0.598 | 0.3587 | 0.2797 | 0.2843 | 0.2663 |
| K0 default info + LUT | 2.523 | 1.234 | 0.6431 | 0.4718 | 0.4732 | 0.4203 | 0.4066 |
| K1 +Lorentz + LUT | 2.509 | 1.179 | 0.5902 | 0.3959 | 0.3518 | 0.33 | 0.3171 |
| K2 +bend + LUT | 2.575 | 1.206 | 0.5387 | 0.3399 | 0.2802 | 0.2768 | 0.2616 |
| K3a +process noise, filter only + LUT | 2.768 | 1.304 | 0.547 | 0.3378 | 0.2792 | 0.2767 | 0.2612 |
| K3b +process noise, RTS smoother + LUT | 2.557 | 1.185 | 0.5392 | 0.3425 | 0.2801 | 0.2762 | 0.2612 |
| K3c +process noise, outside-in refit + LUT | 2.514 | 1.193 | 0.5406 | 0.3407 | 0.2808 | 0.2762 | 0.2608 |
| K4 +material before first stub (RTS) + LUT | 2.542 | 1.188 | 0.5392 | 0.3425 | 0.2801 | 0.2762 | 0.2612 |
| K4c material before first stub (outside-in) + LUT | 2.514 | 1.193 | 0.5406 | 0.3407 | 0.2808 | 0.2762 | 0.2608 |
| X1 K4 scattering scale 0.5 + LUT | 2.553 | 1.187 | 0.5425 | 0.339 | 0.2812 | 0.2762 | 0.2613 |
| X2 K4 scattering scale 2 + LUT | 2.571 | 1.194 | 0.5441 | 0.3422 | 0.2789 | 0.2767 | 0.2618 |
| X3 K4 with fixed seed pT in Q + LUT | 2.544 | 1.193 | 0.5405 | 0.3407 | 0.2808 | 0.2762 | 0.2608 |
| X4 K4 seed prior 100x wider (variance) + LUT | 2.528 | 1.186 | 0.5394 | 0.3398 | 0.2825 | 0.2819 | 0.2722 |
| X5 K4 no bend + LUT | 2.548 | 1.205 | 0.5837 | 0.3908 | 0.3512 | 0.3293 | 0.3162 |
| X6 K3b no material before first stub, official unc. term kept + LUT | 2.566 | 1.184 | 0.5405 | 0.3421 | 0.2792 | 0.277 | 0.2615 |
| X4b K4 seed prior variance x100 + LUT | 2.528 | 1.186 | 0.5394 | 0.3398 | 0.2825 | 0.2819 | 0.2722 |
| X4c K4 seed prior variance x0.01 + LUT | 2.595 | 1.2 | 0.5414 | 0.3401 | 0.2811 | 0.2762 | 0.2609 |
| X4d K4 seed prior variance x1e4 + LUT | 2.498 | 1.184 | 0.5424 | 0.3534 | 0.2921 | 0.2956 | 0.2845 |
| S0 K4 linearised at the official KF output + LUT | 2.508 | 1.185 | 0.5414 | 0.3435 | 0.2806 | 0.276 | 0.2623 |
| S1 K0 default info linearised at the official KF output + LUT | 2.536 | 1.23 | 0.6432 | 0.4719 | 0.4729 | 0.4221 | 0.4072 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result + LUT | 2.513 | 1.183 | 0.5392 | 0.3425 | 0.2801 | 0.2762 | 0.2612 |
| P2 pre-kink 0.08 at 8cm + LUT | 2.486 | 1.187 | 0.5398 | 0.3407 | 0.2809 | 0.2761 | 0.2608 |

pt [%] 1 sigma

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 1.302 | 1.347 | 1.887 | 3.396 | 5.721 | 7.759 | 11.21 |
| official KF + LUT | 1.274 | 1.229 | 1.8 | 3.418 | 5.926 | 7.667 | 10.11 |
| P0 port float | 1.301 | 1.346 | 1.833 | 3.341 | 5.587 | 7.453 | 11.09 |
| P0 port quantised | 1.299 | 1.348 | 1.839 | 3.341 | 5.64 | 7.395 | 10.97 |
| P1 port float | 1.302 | 1.352 | 1.822 | 3.291 | 5.562 | 7.441 | 10.91 |
| P1 port quantised | 1.302 | 1.347 | 1.819 | 3.299 | 5.495 | 7.317 | 10.96 |
| P4 port float | 1.249 | 1.304 | 1.761 | 3.1 | 5.134 | 7.006 | 10.15 |
| P4 port quantised | 1.251 | 1.306 | 1.755 | 3.124 | 5.102 | 6.984 | 10.22 |
| K0 default info | 1.248 | 1.308 | 1.769 | 3.13 | 5.181 | 6.984 | 10.01 |
| K1 +Lorentz | 1.274 | 1.283 | 1.558 | 2.565 | 4.263 | 5.537 | 8.011 |
| K2 +bend | 1.3 | 1.274 | 1.47 | 2.233 | 3.206 | 4.567 | 6.454 |
| K3a +process noise, filter only | 1.31 | 1.259 | 1.465 | 2.215 | 3.183 | 4.533 | 6.448 |
| K3b +process noise, RTS smoother | 1.31 | 1.259 | 1.465 | 2.215 | 3.183 | 4.533 | 6.448 |
| K3c +process noise, outside-in refit | 1.311 | 1.26 | 1.472 | 2.209 | 3.173 | 4.522 | 6.456 |
| K4 +material before first stub (RTS) | 1.31 | 1.259 | 1.465 | 2.215 | 3.183 | 4.533 | 6.448 |
| K4c material before first stub (outside-in) | 1.311 | 1.26 | 1.472 | 2.209 | 3.173 | 4.522 | 6.456 |
| X1 K4 scattering scale 0.5 | 1.292 | 1.243 | 1.457 | 2.187 | 3.179 | 4.529 | 6.454 |
| X2 K4 scattering scale 2 | 1.334 | 1.286 | 1.488 | 2.24 | 3.17 | 4.535 | 6.437 |
| X3 K4 with fixed seed pT in Q | 1.315 | 1.261 | 1.473 | 2.21 | 3.173 | 4.522 | 6.456 |
| X4 K4 seed prior 100x wider (variance) | 1.328 | 1.264 | 1.49 | 2.301 | 3.304 | 4.721 | 6.542 |
| X5 K4 no bend | 1.294 | 1.292 | 1.563 | 2.573 | 4.268 | 5.552 | 8.027 |
| X6 K3b no material before first stub, official unc. term kept | 1.331 | 1.251 | 1.49 | 2.229 | 3.187 | 4.572 | 6.449 |
| X4b K4 seed prior variance x100 | 1.328 | 1.264 | 1.49 | 2.301 | 3.304 | 4.721 | 6.542 |
| X4c K4 seed prior variance x0.01 | 1.279 | 1.248 | 1.471 | 2.202 | 3.174 | 4.528 | 6.46 |
| X4d K4 seed prior variance x1e4 | 1.327 | 1.295 | 1.542 | 2.443 | 3.508 | 5.152 | 7.045 |
| Z0 official-style stub covariance (phi,z diagonal) everywhere | 3.666 | 3.676 | 4.885 | 12.49 | 21.73 | 29.41 | 47.75 |
| Z1 official-style covariance for tilted barrel modules only | 1.277 | 1.33 | 1.831 | 3.19 | 5.247 | 7.364 | 10.77 |
| Z2 official-style covariance for disk modules only | 3.765 | 3.831 | 5.468 | 14.04 | 25.46 | 36.27 | 50.19 |
| S0 K4 linearised at the official KF output | 1.307 | 1.258 | 1.468 | 2.208 | 3.175 | 4.537 | 6.441 |
| S1 K0 default info linearised at the official KF output | 1.266 | 1.307 | 1.77 | 3.135 | 5.18 | 7.004 | 10.02 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result | 1.315 | 1.26 | 1.466 | 2.215 | 3.183 | 4.533 | 6.448 |
| P2 pre-kink 0.08 at 8cm | 1.317 | 1.269 | 1.473 | 2.207 | 3.173 | 4.522 | 6.456 |
| K0 default info + LUT | 1.238 | 1.211 | 1.679 | 3.065 | 5.323 | 6.892 | 9.106 |
| K1 +Lorentz + LUT | 1.242 | 1.174 | 1.479 | 2.559 | 4.109 | 5.511 | 7.528 |
| K2 +bend + LUT | 1.208 | 1.158 | 1.349 | 2.095 | 3.095 | 4.635 | 6.037 |
| K3a +process noise, filter only + LUT | 1.222 | 1.129 | 1.335 | 2.123 | 3.125 | 4.619 | 6.038 |
| K3b +process noise, RTS smoother + LUT | 1.218 | 1.131 | 1.335 | 2.123 | 3.125 | 4.619 | 6.038 |
| K3c +process noise, outside-in refit + LUT | 1.212 | 1.131 | 1.337 | 2.11 | 3.118 | 4.616 | 6.025 |
| K4 +material before first stub (RTS) + LUT | 1.218 | 1.131 | 1.335 | 2.123 | 3.125 | 4.619 | 6.038 |
| K4c material before first stub (outside-in) + LUT | 1.212 | 1.131 | 1.337 | 2.11 | 3.118 | 4.616 | 6.025 |
| X1 K4 scattering scale 0.5 + LUT | 1.193 | 1.121 | 1.33 | 2.108 | 3.128 | 4.622 | 6.037 |
| X2 K4 scattering scale 2 + LUT | 1.217 | 1.142 | 1.346 | 2.147 | 3.148 | 4.613 | 6.038 |
| X3 K4 with fixed seed pT in Q + LUT | 1.214 | 1.131 | 1.337 | 2.11 | 3.118 | 4.616 | 6.025 |
| X4 K4 seed prior 100x wider (variance) + LUT | 1.183 | 1.144 | 1.342 | 2.265 | 3.337 | 4.836 | 6.192 |
| X5 K4 no bend + LUT | 1.217 | 1.161 | 1.447 | 2.533 | 4.119 | 5.571 | 7.525 |
| X6 K3b no material before first stub, official unc. term kept + LUT | 1.205 | 1.145 | 1.353 | 2.094 | 3.108 | 4.643 | 6.017 |
| X4b K4 seed prior variance x100 + LUT | 1.183 | 1.144 | 1.342 | 2.265 | 3.337 | 4.836 | 6.192 |
| X4c K4 seed prior variance x0.01 + LUT | 1.212 | 1.132 | 1.331 | 2.117 | 3.124 | 4.616 | 6.028 |
| X4d K4 seed prior variance x1e4 + LUT | 1.229 | 1.164 | 1.393 | 2.41 | 3.521 | 5.132 | 6.636 |
| S0 K4 linearised at the official KF output + LUT | 1.219 | 1.131 | 1.337 | 2.119 | 3.127 | 4.607 | 6.024 |
| S1 K0 default info linearised at the official KF output + LUT | 1.245 | 1.206 | 1.683 | 3.073 | 5.321 | 6.862 | 9.152 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result + LUT | 1.213 | 1.134 | 1.335 | 2.123 | 3.119 | 4.619 | 6.038 |
| P2 pre-kink 0.08 at 8cm + LUT | 1.228 | 1.128 | 1.337 | 2.109 | 3.118 | 4.617 | 6.025 |

eta [1e-4] 1 sigma

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 30.8 | 26.01 | 23.16 | 22.51 | 22.12 | 21.51 | 21.96 |
| official KF + LUT | 31.01 | 25.87 | 23.14 | 23.31 | 22.2 | 21.71 | 21.99 |
| P0 port float | 30.61 | 25.48 | 22.73 | 22.22 | 22.2 | 21.13 | 21.72 |
| P0 port quantised | 30.8 | 26.03 | 23.07 | 22.43 | 22.12 | 21.58 | 21.96 |
| P1 port float | 30.54 | 25.56 | 22.74 | 22.23 | 22.22 | 21.14 | 21.72 |
| P1 port quantised | 30.92 | 25.88 | 23.1 | 22.43 | 22.14 | 21.58 | 21.96 |
| P4 port float | 30.41 | 23.34 | 18.48 | 18.25 | 18.09 | 16.9 | 17.48 |
| P4 port quantised | 30.47 | 23.01 | 18.84 | 18.63 | 18.08 | 16.61 | 17.9 |
| K0 default info | 30.47 | 23.32 | 18.57 | 18.19 | 17.71 | 16.81 | 17.37 |
| K1 +Lorentz | 30.52 | 23.16 | 17.82 | 16.63 | 16.74 | 15.85 | 16.23 |
| K2 +bend | 32.02 | 22.13 | 15.98 | 14.85 | 13.95 | 14.15 | 14.35 |
| K3a +process noise, filter only | 29.14 | 21.16 | 15.81 | 14.73 | 14 | 14.15 | 14.35 |
| K3b +process noise, RTS smoother | 28.31 | 21.35 | 15.86 | 14.73 | 14 | 14.15 | 14.34 |
| K3c +process noise, outside-in refit | 28.22 | 21.34 | 15.85 | 14.71 | 14 | 14.16 | 14.35 |
| K4 +material before first stub (RTS) | 28.31 | 21.35 | 15.86 | 14.73 | 14 | 14.15 | 14.34 |
| K4c material before first stub (outside-in) | 28.22 | 21.34 | 15.85 | 14.71 | 14 | 14.16 | 14.35 |
| X1 K4 scattering scale 0.5 | 28.68 | 21.2 | 15.88 | 14.69 | 13.99 | 14.16 | 14.36 |
| X2 K4 scattering scale 2 | 29.14 | 21.62 | 16.06 | 14.71 | 14.05 | 14.12 | 14.34 |
| X3 K4 with fixed seed pT in Q | 28.25 | 21.36 | 15.85 | 14.71 | 14 | 14.16 | 14.35 |
| X4 K4 seed prior 100x wider (variance) | 29.02 | 21.34 | 16.01 | 15.1 | 14.6 | 14.38 | 14.59 |
| X5 K4 no bend | 28.61 | 21.6 | 17.1 | 16.47 | 16.71 | 15.78 | 16.22 |
| X6 K3b no material before first stub, official unc. term kept | 28.1 | 21.82 | 16.12 | 14.93 | 13.95 | 14.14 | 14.36 |
| X4b K4 seed prior variance x100 | 29.02 | 21.34 | 16.01 | 15.1 | 14.6 | 14.38 | 14.59 |
| X4c K4 seed prior variance x0.01 | 29.38 | 21.27 | 15.82 | 14.72 | 14 | 14.15 | 14.35 |
| X4d K4 seed prior variance x1e4 | 28.94 | 21.8 | 16.31 | 15.43 | 14.98 | 14.78 | 15.07 |
| Z0 official-style stub covariance (phi,z diagonal) everywhere | 30.65 | 25.52 | 22.76 | 22.22 | 22.21 | 21.13 | 21.7 |
| Z1 official-style covariance for tilted barrel modules only | 29.89 | 23.93 | 20.06 | 18.27 | 18.75 | 17.58 | 18.56 |
| Z2 official-style covariance for disk modules only | 32.89 | 27.63 | 26.41 | 28.42 | 28.65 | 26.65 | 27.53 |
| S0 K4 linearised at the official KF output | 28.31 | 21.29 | 15.88 | 14.74 | 13.99 | 14.17 | 14.35 |
| S1 K0 default info linearised at the official KF output | 30.5 | 23.35 | 18.57 | 18.21 | 17.7 | 16.8 | 17.37 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result | 28.32 | 21.28 | 15.87 | 14.73 | 14 | 14.15 | 14.34 |
| P2 pre-kink 0.08 at 8cm | 28.2 | 21.34 | 15.85 | 14.72 | 14 | 14.16 | 14.35 |
| K0 default info + LUT | 30.82 | 23.11 | 18.62 | 18.51 | 18.06 | 17.06 | 17.6 |
| K1 +Lorentz + LUT | 30.79 | 23.02 | 17.91 | 16.78 | 17.01 | 16.06 | 16.24 |
| K2 +bend + LUT | 31.82 | 22.32 | 16.32 | 14.77 | 14.1 | 14.34 | 14.59 |
| K3a +process noise, filter only + LUT | 28.85 | 21.45 | 16.03 | 14.75 | 14.19 | 14.32 | 14.64 |
| K3b +process noise, RTS smoother + LUT | 28.71 | 21.29 | 15.99 | 14.75 | 14.19 | 14.32 | 14.65 |
| K3c +process noise, outside-in refit + LUT | 28.74 | 21.28 | 16 | 14.76 | 14.2 | 14.34 | 14.65 |
| K4 +material before first stub (RTS) + LUT | 28.71 | 21.29 | 15.99 | 14.75 | 14.19 | 14.32 | 14.65 |
| K4c material before first stub (outside-in) + LUT | 28.74 | 21.28 | 16 | 14.76 | 14.2 | 14.34 | 14.65 |
| X1 K4 scattering scale 0.5 + LUT | 28.2 | 21.4 | 16.07 | 14.71 | 14.2 | 14.29 | 14.63 |
| X2 K4 scattering scale 2 + LUT | 29.39 | 21.53 | 16.07 | 14.73 | 14.27 | 14.42 | 14.64 |
| X3 K4 with fixed seed pT in Q + LUT | 28.74 | 21.25 | 16 | 14.76 | 14.2 | 14.34 | 14.65 |
| X4 K4 seed prior 100x wider (variance) + LUT | 28.6 | 21.45 | 16.23 | 14.97 | 14.51 | 14.37 | 14.77 |
| X5 K4 no bend + LUT | 29.11 | 21.85 | 17.2 | 16.73 | 16.93 | 15.99 | 16.24 |
| X6 K3b no material before first stub, official unc. term kept + LUT | 29.08 | 21.8 | 16.32 | 14.75 | 14.13 | 14.35 | 14.67 |
| X4b K4 seed prior variance x100 + LUT | 28.6 | 21.45 | 16.23 | 14.97 | 14.51 | 14.37 | 14.77 |
| X4c K4 seed prior variance x0.01 + LUT | 28.63 | 21.41 | 15.98 | 14.76 | 14.2 | 14.34 | 14.65 |
| X4d K4 seed prior variance x1e4 + LUT | 29.09 | 21.87 | 16.46 | 15.41 | 15.14 | 14.78 | 15.17 |
| S0 K4 linearised at the official KF output + LUT | 28.68 | 21.25 | 16 | 14.74 | 14.2 | 14.35 | 14.65 |
| S1 K0 default info linearised at the official KF output + LUT | 30.82 | 23.2 | 18.64 | 18.52 | 17.95 | 17.09 | 17.6 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result + LUT | 28.67 | 21.25 | 16 | 14.75 | 14.19 | 14.32 | 14.64 |
| P2 pre-kink 0.08 at 8cm + LUT | 28.61 | 21.22 | 16 | 14.75 | 14.2 | 14.35 | 14.65 |

### mode free, |eta| endcap, sel all: muons per bin 2-5: 756, 5-10: 1173, 10-30: 4737, 30-65: 1438, 65-100: 1349, 100-135: 1308, >=135: 2547


d0 [um] 1 sigma

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 671.9 | 390 | 246.7 | 202.8 | 206.7 | 200.8 | 198 |
| official KF + LUT | 526.4 | 346.2 | 232.1 | 205 | 224.7 | 158.6 | 162.8 |
| P0 port float | 726.7 | 397.8 | 248.7 | 203.3 | 205.2 | 202.7 | 198.4 |
| P0 port quantised | 725.3 | 395 | 250.2 | 201.8 | 202.3 | 203 | 199.1 |
| P1 port float | 730.4 | 395.7 | 249 | 201.4 | 204.6 | 202.6 | 199 |
| P1 port quantised | 732 | 394.2 | 251.4 | 202.2 | 202.4 | 203.1 | 198.6 |
| P4 port float | 744.1 | 394.1 | 218.4 | 176.9 | 167.2 | 168.6 | 167.7 |
| P4 port quantised | 739.9 | 391.8 | 219 | 179.4 | 167.1 | 168.9 | 169.1 |
| K0 default info | 747.2 | 390.1 | 219.2 | 177.1 | 165.6 | 168.7 | 167.8 |
| K1 +Lorentz | 733.9 | 381.3 | 218.6 | 175.2 | 160.7 | 159 | 162 |
| K2 +bend | 803.9 | 389 | 200.5 | 138.2 | 132.3 | 127.8 | 124.4 |
| K3a +process noise, filter only | 871.3 | 418 | 199.3 | 138.6 | 133.1 | 127.9 | 124.1 |
| K3b +process noise, RTS smoother | 747.3 | 380 | 195.7 | 138.8 | 132.5 | 127.9 | 124.1 |
| K3c +process noise, outside-in refit | 738.8 | 381 | 195.9 | 138.9 | 132.6 | 127.8 | 124.1 |
| K4 +material before first stub (RTS) | 746.3 | 380 | 195.7 | 138.8 | 132.5 | 127.9 | 124.1 |
| K4c material before first stub (outside-in) | 738.8 | 381 | 195.9 | 138.9 | 132.6 | 127.8 | 124.1 |
| X1 K4 scattering scale 0.5 | 752.7 | 385.1 | 197 | 138.9 | 132.7 | 127.8 | 124.1 |
| X2 K4 scattering scale 2 | 744.3 | 377.6 | 194.6 | 138.5 | 132.9 | 128 | 124.1 |
| X3 K4 with fixed seed pT in Q | 743.8 | 381.1 | 195.9 | 138.9 | 132.6 | 127.8 | 124.1 |
| X4 K4 seed prior 100x wider (variance) | 751.4 | 381 | 196 | 138.9 | 133.3 | 130.3 | 126 |
| X5 K4 no bend | 766.5 | 393.3 | 219.8 | 176 | 160.6 | 159.2 | 162.2 |
| X6 K3b no material before first stub, official unc. term kept | 744.6 | 376.3 | 198.5 | 137.9 | 132.7 | 128.1 | 124.4 |
| X4b K4 seed prior variance x100 | 751.4 | 381 | 196 | 138.9 | 133.3 | 130.3 | 126 |
| X4c K4 seed prior variance x0.01 | 767.6 | 383 | 196.6 | 138.8 | 132.6 | 127.8 | 124.1 |
| X4d K4 seed prior variance x1e4 | 738.3 | 384 | 204.1 | 152.8 | 149.3 | 146.5 | 142.3 |
| Z0 official-style stub covariance (phi,z diagonal) everywhere | 1333 | 713.1 | 501.5 | 519.7 | 511.4 | 525.9 | 517.4 |
| Z1 official-style covariance for tilted barrel modules only | 742.1 | 388.7 | 237.4 | 200.1 | 193.9 | 190.2 | 187 |
| Z2 official-style covariance for disk modules only | 1382 | 755.2 | 556 | 599 | 585.6 | 601.3 | 599.1 |
| S0 K4 linearised at the official KF output | 736.6 | 381.1 | 195.5 | 138.5 | 133.2 | 129 | 124.9 |
| S1 K0 default info linearised at the official KF output | 730.1 | 390.1 | 218.7 | 178.6 | 165.7 | 171.6 | 169.3 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result | 749.6 | 379.9 | 195.7 | 138.8 | 132.5 | 128.1 | 124.5 |
| P2 pre-kink 0.08 at 8cm | 747.3 | 381.5 | 195.9 | 139 | 132.6 | 127.8 | 124.1 |
| K0 default info + LUT | 551.1 | 325.2 | 201.8 | 181.1 | 176.7 | 153.1 | 138.5 |
| K1 +Lorentz + LUT | 562.4 | 321.9 | 198.7 | 175.5 | 174.7 | 138.7 | 137 |
| K2 +bend + LUT | 598.9 | 308.1 | 171.6 | 132.8 | 139.9 | 121.5 | 112.1 |
| K3a +process noise, filter only + LUT | 631.5 | 317.6 | 172 | 132.4 | 141.2 | 121.6 | 112.1 |
| K3b +process noise, RTS smoother + LUT | 561.9 | 291.9 | 171 | 133.5 | 141.2 | 122 | 112 |
| K3c +process noise, outside-in refit + LUT | 556.4 | 292.5 | 170.9 | 133.2 | 141.4 | 122 | 112.1 |
| K4 +material before first stub (RTS) + LUT | 562.1 | 292.5 | 171 | 133.5 | 141.2 | 122 | 112 |
| K4c material before first stub (outside-in) + LUT | 556.4 | 292.5 | 170.9 | 133.2 | 141.4 | 122 | 112.1 |
| X1 K4 scattering scale 0.5 + LUT | 566 | 294.9 | 170.5 | 132.9 | 141 | 122 | 112 |
| X2 K4 scattering scale 2 + LUT | 537.6 | 296.2 | 170.6 | 133.8 | 141.2 | 122.3 | 112 |
| X3 K4 with fixed seed pT in Q + LUT | 559.8 | 292.1 | 170.8 | 133.2 | 141.4 | 122 | 112.1 |
| X4 K4 seed prior 100x wider (variance) + LUT | 563 | 293.4 | 170 | 136.1 | 141.1 | 124.1 | 113.8 |
| X5 K4 no bend + LUT | 574.2 | 311.6 | 198.2 | 175.4 | 175 | 140 | 137.7 |
| X6 K3b no material before first stub, official unc. term kept + LUT | 537.5 | 294 | 170.4 | 134.4 | 140.3 | 121.8 | 111.9 |
| X4b K4 seed prior variance x100 + LUT | 563 | 293.4 | 170 | 136.1 | 141.1 | 124.1 | 113.8 |
| X4c K4 seed prior variance x0.01 + LUT | 566.4 | 295.9 | 170.9 | 133 | 141.1 | 122 | 112 |
| X4d K4 seed prior variance x1e4 + LUT | 547.1 | 302.9 | 181.5 | 144.9 | 151.9 | 140.8 | 129.1 |
| S0 K4 linearised at the official KF output + LUT | 539.4 | 292 | 170.9 | 132.2 | 141 | 122.7 | 111.9 |
| S1 K0 default info linearised at the official KF output + LUT | 542.5 | 326.4 | 203.2 | 181.8 | 179.1 | 154.4 | 139.5 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result + LUT | 555 | 292 | 170.8 | 133.5 | 141.2 | 121.7 | 112.1 |
| P2 pre-kink 0.08 at 8cm + LUT | 560.3 | 293.7 | 171 | 133.2 | 141.4 | 122 | 112.1 |

z0 [mm] 1 sigma

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 3.559 | 3.17 | 3.109 | 2.992 | 2.982 | 2.995 | 3.102 |
| official KF + LUT | 3.613 | 3.208 | 3.132 | 2.992 | 3.051 | 3.118 | 3.112 |
| P0 port float | 3.522 | 3.212 | 3.096 | 2.997 | 2.976 | 2.989 | 3.059 |
| P0 port quantised | 3.551 | 3.191 | 3.106 | 2.982 | 2.975 | 2.998 | 3.094 |
| P1 port float | 3.535 | 3.21 | 3.098 | 3 | 2.977 | 2.995 | 3.06 |
| P1 port quantised | 3.562 | 3.2 | 3.107 | 2.983 | 2.977 | 3 | 3.094 |
| P4 port float | 3.45 | 2.942 | 2.709 | 2.564 | 2.538 | 2.563 | 2.636 |
| P4 port quantised | 3.485 | 3 | 2.705 | 2.589 | 2.545 | 2.537 | 2.636 |
| K0 default info | 3.46 | 2.94 | 2.694 | 2.543 | 2.511 | 2.529 | 2.634 |
| K1 +Lorentz | 3.467 | 2.947 | 2.689 | 2.562 | 2.507 | 2.506 | 2.582 |
| K2 +bend | 3.645 | 2.767 | 2.43 | 2.366 | 2.257 | 2.257 | 2.328 |
| K3a +process noise, filter only | 3.496 | 2.773 | 2.422 | 2.334 | 2.261 | 2.258 | 2.326 |
| K3b +process noise, RTS smoother | 3.388 | 2.79 | 2.419 | 2.335 | 2.26 | 2.258 | 2.325 |
| K3c +process noise, outside-in refit | 3.382 | 2.787 | 2.419 | 2.334 | 2.257 | 2.258 | 2.325 |
| K4 +material before first stub (RTS) | 3.388 | 2.79 | 2.419 | 2.335 | 2.26 | 2.258 | 2.325 |
| K4c material before first stub (outside-in) | 3.382 | 2.787 | 2.419 | 2.334 | 2.257 | 2.258 | 2.325 |
| X1 K4 scattering scale 0.5 | 3.452 | 2.778 | 2.42 | 2.343 | 2.254 | 2.258 | 2.325 |
| X2 K4 scattering scale 2 | 3.435 | 2.776 | 2.428 | 2.34 | 2.263 | 2.259 | 2.327 |
| X3 K4 with fixed seed pT in Q | 3.385 | 2.79 | 2.419 | 2.334 | 2.257 | 2.258 | 2.325 |
| X4 K4 seed prior 100x wider (variance) | 3.425 | 2.793 | 2.419 | 2.352 | 2.249 | 2.299 | 2.355 |
| X5 K4 no bend | 3.511 | 2.904 | 2.655 | 2.559 | 2.5 | 2.505 | 2.584 |
| X6 K3b no material before first stub, official unc. term kept | 3.298 | 2.755 | 2.433 | 2.37 | 2.257 | 2.259 | 2.328 |
| X4b K4 seed prior variance x100 | 3.425 | 2.793 | 2.419 | 2.352 | 2.249 | 2.299 | 2.355 |
| X4c K4 seed prior variance x0.01 | 3.482 | 2.805 | 2.418 | 2.342 | 2.255 | 2.258 | 2.325 |
| X4d K4 seed prior variance x1e4 | 3.502 | 2.756 | 2.573 | 2.488 | 2.467 | 2.465 | 2.551 |
| Z0 official-style stub covariance (phi,z diagonal) everywhere | 3.558 | 3.219 | 3.092 | 2.993 | 2.969 | 2.985 | 3.057 |
| Z1 official-style covariance for tilted barrel modules only | 3.532 | 3.058 | 2.829 | 2.749 | 2.69 | 2.719 | 2.762 |
| Z2 official-style covariance for disk modules only | 3.755 | 3.442 | 3.806 | 4.04 | 4.012 | 3.737 | 4.029 |
| S0 K4 linearised at the official KF output | 3.405 | 2.783 | 2.422 | 2.332 | 2.261 | 2.268 | 2.331 |
| S1 K0 default info linearised at the official KF output | 3.45 | 2.965 | 2.696 | 2.534 | 2.529 | 2.533 | 2.636 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result | 3.4 | 2.784 | 2.419 | 2.335 | 2.26 | 2.258 | 2.325 |
| P2 pre-kink 0.08 at 8cm | 3.396 | 2.779 | 2.419 | 2.334 | 2.257 | 2.258 | 2.325 |
| K0 default info + LUT | 3.474 | 3.035 | 2.685 | 2.616 | 2.473 | 2.523 | 2.637 |
| K1 +Lorentz + LUT | 3.481 | 3.021 | 2.68 | 2.627 | 2.503 | 2.542 | 2.606 |
| K2 +bend + LUT | 3.669 | 2.836 | 2.446 | 2.366 | 2.222 | 2.221 | 2.348 |
| K3a +process noise, filter only + LUT | 3.534 | 2.814 | 2.432 | 2.35 | 2.218 | 2.225 | 2.345 |
| K3b +process noise, RTS smoother + LUT | 3.459 | 2.795 | 2.432 | 2.347 | 2.218 | 2.224 | 2.346 |
| K3c +process noise, outside-in refit + LUT | 3.455 | 2.805 | 2.431 | 2.357 | 2.218 | 2.224 | 2.349 |
| K4 +material before first stub (RTS) + LUT | 3.459 | 2.795 | 2.432 | 2.347 | 2.218 | 2.224 | 2.346 |
| K4c material before first stub (outside-in) + LUT | 3.455 | 2.805 | 2.431 | 2.357 | 2.218 | 2.224 | 2.349 |
| X1 K4 scattering scale 0.5 + LUT | 3.444 | 2.847 | 2.424 | 2.345 | 2.22 | 2.222 | 2.35 |
| X2 K4 scattering scale 2 + LUT | 3.396 | 2.799 | 2.43 | 2.352 | 2.224 | 2.222 | 2.345 |
| X3 K4 with fixed seed pT in Q + LUT | 3.453 | 2.799 | 2.432 | 2.357 | 2.218 | 2.224 | 2.349 |
| X4 K4 seed prior 100x wider (variance) + LUT | 3.474 | 2.849 | 2.436 | 2.357 | 2.234 | 2.27 | 2.379 |
| X5 K4 no bend + LUT | 3.518 | 2.954 | 2.645 | 2.61 | 2.488 | 2.537 | 2.601 |
| X6 K3b no material before first stub, official unc. term kept + LUT | 3.317 | 2.81 | 2.441 | 2.367 | 2.216 | 2.219 | 2.349 |
| X4b K4 seed prior variance x100 + LUT | 3.474 | 2.849 | 2.436 | 2.357 | 2.234 | 2.27 | 2.379 |
| X4c K4 seed prior variance x0.01 + LUT | 3.487 | 2.837 | 2.42 | 2.356 | 2.22 | 2.224 | 2.349 |
| X4d K4 seed prior variance x1e4 + LUT | 3.544 | 2.819 | 2.594 | 2.549 | 2.429 | 2.521 | 2.596 |
| S0 K4 linearised at the official KF output + LUT | 3.463 | 2.793 | 2.432 | 2.352 | 2.217 | 2.23 | 2.343 |
| S1 K0 default info linearised at the official KF output + LUT | 3.467 | 3.046 | 2.702 | 2.614 | 2.482 | 2.533 | 2.652 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result + LUT | 3.458 | 2.796 | 2.434 | 2.347 | 2.218 | 2.224 | 2.346 |
| P2 pre-kink 0.08 at 8cm + LUT | 3.456 | 2.798 | 2.431 | 2.357 | 2.219 | 2.224 | 2.349 |

phi [mrad] 1 sigma

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 4.394 | 2.355 | 1.272 | 0.9365 | 0.9144 | 0.8984 | 0.8786 |
| official KF + LUT | 3.414 | 1.993 | 1.147 | 0.9333 | 1.039 | 0.6861 | 0.729 |
| P0 port float | 4.653 | 2.408 | 1.288 | 0.9223 | 0.9104 | 0.8966 | 0.8635 |
| P0 port quantised | 4.653 | 2.408 | 1.288 | 0.9223 | 0.9104 | 0.8966 | 0.8635 |
| P1 port float | 4.57 | 2.423 | 1.289 | 0.9361 | 0.9005 | 0.8995 | 0.8709 |
| P1 port quantised | 4.57 | 2.423 | 1.289 | 0.9361 | 0.9005 | 0.8995 | 0.8709 |
| P4 port float | 4.701 | 2.365 | 1.168 | 0.8296 | 0.7597 | 0.7336 | 0.7349 |
| P4 port quantised | 4.701 | 2.365 | 1.168 | 0.8296 | 0.7597 | 0.7336 | 0.7349 |
| K0 default info | 4.714 | 2.364 | 1.167 | 0.8361 | 0.7492 | 0.7352 | 0.7384 |
| K1 +Lorentz | 4.746 | 2.365 | 1.156 | 0.8308 | 0.7418 | 0.7195 | 0.7119 |
| K2 +bend | 4.918 | 2.444 | 1.096 | 0.6729 | 0.597 | 0.5623 | 0.5507 |
| K3a +process noise, filter only | 5.334 | 2.525 | 1.105 | 0.6714 | 0.5949 | 0.5653 | 0.5511 |
| K3b +process noise, RTS smoother | 4.896 | 2.401 | 1.088 | 0.6732 | 0.5953 | 0.5646 | 0.5503 |
| K3c +process noise, outside-in refit | 4.896 | 2.417 | 1.09 | 0.6739 | 0.5958 | 0.5634 | 0.5501 |
| K4 +material before first stub (RTS) | 4.904 | 2.404 | 1.088 | 0.6732 | 0.5953 | 0.5646 | 0.5503 |
| K4c material before first stub (outside-in) | 4.896 | 2.417 | 1.09 | 0.6739 | 0.5958 | 0.5634 | 0.5501 |
| X1 K4 scattering scale 0.5 | 4.988 | 2.428 | 1.09 | 0.6706 | 0.5953 | 0.564 | 0.5503 |
| X2 K4 scattering scale 2 | 4.923 | 2.393 | 1.086 | 0.6749 | 0.5954 | 0.5652 | 0.5504 |
| X3 K4 with fixed seed pT in Q | 4.921 | 2.416 | 1.09 | 0.6739 | 0.5958 | 0.5634 | 0.5501 |
| X4 K4 seed prior 100x wider (variance) | 4.967 | 2.411 | 1.087 | 0.6765 | 0.6061 | 0.5691 | 0.5545 |
| X5 K4 no bend | 4.835 | 2.44 | 1.167 | 0.8301 | 0.7427 | 0.7196 | 0.7112 |
| X6 K3b no material before first stub, official unc. term kept | 4.875 | 2.386 | 1.089 | 0.6742 | 0.5968 | 0.5635 | 0.5506 |
| X4b K4 seed prior variance x100 | 4.967 | 2.411 | 1.087 | 0.6765 | 0.6061 | 0.5691 | 0.5545 |
| X4c K4 seed prior variance x0.01 | 4.979 | 2.436 | 1.09 | 0.6717 | 0.5955 | 0.5635 | 0.5502 |
| X4d K4 seed prior variance x1e4 | 4.953 | 2.411 | 1.097 | 0.6904 | 0.6625 | 0.6291 | 0.5886 |
| Z0 official-style stub covariance (phi,z diagonal) everywhere | 7.894 | 4.187 | 2.649 | 2.635 | 2.514 | 2.584 | 2.529 |
| Z1 official-style covariance for tilted barrel modules only | 4.653 | 2.419 | 1.225 | 0.901 | 0.8336 | 0.829 | 0.816 |
| Z2 official-style covariance for disk modules only | 8.035 | 4.34 | 2.808 | 2.914 | 2.723 | 2.884 | 2.819 |
| S0 K4 linearised at the official KF output | 4.854 | 2.402 | 1.085 | 0.6708 | 0.5954 | 0.5658 | 0.5513 |
| S1 K0 default info linearised at the official KF output | 4.676 | 2.372 | 1.171 | 0.8392 | 0.7456 | 0.7437 | 0.7403 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result | 4.908 | 2.388 | 1.087 | 0.6733 | 0.5953 | 0.5646 | 0.5503 |
| P2 pre-kink 0.08 at 8cm | 4.969 | 2.412 | 1.09 | 0.6742 | 0.5958 | 0.5634 | 0.55 |
| K0 default info + LUT | 3.54 | 1.943 | 1.042 | 0.815 | 0.8176 | 0.6647 | 0.6143 |
| K1 +Lorentz + LUT | 3.506 | 1.913 | 1.02 | 0.793 | 0.8072 | 0.6421 | 0.6073 |
| K2 +bend + LUT | 3.574 | 1.857 | 0.8827 | 0.6184 | 0.6488 | 0.536 | 0.4898 |
| K3a +process noise, filter only + LUT | 3.772 | 1.857 | 0.8802 | 0.6166 | 0.6512 | 0.5379 | 0.4865 |
| K3b +process noise, RTS smoother + LUT | 3.529 | 1.813 | 0.8787 | 0.6158 | 0.6509 | 0.5378 | 0.4868 |
| K3c +process noise, outside-in refit + LUT | 3.507 | 1.813 | 0.8785 | 0.6155 | 0.6508 | 0.5356 | 0.487 |
| K4 +material before first stub (RTS) + LUT | 3.523 | 1.813 | 0.8786 | 0.6158 | 0.6509 | 0.5378 | 0.4868 |
| K4c material before first stub (outside-in) + LUT | 3.507 | 1.813 | 0.8785 | 0.6155 | 0.6508 | 0.5356 | 0.487 |
| X1 K4 scattering scale 0.5 + LUT | 3.573 | 1.818 | 0.8773 | 0.6139 | 0.6515 | 0.5351 | 0.4869 |
| X2 K4 scattering scale 2 + LUT | 3.517 | 1.846 | 0.8789 | 0.6154 | 0.6494 | 0.5353 | 0.4863 |
| X3 K4 with fixed seed pT in Q + LUT | 3.522 | 1.809 | 0.8784 | 0.6154 | 0.6508 | 0.5356 | 0.487 |
| X4 K4 seed prior 100x wider (variance) + LUT | 3.543 | 1.81 | 0.8817 | 0.6289 | 0.649 | 0.5429 | 0.4904 |
| X5 K4 no bend + LUT | 3.596 | 1.892 | 1.015 | 0.792 | 0.8056 | 0.6416 | 0.6077 |
| X6 K3b no material before first stub, official unc. term kept + LUT | 3.528 | 1.813 | 0.8808 | 0.6173 | 0.648 | 0.5374 | 0.4886 |
| X4b K4 seed prior variance x100 + LUT | 3.543 | 1.81 | 0.8817 | 0.6289 | 0.649 | 0.5429 | 0.4904 |
| X4c K4 seed prior variance x0.01 + LUT | 3.627 | 1.845 | 0.8777 | 0.6131 | 0.6511 | 0.5356 | 0.487 |
| X4d K4 seed prior variance x1e4 + LUT | 3.524 | 1.838 | 0.9054 | 0.6548 | 0.6848 | 0.5987 | 0.5363 |
| S0 K4 linearised at the official KF output + LUT | 3.507 | 1.803 | 0.8844 | 0.6135 | 0.6471 | 0.5385 | 0.4912 |
| S1 K0 default info linearised at the official KF output + LUT | 3.489 | 1.938 | 1.045 | 0.8173 | 0.8268 | 0.673 | 0.6161 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result + LUT | 3.535 | 1.812 | 0.8796 | 0.6158 | 0.6511 | 0.5382 | 0.4876 |
| P2 pre-kink 0.08 at 8cm + LUT | 3.538 | 1.803 | 0.8787 | 0.6155 | 0.6507 | 0.5356 | 0.487 |

pt [%] 1 sigma

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 2.193 | 2.591 | 4 | 7.719 | 15.13 | 21.54 | 29.95 |
| official KF + LUT | 1.954 | 2.407 | 3.845 | 7.789 | 17.04 | 15.86 | 19.84 |
| P0 port float | 2.264 | 2.612 | 3.966 | 7.611 | 14.66 | 20.86 | 29.48 |
| P0 port quantised | 2.263 | 2.619 | 3.975 | 7.72 | 14.56 | 20.92 | 29.66 |
| P1 port float | 2.252 | 2.629 | 3.975 | 7.744 | 14.58 | 20.89 | 29.36 |
| P1 port quantised | 2.251 | 2.611 | 3.977 | 7.741 | 14.71 | 20.92 | 29.21 |
| P4 port float | 2.235 | 2.407 | 3.528 | 6.995 | 12.26 | 17.26 | 24.31 |
| P4 port quantised | 2.233 | 2.403 | 3.532 | 6.987 | 12.24 | 17.44 | 24.35 |
| K0 default info | 2.223 | 2.401 | 3.466 | 6.857 | 11.89 | 17.39 | 24.13 |
| K1 +Lorentz | 2.258 | 2.345 | 3.485 | 6.673 | 11.45 | 16.96 | 23.86 |
| K2 +bend | 2.187 | 2.21 | 2.992 | 5.21 | 9.333 | 12.95 | 18.29 |
| K3a +process noise, filter only | 2.027 | 2.124 | 2.964 | 5.168 | 9.329 | 12.91 | 18.31 |
| K3b +process noise, RTS smoother | 2.027 | 2.124 | 2.964 | 5.168 | 9.329 | 12.91 | 18.31 |
| K3c +process noise, outside-in refit | 2.039 | 2.11 | 2.97 | 5.162 | 9.379 | 12.9 | 18.32 |
| K4 +material before first stub (RTS) | 2.027 | 2.124 | 2.964 | 5.168 | 9.329 | 12.91 | 18.31 |
| K4c material before first stub (outside-in) | 2.039 | 2.11 | 2.97 | 5.162 | 9.379 | 12.9 | 18.32 |
| X1 K4 scattering scale 0.5 | 2.098 | 2.131 | 2.979 | 5.17 | 9.354 | 12.9 | 18.31 |
| X2 K4 scattering scale 2 | 2.023 | 2.11 | 2.949 | 5.157 | 9.296 | 12.91 | 18.31 |
| X3 K4 with fixed seed pT in Q | 2.038 | 2.113 | 2.97 | 5.162 | 9.379 | 12.9 | 18.32 |
| X4 K4 seed prior 100x wider (variance) | 2.052 | 2.107 | 2.973 | 5.206 | 9.494 | 13.1 | 18.9 |
| X5 K4 no bend | 2.123 | 2.268 | 3.428 | 6.692 | 11.45 | 16.95 | 23.86 |
| X6 K3b no material before first stub, official unc. term kept | 2.097 | 2.156 | 2.98 | 5.188 | 9.337 | 12.96 | 18.31 |
| X4b K4 seed prior variance x100 | 2.052 | 2.107 | 2.973 | 5.206 | 9.494 | 13.1 | 18.9 |
| X4c K4 seed prior variance x0.01 | 2.135 | 2.122 | 2.969 | 5.163 | 9.385 | 12.9 | 18.32 |
| X4d K4 seed prior variance x1e4 | 2.153 | 2.149 | 3.261 | 6.069 | 11.45 | 14.83 | 23.27 |
| Z0 official-style stub covariance (phi,z diagonal) everywhere | 5.296 | 5.623 | 10.36 | 27.68 | 47.61 | 67.06 | 87.23 |
| Z1 official-style covariance for tilted barrel modules only | 2.229 | 2.484 | 3.752 | 7.392 | 13.23 | 18.67 | 26.22 |
| Z2 official-style covariance for disk modules only | 5.224 | 5.673 | 10.88 | 30.28 | 47.58 | 70.1 | 90.31 |
| S0 K4 linearised at the official KF output | 2.026 | 2.13 | 2.947 | 5.155 | 9.325 | 12.81 | 18.48 |
| S1 K0 default info linearised at the official KF output | 2.238 | 2.423 | 3.515 | 6.862 | 11.8 | 17.42 | 24.11 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result | 2.019 | 2.13 | 2.964 | 5.167 | 9.324 | 12.9 | 18.34 |
| P2 pre-kink 0.08 at 8cm | 2.034 | 2.117 | 2.976 | 5.164 | 9.377 | 12.9 | 18.32 |
| K0 default info + LUT | 1.966 | 2.225 | 3.256 | 6.769 | 13.95 | 14.84 | 16.73 |
| K1 +Lorentz + LUT | 1.965 | 2.185 | 3.271 | 6.631 | 13.35 | 14.33 | 16.65 |
| K2 +bend + LUT | 1.917 | 2.029 | 2.761 | 5.014 | 9.893 | 11.89 | 14.06 |
| K3a +process noise, filter only + LUT | 1.883 | 1.995 | 2.769 | 4.992 | 9.954 | 11.82 | 14.06 |
| K3b +process noise, RTS smoother + LUT | 1.883 | 1.995 | 2.77 | 4.992 | 9.954 | 11.82 | 14.06 |
| K3c +process noise, outside-in refit + LUT | 1.89 | 2 | 2.768 | 4.988 | 9.934 | 11.81 | 14.07 |
| K4 +material before first stub (RTS) + LUT | 1.883 | 1.996 | 2.77 | 4.992 | 9.954 | 11.82 | 14.06 |
| K4c material before first stub (outside-in) + LUT | 1.89 | 2 | 2.768 | 4.988 | 9.934 | 11.81 | 14.07 |
| X1 K4 scattering scale 0.5 + LUT | 1.873 | 1.996 | 2.773 | 4.992 | 9.952 | 11.8 | 14.05 |
| X2 K4 scattering scale 2 + LUT | 1.891 | 1.947 | 2.783 | 5.018 | 9.975 | 11.84 | 14.05 |
| X3 K4 with fixed seed pT in Q + LUT | 1.91 | 1.996 | 2.769 | 4.988 | 9.934 | 11.81 | 14.07 |
| X4 K4 seed prior 100x wider (variance) + LUT | 1.861 | 1.956 | 2.812 | 5.029 | 10.02 | 12.03 | 14.44 |
| X5 K4 no bend + LUT | 1.929 | 2.125 | 3.219 | 6.678 | 13.28 | 14.2 | 16.67 |
| X6 K3b no material before first stub, official unc. term kept + LUT | 1.915 | 2.02 | 2.743 | 4.968 | 9.917 | 11.91 | 14.06 |
| X4b K4 seed prior variance x100 + LUT | 1.861 | 1.956 | 2.812 | 5.029 | 10.02 | 12.03 | 14.44 |
| X4c K4 seed prior variance x0.01 + LUT | 1.897 | 1.954 | 2.764 | 4.987 | 9.936 | 11.81 | 14.06 |
| X4d K4 seed prior variance x1e4 + LUT | 1.94 | 2.022 | 3.092 | 5.906 | 12.53 | 13.3 | 16.12 |
| S0 K4 linearised at the official KF output + LUT | 1.911 | 1.992 | 2.781 | 4.989 | 9.86 | 11.83 | 14.2 |
| S1 K0 default info linearised at the official KF output + LUT | 1.988 | 2.226 | 3.278 | 6.798 | 14.24 | 15 | 16.8 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result + LUT | 1.899 | 1.996 | 2.769 | 4.993 | 9.957 | 11.81 | 14.09 |
| P2 pre-kink 0.08 at 8cm + LUT | 1.91 | 1.994 | 2.768 | 4.99 | 9.935 | 11.82 | 14.07 |

eta [1e-4] 1 sigma

| row | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|
| official KF | 34.2 | 24.25 | 19.82 | 19.22 | 18.38 | 18.82 | 19.4 |
| official KF + LUT | 33.22 | 25.03 | 19.87 | 19.49 | 18.37 | 19.34 | 19.62 |
| P0 port float | 34.01 | 24.33 | 19.84 | 19.11 | 18.75 | 18.92 | 19.29 |
| P0 port quantised | 33.96 | 24.2 | 19.9 | 19.21 | 18.51 | 18.82 | 19.26 |
| P1 port float | 34 | 24.3 | 19.87 | 19.16 | 18.76 | 18.93 | 19.35 |
| P1 port quantised | 34.06 | 24.2 | 19.91 | 19.21 | 18.51 | 18.82 | 19.33 |
| P4 port float | 33.34 | 22.94 | 17.94 | 16.52 | 16.04 | 16.11 | 16.55 |
| P4 port quantised | 33.77 | 23.12 | 17.97 | 16.46 | 16.4 | 16.15 | 16.69 |
| K0 default info | 33.68 | 22.8 | 17.86 | 16.25 | 16.1 | 15.92 | 16.5 |
| K1 +Lorentz | 33.66 | 22.68 | 17.83 | 16.23 | 15.77 | 15.7 | 16.46 |
| K2 +bend | 35.21 | 22.19 | 16.36 | 14.94 | 14.14 | 14.08 | 14.69 |
| K3a +process noise, filter only | 33.11 | 21.68 | 16.3 | 14.72 | 14.15 | 14.06 | 14.7 |
| K3b +process noise, RTS smoother | 32.82 | 21.48 | 16.3 | 14.73 | 14.15 | 14.07 | 14.69 |
| K3c +process noise, outside-in refit | 32.92 | 21.54 | 16.3 | 14.73 | 14.14 | 14.07 | 14.69 |
| K4 +material before first stub (RTS) | 32.83 | 21.48 | 16.3 | 14.73 | 14.15 | 14.07 | 14.69 |
| K4c material before first stub (outside-in) | 32.92 | 21.54 | 16.3 | 14.73 | 14.14 | 14.07 | 14.69 |
| X1 K4 scattering scale 0.5 | 33.49 | 21.92 | 16.33 | 14.81 | 14.15 | 14.07 | 14.69 |
| X2 K4 scattering scale 2 | 33.2 | 21.7 | 16.31 | 14.74 | 14.13 | 14.08 | 14.7 |
| X3 K4 with fixed seed pT in Q | 32.85 | 21.51 | 16.3 | 14.73 | 14.14 | 14.07 | 14.69 |
| X4 K4 seed prior 100x wider (variance) | 33.35 | 21.51 | 16.4 | 15.02 | 14.27 | 14.14 | 14.83 |
| X5 K4 no bend | 34.11 | 22.31 | 17.67 | 16.24 | 15.79 | 15.72 | 16.45 |
| X6 K3b no material before first stub, official unc. term kept | 32.3 | 21.99 | 16.37 | 14.94 | 14.13 | 14.09 | 14.7 |
| X4b K4 seed prior variance x100 | 33.35 | 21.51 | 16.4 | 15.02 | 14.27 | 14.14 | 14.83 |
| X4c K4 seed prior variance x0.01 | 34.65 | 21.98 | 16.33 | 14.73 | 14.14 | 14.07 | 14.69 |
| X4d K4 seed prior variance x1e4 | 34.23 | 22.31 | 17.08 | 15.89 | 15.25 | 15.17 | 15.63 |
| Z0 official-style stub covariance (phi,z diagonal) everywhere | 34.21 | 24.31 | 19.86 | 19.13 | 18.74 | 18.89 | 19.3 |
| Z1 official-style covariance for tilted barrel modules only | 33.54 | 23.47 | 18.44 | 16.91 | 16.68 | 16.81 | 16.95 |
| Z2 official-style covariance for disk modules only | 35.21 | 25.96 | 23.88 | 25.24 | 23.71 | 23.04 | 24.47 |
| S0 K4 linearised at the official KF output | 32.9 | 21.45 | 16.34 | 14.72 | 14.13 | 14.11 | 14.64 |
| S1 K0 default info linearised at the official KF output | 33.72 | 22.99 | 17.91 | 16.25 | 16.09 | 15.92 | 16.52 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result | 32.85 | 21.47 | 16.32 | 14.73 | 14.15 | 14.07 | 14.69 |
| P2 pre-kink 0.08 at 8cm | 32.71 | 21.54 | 16.31 | 14.73 | 14.14 | 14.07 | 14.69 |
| K0 default info + LUT | 32.73 | 23.08 | 17.71 | 16.56 | 16.11 | 15.97 | 16.71 |
| K1 +Lorentz + LUT | 32.81 | 22.94 | 17.88 | 16.36 | 15.8 | 15.77 | 16.62 |
| K2 +bend + LUT | 35.02 | 22.98 | 16.36 | 15.03 | 14.2 | 14.03 | 14.61 |
| K3a +process noise, filter only + LUT | 33.82 | 22.33 | 16.36 | 14.93 | 14.15 | 14.07 | 14.59 |
| K3b +process noise, RTS smoother + LUT | 33.23 | 22.08 | 16.34 | 14.96 | 14.15 | 14.07 | 14.59 |
| K3c +process noise, outside-in refit + LUT | 33.17 | 22.25 | 16.35 | 14.94 | 14.15 | 14.03 | 14.6 |
| K4 +material before first stub (RTS) + LUT | 33.24 | 22.08 | 16.34 | 14.96 | 14.15 | 14.07 | 14.59 |
| K4c material before first stub (outside-in) + LUT | 33.17 | 22.25 | 16.35 | 14.94 | 14.15 | 14.03 | 14.6 |
| X1 K4 scattering scale 0.5 + LUT | 33.54 | 22.49 | 16.39 | 14.92 | 14.15 | 14.03 | 14.59 |
| X2 K4 scattering scale 2 + LUT | 32.43 | 22.45 | 16.41 | 14.99 | 14.1 | 14.07 | 14.59 |
| X3 K4 with fixed seed pT in Q + LUT | 33.19 | 22.26 | 16.34 | 14.94 | 14.15 | 14.03 | 14.6 |
| X4 K4 seed prior 100x wider (variance) + LUT | 33.3 | 22.18 | 16.45 | 14.99 | 14.12 | 14.1 | 14.91 |
| X5 K4 no bend + LUT | 33.37 | 22.58 | 17.69 | 16.4 | 15.77 | 15.81 | 16.58 |
| X6 K3b no material before first stub, official unc. term kept + LUT | 32.92 | 23.01 | 16.34 | 15.02 | 14.23 | 14.04 | 14.62 |
| X4b K4 seed prior variance x100 + LUT | 33.3 | 22.18 | 16.45 | 14.99 | 14.12 | 14.1 | 14.91 |
| X4c K4 seed prior variance x0.01 + LUT | 34.89 | 22.27 | 16.35 | 14.94 | 14.15 | 14.03 | 14.59 |
| X4d K4 seed prior variance x1e4 + LUT | 33.97 | 22.7 | 17.1 | 16.22 | 15.23 | 15.36 | 15.82 |
| S0 K4 linearised at the official KF output + LUT | 33.19 | 22.2 | 16.3 | 14.95 | 14.24 | 14.07 | 14.6 |
| S1 K0 default info linearised at the official KF output + LUT | 32.53 | 22.96 | 17.72 | 16.52 | 16.18 | 15.95 | 16.73 |
| S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result + LUT | 33.07 | 22.14 | 16.34 | 14.95 | 14.14 | 14.06 | 14.59 |
| P2 pre-kink 0.08 at 8cm + LUT | 33.1 | 22.24 | 16.34 | 14.93 | 14.15 | 14.03 | 14.6 |