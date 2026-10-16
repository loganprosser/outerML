# Kasa transverse impact parameter plot: tracks and hits by eta

Counts for the [Kasa $d_0$ residual-sigma plot](plots/kasa_d0_residual_sigma_vs_eta_fixed_pt.png). Each row is a 0.1-wide bin of **true $|\eta|$**. “Tracks” counts muon tracks; “outer hits” counts the retained outer-tracker measurements used by Kasa on those tracks. The two plotted momentum windows are true $p_T=10\pm0.5$ GeV and $100\pm5$ GeV (±5%).

| True $|\eta|$ bin | All tracks | All outer hits | 10 GeV tracks | 10 GeV outer hits | 100 GeV tracks | 100 GeV outer hits |
|---|---:|---:|---:|---:|---:|---:|
| 0.0–0.1 | 2,334 | 15,255 | 20 | 128 | 104 | 679 |
| 0.1–0.2 | 2,614 | 17,150 | 16 | 100 | 142 | 928 |
| 0.2–0.3 | 2,452 | 16,160 | 18 | 115 | 128 | 848 |
| 0.3–0.4 | 2,532 | 16,769 | 12 | 83 | 114 | 757 |
| 0.4–0.5 | 2,602 | 17,423 | 18 | 125 | 118 | 784 |
| 0.5–0.6 | 2,506 | 17,180 | 20 | 136 | 162 | 1,118 |
| 0.6–0.7 | 2,512 | 17,637 | 24 | 163 | 146 | 1,007 |
| 0.7–0.8 | 2,416 | 16,908 | 16 | 110 | 148 | 1,027 |
| 0.8–0.9 | 2,544 | 17,536 | 22 | 150 | 174 | 1,193 |
| **Total** | **22,512** | **152,018** | **166** | **1,110** | **1,236** | **8,341** |

The plotted 10 and 100 GeV lines therefore use **1,402 tracks and 9,451 outer hits** altogether. Every plotted eta bin has at least 10 tracks. The requested $p_T=1\pm0.05$ GeV line has **0 tracks and 0 hits** because this dataset starts above 1.9 GeV. There are no tracks above $|\eta|=0.9$ due to the upstream extraction cut.

Source: [`../../d0-recovery/codex/data/tracks.npz`](../../d0-recovery/codex/data/tracks.npz), prepared from [`../../d0-recovery/recovering-d0/full_hits_output/full_hits_long.csv`](../../d0-recovery/recovering-d0/full_hits_output/full_hits_long.csv). The [plot script](plot_kasa_cern_style.py) uses all cleaned hits with radius at least 19.499369 cm. In this dataset that selects outer-tracker hits (`hit_type=4`) and excludes pixel hits. The cleaning retained lower-sensor outer hits, using a first-hit fallback when no lower-sensor hit was available. Counts are measurements after that cleaning, not the number of detector layers.
