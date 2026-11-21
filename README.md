# outerML

Fall 2026 research, CMS Phase-2 L1 track trigger: correcting the five track parameters (pT, η, φ, d0, z0) of the outer-tracker fit with classical fits and FPGA-sized neural nets.

| Folder | Dates (2026) | Hits | Contents |
|---|---|---|---|
| [`d0-recovery/`](d0-recovery) | Sep 1 to Oct 2 | sim | Can outer-only hits recover d0? Hit extraction, Kasa/EKF fits, learned calibrators |
| [`small-NN/`](small-NN) | Oct 1 to Oct 20 | sim | Small NN correcting FastFit: size, precision, XGBoost, new samples, transformers, η dependence |
| [`hls4ml/`](hls4ml) | Oct 16 to Nov 20 | sim, then reco from Nov 2 | FPGA-sized nets (VU13P), then reco hits, L1 stubs, Kalman filter, Cramér-Rao limit |
| [`presentations/`](presentations) | Oct 19 to Nov 20 | | Group-meeting decks |

`small-NN/` and `hls4ml/` keep their original paths: `hls4ml` imports `small-NN` code, and both are mirrored on lnx4555.

## d0-recovery (Sep, sim hits)

| Study | Dates | Result | Read first |
|---|---|---|---|
| `notebook` | Sep 1-8 | Log of the older recovering-d0 project (SimToRecoDL) | [log.md](d0-recovery/notebook/recovering-d0/log.md) |
| `recovering-d0` | Sep 1-25 | Full muon hit table from CMSSW ntuples: 394,511 hits, 22,512 tracks | [log.md](d0-recovery/notebook/recovering-d0/log.md) |
| `overnight` | Sep 2 to Oct 1 | d0 vs inner hit-radius cutoff. Outer only (r ≥ 19.5 cm): Pearson r(fit d0, true d0) 0.114 Kasa, 0.600 KF + Kasa + boosted; no signal at 77.4 cm (< 3 hits) | [REPORT.md](d0-recovery/overnight/REPORT.md) |
| `codex` | Sep 8 to Oct 2 | Outer-only Kasa/EKF helix fits + learned d0 calibrators: d0 Pearson r 0.098 (Kasa) → 0.590 (circle ensemble) | [REPORT.md](d0-recovery/codex/REPORT.md) |
| `codex/9-11` | Sep 11 | Meeting material: hit selection, held-out predictions by radius cutoff | [README.md](d0-recovery/codex/9-11/README.md) |
| `codex/kasa-uncertainty` | Sep 25 | Per-track Kasa d0 σ: pull RMS 1.065 (pT 0-50 GeV), 0.999 (100-150 GeV) | [README.md](d0-recovery/codex/kasa-uncertainty/README.md) |
| `codex/outer-kasa-by-hit-count` | Sep 25 | Kasa error vs hit count: d0 RMSE 72.2 µm (6 hits), 63.5 µm (7 hits) | [README.md](d0-recovery/codex/outer-kasa-by-hit-count/README.md) |
| `classical-fitting` | Sep 21-22 | Weighted least-squares covariance demo | [General-LS-Theory.py](d0-recovery/classical-fitting/General-LS-Theory.py) |
| `variance-heads` | Sep 22 | Per-track d0 σ heads: median σ 4.53 µm (all hits) vs 9.15 µm (r ≥ 97.2 cm); pull RMS 0.985, 1.026 | [REPORT.md](d0-recovery/variance-heads/REPORT.md) |
| `kasa-d0-vs-truth` | Oct 2 | Kasa d0 vs true d0, pT 0-30, 65-100, > 135 GeV | [plots](d0-recovery/kasa-d0-vs-truth) |

## small-NN (Oct, sim hits)

| Study | Dates | Result | Read first |
|---|---|---|---|
| Part 1 `summary` | Oct 4 | Size/precision sweep: 256/128 MLP (43,402 parameters), d0 residual RMSE 12.15 µm | [summary.pdf](small-NN/summary/summary.pdf) |
| Part 2 `summary_full` | Oct 5 | One net vs per-region nets, full η: d0 RMSE 178 µm (FastFit) → 12 µm; regional nets no better | [summary_full.pdf](small-NN/summary_full/summary_full.pdf) |
| Part 3 `summary_xgb` | Oct 5 | XGBoost alone ≈ 52 µm d0 RMSE vs NN 12.1 µm; NN + XGBoost 11.4 µm | [summary_xgb.pdf](small-NN/summary_xgb/summary_xgb.pdf) |
| Part 4 `summary_newdata` | Oct 7 | Zero-shot on 6-pion and ttbar PU200: median d0 error 10.3 / 12.1 µm vs 5.4 µm on muons | [summary_newdata.pdf](small-NN/summary_newdata/summary_newdata.pdf) |
| `complete-review` | Oct 7 | Audit of parts 1-4: zero predictor d0 RMSE 8.93 µm vs NN 12.07 µm (muon holdout) | [review.pdf](small-NN/complete-review/review.pdf) |
| Part 5 `transformer_study` | Oct 7-8 | 7,098-parameter transformer: median d0 error 5.39 µm vs MLP 6.81 µm; RMSE 36.9 vs 12.07 µm (4 tracks > 1 mm) | [summary_tr.pdf](small-NN/transformer_study/summary_tr/summary_tr.pdf) |
| `eta-vs-param` | Oct 1-16 | d0 residual SD on 4,502 tracks: FastFit 68.79 µm, NN 14.76 µm, predict zero 8.80 µm; `archive/` holds the Oct 2 version | [STRICT_D0_RESOLUTION.md](small-NN/eta-vs-param/STRICT_D0_RESOLUTION.md) |
| `z0d0_64x64` | Oct 14-20 | 64x64 MLP runs for z0 and d0 (code imported by `hls4ml`) | |

## hls4ml (Oct-Nov, sim hits then reco hits)

1σ resolution = half the 16-84 % spread of the error.

| Study | Dates | Result | Read first |
|---|---|---|---|
| `summary` | Oct 16-23 | Prompt-trained d0 net collapses to d0 = 0 (slope 0.14); fixed with a flat d0 prior | [summary.pdf](hls4ml/summary/summary.pdf) |
| `hits-signal` | Oct 23 | Leak-free: hits add d0 information, 1σ resolution 40.2 → 36.0 µm | [summary.pdf](hls4ml/hits-signal/summary.pdf) |
| `split-vs-3d` | Oct 23 | Joint 3D helix vs split circle + line: median \|Δd0\| 0.017 µm, against 51 µm resolution | [summary.pdf](hls4ml/split-vs-3d/summary.pdf) |
| `fpga-config` | Oct 25 to Nov 5 | Chosen nets: ≈ 256 DSPs for all five parameters (2.1 % of a VU13P); d0 51.1 → 35.7 µm, z0 112.3 → 74.3 µm | [summary.pdf](hls4ml/fpga-config/summary.pdf) |
| `next-tests` | Oct 28-29 | Prompt d0: FastFit 51.1 µm, 2 innermost hits 42.5 µm, net 35.5 µm | [PLAN.md](hls4ml/next-tests/PLAN.md) |
| `two-gauss` | Nov 2-5 | Error model: 2 Gaussians χ²/ndf 12.6-17.2, 4 Gaussians 1.00-1.18 | [summary.pdf](hls4ml/two-gauss/summary.pdf) |
| `phi-frame` | Nov 2-5 | Rotating each track to φ = 0: largest change 0.84 % of the resolution (600 nets) | [summary.pdf](hls4ml/phi-frame/summary.pdf) |
| `reco/reco-hits` | Nov 2-5 | FastFit on reco hits: d0 51 → 383 µm, z0 112 µm → 10.4 mm | [summary.pdf](hls4ml/reco/reco-hits/summary.pdf) |
| `reco/reco-study` | Nov 3-5 | Hit-error-weighted robust fit + lookup table: d0 103 µm, z0 1.48 mm, pT 2.44 % of true pT | [summary.pdf](hls4ml/reco/reco-study/summary.pdf) |
| `reco/reco-limits` | Nov 9 | Cramér-Rao limit: fit + lookup table d0 97 µm, z0 1.44 mm (1.02-1.12x the limit); sim nets retrained on reco 2.2-3.1x | [summary.pdf](hls4ml/reco/reco-limits/summary.pdf) |
| `reco/reco-why` | Nov 13 | Missing OT simhits 0.087 %; 97 % of z0 and η information from PS macro-pixels | [README.md](hls4ml/reco/reco-why/README.md) |
| `reco/reco-hitmodel` | Nov 13-17 | Per-hit model gains 1-3 % per parameter on muons, 0 on ttbar PU200; reco loss is binary readout | [README.md](hls4ml/reco/reco-hitmodel/README.md) |
| `reco/reco-allhits` | Nov 16 | Every layer/disk hit: d0 123.3 → 110.8 µm, z0 1.549 → 1.412 mm, at 1504 vs 1137 DSPs | [report.md](hls4ml/reco/reco-allhits/report.md) |
| `reco/reco-wnets` | Nov 16-17 | Chosen nets on the weighted fit: d0 16x16 (193 DSPs), others 8x8 | [report.md](hls4ml/reco/reco-wnets/report.md) |
| `kalman` | Nov 15-17 | pT ≥ 135 GeV: default KF 4.93 %, improved KF 2.50 %, limit 2.49 % of true pT; improved KF 185-308 DSPs vs 683 | [README.md](hls4ml/kalman/README.md) |
| `reco-final` | Nov 15-20 | Story deck: sim-hit recipe on reco hits from the start | [deck](presentations/2026-11-20-reco-final-v3.pptx) |

Other `hls4ml/reco/` studies (`reco-improve`, `reco-pipeline`, `reco-nn`, `reco-overlap`, `reco-edges`, `reco-cheapfit`, `reco-tails`, `kf-*`) each have a `report.md`, `README.md`, `PLAN.md` or `summary.pdf`. `l1-vs-offline` (official L1 stubs, gun17) and `stubs` (home-made stubs) are code; see [`hls4ml/kalman/README.md`](hls4ml/kalman/README.md).

## Presentations

| Date | Deck | Built by |
|---|---|---|
| Sep 11 | codex meeting material (markdown + plots) | [`d0-recovery/codex/9-11`](d0-recovery/codex/9-11) |
| Oct 19 | [small NN for FPGA](presentations/2026-10-19-small-NN-for-FPGA.pptx) | `hls4ml/deck/build_deck.py` |
| Oct 30 | [we need the hits](presentations/2026-10-30-we-need-the-hits.pptx) | `hls4ml/hits-deck/build_deck.py` |
| Nov 13 | [reco hits](presentations/2026-11-13-reco-hits.pptx) | `hls4ml/reco-deck/build_deck.py` |
| Nov 20 | [reco final v3](presentations/2026-11-20-reco-final-v3.pptx) | `hls4ml/reco-final/` (earlier drafts there) |

`presentations/` holds copies; the working decks stay next to their build scripts.

## Not in git

- Bulk data (`*.npz`, `*.zst`, `*.joblib`, `*.pkl`, `*.tar.gz`, CSVs over 25 MB, about 8 GB): this Mac and `lnx4555:/nfs/cms/tracktrigger/logan/claude_autorun/outerML`
- Sim-hit samples: `../SimToRecoDL` (sibling of this repo)
- Environments: [`requirements.txt`](requirements.txt) is the lnx4555 venv (Python 3.13.5); `d0-recovery/codex` uses uv (`pyproject.toml`, `uv.lock`)
