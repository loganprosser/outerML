# W-based correction nets (reco hits)

Small correction nets on top of the hit-error-weighted helix fit (W), trained like the G-based study (reco-study), exported for slides.

## Method
- `swap_w.py`: rebases `data_recofit` to W. X[:, :5] = W (absolute, from FastFit + cols 63-67), 63-67 := FastFit - W, 68-72 := G - W, other columns unchanged. Round-trip asserts for both G and W offsets. Output `fpga-config/data_recow/` (new).
- Training: `reco-study/train_g.py` unchanged, `FC_DATA=data_recow FC_RUNS=runs_recow FC_CLIP_WIDTHS=75`, hidden 8x8 and 16x16, input sets ff (= W), ff_local_cl, ff_local_cl_eq, ff_all, 5 targets, 3 learning rates (3e-3, 1e-3, 3e-4) x 3 seeds (42, 1337, 2024): 360 nets, then `quant_g.py` (holdout-calibrated fixed point), 180 nets per size. Targets as train.py: d0 = true d0 (base d0 is an input), z0/phi/pT/eta = corrections to W.
- Selection (holdout only, never test): per target the size of the deck (d0 16x16; z0, phi, pT, eta 8x8); among 4 input sets x 3 lrs the (set, lr) with the best mean `best_hold_nll` over the 3 seeds.
- `extract_w.py` writes `hls4ml/reco-final/data/w_nets.npz`: `{t}_{prompt,disp}_{pred,sigma}` [3, N] float32 (3 seeds, fixed point, holdout-calibrated), plus `meta` JSON (size, inputs, lr, seeds, hold_nll, dsp, NLL of every (set, lr)). d0 pred is d0 itself (um); the others are corrections to W (z0 um, phi urad, pT %, eta 1e-4), as in reco_nets.npz.
- `eval_w.py` (-> `eval.json`, `logs/eval.log`) scores; same err/scores code as reco-study/analyze.py. 1 sigma resolution = (P84.13 - P15.87)/2 of (estimate - truth); barrel = |eta| < 0.9. d0, phi, pT, eta on test_disp, z0 on test_prompt. pT error = pT_est/pT_true - 1 in %.

## Chosen configs (holdout NLL)
| target | size | inputs | lr | DSP | mean holdout NLL |
|---|---|---|---|---|---|
| d0 | 16x16 | ff_local_cl_eq | 3e-3 | 193 | -1.599 |
| z0 | 8x8 | ff_all | 3e-3 | 100 | 0.620 |
| phi | 8x8 | ff_local_cl_eq | 1e-3 | 84 | 0.814 |
| pT | 8x8 | ff_all | 3e-3 | 100 | 0.787 |
| eta | 8x8 | ff_all | 3e-3 | 100 | 0.559 |

## (a) W base on test (all (barrel))
| target | sample | here | expected |
|---|---|---|---|
| d0 um | disp | 146.66 (63.28) | 146.7 (63.3) |
| z0 mm | prompt | 1.6468 (0.962) | 1.647 (0.962) |
| phi mrad | disp | 0.6691 (0.2346) | 0.669 |
| pT % | disp | 3.7297 (2.085) | 3.73 |
| eta 1e-4 | disp | 21.84 (21.99) | 21.8 |

Reproduced for all five.

## (b) W + chosen net (3-seed mean prediction, fixed point), test
| target | W base | W + net | change | per-seed (all), single seed; the 3-seed mean is better than each |
|---|---|---|---|---|
| d0 um | 146.66 (63.28) | 132.62 (61.33) | -9.6 % of base value | 134.1, 133.6, 133.1 |
| z0 mm | 1.6468 (0.962) | 1.5986 (0.952) | -2.9 % | 1.614, 1.603, 1.608 |
| phi mrad | 0.6691 (0.2346) | 0.6016 (0.2307) | -10.1 % | 0.618, 0.609, 0.610 |
| pT % | 3.7297 (2.085) | 3.3420 (2.126) | -10.4 % | 3.415, 3.360, 3.353 |
| eta 1e-4 | 21.84 (21.99) | 21.55 (22.00) | -1.3 % | 21.63, 21.61, 21.56 |

("change" is relative to the W base value of the same row; barrel pT and eta are not improved.)

## (c) Every input set at the chosen size (test; NOT used for selection), all (barrel)
| target (size) | ff | ff_local_cl | ff_local_cl_eq | ff_all |
|---|---|---|---|---|
| d0 um (16x16) | 136.90 (65.80) | 137.61 (61.16) | 132.62 (61.33) | 131.18 (61.36) |
| z0 mm (8x8) | 1.656 (0.970) | 1.640 (0.961) | 1.642 (0.962) | 1.599 (0.952) |
| phi mrad (8x8) | 0.637 (0.256) | 0.626 (0.230) | 0.602 (0.231) | 0.599 (0.231) |
| pT % (8x8) | 3.435 (2.185) | 3.369 (2.113) | 3.370 (2.124) | 3.342 (2.126) |
| eta 1e-4 (8x8) | 21.74 (22.00) | 21.82 (21.97) | 21.82 (21.98) | 21.55 (22.00) |

Extra, d0 at 8x8 (logs/eval_d0_8x8.log, `eval_d0_8x8.py`): ff 140.32 (68.5), ff_local_cl 139.13 (61.9), ff_local_cl_eq 134.55 (62.4), ff_all 133.11 (61.9).
The chosen set is the holdout-NLL winner; on test the best set differs for d0 (ff_all 131.2 vs chosen 132.6), phi (0.599 vs 0.602). Not re-selected.

## (d) Versus the G-based study (numbers.json["ml"], base "W + scattering"), all (barrel)
| target | G base | G + net 8x8 | G + best net (size) | W base | W + net (chosen, size) |
|---|---|---|---|---|---|
| d0 um | 145.49 (62.58) | 132.51 (61.67) | 129.04 (61.58) (64x64, 1395 DSP) | 146.66 (63.28) | 132.62 (61.33) (16x16); 8x8: 134.55 (62.36) with the same set, 133.11 best set |
| z0 mm | 1.640 (0.968) | 1.607 (0.953) | 1.585 (0.953) (16x16) | 1.647 (0.962) | 1.599 (0.952) (8x8) |
| phi mrad | 0.663 (0.232) | 0.599 (0.230) | 0.591 (0.225) (32x32) | 0.669 (0.235) | 0.602 (0.231) (8x8) |
| pT % | 3.735 (2.090) | 3.304 (2.108) | 3.129 (2.045) (32x32) | 3.730 (2.085) | 3.342 (2.126) (8x8) |
| eta 1e-4 | 21.78 (22.01) | 21.66 (22.08) | 20.94 (21.08) (32x32) | 21.84 (21.99) | 21.55 (22.00) (8x8) |

Consistent: at equal size (8x8) W-based and G-based nets agree to about 1 to 2 % (d0 134.6 or 133.1 vs 132.5 um; z0 1.599 vs 1.607 mm; phi 0.602 vs 0.599 mrad; pT 3.342 vs 3.304 %; eta 21.55 vs 21.66). The two bases differ by < 1.5 % in every target, and the nets end up at about the same resolution from either base. The G study's gains from bigger nets (64x64 d0 129.0; 32x32 pT 3.13) are not reproduced here since only 8x8 and 16x16 were trained. Not tested: seed-to-seed spread of these differences (per-seed scores are in eval.json).

## Timings and commands
- swap_w.py: 45 s. Training: 8x8 13.7 min, 16x16 14.6 min, run concurrently on the L4 (GPU 1); the L40 (GPU 0) had a foreign process (user gsn27, cmsRun, ~1 GB, 0 % util) so it was left alone. quant_g.py: a couple of minutes for both sizes (180 nets each, Pool(12)). Whole `run_w.sh` < 17 min wall.
- From CLUSTER_OUTER (claude_autorun/outerML):
```
../venv/bin/python hls4ml/reco/reco-wnets/swap_w.py
nohup bash hls4ml/reco/reco-wnets/run_w.sh > hls4ml/reco/reco-wnets/logs/run_w.log 2>&1 &
export FC_DATA=data_recow FC_RUNS=runs_recow FC_CLIP_WIDTHS=75 PYTHONPATH=small-NN:small-NN/z0d0_64x64
../venv/bin/python hls4ml/reco/reco-wnets/extract_w.py
../venv/bin/python hls4ml/reco/reco-wnets/eval_w.py
PYTHONPATH=$PYTHONPATH:hls4ml/reco/reco-wnets ../venv/bin/python hls4ml/reco/reco-wnets/eval_d0_8x8.py
```
Files: swap_w.py, run_w.sh, extract_w.py, eval_w.py, eval_d0_8x8.py, eval.json, logs/. Outputs on the cluster: fpga-config/data_recow, fpga-config/runs_recow, reco-final/data/w_nets.npz (copied to the Mac, 1.4 MB).

## Caveats
- Selection by holdout NLL over only 3 seeds x 3 lrs x 4 sets; test differences between sets of 1 to 2 % are within what that selection can resolve.
- z0 FC_CLIP_WIDTHS=75 as in the G study; the training log prints an overflow warning in exp() for sigma of some nets (same as in the G study logs).
- numbers.json lives only on the Mac, so eval.json holds G_ref only if eval_w.py is run there; section (d) was filled by hand from numbers.json.
- All 360 nets exist on the cluster; the Mac holds only w_nets.npz, eval.json, logs and scripts.
