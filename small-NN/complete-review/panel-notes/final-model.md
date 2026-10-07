# Panel: Final Model & FPGA Readiness

Reviewer scope: candidate 256/128 heteroscedastic MLP + per-parameter routing + 3-arm veto. All numbers below verified against artifacts in /Users/logan/Documents/dev/classe/trackDL/outerML/small-NN/ unless noted.

## Verdicts

**V1. 256/128 architecture choice — OVERSTATED.**
quantize/results.json shows the architecture ladder is flat-to-noisy at fixed seed: hetero_256x128 12.15 um, homo_128x128 17.48, homo_32x32 (2,373 params) 16.53, hetero_512x512x256 (415k) 18.90. Meanwhile seed variance at the SAME architecture is 12.07 / 56.5 / 67.3 um (runs_full/global_hetero_256x128*/metrics.json; r 0.138/0.029/0.014). The seed lottery (5x spread) is larger than any architecture effect (~1.5x), so the 43k-param choice is not identifiable from this data. 256/256 (44.8 um, r 0.026) is worse, but nothing establishes that 43k params buy anything over ~3k. What IS identifiable: barrel-only 256x128 is seed-stable (r 0.305/0.363/0.372 across three seeds, runs_full/barrel_*/metrics.json) while global is not — the instability is a domain-mixing problem, not a capacity problem.

**V2. d0 leg: hybrid A + exclude-gate — FLAWED (as the headline; valid as catastrophe insurance).**
Hybrid A 25x3 ungated 12.06 um, exclude-gated 8.62 um (xgb_study/results/hybridA_d3_t25.json + review reproduction; README 8.58). The zero predictor is 8.93 um and muon true-d0 std is 8.90 um. The "12 -> 8.6 um" improvement is a fall to the trivial floor, obtained by flagging 0.05% of tracks (n=6-12) with thresholds (25 um, top-0.1%) tuned on the same holdout used for evaluation. Real information content: r 0.138 (deployed seed). The NN predicts its own training target (FastFit residual) at r 0.984 yet still loses to zero on pred-vs-truth d0 — the residual variance is fit error, not displacement signal.

**V3. Direct-HistGBM vs NN for d0 — DECISION: REPLACE the d0 mean path with direct-target HistGBM; RETAIN the NN sigma head + veto.**
Both sides:
- For the NN: it alone provides a per-track uncertainty (sigma head, gate AUC 1.000 on new samples; 3-arm veto catches 99.8/99.9% of catastrophes at 2.28% muon cost — newdata/summary_newdata.tex); it is multi-task, so c/eta/phi/dz come free; hybrid A is already built on it; the NN wins MAE (6.81 vs 7.05 zero, 6.52 HistGBM).
- For HistGBM-direct: r 0.362 vs NN 0.138 on the identical split (48,508/12,126); RMSE 8.33 vs 12.07; beats NN and zero in EVERY eta band (barrel 7.68/r 0.523, transition 8.71, endcap 9.33 vs NN 8.48/14.44/9.87); deterministic — no seed lottery; OOD-safe (new samples: med 5.9/5.8 um, p99 26/64 vs NN med 10.3/12.1, p99 438/1154); it was never benchmarked in parts 1-3 because trees only ever got the residual target (XGB plateau 52.7 um, runs_new/).
DECISION: the mean-prediction job is decisively lost by the NN; the uncertainty job is uniquely the NN's. Routing becomes: d0_mean <- HistGBM-direct (deterministic), sigma/veto <- NN (until a calibrated tree uncertainty exists). Hybrid A should be re-derived on top of HistGBM residuals.

**V4. c<-XGB, eta<-FastFit legs — SOUND.**
c: XGB 2.04e-3 vs FastFit 2.88e-3 vs NN 3.05e-3 RMSE (gate_targets.json); routing to XGB is correct and the gated variant (2.015e-3 at 0.1% flag) adds little. eta: FastFit passthrough 0.82e-3 beats XGB and NN (gate_targets.json) — passthrough is correct. Caveat: both parameters have trivial-baseline RMSE ~2 orders worse (c: 79.7e-3, eta: 1.41), so these legs are polish on fully-determined quantities; any method works, and the choice among them is not load-bearing.

**V5. phi<-gated NN, dz<-gated NN — phi SOUND-with-caveat, dz OVERSTATED.**
phi: gated NN with XGB fallback 0.389 mrad vs XGB 0.493, bootstrap CI [-0.170,-0.052] excludes 0 (console-only, reproduced). But ungated NN is 9.14 mrad vs FastFit 1.12 — the gate, not the NN, carries the result; thresholds again tuned on the eval split. dz: gated 60.36 vs FastFit 63.03 mm (gate_targets.json) — a 4.3% gain on a 4,350 mm true-std parameter (r 1.0 already). Not worth a gated fallback chain; keep FastFit dz and drop the leg, or justify with a downstream-use argument. phi seed sensitivity is real: seed1337 phi MAE 4.17 mrad vs seed-42 0.319 (runs_full/global_*_seed1337/metrics.json) — gate robustness for phi must be shown per-seed, not just for the champion.

**V6. Precision: FP16 (or weight-only INT12) — SOUND.**
quantize/results.json hetero_256x128: fp32 12.154 / fp16 12.144 / w_int12 12.13 / w_int16 12.152 — lossless. int8_w 17.371 (+5 um, ~back to seed-lottery noise scale), int8_ptq 124.52 and int8_qat 70.89 — destroyed; inputs reach |x|~134, so per-channel input scaling would be mandatory for any 8-bit attempt. Recommendation: FP16 for the deployed model including the sigma head (calibration is fragile — coverage already only 49%/79% at 1/2 sigma, results/calibration.json — and quantizing sigma would break the veto thresholds).

**V7. "FPGA-deployable" claim — INVALID as stated.**
No chip, no latency budget, no resource budget, no HLS/synthesis report, no hls4ml anywhere; README only asserts it. 43,008 MACs/track is genuinely small — fully unrolled at 320 MHz (Xilinx VU13P-class) it is a few-hundred-DSP, <100 ns design, and L1 track-trigger latency shares are O(100 ns-1 us) — so the claim is PLAUSIBLE, but "plausible on a napkin" is not "deployable." A synth report is a one-day task and is missing.

**V8. Validation population — FLAWED (invalidates headline resolution numbers, not the method).**
All evaluation uses truth-level simhits: no digitization, no smearing, no multiple-scattering noise anywhere in the repo. The muon d0 signal (std 8.9 um) is BELOW single-hit resolution of any real outer-tracker sensor (~10-30 um). The d0 leg may collapse entirely under realistic smearing, and every absolute number (8.6 um, 12 um) is currently a property of a noise-free toy. Also: 35% of raw muons have <3 hits and are silently excluded; no protocol documented for seed selection.

## FPGA-readiness gaps, ranked

1. Truth-level simhits (no smearing/digitization) — threatens every d0 conclusion; re-run with realistic hit resolution before anything else.
2. Seed-selection protocol — deployed checkpoint is best-of-3 selected on the eval split (runs_full, export_for_xgb.py line 68, seed 42); gate thresholds also tuned on eval split. Need untouched final test split + >=10 seeds with median/IQR reporting.
3. No target chip / latency / resource spec — one synth report (hls4ml or HLS) would settle it.
4. d0 mean path built on the weakest component — swap to HistGBM-direct (V3).
5. Sigma calibration (49%/79% coverage) — veto thresholds tuned on an uncalibrated score; conformalize or recalibrate before the 25 um veto threshold means anything physically.
6. OOD/displacement behavior — NN erases genuine displacement (|pred|/|truth| ~0.01, r -0.42/-0.50 for |d0|>2 mm); fine if veto escalates, but the veto's z-kink arm flags 36% of ttbar (z-only) or 74% (z+phi variant, which the README's 74% traces to) — escalation-rate budget never stated.

## Strengths

- Sigma head is a genuine, transferable asset: gate AUC 1.000 vs FastFit catastrophes on all splits (check_assumptions.out), 3-arm veto catches 99.8/99.9% of catastrophes at 2.28% cost — this is the one thing no tree provides.
- Routing instinct (per-parameter best-of-breed) is right; c/eta legs are correctly assigned.
- Quantization study is honest and thorough (quantize/results.json); FP16 losslessness verified.
- Old-project geometric-wall analysis (<3 hits, r 0.114 outer-only) is respected by the fittable-set filter.

## Recommendation

MODIFY. The multi-task NN survives as an uncertainty/veto engine, not as a d0 mean predictor. Concrete changes:

1. d0 mean <- HistGBM-direct on truth d0 (r 0.362, 8.33 um, deterministic); re-derive any hybrid on HistGBM residuals; keep XGB/direct-tree comparison in the loop for all params.
2. Keep NN for: sigma head + veto, phi gated polish (with per-seed gate proof), c/eta/dz heads as-is via existing routing.
3. Fix evaluation: untouched final test split, >=10 seeds, report medians; move gate/veto threshold tuning off the eval split.
4. Add realistic smearing (10-30 um hit resolution + MS) and re-audit the d0 leg before any resolution claim.
5. Write the FPGA spec (target part, latency budget, tracks/BX at PU 200) and produce one HLS/hls4ml synthesis report; deploy FP16 including sigma.

Top-line: the champion's headline number equals a trivial floor and its seed luck; the honest summary is "NN = veto engine, HistGBM = d0 predictor, and nothing is FPGA-ready until a chip budget and realistic smearing exist."
