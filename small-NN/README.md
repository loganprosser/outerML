# small-NN: how small can the FastFit-correction network be?

Size / precision study for an FPGA-deployable residual NN correcting the
linearized least-squares (Kasa/FastFit) circle fit on outer-only silicon
hits. Companion paper: `summary/summary.pdf`.

## Headline findings

1. **43k parameters beat 415k.** A heteroscedastic 256/128 MLP (43,402
   params) reaches 12.15 um d0 residual SD with r=0.234 on the 4,502-track
   validation split --- better than the production 512/512/256 architecture
   (our retrain: 18.90 um, r=0.145; the original published run: 14.76 um,
   r=0.195) at ~10x fewer params and MACs.
2. **Below ~2.5k params the correction collapses** to the zero predictor
   (slope ~ 0); above ~45k nothing improves. Low-pT (0-30 GeV) is where
   capacity matters; high-pT bins are easy for every size.
3. **Seed noise rivals the size effect.** Four seeds: 256/128 spans
   12-53 um; the 415k canonical architecture spans 19-272 um (the big net
   is the *least* stable under NLL). Rank models by r, not by single-run SD.
4. **Precision ladder:** FP16 is free everywhere. Full INT8 (weights +
   activations, PTQ or QAT) destroys the correction --- standardized inputs
   reach |x|~134 so 8-bit activation grids resolve the signal to a few
   levels. Weight-only INT12/INT16 (per-channel) are lossless; weight-only
   INT8 costs ~5 um SD and half the correlation.

## Layout

| Path | What it is |
|---|---|
| `pipeline.py` | self-contained data/training/eval replication of the canonical recipe (validated bit-exact vs the published checkpoint to 3e-4 um) |
| `validate_pipeline.py` | loads the canonical checkpoints through our pipeline, checks the published numbers |
| `run_sweep.py` | 12 architectures x {hetero, homo} x 750 epochs, seed 42 -> `runs/` |
| `run_seeds.py` | 6 key hetero architectures x 3 more seeds -> `runs_seeds/` |
| `quantize_study.py` | FP16 / INT8 PTQ / INT8 QAT / weight-only INT8/12/16 (engine-free fake quant) -> `quantize/results.json` |
| `calibration_study.py` | heteroscedastic sigma calibration + coverage -> `results/calibration.json` |
| `shrinkage_study.py` | pred-vs-true d0 regression slope (shrinkage detector) -> `results/shrinkage.json` |
| `make_plots.py` | all figures + LaTeX table fragments -> `summary/plots`, `summary/tables` |
| `summary/summary.tex` | the concise write-up |
| `data/` | `filtered_particles.csv` (22,513 tracks) + cached FastFit outputs |

## Reproduce

```
../../SimToRecoDL/venv/bin/python validate_pipeline.py   # pipeline sanity check
../../SimToRecoDL/venv/bin/python run_sweep.py           # ~35 min on MPS
../../SimToRecoDL/venv/bin/python run_seeds.py           # ~25 min on MPS
../../SimToRecoDL/venv/bin/python quantize_study.py      # ~15 min on CPU
../../SimToRecoDL/venv/bin/python calibration_study.py
../../SimToRecoDL/venv/bin/python shrinkage_study.py
../../SimToRecoDL/venv/bin/python make_plots.py
cd summary && pdflatex summary.tex && pdflatex summary.tex
```

Every training run uses the identical canonical recipe (Adam 1e-3, cosine to
1e-5, batch 256, 750 epochs, canonical phi rotation, rng(42) 20% val split,
train-stats standardization) so size / loss / seed are the only variables.
Metrics reported on final-epoch weights (best-val NLL checkpoints
systematically undersell d0 accuracy because NLL trades mean fit against
variance calibration).

## Part 2 — full-acceptance, all-5-target, global-vs-specialist

Data: `data/filtered_particles_noEta.csv` (93,359 particles; 60,634 fittable
with >= 3 hits, |eta| < 2.8, all pT). Scripts: `pipeline_full.py` (FastFit
port + full-set arrays), `run_full_study.py` (3 archs x {global, barrel,
transition, endcap} on a SHARED 80/20 holdout), `run_full_seeds.py` /
`run_spec_seeds.py` (seed robustness), `analyze_full.py`, `make_full_plots.py`.
Write-up: `summary_full/summary_full.pdf`.

Findings:
- One global 256x128 (43k params) corrects d0 over the whole detector:
  FastFit 178 um RMSE -> 12 um raw, ~8.6-8.8 um with sigma-gating.
- Eta-split specialists do not help: each is worse in its own band than the
  global model at the best seed (endcap specialist 39-47 um vs global ~10 um,
  stable across seeds), and no specialist is seed-stable in barrel/transition
  either (transition specialist spans 10.6-94.6 um over 3 seeds).
- Training is seed-unstable in barrel/transition (global 256x128 barrel
  8.5-83.7 um over 3 seeds; bigger 256x256 / 512x512x256 are worse). The
  failures are rare (0.03-0.06% of tracks > 50 um) and concentrate in
  transition-band 4-hit tracks (ambiguous barrel-layer dropout geometry).
- The heteroscedastic sigma head flags them: gating on sigma_d0 > 25 um
  removes 0.05% of tracks, catches 5/6 catastrophic errors at the good seed
  and turns the worst seed from 56.5 -> 8.8 um overall. Deployment recipe:
  NN correction with a sigma-based fallback flag.
- FastFit itself is near-useless for d0 on the full set (r = 0.06); the NN
  restores a usable correction in every region.

Reproduce part 2:

```
../../SimToRecoDL/venv/bin/python run_full_study.py      # ~45 min on MPS
../../SimToRecoDL/venv/bin/python run_full_seeds.py     # ~25 min
../../SimToRecoDL/venv/bin/python run_spec_seeds.py     # ~15 min
../../SimToRecoDL/venv/bin/python analyze_full.py
../../SimToRecoDL/venv/bin/python make_full_plots.py
cd summary_full && pdflatex summary_full.tex && pdflatex summary_full.tex
```

## Part 3 — XGBoost size study + NN/XGB hybrids

Question: can gradient-boosted trees replace or improve on the residual NN?
Scripts: `export_for_xgb.py` (torch venv; exports the NN + shared-split data
to `xgb_study/data.npz`), `export_badseed_nn.py` (retrains the bad-seed NNs),
`xgb_study/run_xgb_study.py` (codex venv with xgboost; size sweep, hybrids,
seeds), `xgb_study/make_xgb_plots.py`. Targets are the same wrapped residuals
scaled to unit train-pool variance; one booster per target (5 targets).
Write-up: `summary_xgb/summary_xgb.pdf`.

Findings:
- Plain XGB cannot do this job: it plateaus at ~52 um overall d0 RMSE across
  ALL sizes tried (25-700 trees x depth 2-8, 499-183k leaves). The NN is 4x
  better (12.1 um). The earlier "XGB beats NN" result was a different task
  (raw-d0 prediction from scratch, different features), not residual
  correction on these 35 features.
- Smallest sensible plain XGB: 200 trees x depth 4 (13,674 leaves, 51.7 um);
  beyond that more trees change nothing or slightly hurt.
- Hybrid A (XGB predicts the NN's leftover residual from 35 features + NN
  pred + NN sigma) is the BEST model in the study: 11.4 um overall
  (7.8 / 13.8 / 9.6 barrel/transition/endcap vs NN 8.5 / 14.4 / 9.9).
  Better than the NN in every band.
- The hybrid boost stage can be tiny: 25 trees x depth 3 (927 leaves) gets
  11.9 um — 96% of the gain. Flat after ~500 trees. XGB-seed variation is
  negligible (11.5-11.9 um).
- Hybrid B (XGB re-predicts the full residual with NN outputs as extra
  features) does NOT work: 43.7 um, barely better than plain XGB. Trees
  can't learn the smooth correction even when shown the NN's answer.
- CRITICAL: the hybrid does not rescue a bad-seed NN — it rides along
  (badseed1337: 43.8 um vs plain bad NN 56.5; badseed2024: 57.6 vs 67.3).
  Sigma-gating the bad NN directly is far better (-> 8.8 / 8.5 um). The
  hybrid gain is conditional on a good base NN.
- XGB is genuinely best at phi (MAE 0.174 mrad vs NN 0.319); the hybrid
  keeps the NN's phi.

Reproduce part 3:

```
# torch venv (../../SimToRecoDL/venv/bin/python)
../../SimToRecoDL/venv/bin/python export_for_xgb.py           # ~8 min
../../SimToRecoDL/venv/bin/python export_badseed_nn.py        # ~12 min
# codex venv (../d0-recovery/codex/.venv/bin/python, has xgboost, no torch)
cd xgb_study
/Users/logan/Documents/dev/classe/trackDL/outerML/codex/.venv/bin/python run_xgb_study.py
/Users/logan/Documents/dev/classe/trackDL/outerML/codex/.venv/bin/python make_xgb_plots.py
cd ../summary_xgb && pdflatex summary_xgb.tex && pdflatex summary_xgb.tex
```

## Part 3b — aggressive hybrid: per-parameter splice + head ablation

Question: the NN only clearly wins d0 (XGB wins c and phi; FastFit wins eta;
dz is a tail-vs-typical tradeoff). Should we route each parameter to its best
source instead of using one model for all five? And does the NN need its
c/eta/phi heads to do d0 well?  Scripts: `xgb_study/splice_eval.py`
(per-target splice at inference, incl. a per-band oracle), `ablate_heads.py`
(retrains 256x128 with d0-only / d0+dz targets, 3 seeds, same split).
Results: `xgb_study/results/splice.json`, `runs_full/ablation/*.json`.

Findings:
- Splice recipe (c,phi <- XGB; eta,dz <- FastFit passthrough; d0 <- hybrid A)
  matches the best single model on EVERY parameter: c=2.04e-3, eta=0.82e-3,
  phi=0.49 mrad, d0=11.4 um, dz=63.0 mm overall RMSE. No retraining needed —
  it is pure inference-time routing.
- The per-band oracle (best source per eta-band x parameter) adds only ~2%.
  Routing is saturated.
- dz caveat: NN halves typical dz error (MAE 21 vs 32 mm) but has rare
  outliers inflating RMSE (78 vs 63 mm). Recipe takes FastFit's dz for
  RMSE-safety; swap if typical error matters more.
- Endcap phi: NN slightly better there (0.78 vs 1.12 mrad) — the only place
  per-band routing pays.
- Head ablation: d0-only and d0+dz nets (correct 1/2-output heads, 3 seeds
  each) are NOT better than the 5-head net — same seed lottery (d0-only spans
  8.9-82 um over seeds; d0+dz 12.5-41 um), endcap stable ~10 um everywhere,
  and every variant sigma-gates to 8.8-9.2 um. The extra heads neither help
  nor hurt d0; they are not the bottleneck.
- Deployment: keep the 5-head NN (sigma head = safety mechanism), fix weak
  parameters by routing, not retraining.
- Residual-target audit (all three parts): training targets verified to BE
  actual residuals (truth - FastFit, phi wrapped) to machine precision —
  part 1 (barrel, 3.4e-9), part 2 (full set, 0.0), part 3 XGB study
  (0.0 on the exported targets; NN outputs only ever enter as FEATURES,
  and hybrid A's target is actual-minus-NN-leftover by design).

Reproduce part 3b:

```
# codex venv
cd xgb_study && /Users/logan/Documents/dev/classe/trackDL/outerML/codex/.venv/bin/python splice_eval.py
# torch venv
cd .. && ../../SimToRecoDL/venv/bin/python ablate_heads.py
cd summary_xgb && pdflatex summary_xgb.tex && pdflatex summary_xgb.tex
```

## Part 3c — sigma-gated routing: the NN keeps phi and dz after all

The ungated RMSE table over-punished the NN: its bad c/phi/dz RMSE is a
handful of catastrophic outputs, and its sigma head predicts them
(spearman sigma~|err| = 0.65-0.79 on c/eta/phi/dz). Gate = route through the
NN, fall back on the top-0.1%-sigma tracks. Script: `xgb_study/gate_eval.py`;
results: `xgb_study/results/gate_targets.json`. Bootstrap CIs (2000 resamples)
on the gated-vs-alternative RMSE difference:

- phi: gated NN 0.39 mrad beats XGB 0.49 SIGNIFICANTLY (CI excludes 0);
  best fallback on flagged tracks is XGB (2.6 mrad there vs FastFit 6.0).
- dz: gated NN 60.4 mm beats FastFit 63.0 SIGNIFICANTLY, and halves typical
  error (MAE 20 vs 32 mm). FastFit is the better fallback there.
- c: gated NN vs XGB is a statistical tie (2.02 vs 2.04); take XGB (simpler).
- eta: FastFit stays best even vs the gated NN — correctors don't help.
- d0: hybrid(25x3) + exclude-gate = 8.58 um (flag 0.05%); on flagged tracks
  even FastFit is 1.9 mm-wrong -> fallback is "slower algorithm", not FastFit.
- Final gated recipe: c<-XGB, eta<-FastFit, phi<-gated NN (XGB fallback),
  d0<-hybrid+gate, dz<-gated NN (FastFit fallback).
- Caveat: 0.1% thresholds chosen on the evaluation holdout itself; only
  ~12 tracks flagged at that budget. Independent-sample validation would
  make the thresholds honest. That, plus endcap-heavy statistics (the val
  set has only 1,284 endcap tracks), is what more data would buy.

Reproduce part 3c: `cd xgb_study && <codex venv>/python gate_eval.py`

## Part 3d — robust paired comparison: is the hybrid better on typical tracks?

Tail-proof statistics (paired per-track, union-trimmed RMSE dropping the
worst 1% of tracks by any method, Wilcoxon signed-rank). Script:
`xgb_study/robust_compare.py`.

- Definite answer: hybrid A improves ONLY d0, and by ~0.5-1% on typical
  tracks (8.08 vs 8.13 um trimmed, p=1e-3) — not the 5% raw RMSE suggested.
- c, dz: statistical ties with the plain NN (hybrid's raw-RMSE "win" on c
  vs XGB and "loss" vs XGB on dz were both tail effects).
- phi: the 700-tree boost is slightly WORSE than plain NN on typical tracks
  (0.245 vs 0.230 mrad trimmed, p=0.004); the 25-tree boost is a tie. The
  NN was already best-in-study on typical phi.
- eta: nobody beats FastFit; no learnable correction at all.
- Bottom line: no single model (hybrid included) is best on every
  parameter; the gated-routing recipe of part 3c is the complete answer.

## Part 4 — new-sample validation: the model travels, the veto catches the rest

Two new samples (6-pion, 4,278 tracks; ttbar+PU200, 37,033 tracks) validate
the frozen muon-trained NN zero-shot. Scripts: `newdata/convert_new_samples.py`
+ `convert_ttbar.py` (same 35-feature recipe), `newdata/evaluate_new_samples.py`
(torch venv; frozen-NN inference -> `newdata/{6pion,ttbar}_arrays.npz`),
`newdata/clean_split_eval.py` (zero-shot splits), `newdata/check_assumptions.py`,
`newdata/train_combined.py` (combined-training test, torch venv, ~2 h/config),
`newdata/compare_configs.py` (-> `runs_combined/config_comparison.json`),
`newdata/xgb_newdata_eval.py` (codex venv; XGB/hybrid transfer),
`newdata/make_summary_tables.py` (codex venv; PDF tables).
Write-up: `summary_newdata/summary_newdata.pdf`.

Findings:
- Zero-shot transfer is good: clean-prompt d0 median 10.3 um (pion) / 12.1 um
  (ttbar) vs 5.4 um on the muon holdout (~1.4x matched in pT); NN/FastFit
  residual correlation 0.88/0.91 on clean tracks (0.997 in-distribution);
  a -6 um signed bias appears. Endcap is the weak band (27-36 um median
  vs 6-9 barrel). The sigma-gate transfers (AUC ~1.0 vs FastFit cats;
  clean-prompt flag 1.3%/3.7%, kept med 10.2/11.6 um).
- FastFit catastrophes (|d0 err|>1cm or |dz err|>10cm; 4.9%/6.7% of new
  tracks, 0 on muons) are decays-in-flight / hadronic interactions, caught
  by a hits-only z-kink flag (z-slope split at 0.02): 95%/94% recall among
  tracks with >=4 hits, only 6/96 unexplained. z-only flag chosen over z+phi
  (phi-kinks misfire on 74% of ttbar at low pT).
- NEW failure mode: the NN ERASES genuine displacement. On kink-free tracks
  with |d0 truth| > 2 mm (muon training max |d0| = 38 um), |pred|/|truth|
  ~ 0.01, 61-63% become >1cm catastrophes, while FastFit stays accurate
  (371-542 um median). Pure training-support extrapolation; sigma only
  partially aware (flags 46-59% of clean displaced). FastFit is BETTER than
  the NN exactly where the NN erases displacement.
- Deployment recipe (all hits-only, no truth): escalate to full tracking if
  z-kink flag OR |FastFit d0| > 500 um OR sigma_d0 > 25 um. Catches 99.8%/
  99.9% of NN catastrophes on the new samples at 2.28% muon cost; kept
  populations pristine (med 5.4/10.0/10.6 um, p99 23/232/402 um, 0-2 cat
  survivors out of 574/3,734). AND-veto fails (64-70% catch: sigma is honest
  on displaced tracks). Escalation is pT-dependent on ttbar: 75% below 3 GeV
  (multiple scattering inflates |FastFit d0| on prompt tracks) vs 15-20%
  above 10 GeV. Vetoed tracks should go to full tracking, not FastFit
  fallback (kinked tracks break FastFit too).
- Do NOT retrain on the new files. All 4 combined-training configs lose to
  muon_only everywhere, including on the new samples themselves: ttbar
  clean-prompt med 11.9 -> 19.6-21.5 um, p99 1.2 mm -> 6.6-129 mm; muon
  holdout 5.4 -> 8.0-9.2 um. Naive pooling poisons NLL gradients with
  meter-scale kinked residuals; kink-filtered pooling (muon_new_clean) is
  also unstable (late-epoch val collapse; best-state checkpoint needed).
  The new files are validation / veto-calibration data, not training data.
- XGB/hybrid verdicts transfer: XGB 25x3 d0 med 30.1/144 um (inherits
  FastFit's meter-scale tail), NN 10.3/12.1, hybrid A traces NN. Part-3c
  routing (d0 from the NN) holds on realistic samples.
- What more data would buy: endcap statistics (only 1,284 endcap muon-holdout
  tracks) and, if pass-through of large d0 ever matters, a dedicated
  displaced-clean training sample --- not more pooled hadronic data.

Reproduce part 4:

```
# torch venv (../../SimToRecoDL/venv/bin/python)
../../SimToRecoDL/venv/bin/python newdata/convert_new_samples.py   # + convert_ttbar.py
../../SimToRecoDL/venv/bin/python newdata/evaluate_new_samples.py  # frozen-NN inference
../../SimToRecoDL/venv/bin/python newdata/train_combined.py        # ~2 h per config
# codex venv (has xgboost, no torch)
/Users/logan/Documents/dev/classe/trackDL/outerML/codex/.venv/bin/python newdata/clean_split_eval.py
/Users/logan/Documents/dev/classe/trackDL/outerML/codex/.venv/bin/python newdata/compare_configs.py
/Users/logan/Documents/dev/classe/trackDL/outerML/codex/.venv/bin/python newdata/xgb_newdata_eval.py
/Users/logan/Documents/dev/classe/trackDL/outerML/codex/.venv/bin/python newdata/make_summary_tables.py
cd summary_newdata && pdflatex summary_newdata.tex && pdflatex summary_newdata.tex
```

## Part 5 - Transformers for the residual correction (`transformer_study/`)

Summary: `transformer_study/summary_tr/summary_tr.pdf` (5 pages). Question: does a
transformer over the hit set beat the part-2 MLP (256x128 hetero, 43k params,
d0 med 6.81 / p99 23.8 / RMSE 12.07 um)? Swept 7k-400k params, 2 losses, 6
seeds, 3 architecture ablations, 3 recipe variants, XGB hybrids, and a
two-stage sigma head. Same 60,634 muon tracks, rng(42) split, canonical recipe.

IMPORTANT BUG FOUND AND FIXED: tr_common.load_bundle double-standardized the
evaluation truth (physical residual re-multiplied by y_std), so the first
sweep pass scored every transformer against a corrupted truth (all looked
like ~150 um RMSE failures, and phantom findings: "NLL helps the transformer",
"endcap-only failure", "sigma spearman collapses with size" - all artifacts).
reeval_all.py re-evaluates all checkpoints against the corrected truth
(bit-exact vs raw truth columns). MLP numbers were never affected (its
harness was correct - which is how the bug was caught).

Findings (all corrected numbers):
- Transformers match the MLP on typical tracks; smallest beats it on the bulk:
  d16xL2 (7,098 params, 6x smaller) med 5.39 / p99 23.7 vs MLP 6.81 / 23.8.
  Its RMSE 36.9 vs 12.07 is carried by 4 tracks > 1 mm out of 12,126 (the
  recurring "RMSE misleads" lesson). Scaling 7k -> 400k params: no trend,
  largest models worst on the tail.
- Joint heteroscedastic (NLL) training hurts the transformer mean AND kills
  its sigma head (Spearman rho ~ 0 at every size/seed vs MLP 0.62). Mean-only
  (MSE) training: RMSE 15.9-22.8 vs 43.0-48.9 across seeds. Part-1 MLP
  finding replicates, more strongly.
- Ablations (no positional emb / mean pooling / no attention mask): < 8%
  RMSE change each. None of the transformer machinery is load-bearing at
  8 tokens.
- Recipe fairness: the canonical no-warmup recipe was crippling the
  transformer. Mean-only 64x4 s7777 + 50-epoch warmup: RMSE 12.31 (from
  15.90), med 6.08, p99 31.7 - statistical parity with the MLP at 4.6x
  params. Weight decay hurts.
- XGB hybrid A (25x3 on the transformer's leftover) on the best mean-only
  transformer: med 5.62 / p99 28.2 (clean+prompt) - the first hybrid in the
  study to beat its base model on the median (TR alone 6.04 / 29.2; XGB alone
  10.5 / 118.7). Still does not beat the plain MLP (5.41 / 23.7). Part-3
  verdicts hold with a transformer base: plain XGB inherits FastFit's tail.
- Two-stage sigma (frozen mean-only backbone + post-hoc 8.6k-param NLL head
  on CLS features): rho = 0.09 (vs MLP 0.62) - coarser, but its 15 um gate
  catches all 12 tracks with > 100 um error at 4.4% flag cost. Usable as an
  escalation trigger, not as a calibrated per-track error. The sigma head
  diverges late exactly like joint models (best-state checkpoint needed).
- Verdict: transformers are viable but not better; the MLP stays the
  deployment choice (equal-or-better everywhere + calibrated sigma + 4 parts
  of validation). If forced: mean-only + warmup + post-hoc sigma + XGB
  hybrid A.

Reproduce part 5:

```
# torch venv
../../SimToRecoDL/venv/bin/python transformer_study/run_tr_sweep.py      # 19 runs, ~10 h on MPS
../../SimToRecoDL/venv/bin/python transformer_study/reeval_all.py        # corrected-truth re-eval
../../SimToRecoDL/venv/bin/python transformer_study/run_tr_recipe.py     # 6 recipe variants
../../SimToRecoDL/venv/bin/python transformer_study/run_two_stage.py     # post-hoc sigma head
../../SimToRecoDL/venv/bin/python transformer_study/export_tr_for_xgb.py # best hetero + best mean
# codex venv
/Users/logan/Documents/dev/classe/trackDL/outerML/codex/.venv/bin/python transformer_study/xgb_tr_eval.py
/Users/logan/Documents/dev/classe/trackDL/outerML/codex/.venv/bin/python transformer_study/make_tr_tables.py
cd transformer_study/summary_tr && pdflatex summary_tr.tex && pdflatex summary_tr.tex
```
