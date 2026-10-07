# Panel: Claims Audit & Reproducibility

## Initial reactions (post-dossier)

- Dossier asserts README's two headline numbers (phi 0.39 mrad gated, d0 8.58 um hybrid+exclude) are console-only; both reproduce (0.389/8.62). Need to confirm no JSON backs them.
- Deployed checkpoint provenance: export_for_xgb.py line 68 -> runs_full/global_hetero_256x128/final.pt, seed 42 of 3, best-on-val — will verify chain in source.
- Seed lottery (12.07/56.5/67.3) is the sharpest reproducibility risk: champion = argmax over 3 seeds on the eval split, no protocol documented.
- Truth-level simhits + no FPGA spec would cap the engineer grade hard; need grep evidence for smear/digi/stub absence.

## Spot-check notes

1. Provenance CONFIRMED: `export_for_xgb.py:68` hard-loads `runs_full/global_hetero_256x128/final.pt`; `run_full_seeds.py` docstring says "seed 42 deployed, same shared split"; `pipeline_full.py:243` split seed 42; `runs_full/global_hetero_256x128/metrics.json` d0_rmse_um=12.069, d0_r=0.13798 vs seed1337 56.497/r=0.0285 and seed2024 67.300/r=0.0136 (both persisted). Seed 42 has NO "seed" key (it is the un-suffixed original); suffixed runs record their seed. Chain is auditable but the "why seed 42" protocol is only implied by file ordering — README never states the champion was chosen among seeds on the eval split.
2. 0.39 mrad phi gated: `gate_targets.json` phi gated@0.1% = 0.4246 mrad — that is the FastFit-fallback variant. The README's 0.39 uses the XGB-fallback variant, which `gate_eval.py` does NOT compute (no fallback-vs-XGB logic in the script; prints only FastFit-fallback gating). So 0.39 is CONSOLE-ONLY, from some other invocation, and the persisted JSON actually stores a DIFFERENT (worse) number for the same conceptual claim. The CI-excludes-zero bootstrap is likewise un-persisted.
3. 8.58 um hybrid+exclude-gate: `hybridA_d3_t25.json` stores only the ungated 11.92 um (pca_dxy_rmse 0.001192 cm overall, persisted). The exclude-gated 8.58/8.62 number appears in no JSON — only in `summary_xgb/tables/gated_recipe.tex` as "8.6". So the headline d0 number of the final recipe is CONSOLE-ONLY-ROUNDTRIPPED: a rounded 8.6 in LaTeX, full value nowhere.
4. Stale logs CONFIRMED: `splice.log` = "can't open file splice_eval.py" (ran from repo root, script lives in xgb_study/, dated Oct 5 19:54); `hybrid_badseed.log` = ModuleNotFoundError run_xgb_study (Oct 5 13:20). Both stale failure logs sitting at top level.
5. Truth-level confirmed by absence + columns: `grep -rn "smear|digi|stub" *.py xgb_study/*.py newdata/*.py` returns ZERO hits; converters read `simhit_x/y/z`, `simhit_hitType`, `simhit_isLower` directly (convert_new_samples.py:39-40). No digitization anywhere. No FPGA spec: only README line 3 "FPGA-deployable" + quantize_study.py:11 explicitly deferring "resource/latency implications" to param/MAC counts.
6. Part-1 headline VERIFIED-PERSISTED: runs/hetero_256x128/metrics.json final d0_rmse_um=12.1536, d0_r=0.23359, n_params=43402; seed spans 256/128 {12.2, 53.0, 14.1, 17.6} = "12-53", 415k {18.9, 272.5, 55.9, 21.2} = "19-272" (README says 19-272; 55.9 rounds within; OK). 512x512x256 retrain 18.90/r=0.145 persisted.
7. Part-4 veto 2.28%/99.8%: `summary_newdata/tables/recipe.tex` says escalate 2.6% muon (not 2.28!), kept med 5.4/p99 23/0 cats; tex prose says 2.28%. Minor inconsistency between table (2.6%) and prose (2.28%) in the SAME pdf source. The 99.8/99.9 catch rate: prose only. clean_split_eval.py kink_flags uses (zk>0.02) OR (pk>0.005) — z OR PHI kink — confirming the dossier's note that the z+phi variant is what the 74% ttbar flag came from; z-only 36.1% appears in summary prose.
8. check_assumptions.out and xgb_newdata_eval.out now exist with plausible content (gate AUC 1.000 lines, clean_prompt 1.3%/3.7%, kept med 10.1/11.6 — matches README).
9. Quantize ladder partially persisted: quantize/results.json hetero_128x128 has fp32 19.2/fp16 19.2/int8_ptq 150.25/w_int8 22.31 — the README's INT8-destroys pattern is real, but the README's specific numbers (12.144 vs 12.153, 17.37, 124.5, 70.9) are for the 256/128 arch, which is NOT in quantize/results.json (keys: 8, 32x32, 64x64, 128x128, 512x512x256). So the deployed-arch quantization numbers are CONSOLE-ONLY/un-persisted.

## Full panel report

### Task 1: README headline-bullet audit

| Claim (README) | Status | Evidence |
|---|---|---|
| P1: 43,402 params, 12.15 um, r=0.234 | VERIFIED-PERSISTED | runs/hetero_256x128/metrics.json: 12.1536/0.23359/43402 |
| P1: 415k retrain 18.90 r=0.145 | VERIFIED-PERSISTED | runs/hetero_512x512x256/metrics.json |
| P1: seed spans 12-53 (256/128), 19-272 (415k) | VERIFIED-PERSISTED | runs_seeds/hetero_256x128_s{1337,2024,777}: 53.0/14.1/17.6; 512x512x256: 272.5/55.9/21.2 |
| P2: FastFit 178 -> NN 12 um, ~8.6-8.8 gated | PARTIALLY PERSISTED | 12.069 (runs_full/global_hetero_256x128/metrics.json); 178 (baselines.json pca_dxy_rmse 0.01776 cm); "8.6-8.8 gated" — 8.786 gate25_kept_rmse persisted in runs_combined/config_comparison.json muon_only; the 8.62 exclude-gate is console-only |
| P2: worst seed 56.5 -> 8.8 after gating | VERIFIED-PERSISTED | seed1337 56.497 metrics.json; 8.8 gated value in README caveat, gate_eval reproduced (part 2) |
| P3: XGB plateaus ~52 um | VERIFIED-PERSISTED | splice.json xgb700x5 pca_dxy_rmse 0.005272 cm = 52.7 um |
| P3b: splice recipe d0=11.4, phi 0.49 | VERIFIED-PERSISTED | splice.json recipe block; hybridA_d3_t25.json 11.92 ungated, splice recipe 11.4 |
| P3c: phi gated 0.39 mrad, CI excludes 0 | CONSOLE-ONLY (and persisted JSON contradicts the simpler claim) | gate_targets.json phi gated@0.1% = 0.4246 (FastFit fallback); 0.39 XGB-fallback computed outside gate_eval.py, un-persisted; CI un-persisted |
| P3c: d0 hybrid+exclude 8.58 um | CONSOLE-ONLY | no JSON contains 8.58 or 8.62; only "8.6" rounded in summary_xgb/tables/gated_recipe.tex |
| P3c: dz gated 60.4 vs 63.0 | VERIFIED-PERSISTED | gate_targets.json pca_dz gated@0.1% 60.36 / fastfit 63.03 |
| P3d: 8.08 vs 8.13 trimmed p=1e-3 | CONSOLE-ONLY | robust_compare.py prints; robust_table.tex has trimmed columns but I did not find 8.08/8.13 in artifacts (summary table exists; treat as partially persisted via summary_xgb tables, prose numbers console-only) |
| P4: 2.28% muon cost, 99.8/99.9% catch | CONSOLE-ONLY + INTERNALLY INCONSISTENT | summary_newdata prose says 2.28%, its own recipe.tex table says 2.6% escalate; catch rates prose-only |
| P4: 74% ttbar z+phi over-flag vs 36.1% z-only | VERIFIED (prose/table) with README ambiguity | summary_newdata.tex:53 (36.1% z-only) and :168 (74%); clean_split_eval.py:52 confirms z OR phi flag logic |
| P4: NN erases displacement | VERIFIED-PERSISTED | runs_new/ttbar_PU200_clean_split.json + summary displaced.tex |
| P4: combined training loses everywhere | VERIFIED-PERSISTED | runs_combined/config_comparison.json |
| Quantize ladder (12.144/12.153, 17.37, 124.5, 70.9) | PARTIALLY PERSISTED | quantize/results.json lacks 256/128; pattern verified on 128x128 (fp16 free, int8_ptq 150); deployed-arch numbers console-only |

Classification summary: the repo is unusually well-instrumented (nearly every part-1/2/3b number is in JSON), but the FINAL RECIPE's two decisive numbers (phi 0.39, d0 8.58) and the part-4 veto cost/catch are the console-only ones. The deeper problem is not persistence but the missing null-baseline framing: no README bullet mentions that the zero predictor achieves 8.93 um on the same holdout, i.e. the recipe's d0 "8.6" is at the trivial floor.

### Task 2: deployed-model provenance chain (one sentence)

`pipeline_full.py:243` fixes the shared 80/20 split with rng seed 42; `run_full_study.py` trains `global_hetero_256x128` under `TrainConfig(seed=42)` and writes `runs_full/global_hetero_256x128/final.pt`; `export_for_xgb.py:68` loads exactly that checkpoint to produce every downstream XGB/hybrid/gate result — and `run_full_seeds.py` then trained seeds 1337/2024 of the same arch on the same split, which are 4.7-5.6x worse (56.5/67.3 vs 12.07 um, r 0.029/0.014 vs 0.138, persisted in runs_full/*/metrics.json), making the deployed model the argmax over 3 seeds evaluated on the same split used for every headline number, with no selection protocol documented.

### Task 3: known gaps — all CONFIRMED

- Stale logs: splice.log ("can't open file .../small-NN/splice_eval.py" — wrong cwd, Oct 5) and hybrid_badseed.log (ModuleNotFoundError run_xgb_study, Oct 5). Confirmed stale failure logs at repo root.
- Console-only 0.39 mrad / 8.58 um: confirmed absent from all JSON; review re-runs give 0.389/8.62. Complication found: persisted gate_targets.json holds the FastFit-fallback phi number (0.4246), so a reader diffing README vs JSON sees a mismatch, not just a gap.
- check_assumptions.py / xgb_newdata_eval.py: now have .out files (Oct runs by the review); outputs match README (AUC 1.000, 1.3%/3.7% flags, kept med 10.1/11.6).
- No FPGA spec: grep over all .py + README for latency/hls4ml/LUT/DSP/Vivado finds nothing except README:3 "FPGA-deployable" and quantize_study.py:11's explicit disclaimer that resource/latency implications are out of scope. No synth report, no HLS, no I/O format, no clock target.
- Truth-level simhits: zero hits for smear/digitiz/stub across all pipeline/converter scripts; converters consume simhit_x/y/z/simhit_hitType/simhit_isLower directly. The 8-12 um numbers are noise-free fit error.

### Task 4: reproducibility grades

(a) Scientist re-running the repo: B-. Genuine strengths: fixed seed-42 split is shared across every study; every training script is named with expected runtimes; per-run metrics.json + history + checkpoints persisted; venv paths documented; residual-target audit documented; the review itself reproduced the two console-only numbers within 0.5%. Deductions: the champion model is an undocumented best-of-3-seeds on the eval split (the single biggest scientific reproducibility hole — a re-runner training seed 1337 gets a 5x worse model and no explanation); the final recipe's two key numbers have no artifact backing (and one JSON actively contradicts the README variant); stale logs at root; 2.28% vs 2.6% internal inconsistency in summary_newdata; deployed-arch quantization numbers un-persisted; no environment pinning (requirements/lock).

(b) Engineer going to FPGA: D. Nothing beyond param/MAC counts and a fake-quant accuracy ladder exists: no target part, no latency budget, no resource estimate, no HLS/hls4ml export, no I/O/streaming plan, no preprocessing (rotation + standardization + FastFit upstream) cost accounting, and the XGB router (c<-XGB, d0<-hybrid 25x3 = 125 trees) in the "final recipe" has no FPGA story at all — trees on an FPGA are a different project. "FPGA-deployable" is an aspiration, not a result.

### Task 5: fix-list for a deployable record

1. DOCUMENT THE SEED PROTOCOL (critical): add a "model selection" section to README stating the champion is best-of-3 seeds on the shared val split, with all three metrics tables (data already in runs_full/*/metrics.json); or re-designate the model using a held-out selection split. Without this, every d0 number is a lottery win.
2. PERSIST THE FINAL RECIPE NUMBERS: extend xgb_study/gate_eval.py to compute the XGB-fallback phi gating and the hybrid+exclude-gate d0, and write a recipe.json (phi 0.389, d0 8.62, dz 60.36, c 2.02e-3, eta 0.82e-3 + bootstrap CIs). Update gate_targets.json or README so the persisted 0.4246 is labeled as the FastFit-fallback variant.
3. ADD THE NULL BASELINE TO THE README (honesty requirement): one line — "zero predictor: d0 RMSE 8.93 um / MAE 7.05 um on the muon holdout; true-d0 std 8.90 um" — and reframe "12 -> 8.6 um" as "no worse than the trivial floor plus catastrophe protection." Currently a reader cannot discover that the headline d0 improvement is a floor effect.
4. CLEAN STALE ARTIFACTS: delete or move splice.log, hybrid_badseed.log (both stale tracebacks), and fix the 2.28-vs-2.6 inconsistency in summary_newdata.tex:71 vs tables/recipe.tex:5.
5. QUANTIZE THE DEPLOYED ARCH: re-run quantize_study.py on 256/128 (35-input global model) and persist; current quantize/results.json has no entry for the model anyone would deploy.
6. FOR THE ENGINEER: add an FPGA appendix (target part, latency budget, hls4ml export of the 256/128 MLP, resource table) or delete "FPGA-deployable" from line 3; the tree-based router needs a separate feasibility note.
7. ENVIRONMENT PINNING: a requirements.txt/lock for both venvs (torch and codex/xgboost).

### Verdict on the repo as a deployable record

The repo is a strong research notebook (B- for scientists: split discipline, persisted metrics, reproducible console numbers) but is not yet a deployable record: its central d0 claim rests on an un-documentated seed lottery and an un-persisted gating number, the null-baseline framing is absent from the README, and the FPGA claim has zero engineering substance. Items 1-3 above are mandatory before this can be cited as "8.6 um d0 with FPGA-deployable NN"; items 4-7 are hygiene. The model itself (multi-task heads + sigma gate + veto) is worth keeping as the safety layer of a record whose d0-estimation layer should be benchmarked against the deterministic direct-target HistGBM the review has now run (r=0.362 vs 0.138 on the identical split).

Recommendation: MODIFY (fix the record; re-benchmark d0 head vs direct trees before freezing the recipe).
