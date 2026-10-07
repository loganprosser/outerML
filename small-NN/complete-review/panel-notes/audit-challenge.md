# Hostile cross-examination of panel: Claims Audit & Reproducibility (audit.md)

Report status: COMPLETE (not truncated mid-sentence; ends with a decisive
Recommendation line). Panel verdict: MODIFY; scientist grade B-, engineer D.

## Challenge 1 — "gate_targets.json's 0.4246 mrad contradicts/undercuts the 0.39 claim"

topic: phi gated 0.39 mrad classified CONSOLE-ONLY with persisted contradiction

challenge: Steelman the panel being WRONG about the contradiction: 0.4246 (gate_targets.json) and 0.389 (README) are DIFFERENT ROUTERS — the JSON is gated-NN-with-FastFit-fallback, the README is gated-NN-with-XGB-fallback. Two numbers for two different recipes cannot "contradict" each other any more than 63.0 vs 60.4 dz do. The panel itself cites the dossier's line that both variants exist (0.389 / 0.425); labeling the mismatch "a reader diffing README vs JSON sees a mismatch" is a labeling/documentation sin, not a persistence sin — the panel even concedes 0.39 reproduces within 0.5%. Was the "actively contradicts" charge overstated?

upheld: no (the CHARGE, yes — the CLASSIFICATION stands)

evidence: The steelman is correct on substance but does not overturn the verdict. A "CONSOLE-ONLY" label is definitionally right: no JSON contains 0.389 or the bootstrap CI (dossier: "0.39 mrad ... are console-only; both reproduce (0.389 / 8.62)"). The contradiction complaint is fair as written because gate_targets.json presents phi gated@0.1% as THE gated-phi number with no variant label, while README presents a different variant with no label either — an auditor cannot tell they are different recipes without reading gate_eval.py source (panel spot-check 2 confirms the script computes only the FastFit-fallback variant). The panel's own fix-list item 2 asks exactly for the variant labeling. Classification upheld; the word "contradicts" would be better as "silently diverges", but the audit conclusion (recipe.json must be persisted, variants labeled) survives refutation.

## Challenge 2 — "seed lottery" framing: is best-of-3-on-val actually a flaw?

topic: deployed checkpoint = best of 3 seeds (12.07 vs 56.5/67.3), selected on eval split

challenge: Steelman the NN side: (a) 3 seeds is a small, honest sweep — many papers train 3-5 seeds and report the best or median; the runs ARE persisted (runs_full/*/metrics.json), so nothing is hidden. (b) The val split here is a 20% split of a 60k-particle sim sample, not a precious test set; sigma-gating rescues the WORST seed to 8.8 um (dossier, part 2), so the deployed recipe's d0 output is seed-robust even if r is not — the deployed SYSTEM may be lottery-proof even though the deployed HEAD is a lottery. (c) Direct-d0 r is the wrong metric for a veto+floor regime: if the recipe's gated output is at the 8.93 um floor for all seeds, per-track r differences among seeds are second-order for physics use.

upheld: yes (with scope sharpened)

evidence: The steelman fails on its own terms. (a) The problem is not the sweep existing but the SELECTION being done on the same split that produces every headline number, with no protocol sentence — the panel's ask is one paragraph of documentation or a held-out selection split, which is minimal. (b) The gating rescue is real for RMSE but the dossier records the rescue's own caveat: gate thresholds (25 um, top-0.1%) "were tuned on the eval holdout itself (README caveat), and only ~12 tracks are flagged" — so the seed-robustness argument leans on a gate whose threshold was fit on the same compromised split, and at the 0.1% budget it flags n=6-12 tracks (dossier null-baseline section). A rescue machinery keyed to a dozen tracks is not a robustness guarantee. (c) Typical-seed r~0.01-0.03 UNGATED (dossier seed section) means 2 of 3 runs of the deployed architecture carry essentially zero per-track d0 information; "the system is seed-robust" is then true only in the sense that the system collapses to the zero predictor for most seeds. That is precisely the panel's point. Upheld; I add the sharpening that the 6-12-track gate budget weakens any gating-based defense, and the panel could have made its case stronger with it.

## Challenge 3 — "no FPGA story" engineer grade D

topic: engineer grade D; "trees on an FPGA are a different project"; delete "FPGA-deployable"

challenge: Steelman the project: FP16 losslessness (12.144 vs 12.153 um) plus INT12/16 weight-only at 12.13/12.15 um IS the standard FPGA feasibility evidence at R&D stage — hls4ml reports routinely precede resource tables, and 43k params / 43k MACs is trivially small by L1 standards (a modern L1 correlator has millions). Grading D for missing synth reports at a truth-sim R&D stage may conflate "not yet done" with "not deployable"; the panel's own evidence (quantize_study.py:11) shows the authors explicitly scoped resource/latency as future work rather than claiming it.

upheld: yes

evidence: The grade survives, but on a different axis than "no synth report". (a) The dossier's harder fact: there is NO documented target — "No FPGA target documented anywhere (chip, latency budget, resource budget, I/O format)" — and the L1 context makes the preprocessing non-trivial: the pipeline consumes FastFit outputs + per-hit rotation to a canonical phi frame + standardization; the routing recipe adds an XGB ensemble (c) and a 25-tree-depth-3 hybrid plus XGB fallback for phi. Whether that fits a latency budget is unanswerable because no budget exists. (b) The panel's charge about the tree router is well-founded: trees at L1 latency are a known hard problem, and the "final recipe" as documented routes 2 of 5 parameters through them with zero feasibility note. (c) Grade inflation to C- would require at least a stated target and a preprocessing-cost sketch. D for "deployable record" (the panel's actual criterion, per its Task-4 framing and verdict paragraph) is defensible; the panel explicitly grades the RECORD, not the science. Upheld, though I note the D rests on the absent target spec more than on the absent synth report.

## Challenge 4 — B- scientist grade may be too GENEROUS given the null-baseline gap

topic: scientist grade B- despite headline d0 being a floor effect absent from README

challenge: Reverse direction — attack the panel's generosity. The dossier's central finding (zero predictor 8.93 um vs NN 12.07 um; "8.6 gated" = trivial floor; true-d0 std 8.90 um) means the README's part-2/3c d0 story, read at face value, is materially misleading: "178 -> 12 -> 8.6 um" invites the reader to believe a 20x improvement over FastFit when the population simply has no d0 dynamic range. The old project DISCOVERED this confound (2026-09-02 log) and the small-NN parts 1-3 never mention it (dossier, old-project section). A record whose central number is a floor effect un-marked in the README is arguably a C, not B-; the panel grades instrumentation quality while the scientific claim is the casualty. Is B- defensible?

upheld: no (the challenge to B- succeeds in part)

evidence: The B- is defensible only under the panel's stated rubric ("a scientist re-running the repo"), which is a reproducibility grade, and there the panel's specifics are right (fixed shared split, per-run metrics.json, 0.5% reproduction of console numbers). But the panel under-weights the framing failure in the GRADE even though it names it "the deeper problem" in Task 1 and fix-list item 3 calls it an "honesty requirement". Grading a record whose single most-quoted number (8.6 um) is indistinguishable from predicting zero — with the confound known to the same author from the predecessor project — sits at the boundary of misdocumentation rather than missing documentation. My challenge does not overturn the panel's analysis (which is correct and well-evidenced) but its calibration: B- overstates; C+/B- borderline, and only fix-list items 1-3 (seed protocol, persisted recipe numbers, null baseline line) restore it. This is a calibration dissent, not a factual refutation — the panel's underlying finding stands unrefuted.

## Challenge 5 — recommendation "re-benchmark d0 head vs direct trees" is under-specified given dossier caveats

topic: verdict line: "d0-estimation layer should be benchmarked against the deterministic direct-target HistGBM (r=0.362 vs 0.138)"

challenge: Steelman against the panel's closing recommendation: the dossier itself lists what the HistGBM result is NOT — "Not tested: endcap-heavy training, longer training, sigma head, seeds, quantization, per-parameter routing ... XGBoost direct variant" — and the HistGBM pred_sd/true_sd is 0.36, i.e. it shrinks predictions 3x toward the prior. Its band-wise r (0.523/0.239/0.124) collapses toward the prior OOD (new-sample r +0.14/+0.03). A hostile reader could say the panel recommends swapping a lottery for a shrinker: HistGBM wins r on the holdout precisely because it half-predicts the prior, and its OOD behavior (r~0.03 on ttbar) is not obviously better than the NN's for displaced tracks. Is the recommendation sound, or does it import the dossier's single-run result too credibly?

upheld: yes (recommendation sound; a caveat is owed)

evidence: The recommendation is BENCHMARK-against, not adopt — the panel's exact words are "should be benchmarked against the deterministic direct-target HistGBM" — which is the minimal correct action under either reading of the HistGBM result. The refutation attempt actually strengthens the case: (a) shrinkage toward a correct prior is the BAYES-OPTIMAL behavior when information is scarce, and d0 is the one information-limited parameter (dossier per-parameter audit); the NN's pred_sd/true_sd of 1.06 with r=0.138 means it predicts noise at full scale — strictly worse behavior for the same information content. (b) The shrinkage critique cuts against using HistGBM RAW, not against benchmarking it; a rescaled HistGBM (alpha-rescaling analogous to the NN's alpha=0.131 -> 8.85 um) is the obvious first experiment. (c) Determinism alone (no seed lottery, safe OOD collapse to the prior, med 5.9/5.8 vs NN 10.3/12.1, p99 26/64 vs 438/1154 on new samples) settles the reproducibility axis the panel was grading. Upheld, with the caveat that the panel should have stated the HistGBM result is single-run/un-tuned and that its OOD r~0.03 means it is a safe floor predictor, not a displacement finder — the veto/displacement axis stays with FastFit+sigma (FastFit r 0.60/0.75 on genuinely displaced tracks, dossier).

## Challenge 6 — "12 um -> 8.6 um" reframing: does the panel concede too MUCH to the dossier?

topic: fix-list item 3's reframing: "no worse than the trivial floor plus catastrophe protection"

challenge: Steelman the original headline: MAE is NOT at the floor (NN 6.81 vs zero 7.05, and hybrid/gated variants better still), per-track r=0.138 > 0 is real information, and the barrel band shows NN 8.48 with r 0.403 vs zero 8.78 — in the barrel the NN beats the floor ON RMSE with genuine correlation. The panel's proposed README line ("no worse than the trivial floor") flattens a real if modest barrel-level signal into a null result. Is the panel's reframing an overcorrection?

upheld: no

evidence: The barrel signal is real but the panel's reframing is for the GLOBAL headline, which is what the README quotes. Checking the dossier: barrel NN 8.48 vs zero 8.78 is a 0.30 um RMSE edge with r 0.403 — genuine; but the same table shows transition 14.44 vs zero 8.94 and endcap 9.87 vs zero 9.39, i.e. the NN is WORSE than zero on 2 of 3 bands, and the overall 12.07 vs 8.93 is worse. MAE 6.81 vs 7.05 is a 0.24 um edge the panel itself does not dispute (it grades the NN's MAE win explicitly in Task 1's framing paragraph and fix item 3's proposed line does not deny it). The honest one-liner would be "at the floor overall (RMSE), small MAE and barrel-r gains, worse than floor in transition/endcap" — the panel's proposed line is compressed but directionally right for a README bullet, and its Task-1 close ("must be read as 'no worse than the floor, with rare-catastrophe protection'") matches the dossier's own verdict sentence. Not refuted; minor compression, not error.

## Spot-check (post-challenge, runs_full/*/metrics.json)

Direct read of the three global_hetero_256x128 metrics.json files confirms the
lottery EXACTLY: global_hetero_256x128 (no seed key = original) d0_rmse_um
12.06925 / d0_r 0.13798; _seed1337 56.49715 / 0.02854; _seed2024 67.29953 /
0.01356. Panel and dossier numbers are accurate to the digit.

NEW FACT the panel did not report: the BARREL runs are seed-STABLE —
barrel_hetero_256x128 r = 0.372 (orig), 0.304 (seed1337), 0.363 (seed2024);
RMSE 8.92/10.29/8.95. Endcap runs are uniformly bad (r 0.005-0.025, RMSE
39-47 um, and 512x512x256 endcap r = -0.007). So the seed lottery is NOT an
architecture-wide property: it is the GLOBAL (barrel+endcap joint) recipe that
is unstable, while the barrel-only recipe reproduces across seeds. This
slightly reframes panel fix-list item 1: alongside documenting the seed
protocol, an equally valid fix is architectural (barrel-only model + explicit
endcap handling), since the repo's own artifacts show the barrel recipe does
not need a lottery to reach r~0.3-0.37. It also strengthens challenge 2's
steelman while leaving its verdict intact: the DEPLOYED global model is still
a best-of-3 lottery win; but "the NN is seed-unstable" should be narrowed to
"the global NN is seed-unstable; the barrel NN is not". runs_full/baselines
also persists the zero floor: d0_rmse_um 8.9317 / r 0.0628 beside FastFit
177.6 — so the null baseline IS in a JSON, just never quoted in the README
(panel fix item 3 remains valid but should cite runs_full/baselines/metrics.json
as its data source).

## Summary of cross-examination

- 6 challenges raised; 3 fully upheld (#2 seed lottery, #3 engineer grade D, #5 benchmark-vs-direct-trees recommendation), 1 partially upheld (#4: B- grade calibration — defensible under the reproducibility rubric but borderline-C+ given the un-marked floor effect), 2 not upheld (#1: "actively contradicts" wording overstated though the CONSOLE-ONLY classification is correct; #6: the panel's floor reframing is fair, not an overcorrection). Count: 3/6 upheld, 1 partial.
- Net effect on the panel's verdict (MODIFY): UNCHANGED. The hostile pass could not break the central chain, now verified to the digit against runs_full/*/metrics.json (global 12.06925/0.13798 vs seed1337 56.49715/0.02854 vs seed2024 67.29953/0.01356): persisted seed spread + no documented selection protocol + un-persisted final-recipe numbers (no JSON holds 0.389 mrad or 8.62 um) + null baseline present in runs_full/baselines/metrics.json (8.9317 um, r 0.0628) but never quoted in the README + no FPGA target anywhere.
- Material the challenges ADD for the panel to incorporate: (a) the 6-12-track exclude-gate budget undercuts any gating-based seed-robustness defense; (b) engineer-D rests chiefly on the missing target spec, not the missing synthesis report; (c) the HistGBM benchmark recommendation needs a single-run/un-tuned caveat (dossier's own not-tested list) and should state that displacement-finding stays with FastFit+sigma (FastFit r 0.60/0.75 on displaced tracks); (d) "contradicts" should read "silently diverges" for the 0.4246-vs-0.39 phi issue; (e) the seed lottery is a GLOBAL-recipe property, not an architecture property — barrel_hetero_256x128 is seed-stable (r 0.372/0.304/0.363; RMSE 8.92/10.29/8.95) and endcap is uniformly dead (r 0.005-0.025; 512x512x256 endcap r = -0.007), so fix item 1 should pair the seed-protocol documentation with an architectural option (barrel-only + explicit endcap policy); (f) fix item 3 should cite runs_full/baselines/metrics.json as the persisted source of the 8.93 um floor.
