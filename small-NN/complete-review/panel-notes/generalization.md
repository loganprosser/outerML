# Panel: Generalization & Veto Design

Reviewer scope: zero-shot transfer, 3-arm veto deployability, displaced-erasure routing, combined-training verdict, kink flag, residual risks, overall generalization verdict.

Evidence base: EVIDENCE.md (chair-verified), `newdata/make_summary_tables.py`, `runs_combined/config_comparison.json`, `newdata/train_combined.py`, `summary_newdata/summary_newdata.tex` + `tables/recipe.tex`, `tables/recipe_pt.tex`.

---

## 1. Zero-shot transfer: NOT acceptable as headline claims stand

Facts (persisted, `runs_combined/config_comparison.json` + summary tex):
- Clean-prompt median: muon holdout 5.41 um -> pion 10.29 / ttbar 11.94 um (tex says 10.3/12.1; 1.4x when pT-matched, 2x raw).
- Signed bias: -6.2/-6.6 um vs -0.07 on muons. The muon population's ENTIRE true-d0 std is 8.9 um — a -6 um sample-dependent bias is the same order as the quantity being measured. The NN's OOD output is dominated by bias, not track information.
- Endcap medians 27-36 um vs 6-9 um barrel (tex bands table).
- Tails: p99 438 um (pion) / 1222 um (ttbar clean-prompt!) vs 23.8 holdout (`config_comparison.json`: p99_um 437.99 / 1221.6). That is 20-50x tail blowup on the *clean prompt* population.

Decisive comparison (chair-computed, EVIDENCE.md): the direct-target HistGBM zero-shot gives med 5.9/5.8, p99 26/64 — it collapses to the population prior (zero predictor: 6.0/5.8). The NN's OOD med is 2x the prior and its p99 is 17x the tree's. "The model travels" (tex headline) is true only in the weak sense that it beats FastFit (48/334 um median); it is beaten by a trivial constant on the new samples' clean-prompt median-to-p99 range.

What genuinely transfers: the sigma head. Gate AUC 1.000 vs FastFit catastrophes on every split (`check_assumptions.out`); clean-prompt flag rates 1.3%/3.7% with flagged-track medians 343/74 um — it flags the right tracks. The veto machinery transfers; the mean head does not.

Verdict: transfer is conditional — acceptable only WITH the veto, and only if reported as "clean-prompt med ~10-12 um with a -6 um bias to be recalibrated per sample." Not acceptable as an unqualified generalization claim.

## 2. The 3-arm veto: sound physics, unproven calibration, and on ttbar it is a population redefinition

Verified in code: `newdata/make_summary_tables.py` lines 89-90 hard-code `veto = |ff_d0|>500um OR sigma>25um`, `escalate = kink | veto`. Thresholds were chosen and evaluated on the same samples; the 25 um sigma threshold was additionally tuned on the muon eval holdout itself (README caveat; ~12 tracks flagged at the 0.1% budget). No held-out veto-calibration sample exists. No cost-vs-catch operating curve — one point per population.

Costs (persisted, `tables/recipe.tex`): escalate 2.6% muon / 26.7% pion / 63.9% ttbar; kept ttbar 13,351 of 37,033. By pT (`recipe_pt.tex`): 75% escalation at 1.9-3 GeV, 15% above 20 GeV. The tex reports these honestly ("Honest costs...") — credit where due.

But two things are under-reported:
- At 63.9% ttbar escalation, "escalate to full tracking" IS the tracker for realistic events. This is a population redefinition (serve clean prompt tracks; send everything else to full tracking), not a per-track quality gate. For an L1 trigger the interesting number is the 2.6% muon cost plus the 75%-at-low-pT cost — and low pT is exactly the L1-threshold region.
- The kept ttbar p99 is 402 um vs muon 23 um ("pristine" is the tex's word for kept medians 5.4/10.0/10.6; the kept ttbar tail is 17x the muon tail).

Catch quality is real: 99.8/99.9% of NN catastrophes caught; the 5 survivors are 2 dz-only and 2 tracks where FastFit also erased the displacement (invisible to any d0 veto — correctly noted). The OR-vs-AND logic is well argued (AND drops catch to 64-70%).

Verdict: deployable in a low-PU prompt-dominated environment; for ttbar it is a redefinition and must be framed as one. Before any deployment: freeze thresholds on a held-out calibration sample, publish the operating curve, and re-tune after digitization (see risks).

## 3. Displaced-erasure routing: the FF-d0 arm should route to FastFit — never tested, cheap, and the data already supports it

Facts: on clean displaced tracks the NN erases (|pred|/|truth| ~0.01, r negative -0.42/-0.50, 61-63% become >1 cm wrong) while FastFit keeps med 371-542 um, r 0.60/0.75. The tex itself computes that on vetoed clean displaced tracks FastFit med error is 338/514 um vs NN 9903/7791 um — then declines to route because "vetoed kinked tracks are exactly where FastFit also fails."

That conflates two arms. The failed panel test was veto->FastFit-everywhere (150.9 um disaster) — dominated by the KINK arm, where FastFit is genuinely broken. The correct design is per-arm:
- z-kink arm -> escalate (FastFit cm-wrong there; nothing else to do),
- |FastFit d0| > 500 um arm -> take d0 FROM FastFit (FastFit is at its best precisely when its own d0 is large and the track is clean-displaced),
- sigma > 25 um arm -> escalate (NN uncertain, FF quality unverified there).

This recovers displaced tracks at ~370-540 um honesty instead of cm-scale erasure at ZERO additional escalation cost. The tex's own numbers (338/514 vs 9903/7791) are the argument; the experiment is one routing change. It should be run before this recipe is called final.

## 4. Combined-training failure: artifact, not yet a conclusion

The summary's "Do not retrain on the new files" is too strong. Verified in `newdata/train_combined.py` (lines 181-187): the best pooled config, `muon_new_clean`, filters ONLY the z-kink flag from the new-sample training slices. It does NOT restrict to prompt and does NOT exclude displaced tracks — so meter-scale residual targets (displaced fraction 20.5% pion / 14.8% ttbar) still feed the NLL gradients. Additionally the sigma head collapses under pooling: gate25 flag rates fall to 0.00-0.27% on combined models (e.g. muon_ttbar ttbar all-tracks 0.135% vs muon_only 7.90%, `config_comparison.json`) — the component that transfers is the one pooling destroys. And `muon_new_clean` shows late-epoch val collapse, i.e. optimization instability, not an information limit.

The ONE distinguishing experiment: retrain pooled with new-sample tracks filtered to clean AND prompt (|truth d0| < 100 um AND ~kink) — the exact population the deployed model is evaluated on — ideally with the displaced tail either excluded or given its own output pathway. If that still loses to muon-only everywhere, "do not retrain" stands. Note the summary already concedes the displaced version of this ("a dedicated sample of displaced-but-clean tracks... a network that sees them at training time") — which contradicts the flat "no retraining" headline. Current evidence shows "naive and kink-only pooling fail," not "combined training fails."

## 5. Kink flag at 36.1% of ttbar: a real catcher that doubles as a redefinition

The z-kink flag is physics (decays in flight, hadronic interactions), hits-only, inference-legal, 94-95% recall on FastFit catastrophes (>=4 hits), and the z-only choice over z+phi (74% over-flagging from low-pT curling) is well justified. But 36.1% of ttbar is not a tail — it is a third of the population. As a failure-mode diagnostic it is sound; as a deployment arm it means the package serves only the geometrically-clean remainder. Two unaddressed holes: the flag is undefined below 4 hits (13-17% of tracks — what happens to them in the recipe?); and kink + veto overlap on ttbar compounds to the 63.9% escalation. Framing must be "clean-prompt d0 tagger," not "d0 for ttbar tracks."

## 6. Ranked residual risks

1. No digitization/smearing anywhere; truth-level simhits. All 8-12 um numbers and BOTH veto thresholds (500 um, 25 um) are noise-free. Real multiple scattering and hit resolution will inflate everything and require full veto retuning. This is the single largest deployment risk.
2. Veto thresholds tuned and evaluated on the same samples (make_summary_tables.py); no held-out calibration set; no operating curve.
3. Seed lottery on the deployed champion: seed 42 (12.07 um, r 0.138) vs seeds 1337/2024 (56.5/67.3 um, r 0.029/0.014). The entire zero-shot transfer study used the best-of-3 seed only; whether typical seeds "travel" (their gated medians OOD) is unknown. Part-2 shows gating rescues RMSE across seeds (56.5 -> 8.8 um), which mitigates but was not re-verified on new samples.
4. PU: ttbar is PU200 but training is zero-PU single muons; with truth hits, PU enters only via track composition, not via hit confusion — real PU200 stubs will be far harsher.
5. pT spectrum: ttbar median pT 2.48 GeV; escalation 75% below 3 GeV. The L1-relevant region is where the veto fires most and where (unmodeled) multiple scattering is worst.
6. -6 um OOD bias implies per-sample recalibration (a signed offset) will be needed for any real deployment; nothing in the package does this online (truth-free).
7. Muon-trained composition: no nuclear interactions, no conversions in training; 36.1%/7.2% kink rates are the symptom.

## 7. Verdict: does the package generalize?

Conditionally, and less than the summary claims. What generalizes: the sigma gate (AUC 1.0), the catastrophe veto (99.8/99.9% catch), and the kink flag. What does not: the d0 mean head (2x median, -6 um bias ~ population width, endcap 27-36 um, clean-prompt p99 20-50x holdout, beaten OOD by a deterministic direct-target tree and by the trivial prior on median). On realistic samples the package functions as a population redefinition (keep 36% of ttbar, escalate 64%) — honest in the tables, over-sold in the headlines.

## Strengths

- Failure-mode analysis is genuinely excellent: kink vs clean-displaced separation, the erasure mechanism (training max |d0| 38 um), and the survivors audit (2 dz-only, 2 FF-erased) are the strongest part of part 4.
- Costs are reported, not hidden: 26.7%/63.9% escalation and the pT table are in the persisted summary.
- OR-vs-AND veto logic quantified; z-vs-phi kink choice justified with the 74% over-flag number.
- check_assumptions.py and xgb_newdata_eval.py now run and their outputs are saved.

## Recommendation (model changes)

1. Per-arm routing: FF-d0 arm -> FastFit d0; kink and sigma arms -> escalate. One experiment; tex's own numbers predict a win on displaced tracks.
2. Run the clean+prompt-filtered pooled retrain (the one distinguishing experiment) before endorsing "do not retrain."
3. Freeze veto thresholds on a held-out calibration sample; publish cost-vs-catch curves; state muon-cost 2.6% and ttbar-cost 63.9% side by side in the headline.
4. Re-run the zero-shot transfer for all 3 seeds; report typical-seed behavior, not champion-only.
5. If d0 OOD accuracy is the goal, benchmark a deterministic direct-target tree (HistGBM r=0.362 in-dist, prior-collapse OOD) as the d0 mean head with the NN sigma head retained for gating — it dominates the NN on OOD median and p99 and removes the seed lottery.
6. Any displaced-d0 ambition needs a dedicated displaced-but-clean training sample (the summary already concedes this); until then the FF-d0 routing arm is the honest answer.
7. Reframe headlines: "clean-prompt d0 tagger with a 2.6%/27%/64% escalation cost" rather than "the model travels."

Bottom line: modify. The veto/sigma machinery is real and worth keeping; the generalization claim, the blanket no-retrain conclusion, and the missing per-arm routing each need one concrete fix.
