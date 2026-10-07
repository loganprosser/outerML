# Challenge: Final Model & FPGA Readiness panel

Hostile cross-examination of final-model.md. Format per item: topic / challenge / upheld / evidence.

## Initial reactions (pre-spot-check)

- V1-V8 present and complete; report does NOT end mid-sentence. 8 verdicts + 5 recs.
- Main internal contradiction candidate: panel kills the d0 gate for eval-split-tuned
  thresholds (V2) but retains the veto (also eval-split-tuned, uncalibrated 49%/79%
  sigma) as the NN's surviving virtue (V3, Strengths). Same critique, unevenly applied.
- V3 "retain sigma+veto" ignores that sigma was trained to predict the NN's OWN residual
  error; its AUC 1.0 was measured against FastFit catastrophes, not HistGBM errors. If the
  mean path becomes HistGBM, veto value is unproven for that pipeline.
- V3/rec 1 never costs HistGBM on FPGA — the project's central constraint. Tree count,
  BRAM/LUT cost unstated anywhere in dossier.
- Rec ordering: smearing re-audit (rec 4) may moot the HistGBM swap (rec 1); panel ranks
  smearing as gap #1 but swaps the mean path first.
- V6: FP16 losslessness verified for MEAN head only; "deploy FP16 including sigma" is
  asserted, maybe not measured. Check quantize/results.json.
- V1: "barrel-only seed-stable" from 3 seeds; "domain mixing not capacity" is causal
  overreach from an untested inference. Check a barrel metrics.json.

## Spot-check notes

- quantize/results.json hetero_256x128: fp32 12.1536 -> fp16 12.1443, w_int12 12.1300,
  w_int16 12.1518; int8_w 17.371, int8_ptq 124.52, int8_qat 70.89. CONFIRMS panel's V6
  numbers exactly. BUT: the per-precision blocks contain ONLY d0/mean metrics
  (d0_rmse, pca_*_rmse). There is NO sigma-head / NLL / sigma-calibration metric in any
  block. Panel's "deploy FP16 including sigma" and "quantizing sigma would break the veto
  thresholds" are extrapolations from mean-head-only evidence — asserted, not measured.
  Also note these quantize runs are a DIFFERENT model (r 0.2336, RMSE 12.15) than the
  deployed seed-42 (r 0.138, 12.07) — quantization was studied on a non-champion
  checkpoint, which the panel never flags.
- runs_full/barrel_hetero_256x128/metrics.json: d0_rmse 8.92, r 0.372, n_val 4,532 —
  barrel n is only 4,532 vs global 12,126, and barrel eval is barrel-only. Panel's V1
  cross-domain comparison (barrel "seed-stable" r 0.305-0.372 vs global unstable)
  conflates a domain shift with a stability claim: the barrel task is EASIER (zero-floor
  ~8.8, endcap excluded), so stability there says little about whether "domain mixing"
  causes global instability. 3 seeds per claim either way.
- Dossier caveat check (finding 3): "Not tested: endcap-heavy training, longer training,
  sigma head, seeds, quantization, per-parameter routing... XGBoost direct variant" for
  HistGBM. Panel's V3 decision routes d0_mean to HistGBM while listing NONE of these
  untested dimensions in its decision (only mentions seeds/determinism). Rec 3 demands
  >=10 seeds for the NN but the HistGBM replacement gets a single run, single config,
  zero hyperparameter audit. Asymmetric rigor.

## Challenges

**C1. topic: V3 decision — retain NN sigma+veto after replacing the mean path**
challenge: The veto's headline evidence (gate AUC 1.000 vs FastFit catastrophes; 99.8/99.9%
catastrophe catch) is evidence about FASTFIT's failure modes and the NN's own residual
distribution. If d0_mean becomes HistGBM-direct, the error distribution the sigma head was
trained on no longer matches the deployed pipeline's errors; AUC 1.0 vs FastFit
catastrophes does not transfer by construction. The panel's own V2 logic (thresholds tuned
on eval split, sigma uncalibrated at 49%/79% coverage) applies with FULL force to the
retained veto, yet V3/Strengths treat the veto as the NN's unqualified surviving asset.
upheld: YES. The panel nowhere shows sigma transfers to a HistGBM pipeline, and it flags
the uncalibrated sigma in gap #5 while simultaneously calling the veto "the one thing no
tree provides" — an internal tension it never resolves.
evidence: EVIDENCE.md "Sigma-gating rescue... gate THRESHOLDS tuned on the eval holdout
itself" and "coverage 49% at 1 sigma / 79% at 2 sigma (results/calibration.json)";
final-model.md V3, Strengths bullet 1, gap 5.

**C2. topic: V3/rec 1 — HistGBM swap without FPGA cost or maturity audit**
challenge: The project's stated constraint is FPGA deployment; the panel replaces the d0
mean path with HistGBM(max_depth=6) without a single word on tree count, latency, BRAM, or
throughput, and with the dossier's own list of untested HistGBM dimensions (seeds aside:
no endcap-heavy training, no longer training, no sigma head, no quantization, no
per-parameter routing, no XGBoost-direct variant). A depth-6 HistGBM is typically hundreds
of trees; on an FPGA that can be far more expensive than 43k MACs. The decision "decisively
lost by the NN" is supported on statistical grounds but the deployment recommendation is
unsupported on the project's own terms.
upheld: YES. No FPGA cost for HistGBM appears in the dossier, README (per dossier), or the
panel report; the dossier explicitly lists the untested HistGBM dimensions.
evidence: EVIDENCE.md "Not tested: endcap-heavy training, longer training, sigma head,
seeds, quantization, per-parameter routing for c/eta/dz; XGBoost direct variant" and "No
FPGA target/latency/resource spec anywhere"; final-model.md V3, rec 1.

**C3. topic: V6 — "deploy FP16 including the sigma head"**
challenge: The quantization evidence covers mean-head metrics only; no sigma-head or
calibration metric exists in any precision block of quantize/results.json. The panel's
recommendation to deploy FP16 "including the sigma head" and its claim that quantizing
sigma "would break the veto thresholds" are unmeasured extrapolations stated as findings.
Also unflagged: the quantized checkpoint (r 0.2336) is not the deployed seed-42 champion
(r 0.138), so even the mean-head losslessness was verified on a different model.
upheld: YES (partially). FP16-vs-fp32 mean-head losslessness IS confirmed (12.1443 vs
12.1536), so the headline V6 verdict stands; but the sigma-head half of the
recommendation is asserted from absent evidence, and the checkpoint mismatch is a real
omission.
evidence: quantize/results.json hetero_256x128 blocks (fp32/fp16/w_int12/w_int16/int8_*:
only d0_rmse/mae/r and pca_* fields; no sigma/NLL/coverage fields); r 0.233589 in fp32
block vs EVIDENCE.md "seed-42 re-verified live: 12.07 um, r=0.138".

**C4. topic: V1 — "instability is a domain-mixing problem, not a capacity problem"**
challenge: This is a causal claim from two uncontrolled observations: global 256x128
unstable across 3 seeds; barrel 256x128 stable across 3 seeds. But barrel-only evaluation
is on a different (easier, zero-floor ~8.8, n=4,532) population with endcap excluded —
seed stability there is confounded with task difficulty. No experiment in the dossier
mixes domains while controlling anything else (e.g., per-domain heads, domain-conditional
training, loss reweighting). "Not identifiable" was the panel's own standard for
architecture; the domain-mixing attribution fails the same standard.
upheld: YES as overreach (the observation is real; the causal label is not earned).
evidence: runs_full/barrel_hetero_256x128/metrics.json (r 0.372, n_val 4532, barrel-only
band table) vs EVIDENCE.md part-2 seed spans; final-model.md V1 last sentence.

**C5. topic: V2/V8 headline framing — "equals a trivial floor"**
challenge: Steelman the report's target: the exclude-gated 8.62 um is BELOW the zero
predictor's 8.93, and the NN wins MAE (6.81 vs 7.05) and correlation (0.138 vs 0). If the
operational metric is MAE or per-track ranking (e.g., for a displaced-track tag at L1),
the NN does beat zero even on this population; "equals the trivial floor" is true only for
RMSE. Does the panel overstate?
upheld: NO (panel survives). The panel already concedes MAE and r explicitly (V2 cites r
0.138; V3 cites MAE 6.81), and the muon population's r 0.138 with alpha=0.131 optimal
rescale means the per-track information is ~2% of variance (1-r^2 relation, EVIDENCE.md).
A 2%-of-variance signal is not an operational d0 measurement; the panel's "valid as
catastrophe insurance" framing is the correct reading, not an overstatement.
evidence: EVIDENCE.md null-baseline audit (alpha=0.131 -> 8.85 um = true_sd*sqrt(1-r^2));
final-model.md V2.

**C6. topic: Recommendation ordering — swap mean path before smearing re-audit**
challenge: The panel ranks truth-level simhits as gap #1 ("threatens every d0
conclusion... before anything else") but its first concrete model change is the HistGBM
swap, whose supporting comparison (r 0.362 vs 0.138, 8.33 vs 12.07) was measured entirely
under the noise-free toy. If smearing collapses the d0 leg (V8's own prediction), the
HistGBM-vs-NN ranking could invert (e.g., if the signal the tree exploits is
fit-error-geometry structure that smearing destroys). Recommending the swap now inverts
the panel's own priority.
upheld: YES. This is a sequencing contradiction: gap #1 should gate rec #1, and the panel
never says the swap is conditional on the smearing re-audit passing.
evidence: final-model.md gap ranking ("re-run with realistic hit resolution before
anything else") vs rec list order (rec 1 = HistGBM swap, rec 4 = smearing).
evidence (dossier): EVIDENCE.md direct-tree section — all HistGBM numbers are on the
same unsmeared sample; no smeared variant exists anywhere.

**C7. topic: V4/V5 routing verdicts — c<-XGB, eta<-FastFit "SOUND"**
challenge: The panel itself notes these parameters are fully determined (trivial baselines
2 orders worse) and "any method works, and the choice among them is not load-bearing." If
the choice is not load-bearing, is a "SOUND" verdict meaningful, and is keeping three
model families (XGB + NN + FastFit) alive for polish worth the FPGA cost the panel
elsewhere demands? Steelman for the panel: routing verdicts are about not making things
WORSE, and per-parameter routing is cheap in control flow.
upheld: NO (verdict stands, with the panel's own caveat doing the work). The panel
explicitly labels the legs non-load-bearing; "SOUND" here means "no error in assignment,"
which the numbers support (c: 2.04e-3 XGB < 2.88e-3 FF < 3.05e-3 NN; eta: 0.82e-3 FF
best). The FPGA-cost-of-three-families point is fair but belongs to C2's missing-cost
theme, not a refutation of the assignment.
evidence: EVIDENCE.md per-parameter table; final-model.md V4 caveat sentence.

**C8. topic: Completeness/integrity of the panel report**
challenge: Does the report end mid-sentence or omit required sections (verdicts with
cited evidence, strengths, recommendation, model changes)? Are any cited numbers
non-persisted (console-only) without flagging?
upheld: NO (report is complete). All 8 verdicts, strengths, 6 ranked gaps, and 5
recommendations are present and end cleanly. The report's one soft spot: V5's phi
bootstrap CI is cited as "console-only, reproduced" — it does flag it, matching the
dossier's reproducibility note. No fabricated numbers found in spot-checks (V6's
quantize numbers match the artifact exactly).
evidence: final-model.md full read; quantize/results.json cross-check above.

## Summary

Challenges upheld: 5 of 8 (C1, C2, C3, C4, C6). The panel's statistical verdicts survive
cross-examination (V2 floor framing, V4/V5 assignments, report completeness), but its
prescriptive content has a consistent blind spot: it applies its eval-split/calibration
critique to the components it removes and not to the NN-veto component it keeps (C1), it
swaps in HistGBM without the FPGA-cost and maturity evidence it demands of the NN (C2),
recommends deploying FP16 sigma on unmeasured evidence (C3), and sequences its own #1 gap
after the model change that gap could invalidate (C6).
