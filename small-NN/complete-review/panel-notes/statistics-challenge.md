# Hostile cross-examination: STATISTICS panel (statistics.md)

Challenger: hostile examiner. Ground rule: for each panel verdict/recommendation I
steelman the opposite and hunt internal contradictions before deciding upheld/not.
The panel report is complete (not cut mid-sentence): it runs through Q7's verdict
table to a final MODIFY recommendation.

Initial reactions (before spot-checks):
- The panel's Q2 arithmetic claim — that the NN-vs-zero RMSE gap is carried by ~1-12
  tail tracks — is checkable from dossier numbers (12.07^2 - 8.93^2 per track,
  1325 um max residual). If wrong, several RETRACT verdicts wobble.
- "Holdout is burnt" + "MAE headline PUBLISHABLE" may contradict each other: the MAE
  number comes from the same burnt split and the same best-of-3 seed.
- "gating rescue to ~8.8 um is seed-robust... but r is not rescued" needs care: if
  zero-RMSE is 8.93 and gated RMSE is 8.8, "rescue" may just be regression to the
  floor, not a rescue.
- Direct-HistGBM r=0.362 is review-computed, single run, no seed/CV stated in the
  dossier — the panel leans on it heavily while attacking the NN for n=3 seeds.

## Spot-check notes

Spot-check 1 (runs_full/*/metrics.json + README 205-235 + arithmetic):
- Seed numbers confirmed exactly: 12.07/6.81/0.138; 56.50/7.60/0.029;
  67.30/7.88/0.014. README caveat lines confirmed verbatim (0.1% thresholds on
  eval holdout, ~12 tracks, endcap n=1284).
- Panel's tail arithmetic CONFIRMED and actually understated: excess MSE
  (12.07^2 - 8.93^2) x 12,126 = 8.0e5 um^2 = 0.46 track-equivalents of ONE
  1325-um error; only ~3 tracks at ~500 um carry the whole RMSE gap. So "roughly
  one to a dozen tail tracks" is right in direction and conservative in count.
  But note the asymmetry the panel glosses: MAE 6.81 vs 7.05 across 12,126
  tracks is a real typical-track win (p would be tiny), so "both framings are
  tail-vs-typical confusions" is fair to the RMSE side but the MAE side is NOT a
  confusion — it is a genuine small win the panel itself marks PUBLISHABLE.
- Also confirmed: alpha-floor 8.84 um matches the dossier's 8.85 optimal rescale,
  and skill score -0.352 matches the panel's -0.35.
