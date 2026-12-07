# boxcheap: the box (flat along-strip) correction at lower cost (2026-12-05)

Written by the main session from the experiment agent's returned summary (the agent could not write files) and corrected after an independent verifier. Numbers: `results_boxcheap_{g17,pu}.json`, `tables_boxcheap.md`, `cost_boxcheap.json`, `declared_primary.json`, logs in `logs/`.

## Result in short
- **Kalman-filter form, B1** (improved KF "K4 RTS" smoother, then one expectation-propagation (EP) truncated-Gaussian step per hit with the cavity variance from a table, then one outside-in pass): keeps boxfast's z0/eta gain for **538 DSP** (kf-improve/cost.md every-multiply model), 1.5 x the improved KF as emulated (K4c, 360 DSP) and 1.75 x K4 RTS (308 DSP). This is the cheapest form that keeps the gain with an FPGA-realistic start.
- Like-for-like (B1 + LUT vs its own base K4 RTS port + the same LUT procedure, all |eta|, 2-5 / 10-30 / >=135 GeV): z0 -1.4 / -5.0 / -6.9 %, eta -0.9 / -5.2 / -6.8 %, d0 +0.2 / -2.0 / -2.5 %, pT -1.7 / -0.4 / +0.5 %, phi within 0.8 %.
- Against 'improved KF + LUT' (the harness row; its LUT is fitted differently, see notes): B1 41/71/0 (beam 112 cells), 5/23/0 (d0 28); PU200 44/66/2, 6/21/1. Against boxfast primary + LUT: 0/112/0, 0/28/0 (no difference).
- **Holistic form, A1** (Gauss-Newton step, EP step, weighted Gauss-Newton step: no extra step; 710 DSP): matches boxfast on gun17 against the improved KF (40/72/0 vs improved KF + LUT; against boxfast primary + LUT itself 0/107/5 beam, 0/28/0 d0, where B1 and A2 are 0/112/0), BUT its start (seed "FF") uses an iterative LM geometric circle fit and kink priors from a converged LM W fit, neither counted in the 710 DSP. On the training holdout, with a truly closed-form start (Kasa circle, priors from its own pT), A1's gain above 65 GeV disappears (z0 0.996, eta 1.001 of the Gaussian fit) and pT gets 4.8 % worse. So A1's 710 DSP is not an FPGA-realistic number as it stands.
- **A2** (2 Gauss-Newton steps, EP, one more step; 1,052 DSP) keeps z0/eta with the closed-form start on the holdout (0.955 / 0.966) but pT is 3.4 % worse there.
- **B2** (EP inline in K4c with a fused 5-parameter cavity; 988 DSP): 44/68/0 vs improved KF + LUT; nearly as expensive as boxfast (988 vs about 1,041 DSP).
- Cavities from simple scalar fusion of the two predicted along coordinates fail: z0 gets worse (holdout ratios to K4c 1.058 / 1.015 / 1.009 at 2-10 / 10-65 / >=65 GeV) and eta keeps under half of boxfast's gain (43 % at 10-65 GeV, 49 % at >=65 GeV; logs/ana_tuneB.txt).
- Little gain at 2-5 GeV: eta -0.9 % (B1 vs its base), unchanged for A1, -1.6 % for B2; z0 -1.4 % (B1 vs its base) to -2.2 % (B1 vs the harness row).

## 1 sigma, all |eta|, gun17, + LUT (2-5 / 10-30 / >=135 GeV)

| row | DSP | z0 [mm] | eta [1e-4] | pT [% of pT] | phi [mrad] | d0 [um] |
|---|---|---|---|---|---|---|
| improved KF + LUT (harness) | 185-308 (K4c emulated 360) | 1.743 / 1.240 / 1.102 | 29.57 / 16.75 / 14.57 | 1.043 / 1.057 / 2.485 | 1.030 / 0.2213 / 0.0664 | 405.6 / 110.9 / 67.68 |
| B0r K4 RTS port + LUT | 308 | 1.728 / 1.239 / 1.097 | 29.56 / 16.76 / 14.61 | 1.043 / 1.063 / 2.492 | 1.040 / 0.2214 / 0.0665 | 408.9 / 111.1 / 68.93 |
| **B1** | 538 | 1.704 / 1.178 / 1.022 | 29.29 / 15.89 / 13.61 | 1.026 / 1.059 / 2.505 | 1.036 / 0.2213 / 0.0660 | 409.7 / 108.9 / 67.24 |
| A1 (seed not FPGA-realistic) | 710 + seed | 1.707 / 1.178 / 1.021 | 29.56 / 15.97 / 13.66 | 1.038 / 1.066 / 2.503 | 1.038 / 0.2214 / 0.0659 | 405.0 / 108.8 / 67.31 |
| boxfast primary | about 1,041 | 1.695 / 1.181 / 1.021 | 29.32 / 15.97 / 13.64 | | | |
| limit L4m | | 1.547 / 1.115 / 1.022 | 26.70 / 14.91 / 13.44 | | | |

All rows, regions and W/T/L: `tables_boxcheap.md`.

## DSP (kf-improve/cost.md every-multiply model, ceil(mults x 22/108), 5.74 hits)
| pipeline | DSP |
|---|---|
| holistic base, 2 GN steps, banded kink priors | 683 |
| one more GN step | 342 |
| EP step (23 mults per hit) | 27 |
| A1 | 710 (+ the uncounted LM seed and W-fit priors) |
| A2 | 1,052 |
| boxfast primary | about 1,041 (counted with 13 mults per hit; with A's per-hit items about 1,052) |
| improved KF: K4' outside-in 185, K4 RTS 308, K4c as emulated 360 | |
| B1 (K4 RTS + 39 mults per hit + one outside-in pass) | 538 |
| B2 | 988 |
Tables (moment 2,736 entries, cavity 1,010 keys) cost 0 DSP. The B counts are assembled from kf-improve's items, not a firmware count.

## Protocol
- Tuned on the trA/trB training holdout only ((evt // 7) % 10 == 0, 5,966 beam muons): seed, step program, EP on current vs predicted z, moment-table edge (0.0625 kept), cavity forms, RTS variants. Rule: cheapest variant within noise of the best.
- Primary rows declared in `declared_primary.json` (01:38:41) before the gun17 (01:54, 01:59) and PU200 runs; each evaluated once. LUT per row from 40,000 non-holdout training muons.
- The K4c port reproduces the stored improved-KF row exactly, according to the agent's summary (max difference 0 on 298 of 300 beam and 299 of 300 free muons); the reproduction file was deleted and no log was kept, so this was not independently confirmed. After the fact, the gun17 B0 port matches the raw improved KF in every all-|eta| cell the verifier checked. 300 gun17 muons were run through six part-B variants for that check; only the K4c row was read.
- A bug in the first holdout run of the B rows (RTS rows routed to the wrong code) was found and fixed before any gun17 evaluation.
- At most about 14 of the agent's processes at a time.

## Verification notes (independent verifier; corrections applied above)
- The seed caveat for A1 (above) was missing from the agent's summary, which called the seed closed form; the holdout runs that show A1's high-pT gain disappearing with a closed-form seed (logs ana_tuneH/I, 02:12-02:14) were made after the gun17 evaluation.
- bclib.py and run_bc.py were changed at 02:12:56 (K/KW seeds added), after the gun17/PU200 results (02:08, 02:10); the FF path is unchanged (logs/ana_fin_A_recheck.txt identical to ana_fin_A.txt), but the test outputs were not regenerated with the current code.
- The comparison against 'improved KF + LUT' mixes LUT procedures: the B0 port + its LUT differs from the harness row (0/110/2 beam, 0/26/2 d0; d0 >=135 GeV 68.96 vs 67.68 um). Use the like-for-like numbers above.
- The 2-step base equals the converged Gaussian fit within 0.5 % (W/T/L 0/112/0, 0/28/0), not 0.1 %.
- The holistic reference was taken from boxfast's rerun, not re-reproduced here.
- In d0 at 2-5 GeV, B1 is 1.0 % worse (409.7 vs 405.6 um) and B2 0.8 % worse (408.8 um).
- Not checked: per-region tables and PU200 sigma values in detail (PU200 W/T/L checked); firmware-level DSP; fixed point and latency; significance against L4m; one bootstrap seed.

## Fact-check (2026-12-05)
An independent fact-checker confirmed 62 claims against the files (table values, like-for-like changes, W/T/L on gun17 and PU200, the DSP assembly, holdout ratios, timestamps); its six fixes are applied above.
