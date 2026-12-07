# manual-gigafitter: where the net sits in the gigafit

`summary.pdf` (paper-style write-up, 11 pages) is the result. Every configuration and width has 5 seeds (2026-12-01); the paper reports means over seeds, the spread between seeds, one deck net (mean of its 10) next to one net here, and what the net after the fit learns.
`followup.pdf` (8 pages, 2026-12-02) is the follow-up: the gigafitter against the L1 Kalman filters on the official stubs (`stubs/`) and on these reco hits (`kf-reco/`), where NN3's biases come from (`bias/`: the field weakens toward the solenoid ends; field correction in the fit), and both sensors + one chi2 hit removal + LUT or field (`upgrade/`, `recipe/`), each folder with its own report.md. Tables `make_followup.py` (local), figures `make_figs2.py` (cluster). GPU grids of the follow-up: `next_worker.sh`.
`compare.pdf` (8 pages, 2026-12-04): the official and firmware L1 Kalman filters against the gigafitter on the official stubs, and both against the Cramér-Rao limit (stub positions only = the gigafitter's inputs, and positions + bend), plus the reco-hit fits against the both-sensor limit. kf-limit's overlap-stub limits (X2a/X2b) are numerically unreliable and not used. Everything from `stubs/compare.py` (cluster: `bash run.sh compare.py`) -> `compare.json`, `cmp_*.tex`, `plots/cmp_*.pdf`; the no-bend limit from `stubs/lim_extra.py` (kf-limit env, writes `stubs/data/lim_extra_{A,B}.npz` on the cluster only).
`pipeline.pdf` (6 pages, 2026-12-04): what the gigafitter is fed and puts out on each path (L1 stubs on the FPGA, reco hits offline), one real muon step by step, the 1σ comparison on L1 stubs (all |η| and barrel), and what the error ellipse does (stub fit rerun with changed errors). From `stubs/pipeline_examples.py` -> `pipeline.json`, `pl_*.tex`. A 30 s explainer film of the same is a private Motion artifact (claude.ai/artifact/6nE4AGdw5FeXi5NffeaUwP).
DSP rule (both papers, 2026-12-02): with NN1 or NN2 each parameter has its own pipeline, so the fit counts five times (one NN2 net 3,545 DSPs, not 1,977); NN3 alone reads one fit.

reco hits → **NN1** (per hit) → fit 1 (FastFit: least-squares circle + line z(s)) → **NN2** → fit 2 (2 Gauss-Newton steps, hits weighted by their error matrix) → **NN3** → parameters.
Fit 2 is the deck's Step 4 "weighted fit" (`../reco/reco-study/lin.py`, "odr 2 steps", lower hits, 392 DSPs). Both fits run batched in torch and reproduce lin.py
(seed within 3e-7 σ, 1σ of all five parameters identical to 4 digits), so the nets train end to end through them. No Kalman filter, no lookup table.
The earlier study on stubs + the improved Kalman fit (a misunderstanding of the request) is in `../kalman/kalman-gigafit-misunderstand-test`.

| file | does |
|---|---|
| `dump.py` | the reco-hit tracks of fpga-config/data_reco (same rows, mirrors, displacements) frozen as arrays → `data/{train_disp,hold_disp,test_prompt,test_disp}.npz` |
| `gf.py` | the pipeline + training of one (placement, parameter, size, seed); `--check` = parity with lin.py |
| `mkjobs.py`, `queue_claim.sh`, `launch.sh` | 195-run grid (`jobs.txt`) + 440 more seeds (`jobs_seeds.txt`, `JOBS=jobs_seeds.txt bash launch.sh`) on lnx4555 (L40, L4) and lnx7188 (V100, `claude_autorun/venv_v100`) |
| `evaluate.py` | 1σ per cell, W/T/L vs the plain fit, the deck's Step 5 nets on the same tracks → `results.json` (first evaluation, best-holdout seed) |
| `evaluate_seeds.py` | the same per seed, mean/min/max over seeds, mean prediction of the seeds, deck single nets; 2000 bootstrap resamples → `results_seeds.json` (the paper); `--orig` reproduces `results.json` |
| `tails.py` | 1σ against the 95 % half-width and the fraction beyond 3σ, every seed → `tails.json` |
| `pt_realizable.py` | NN3's pT correction as trained (added in % of true pT) vs applied as pT/(1 − c/100) → `pt_realizable.json` |
| `learn_vars.py` | per-track fit variables, NN3 corrections (vs plain fit) and deck-net corrections (vs the deck's W fit) |
| `learn_{d0,z0,phi,pt,eta}.py` | what NN3 and the deck nets learn per parameter (functions, simple rules, held-out 1σ, splits) → `learn_*.json`, `plots/learn_*.pdf`; independently verified, refuted claims kept out of the paper |
| `learn_fig.py` | binned medians for the paper's Fig. 4 → `learn_fig.json` |
| `explain.py` | what NN1/NN2/NN3 learned, measured / stated hit errors (reco − sim hit) → `explain.json` |
| `make_table.py`, `make_figs.py`, `summary.tex` | tables (`table*.tex`), figures (`plots/`), PDF; `make_table.py` runs locally, `make_figs.py` needs matplotlib (cluster) |

Training leaves out the 0.27 % of tracks whose plain fit is broken (FastFit circle radius < 1 m, or the fit at |d| > 3 cm or |z0| > 50 cm); they stay in every 1σ.

Cluster: `/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/manual-gigafitter` (`bash sync.sh` code up, `bash pull.sh` results down; data and runs stay there).
Dump: `bash run.sh dump.py` (2 min, 48 processes). Resume: `bash run.sh evaluate_seeds.py && bash run.sh tails.py && bash run.sh learn_fig.py && bash run.sh explain.py && bash run.sh make_figs.py` (matplotlib is only on the cluster), copy `results_seeds.json learn_fig.json plots/*.pdf` down, `python3 make_table.py` (local is fine), `pdflatex summary.tex` (twice).
