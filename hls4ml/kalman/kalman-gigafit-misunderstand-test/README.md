# kalman-gigafit-misunderstand-test (was manual-gigafitter): where the net sits in the stub + Kalman fit chain

Superseded: the user meant reco hits -> FastFit -> weighted Gauss-Newton update -> parameters (`../../manual-gigafitter`). This tests stubs + improved Kalman fit + bias table instead.

`summary.pdf` (one page) is the result.

stubs → **NN1** (per stub) → fit 1 (weighted least squares) → **NN2** → fit 2 (improved Kalman fit) → **NN3** → parameters.
Both fits are the improved KF of `../kalman/kf-improve` as one batched least-squares solve in torch (equal to it within 1e-8 σ), so the nets train end to end through them.

| file | does |
|---|---|
| `dump.py` | improved KF of every muon frozen as arrays (measurements, Jacobians, kinks, truth) → `data/{tr_0,w_1,g17_0,g17_1}.npz` |
| `gf.py` | the pipeline + training of one (placement, parameter, size, seed); `--check` = parity with the improved KF |
| `mkjobs.py`, `queue.sh` (= `queue_claim.sh` on the cluster), `launch.sh` | 195-run grid on lnx4555 (L40, L4) and lnx7188 (V100, `claude_autorun/venv_v100`, torch 2.7.1+cu126) |
| `evaluate.py` | 1σ per cell, LUT, W/T/L vs improved KF + LUT, Cramér-Rao limit → `results.json` |
| `explain.py` | what NN1/NN2/NN3 learned → `explain.json` |
| `make_table.py`, `make_figs.py`, `summary.tex`, `body.tex` | table, figures, PDF |

Cluster: `/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/kalman/kalman-gigafit-misunderstand-test` (`bash sync.sh` code up, `bash pull.sh` results down; data and runs stay there).
Superseded runs kept there: `runs_huber/` (robust loss, module-axis residuals), `runs_fitsigma/` (loss σ from the fit covariance: NN1 traded accuracy for calibration), `runs_15k/`.

Resume: `bash run.sh evaluate.py && bash run.sh make_table.py && bash run.sh explain.py && bash run.sh make_figs.py` on lnx4555, copy `plots/*.pdf table.tex`, `pdflatex summary.tex`.
