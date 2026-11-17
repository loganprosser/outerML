# kf-nn STATUS (resume notes)
Cluster dir: /nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/kalman/kf-nn  (local mirror: this folder; `bash sync.sh` code up, `bash pull.sh` results down; big data stays on the cluster)
Env: `bash run.sh script.py args` (cwd = kf-nn, PYTHONPATH kf-improve, kf-holistic, small-NN, reco-study; venv with torch + GPU on lnx4555). Nothing is running (2026-11-17 05:30).

## Done (2026-11-17)
- Samples: trA/trB (80 + 80 shards x 250 events, prompt, seeds 1000+k / 2000+k), dA/dB (20 + 20, vertex box +-1.4 mm, 3000+k / 4000+k), wA/wB (40 + 40, box +-1.4 cm, 5000+k / 6000+k). Dumps samples/NAME_dump.root, npz data/{trA,trB,dA,dB,wA,wB}.npz. 64.5 CPU-h (sample_stats.json).
- Fit products: data/f_tr.npz (prompt coll 0), f_tr1.npz (prompt coll 1, leak ablation), f_d.npz (narrow box coll 1), f_w.npz (wide box coll 1), f_gun17.npz, f_pu.npz (puA+puB, loosely genuine). feat.py = FastFit + K4c (copy with cov/chi2/residuals) + official.
- Nets: nn_prompt (beam z0 phi pt eta) -> runs_beam/{8x8,16x16}; nn_disp (narrow box d0) -> runs_d0; nn_promptd0 (prompt d0, leak) -> runs_d0leak; nn_wide (wide box d0) -> runs_d0w (used for results). 200k steps, 3 lr x 3 seeds, ~13 min per call on the L40.
- Evaluation: res_g17.json, res_pu.json (evaluate.py, d0 from runs_d0w), res_narrow_{g17,pu}.json (narrow-box d0, kept), ablation_d0.json, d0_hold.json, results.json + fragments.md + kf_nn.png (make_report.py), report.md (build_md.py).
- Verification of the report numbers by an independent agent: see the final reply / report.md section 8.

## Resume
- Re-run all evaluation: `KFNN_D0=runs_d0w KFNN_TRD=nn_wide_train.npz bash run.sh evaluate.py g17 res_g17.json 400` (and pu), `bash run.sh ablation_d0.py`, `bash run.sh d0_hold.py`, `bash run.sh make_report.py res`, then locally `bash pull.sh; python3 build_md.py`.
- Regenerate samples: `nohup bash launch_gen.sh 80 &` / `launch_wide.sh` (markers skip finished stages). Then prep_all.sh, train_all.sh, wide_all.sh.
