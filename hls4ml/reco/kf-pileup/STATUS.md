# kf-pileup STATUS (update as you go)
Cluster dir: /nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/kf-pileup  (local mirror: same path under outerML/; large files stay on the cluster)
Container: /cvmfs/cms.cern.ch/common/cmssw-el9 -B /nfs -- bash run.sh <cmd>  (own scram area kf-pileup/CMSSW_17_0_0, plugin L1VPU built by build.sh)
## Facts found
- No grid access: only proxy on the machine is /tmp/x509up_u63526 owned by kk829 (NOT used). -> local MinBias library.
- PU template: runTheMatrix 34634.0 (TTbar_14TeV Run4D121PU, classic mixing): step2 `--pileup AVE_200_BX_25ns --pileup_input das:/RelValMinBias_14TeV/...`; mix: Poisson mean 200 per BX, BX -3..+3 (7 BX) => ~1400 MB events per signal event.
- gun17 dump plugin (gun17/dump/L1V/...) already dumps all tracks + per-stub tpIdx/genuine; my copy plugin/L1VPU adds: variable number of track collections, onlyTrackStubs, rechitsFirstN, per-TP nStubTP/nLayTP/nClusTP.
- Cluster load: gsn27 used ~140 cores at 00:26; by 00:40 load ~10. Re-check uptime before each launch.
## Jobs
- 00:43 MB library: 8 jobs x 2500 events (seeds 2000+10k), 6 threads each, gen/mb_K.root, marker gen/mb_K.done, logs gen/mb_K.log   (10-event test: 5m40 wall incl. startup, 365 kB/event RAWSIM)
- 00:45 test chain (10 events mu + tt with PU from the 10-event test lib) in test/ (marker test/chain.done)
- 01:19 launched: lowpt_s0..3 (mugun 2-10 GeV, no PU, 4 x 1000 events, seeds 400-403; restarted from step2 after the output-content fix), and launch_pu.sh (xargs -P 16, 4 threads each): puA_s0-7 (mugun 2-30, 8x250, seeds 100-107), puB_s0-7 (30-200, 8x250, seeds 200-207), tt_s0-9 (ttbar, 10x100, seeds 300-309). All under kf-pileup/samples/. Per shard markers NAME.{cfg,step1,step2,dump,fwdump}.done; queue end marker samples/queue.done. Resume: re-run launch_pu.sh (skips done stages).
- Tested end-to-end on 4-event shards (samples_test/tmu, ttt): step2 38 CPU-s/event, 5.6 MB/event output, dumps OK (default + firmware chain, stubs of tracks only).
- 01:22 host split (coordinator note, permission given): lnx4555 runs lowpt_s0-3 and puA_s0-7, puB_s0-7 (16 x 4 threads, launch_pu.sh xargs killed after the first 16 started); lnx7188 (64 thr, cap 48) runs tt_s0-9 via launch_tt_7188.sh (10 x 4 threads), marker samples/queue_7188.done. Same tree on /nfs/cms.
- fit_pu.py cost: 0.2 CPU-s/track with the 4 rows; production uses full=signal bg=N to bound it.
## Stages done
- 02:08 ALL generation done: lowpt_s0-3 (lnx4555), puA_s0-7, puB_s0-7 (lnx4555), tt_s0-9 (lnx7188), ttrech (10 events full output, lnx7188). samples/ = 30 GB. lowpt had to be rerun from step2 once (genParticles needed in the trimmed output).
- modtab_pu.pkl = gun17 module table + 291 modules from ttrech rechits (ext_modtab.py). gun17_lut.pkl = frozen gun17 LUT training data (gun17_frozen.py).
- 02:10 prep_all.sh (prep_pu.py -> data/{puA,puB,tt}.npz) then fit_pu.py for puA, puB (bg=400), tt (bg=1000); lowpt fit running since 01:51 (data/lowpt_fit.npz). Logs logs/fit_*.log.
- TODO: analyze_pu.py res/wrong/effake on lowpt, puA+puB, tt; report.md, results.json.
- MB library DONE 01:05: gen/mb_{0..7}.root, 8 x 2500 = 20,000 events, 7.4 GB, 927 CPU-min (user), 21 min wall at 8 x 6 threads.
- Finding: standard PU200 step2 (all subdetector digitizers) > 10 CPU-min/event, dominated by HGCal digitisation of 1400 mixed events. Deviation adopted: mix.digitizers = tracker pixel/OT + mergedtruth only (+ trimmed output, 17 MB/event -> TT* only). Test (10-event lib): 37 s/event wall on 2 threads incl. default prompt+extended L1TT.

- 03:10 DONE: fits (data/*_fit.npz on cluster), analyses (pu_mu_*, tt_*, lowpt_*), results.json (summarize.py), report.md written. Cluster data/ (341 MB) and samples/ (30 GB) stay on the cluster; gen/mb_*.root = library. Nothing running.
