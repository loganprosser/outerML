#!/bin/bash
# cluster: final runs with the settings fixed on the holdout (tune1/tune2): test (gun17), training samples for the LUT, PU200
cd /nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/kf-next/boxfast
export RI_PROCS=14
for a in "trainb fin 40000" "trainf fin 40000" "test fin" "pu fin"; do bash run.sh run_bf.py $a > out/log_${a// /_}.txt 2>&1; done
touch out/chain.done
