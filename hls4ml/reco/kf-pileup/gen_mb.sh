#!/bin/bash
# inside container+env, cwd = kf-pileup/gen:  bash ../gen_mb.sh K NEVT NT      -> mb_K.root (GEN-SIM MinBias 14 TeV TuneCP5, D121, RAWSIM)
K=$1; NEVT=$2; NT=$3; HERE=$(dirname "$(readlink -f "$0")")
L=$(awk '{print int($1)}' /proc/loadavg); [ $L -gt 150 ] && { echo "load $L too high"; exit 1; }
bash $HERE/mkmb.sh $NEVT $((2000+10*K)) $NT mb_$K > mkmb_$K.log 2>&1
( time cmsRun mb_${K}_cfg.py ) > mb_$K.log 2>&1 && touch mb_$K.done
