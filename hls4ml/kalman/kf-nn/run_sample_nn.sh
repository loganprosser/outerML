#!/bin/bash
# inside container+env, cwd = kf-nn/samples:  bash run_sample_nn.sh NAME PMIN PMAX NEVT SEED NT DISP
# step1 GEN-SIM -> step2 DIGI+L1TT -> default-chain dump (kf-pileup/dump_cfg.py, plugin L1VPU, all tracks + their stubs + TPs). Markers NAME.{cfg,step1,step2,dump}.done; resumable.
NAME=$1; PMIN=$2; PMAX=$3; NEVT=$4; SEED=$5; NT=$6; DISP=$7
H=$(dirname "$(readlink -f "$0")"); P=/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/kf-pileup
guard() { L=$(awk '{print int($1)}' /proc/loadavg); [ $L -gt ${MAXLOAD:-170} ] && { echo "load $L too high, stop"; exit 1; }; }
guard
[ -f $NAME.cfg.done ] || { bash $H/mkgen.sh $NAME $PMIN $PMAX $NEVT $SEED $NT $DISP > ${NAME}_mkcfg.log 2>&1 && touch $NAME.cfg.done; }
[ -f $NAME.step1.done ] || { ( time cmsRun ${NAME}_step1_cfg.py ) > ${NAME}_step1.log 2>&1 && touch $NAME.step1.done; }
[ -f $NAME.step2.done ] || { ( time cmsRun ${NAME}_step2_cfg.py ) > ${NAME}_step2.log 2>&1 && touch $NAME.step2.done && rm -f ${NAME}_step1.root; }
[ -f $NAME.dump.done ] || { ( time cmsRun $P/dump_cfg.py infile=${NAME}_step2.root out=${NAME}_dump.root chain=default nthreads=$NT stubs=track ) > ${NAME}_dump.log 2>&1 && touch $NAME.dump.done; }
echo finished $NAME
