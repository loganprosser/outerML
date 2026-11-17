#!/bin/bash
# inside container+env, cwd = kf-pileup/samples:
#   bash ../run_sample.sh NAME KIND PMIN PMAX NEVT SEED NT LIB          full chain of one shard: step1 GEN-SIM -> step2 DIGI(+PU mixing)+L1TT -> dump default chain -> dump firmware chain
#   LIB = "none" (no pileup) or "mb" (all gen/mb_*.root). markers NAME.step1.done / .step2.done / .dump.done / .fwdump.done; logs NAME_*.log (with `time`)
NAME=$1; KIND=$2; PMIN=$3; PMAX=$4; NEVT=$5; SEED=$6; NT=$7; LIBS=$8; HERE=$(dirname "$(readlink -f "$0")")
guard() { L=$(awk '{print int($1)}' /proc/loadavg); [ $L -gt ${MAXLOAD:-150} ] && { echo "load $L too high, stop"; exit 1; }; }
if [ "$LIBS" = mb ]; then LIB=$(ls $HERE/gen/mb_*.root | sed 's/^/file:/' | paste -sd,); else LIB=none; fi
guard
[ -f $NAME.cfg.done ] || { bash $HERE/mkpu.sh $NAME $KIND $PMIN $PMAX $NEVT $SEED $NT "$LIB" > ${NAME}_mkcfg.log 2>&1 && touch $NAME.cfg.done; }
[ -f $NAME.step1.done ] || { ( time cmsRun ${NAME}_step1_cfg.py ) > ${NAME}_step1.log 2>&1 && touch $NAME.step1.done && rm -f $NAME.step1.root.tmp; }
guard
[ -f $NAME.step2.done ] || { ( time cmsRun ${NAME}_step2_cfg.py ) > ${NAME}_step2.log 2>&1 && touch $NAME.step2.done; }
[ -f $NAME.dump.done ] || { ( time cmsRun $HERE/dump_cfg.py infile=${NAME}_step2.root out=${NAME}_dump.root chain=default nthreads=$NT stubs=track ) > ${NAME}_dump.log 2>&1 && touch $NAME.dump.done; }
[ -f $NAME.fwdump.done ] || { ( time cmsRun $HERE/dump_cfg.py infile=${NAME}_step2.root out=${NAME}_fwdump.root chain=fw nthreads=$NT stubs=track ) > ${NAME}_fwdump.log 2>&1 && touch $NAME.fwdump.done; }
echo finished $NAME
