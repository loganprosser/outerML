#!/bin/bash
# inside container+env, cwd kf-pileup/samples: 10 ttbar PU200 events with FULL step2 output, dump with offline rechits (module constants for modules missing from the gun17 table)
HERE=$(dirname "$(readlink -f "$0")")
LIB=$(ls $HERE/gen/mb_*.root | sed 's/^/file:/' | paste -sd,)
export FULLOUT=1
bash $HERE/mkpu.sh ttrech ttbar 0 0 10 999 4 "$LIB" > ttrech_mkcfg.log 2>&1
cmsRun ttrech_step1_cfg.py > ttrech_step1.log 2>&1
cmsRun ttrech_step2_cfg.py > ttrech_step2.log 2>&1
cmsRun $HERE/dump_cfg.py infile=ttrech_step2.root out=ttrech_rechdump.root chain=default nthreads=4 stubs=all rechits=-1 > ttrech_dump.log 2>&1
touch ttrech.done
