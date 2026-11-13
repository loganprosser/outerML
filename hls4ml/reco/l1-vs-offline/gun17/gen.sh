#!/bin/bash
# usage (inside container+env): bash gen.sh A 2 30 2000 ; bash gen.sh B 30 200 2000
N=$1
L=$(awk '{print int($1)}' /proc/loadavg); [ $L -gt 180 ] && { echo "load $L too high"; exit 1; }
bash mkcfg.sh $N $2 $3 $4 >mkcfg_$N.log 2>&1
( time cmsRun ${N}_step1_cfg.py ) > ${N}_step1.log 2>&1
L=$(awk '{print int($1)}' /proc/loadavg); [ $L -gt 180 ] && { echo "load $L too high"; exit 1; }
( time cmsRun ${N}_step2_cfg.py ) > ${N}_step2.log 2>&1
echo done $N
