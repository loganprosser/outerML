#!/bin/bash
# rerun after the rot fix (verifier problem 1): field -> fits -> fixed fits -> hyp -> eloss -> pt_hi_eta -> compare -> report
cd "$(dirname "$0")"
set -e
bash run.sh field.py > logs/field.log 2>&1
bash run.sh fit_all.py > logs/fit_test2.log 2>&1
bash run.sh fixed_fit.py > logs/fix_test2.log 2>&1
bash run.sh fixed_fit.py hold_disp train_disp:43658 > logs/fix_train2.log 2>&1
bash run.sh hyp.py > logs/hyp.log 2>&1
bash run.sh eloss.py > logs/eloss.log 2>&1
bash run.sh pt_hi_eta.py > logs/pt_hi_eta.log 2>&1
echo CHAIN_DONE > logs/chain.done
