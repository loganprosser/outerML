export RI_PROCS=12
bash run.sh run_bc.py hold tuneD 6000 > logs/hold_tuneD.txt 2>&1
bash run.sh run_bk.py hold tuneE 6000 > logs/hold_tuneE.txt 2>&1
touch out/chain_tune2.done
