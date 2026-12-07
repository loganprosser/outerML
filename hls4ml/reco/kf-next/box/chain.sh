export RI_PROCS=14
bash run.sh run_box.py test fin > logs/test_fin.log 2>&1
bash run.sh run_box.py trainb fin 40000 > logs/trainb_fin.log 2>&1
bash run.sh run_box.py trainf fin 40000 > logs/trainf_fin.log 2>&1
