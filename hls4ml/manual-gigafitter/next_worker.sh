#!/bin/bash
# one GPU worker for the 2026-12-02 follow-up studies: study A's runs (stubs/jobs.txt), then B's (upgrade/jobs.txt), then D's (bias/jobs_fixed.txt); each folder keeps its own claims/ and runs/.
#   lnx4555: setsid nohup bash next_worker.sh 0 > logs/nw_4555_0_$RANDOM.log 2>&1 < /dev/null &
#   lnx7188: PY=/nfs/cms/tracktrigger/logan/claude_autorun/venv_v100/bin/python setsid nohup bash next_worker.sh 1 > ... &
M=/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/manual-gigafitter
bash $M/stubs/queue_claim.sh $1
bash $M/upgrade/queue_claim.sh $1
bash $M/bias/queue_claim_fix.sh $1
