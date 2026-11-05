#!/bin/bash
# Reco-hit pipeline, one sample: extract -> stubs -> associate -> fit -> evaluate -> plots (stages of PLAN.md). Muon gun first: it calibrates the
# stub windows (stubs/windows.json) and the road widths (out/road.json) that the other samples use.
# Run on lnx4555 from claude_autorun/outerML/hls4ml/reco/reco-pipeline:  bash run.sh muongun [from_stage]   (stages: extract stubs associate fit evaluate plots)
set -ex
S=$1
FROM=${2:-extract}
PY=../../../../venv/bin/python
export PYTHONPATH=../../../small-NN RS_PROCS=${RS_PROCS:-60}
CAL=$([ "$S" = muongun ] && echo --calibrate || true)
stages=(extract stubs associate fit evaluate plots)
start=0; for k in "${!stages[@]}"; do [ "${stages[$k]}" = "$FROM" ] && start=$k; done
for k in "${!stages[@]}"; do
  [ $k -lt $start ] && continue
  case ${stages[$k]} in
    extract) $PY extract.py $S; [ "$S" = muongun ] && $PY extract.py --check ;;
    stubs) $PY ../stubs/build.py $S $CAL ;;
    associate) $PY associate.py $S $CAL ;;
    fit) $PY fit.py $S ;;
    evaluate) $PY evaluate.py $S ;;
    plots) MPLCONFIGDIR=/tmp/lap284_mpl $PY plots.py $S ;;
  esac
done
echo DONE $S
