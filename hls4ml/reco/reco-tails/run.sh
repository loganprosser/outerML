#!/bin/bash
# usage: run.sh <script args...>   (lnx7188 or lnx4555; shares /nfs/cms)
cd /nfs/cms/tracktrigger/logan/claude_autorun/outerML
export FC_DATA=data_reco FC_HITS_CSV=$PWD/hls4ml/reco/reco-hits/filtered_particles_reco.csv
export PYTHONPATH=small-NN:small-NN/z0d0_64x64:hls4ml/reco/reco-study:hls4ml/reco/reco-improve:hls4ml/reco/reco-limits:hls4ml/reco/reco-hitmodel:hls4ml/reco/reco-nn
exec ../venv/bin/python "$@"
