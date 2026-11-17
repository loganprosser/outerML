#!/bin/bash
# usage: /cvmfs/cms.cern.ch/common/cmssw-el9 -B /nfs -- bash run.sh <cmd...>   (keeps the caller's cwd)
HERE="$(dirname "$(readlink -f "$0")")"
W=$PWD
source $HERE/env.sh
cd "$W"
"$@"
