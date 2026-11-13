#!/bin/bash
# usage: cmssw-el9 -B /nfs -- bash run.sh <cmd...>   (cwd=gun17 dir, CMSSW env set)
source "$(dirname "$(readlink -f "$0")")/env.sh"
cd "$(dirname "$(readlink -f "$0")")"
"$@"
