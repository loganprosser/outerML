#!/bin/bash
# usage (inside container+env, cwd kf-pileup/gen): bash ../mkmb.sh NEVT SEED NTHREADS OUTNAME   -> GEN-SIM MinBias_14TeV_pythia8_TuneCP5, D121, conditions as gun17 step1
N=$1; SEED=$2; NT=$3; OUT=$4
cmsDriver.py MinBias_14TeV_pythia8_TuneCP5_cfi -s GEN,SIM -n $N --conditions auto:phase2_realistic_T35_13TeV --beamspot DBrealisticHLLHC \
  --datatier GEN-SIM --eventcontent RAWSIM --geometry ExtendedRun4D121 --era Phase2C22I13M9 --no_exec --nThreads $NT \
  --fileout file:${OUT}.root --python_filename ${OUT}_cfg.py \
  --customise_commands "process.RandomNumberGeneratorService.generator.initialSeed=$SEED; process.RandomNumberGeneratorService.g4SimHits.initialSeed=$((SEED+1)); process.RandomNumberGeneratorService.VtxSmeared.initialSeed=$((SEED+2)); process.source.firstLuminosityBlock=cms.untracked.uint32($SEED)"
