#!/bin/bash
# usage (inside container+env, cwd = output dir):  bash mkpu.sh NAME KIND PMIN PMAX NEVT SEED NT LIB
#   KIND = mugun (5 mu pairs/event, flat pT PMIN-PMAX, |eta|<2.4, as gun17) | ttbar (TTbar_14TeV_TuneCP5)
#   LIB  = comma separated list of file: minimum-bias GEN-SIM files for classic mixing, or "none" (no pileup, as gun17)
# Deviations from gun17/mkcfg.sh: --pileup AVE_200_BX_25ns --pileup_input LIB in step2; per-job seeds and firstEvent so that shards of one sample have unique event numbers.
N=$1; KIND=$2; PMIN=$3; PMAX=$4; NEVT=$5; SEED=$6; NT=$7; LIB=$8
FE=$((SEED*100000+1))
SEEDS="process.RandomNumberGeneratorService.generator.initialSeed=$SEED; process.RandomNumberGeneratorService.g4SimHits.initialSeed=$((SEED+1)); process.RandomNumberGeneratorService.VtxSmeared.initialSeed=$((SEED+2)); process.source.firstEvent=cms.untracked.uint32($FE)"
SEEDS2="[setattr(getattr(process.RandomNumberGeneratorService,n),'initialSeed',$SEED*100+i) for i,n in enumerate(process.RandomNumberGeneratorService.parameterNames_()) if hasattr(getattr(process.RandomNumberGeneratorService,n),'initialSeed')]"
if [ "$KIND" = mugun ]; then
  GUN="process.generator = cms.EDProducer('FlatRandomPtGunProducer', PGunParameters = cms.PSet(PartID = cms.vint32(-13,-13,-13,-13,-13), MinPt = cms.double($PMIN), MaxPt = cms.double($PMAX), MinEta = cms.double(-2.4), MaxEta = cms.double(2.4), MinPhi = cms.double(-3.14159265359), MaxPhi = cms.double(3.14159265359)), Verbosity = cms.untracked.int32(0), psethack = cms.string('5 mu pairs flat pt $PMIN-$PMAX'), firstRun = cms.untracked.uint32(1), AddAntiParticle = cms.bool(True))"
  cmsDriver.py FourMuPt_1_200_pythia8_cfi -s GEN,SIM -n $NEVT --conditions auto:phase2_realistic_T35_13TeV --beamspot DBrealisticHLLHC --datatier GEN-SIM --eventcontent FEVTDEBUG --geometry ExtendedRun4D121 --era Phase2C22I13M9 --no_exec --nThreads $NT --fileout file:${N}_step1.root --python_filename ${N}_step1_cfg.py --customise_commands "$GUN; $SEEDS"
else
  cmsDriver.py TTbar_14TeV_TuneCP5_cfi -s GEN,SIM -n $NEVT --conditions auto:phase2_realistic_T35_13TeV --beamspot DBrealisticHLLHC --datatier GEN-SIM --eventcontent FEVTDEBUG --geometry ExtendedRun4D121 --era Phase2C22I13M9 --no_exec --nThreads $NT --fileout file:${N}_step1.root --python_filename ${N}_step1_cfg.py --customise_commands "$SEEDS"
fi
PU=""
if [ "$LIB" != none ]; then
  PU="--pileup AVE_200_BX_25ns --pileup_input $LIB"
  # deviation from the standard PU workflow: digitise only the tracker + TrackingParticle truth in the mixing module (calorimeter/HGCal/timing digitization of 1400 pileup events cost > 10 CPU-min/event and is not used by the tracker L1 chain)
  SEEDS2="$SEEDS2; process.mix.digitizers = cms.PSet(pixel=process.theDigitizersValid.pixel, mergedtruth=process.theDigitizersValid.mergedtruth); process.digitisation_step = cms.Path(process.randomEngineStateProducer + process.mix); [delattr(process, _n) for _n in list(process.aliases_()) if _n != 'simSiPixelDigis']; process.schedule = cms.Schedule(process.digitisation_step, process.L1TrackTrigger_step, process.endjob_step, process.FEVTDEBUGHLToutput_step); process.mix.digitizers.mergedtruth.select.ptMinTP = cms.double(1.0)"
fi
if [ -z "$FULLOUT" ]; then
  # keep only what the dump / firmware re-run needs (the standard FEVTDEBUGHLT output is ~17 MB/event at PU200)
  SEEDS2="$SEEDS2; process.FEVTDEBUGHLToutput.outputCommands = cms.untracked.vstring('drop *', 'keep *_TTClustersFromPhase2TrackerDigis_*_*', 'keep *_TTStubsFromPhase2TrackerDigis_StubAccepted_*', 'keep *_TTStubsFromPhase2TrackerDigis_ClusterAccepted_*', 'keep *_TTClusterAssociatorFromPixelDigis_ClusterAccepted_*', 'keep *_TTStubAssociatorFromPixelDigis_StubAccepted_*', 'keep *_TTTrackAssociatorFromPixelDigis*_*_*', 'keep *_l1tTTTracksFrom*_*_*', 'keep Phase2TrackerDigiedmDetSetVector_mix_Tracker_*', 'keep *_mix_MergedTrackTruth_*', 'keep *_genParticles_*_*')"
fi
cmsDriver.py step2 -s DIGI:pdigi_valid,L1TrackTrigger --conditions auto:phase2_realistic_T35 --datatier GEN-SIM-DIGI-RAW -n $NEVT --eventcontent FEVTDEBUGHLT --geometry ExtendedRun4D121 --era Phase2C22I13M9 --no_exec --nThreads $NT $PU --filein file:${N}_step1.root --fileout file:${N}_step2.root --python_filename ${N}_step2_cfg.py --customise_commands "$SEEDS2"
