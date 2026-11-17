#!/bin/bash
# inside container+env (kf-pileup/run.sh), cwd = output dir:  bash mkgen.sh NAME PMIN PMAX NEVT SEED NT DISP
# No pileup. Same as kf-pileup/mkpu.sh (mugun, LIB none; = gun17 setup) with new seeds. DISP=1: the vertex smearing is replaced by a flat transverse box +-0.14 cm
# (d0 = -x sin(phi) + y cos(phi), |d0| < 2 mm), z flat +-10 cm: the leak-free d0 training sample (the prompt sample has d0 ~ 0 for every muon).
N=$1; PMIN=$2; PMAX=$3; NEVT=$4; SEED=$5; NT=$6; DISP=${7:-0}
FE=$((SEED*100000+1))
SEEDS="process.RandomNumberGeneratorService.generator.initialSeed=$SEED; process.RandomNumberGeneratorService.g4SimHits.initialSeed=$((SEED+1)); process.RandomNumberGeneratorService.VtxSmeared.initialSeed=$((SEED+2)); process.source.firstEvent=cms.untracked.uint32($FE)"
SEEDS2="[setattr(getattr(process.RandomNumberGeneratorService,n),'initialSeed',$SEED*100+i) for i,n in enumerate(process.RandomNumberGeneratorService.parameterNames_()) if hasattr(getattr(process.RandomNumberGeneratorService,n),'initialSeed')]"
GUN="process.generator = cms.EDProducer('FlatRandomPtGunProducer', PGunParameters = cms.PSet(PartID = cms.vint32(-13,-13,-13,-13,-13), MinPt = cms.double($PMIN), MaxPt = cms.double($PMAX), MinEta = cms.double(-2.4), MaxEta = cms.double(2.4), MinPhi = cms.double(-3.14159265359), MaxPhi = cms.double(3.14159265359)), Verbosity = cms.untracked.int32(0), psethack = cms.string('5 mu pairs flat pt $PMIN-$PMAX'), firstRun = cms.untracked.uint32(1), AddAntiParticle = cms.bool(True))"
if [ "$DISP" = 1 ] || [ "$DISP" = 2 ]; then
  W=0.14; [ "$DISP" = 2 ] && W=1.4   # DISP=2: wide box +-1.4 cm (d0 sd 0.8 cm >> the 0.05-0.5 mm resolution: no shrinkage towards the prior centre)
  VTX="process.VtxSmeared = cms.EDProducer('FlatEvtVtxGenerator', UseCylindricalCoords = cms.bool(False), MinX = cms.double(-$W), MaxX = cms.double($W), MinY = cms.double(-$W), MaxY = cms.double($W), MinZ = cms.double(-10.0), MaxZ = cms.double(10.0), MinT = cms.double(-0.177), MaxT = cms.double(0.177), src = cms.InputTag('generator','unsmeared'))"
  GUN="$GUN; $VTX"
fi
cmsDriver.py FourMuPt_1_200_pythia8_cfi -s GEN,SIM -n $NEVT --conditions auto:phase2_realistic_T35_13TeV --beamspot DBrealisticHLLHC --datatier GEN-SIM --eventcontent FEVTDEBUG --geometry ExtendedRun4D121 --era Phase2C22I13M9 --no_exec --nThreads $NT --fileout file:${N}_step1.root --python_filename ${N}_step1_cfg.py --customise_commands "$GUN; $SEEDS"
SEEDS2="$SEEDS2; process.FEVTDEBUGHLToutput.outputCommands = cms.untracked.vstring('drop *', 'keep *_TTClustersFromPhase2TrackerDigis_*_*', 'keep *_TTStubsFromPhase2TrackerDigis_StubAccepted_*', 'keep *_TTStubsFromPhase2TrackerDigis_ClusterAccepted_*', 'keep *_TTClusterAssociatorFromPixelDigis_ClusterAccepted_*', 'keep *_TTStubAssociatorFromPixelDigis_StubAccepted_*', 'keep *_TTTrackAssociatorFromPixelDigis*_*_*', 'keep *_l1tTTTracksFrom*_*_*', 'keep Phase2TrackerDigiedmDetSetVector_mix_Tracker_*', 'keep *_mix_MergedTrackTruth_*', 'keep *_genParticles_*_*')"
cmsDriver.py step2 -s DIGI:pdigi_valid,L1TrackTrigger --conditions auto:phase2_realistic_T35 --datatier GEN-SIM-DIGI-RAW -n $NEVT --eventcontent FEVTDEBUGHLT --geometry ExtendedRun4D121 --era Phase2C22I13M9 --no_exec --nThreads $NT --filein file:${N}_step1.root --fileout file:${N}_step2.root --python_filename ${N}_step2_cfg.py --customise_commands "$SEEDS2"
