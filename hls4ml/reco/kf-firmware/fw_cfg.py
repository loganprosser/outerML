# Bit-accurate firmware chain on the gun17 step2 output.
# cmsRun fw_cfg.py sample=A|B [maxEvents=N] [skip=N] [nthreads=4] [label=fw] [kfmode=emul|float|sim]
# Chain = L1TrackNtupleMaker_cfg.py 'HYBRID_NEWKF' (fwConfig: Fakefit, no removal, no multiple matches): DTC -> tracklet (Fakefit) -> ProducerTM -> ProducerDR
#   -> ProducerKF (bit-accurate trklet::KalmanFilter) -> ProducerTQ -> ProducerTFP, associator, L1TrackNtupleMaker on the TFP TTTracks (+ on the KF-stage TTTracks if kf5=1).
import FWCore.ParameterSet.Config as cms
from FWCore.ParameterSet.VarParsing import VarParsing
o = VarParsing('analysis')
o.register('sample', 'A', VarParsing.multiplicity.singleton, VarParsing.varType.string)
o.register('skip', 0, VarParsing.multiplicity.singleton, VarParsing.varType.int)
o.register('nthreads', 4, VarParsing.multiplicity.singleton, VarParsing.varType.int)
o.register('label', 'fw', VarParsing.multiplicity.singleton, VarParsing.varType.string)
o.register('loose', 1, VarParsing.multiplicity.singleton, VarParsing.varType.int)
o.register('kfmode', 'emul', VarParsing.multiplicity.singleton, VarParsing.varType.string)  # emul (default firmware emulation) | float (same bit-accurate algorithm, integer emulation off) | sim (old TMTT float KF on the DR output)
o.parseArguments()
G = '/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/l1-vs-offline/gun17'
from Configuration.Eras.Era_Phase2C22I13M9_cff import Phase2C22I13M9
process = cms.Process('FWKF', Phase2C22I13M9)
process.load('Configuration.StandardSequences.Services_cff')
process.load('Configuration.StandardSequences.MagneticField_cff')
process.load('FWCore.MessageService.MessageLogger_cfi')
process.MessageLogger.cerr.FwkReport.reportEvery = 100
process.load('Configuration.Geometry.GeometryExtendedRun4D121Reco_cff')
process.load('Configuration.Geometry.GeometryExtendedRun4D121_cff')
process.load('Configuration.StandardSequences.FrontierConditions_GlobalTag_cff')
from Configuration.AlCa.GlobalTag import GlobalTag
process.GlobalTag = GlobalTag(process.GlobalTag, 'auto:phase2_realistic_T35', '')
process.maxEvents = cms.untracked.PSet(input=cms.untracked.int32(o.maxEvents if o.maxEvents != 0 else -1))
process.options = cms.untracked.PSet(numberOfThreads=cms.untracked.uint32(o.nthreads), numberOfStreams=cms.untracked.uint32(o.nthreads))
process.source = cms.Source('PoolSource', fileNames=cms.untracked.vstring('file:%s/%s_step2.root' % (G, o.sample)),
                            skipEvents=cms.untracked.uint32(o.skip),
                            # drop the stored tracks/associators of the default chain so labels cannot be confused
                            inputCommands=cms.untracked.vstring('keep *', 'drop *_l1tTTTracksFrom*_*_*', 'drop *_TTTrackAssociatorFromPixelDigis*_*_*', 'drop *_ProducerDTC_*_*'))
process.TFileService = cms.Service('TFileService', fileName=cms.string('ntuple_%s_%s.root' % (o.sample, o.label)))
process.load('L1Trigger.TrackTrigger.TrackTrigger_cff')
process.load('SimTracker.TrackTriggerAssociation.StubAssociator_cff')
process.load('L1Trigger.TrackerDTC.DTC_cff')
process.load('L1Trigger.TrackFindingTracklet.L1HybridEmulationTracks_cff')
process.load('L1Trigger.TrackFindingTracklet.Producer_cff')
process.load('L1Trigger.TrackFindingTracklet.Analyzer_cff')
from L1Trigger.TrackFindingTracklet.Customize_cff import fwConfig
fwConfig(process)
process.HitPatternHelperSetup.useNewKF = True
if o.kfmode == 'float':
    process.ProducerKF.EnableIntegerEmulation = False
elif o.kfmode == 'sim':
    from L1Trigger.TrackFindingTracklet.Customize_cff import oldKFConfig
    oldKFConfig(process)
    process.TrackTriggerSetup.KalmanFilter.UseSimmulation = True
NAME = process.TrackFindingTrackletAnalyzer_params.OutputLabelTFP.value()   # ProducerTFP
LABEL = process.TrackFindingTrackletProducer_params.BranchTTTracks.value()  # TTTrackAccepted
process.TTTrackAssociatorFromPixelDigis.TTTracks = cms.VInputTag(cms.InputTag(NAME, LABEL))
process.dtc = cms.Path(process.StubAssociator + process.ProducerDTC)
process.HybridNewKF = cms.Sequence(process.L1THybridTracks + process.ProducerTM + process.ProducerDR + process.ProducerKF + process.ProducerTQ + process.ProducerTFP)
process.trk = cms.Path(process.HybridNewKF + process.TrackTriggerAssociatorTracks + process.AnalyzerTracklet + process.AnalyzerTM + process.AnalyzerDR + process.AnalyzerKF + process.AnalyzerTQ + process.AnalyzerTFP)
from L1Trigger.TrackFindingTracklet.L1TrackNtupleMaker_cfi import L1TrackNtupleMaker
process.L1TrackNtuple = L1TrackNtupleMaker.clone(
    MyProcess=13, L1Tk_nPar=4, SaveStubs=False,
    L1TrackInputTag=(NAME, LABEL), MCTruthTrackInputTag=('TTTrackAssociatorFromPixelDigis', LABEL),
    TP_minNStub=0 if o.loose else 4, TP_minNStubLayer=0 if o.loose else 4)
process.ana = cms.Path(process.L1TrackNtuple)
process.schedule = cms.Schedule(process.dtc, process.trk, process.ana)
