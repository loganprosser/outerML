# cmsRun ntuple_cfg.py sample=A algo=HYBRID|HYBRID_DISPLACED loose=0|1 nevt=-1
# Reads the L1 tracks / associators already stored in <sample>_step2.root (no re-tracking).
import FWCore.ParameterSet.Config as cms
from FWCore.ParameterSet.VarParsing import VarParsing
o = VarParsing('analysis')
o.register('sample','A',VarParsing.multiplicity.singleton,VarParsing.varType.string)
o.register('algo','HYBRID',VarParsing.multiplicity.singleton,VarParsing.varType.string)
o.register('loose',0,VarParsing.multiplicity.singleton,VarParsing.varType.int)
o.parseArguments()
GEOMETRY = "D121"
process = cms.Process("L1TrackNtuple")
process.load('Configuration.StandardSequences.Services_cff')
process.load('Configuration.StandardSequences.MagneticField_cff')
process.load('FWCore.MessageService.MessageLogger_cfi')
process.MessageLogger.cerr.FwkReport.reportEvery = 200
process.load('Configuration.Geometry.GeometryExtendedRun4D121Reco_cff')
process.load('Configuration.Geometry.GeometryExtendedRun4D121_cff')
process.load('Configuration.StandardSequences.FrontierConditions_GlobalTag_cff')
from Configuration.AlCa.GlobalTag import GlobalTag
process.GlobalTag = GlobalTag(process.GlobalTag, 'auto:phase2_realistic_T35', '')
process.maxEvents = cms.untracked.PSet(input = cms.untracked.int32(o.maxEvents if o.maxEvents != 0 else -1))
process.source = cms.Source("PoolSource", fileNames = cms.untracked.vstring('file:%s_step2.root' % o.sample))
tag = o.algo + ('_looseTP' if o.loose else '')
process.TFileService = cms.Service("TFileService", fileName = cms.string('ntuple_%s_%s.root' % (o.sample, tag)))
process.load('L1Trigger.TrackTrigger.TrackTrigger_cff')
process.load("L1Trigger.TrackFindingTracklet.L1HybridEmulationTracks_cff")  # HitPatternHelper ESProducers
if o.algo == 'HYBRID':
    NPAR, NAME, TRUTH = 4, "l1tTTTracksFromTrackletEmulation", "TTTrackAssociatorFromPixelDigis"
else:
    NPAR, NAME, TRUTH = 5, "l1tTTTracksFromExtendedTrackletEmulation", "TTTrackAssociatorFromPixelDigisExtended"
from L1Trigger.TrackFindingTracklet.L1TrackNtupleMaker_cfi import *
process.L1TrackNtuple = L1TrackNtupleMaker.clone(
    MyProcess = 13,
    L1Tk_nPar = NPAR,
    SaveStubs = True,
    L1TrackInputTag = (NAME, "Level1TTTracks"),
    MCTruthTrackInputTag = (TRUTH, "Level1TTTracks"),
    TP_minNStub = 0 if o.loose else 4,
    TP_minNStubLayer = 0 if o.loose else 4,
)
process.ana = cms.Path(process.L1TrackNtuple)
process.schedule = cms.Schedule(process.ana)
