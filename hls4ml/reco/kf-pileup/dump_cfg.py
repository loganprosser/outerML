# cmsRun dump_cfg.py in=<step2.root> out=<dump.root> chain=default|fw [rechits=0|N|-1] [nthreads=4] [stubs=track|all] [maxEvents=N]
# default: stored prompt (4-par) + extended (5-par) hybrid tracks of the step2 file (as gun17 dump)  -> collections 0,1
# fw:      re-runs DTC -> tracklet(Fakefit) -> TM -> DR -> KF (bit-accurate) -> TQ -> TFP (kf-firmware/fw_cfg.py) and dumps the TFP tracks -> collection 0
# All tracks are dumped (genuine, loosely genuine, combinatoric, fakes, duplicates); stub rows only for stubs on some track when stubs=track.
import FWCore.ParameterSet.Config as cms
from FWCore.ParameterSet.VarParsing import VarParsing
o = VarParsing('analysis')
for n, d, t in (('infile', '', 'string'), ('out', 'dump.root', 'string'), ('chain', 'default', 'string'), ('rechits', 0, 'int'), ('nthreads', 4, 'int'), ('stubs', 'track', 'string')):
    o.register(n, d, VarParsing.multiplicity.singleton, getattr(VarParsing.varType, t))
o.parseArguments()
from Configuration.Eras.Era_Phase2C22I13M9_cff import Phase2C22I13M9
process = cms.Process('L1VPU', Phase2C22I13M9)
process.load('Configuration.StandardSequences.Services_cff')
process.load('Configuration.Geometry.GeometryExtendedRun4D121Reco_cff')
process.load('Configuration.Geometry.GeometryExtendedRun4D121_cff')
process.load('Configuration.StandardSequences.MagneticField_cff')
process.load('Configuration.StandardSequences.FrontierConditions_GlobalTag_cff')
from Configuration.AlCa.GlobalTag import GlobalTag
process.GlobalTag = GlobalTag(process.GlobalTag, 'auto:phase2_realistic_T35', '')
process.load('FWCore.MessageService.MessageLogger_cfi'); process.MessageLogger.cerr.FwkReport.reportEvery = 20
process.maxEvents = cms.untracked.PSet(input=cms.untracked.int32(o.maxEvents if o.maxEvents != 0 else -1))
process.options = cms.untracked.PSet(numberOfThreads=cms.untracked.uint32(o.nthreads), numberOfStreams=cms.untracked.uint32(o.nthreads))
inp = ['keep *']
if o.chain == 'fw':
    inp += ['drop *_l1tTTTracksFrom*_*_*', 'drop *_TTTrackAssociatorFromPixelDigis*_*_*', 'drop *_ProducerDTC_*_*']
process.source = cms.Source('PoolSource', fileNames=cms.untracked.vstring(*['file:' + f if '://' not in f and not f.startswith('file:') else f for f in o.infile.split(',')]),
                            inputCommands=cms.untracked.vstring(*inp))
rech = {}
if o.chain == 'fw':
    process.load('L1Trigger.TrackTrigger.TrackTrigger_cff')
    process.load('SimTracker.TrackTriggerAssociation.StubAssociator_cff')
    process.load('L1Trigger.TrackerDTC.DTC_cff')
    process.load('L1Trigger.TrackFindingTracklet.L1HybridEmulationTracks_cff')
    process.load('L1Trigger.TrackFindingTracklet.Producer_cff')
    from L1Trigger.TrackFindingTracklet.Customize_cff import fwConfig
    fwConfig(process)
    process.HitPatternHelperSetup.useNewKF = True
    LABEL = process.TrackFindingTrackletProducer_params.BranchTTTracks.value()
    process.TTTrackAssociatorFromPixelDigis.TTTracks = cms.VInputTag(cms.InputTag('ProducerTFP', LABEL))
    process.dtc = cms.Path(process.StubAssociator + process.ProducerDTC)
    process.HybridNewKF = cms.Sequence(process.L1THybridTracks + process.ProducerTM + process.ProducerDR + process.ProducerKF + process.ProducerTQ + process.ProducerTFP)
    trk = cms.VInputTag(cms.InputTag('ProducerTFP', LABEL))
    ass = cms.VInputTag(cms.InputTag('TTTrackAssociatorFromPixelDigis', LABEL))
else:
    trk = cms.VInputTag(cms.InputTag('l1tTTTracksFromTrackletEmulation', 'Level1TTTracks'), cms.InputTag('l1tTTTracksFromExtendedTrackletEmulation', 'Level1TTTracks'))
    ass = cms.VInputTag(cms.InputTag('TTTrackAssociatorFromPixelDigis', 'Level1TTTracks'), cms.InputTag('TTTrackAssociatorFromPixelDigisExtended', 'Level1TTTracks'))
process.ntuple = cms.EDAnalyzer('L1vsOfflinePU',
    out=cms.string(o.out), tpMinPt=cms.double(1.0), onlyTrackStubs=cms.bool(o.stubs == 'track'), rechitsFirstN=cms.int32(o.rechits),
    stubAcc=cms.InputTag('TTStubsFromPhase2TrackerDigis', 'StubAccepted'), stubRej=cms.InputTag('TTStubsFromPhase2TrackerDigis', 'StubRejected'),
    stubAssocAcc=cms.InputTag('TTStubAssociatorFromPixelDigis', 'StubAccepted'), stubAssocRej=cms.InputTag('TTStubAssociatorFromPixelDigis', 'StubRejected'),
    clusAssocAcc=cms.InputTag('TTClusterAssociatorFromPixelDigis', 'ClusterAccepted'), clusAssocRej=cms.InputTag('TTClusterAssociatorFromPixelDigis', 'ClusterRejected'),
    tracks=trk, trackAssocs=ass, tps=cms.InputTag('mix', 'MergedTrackTruth'), simLinks=cms.InputTag('simSiPixelDigis', 'Tracker'), rechits=cms.InputTag('reRecHits'))
if o.rechits != 0:
    from RecoLocalTracker.SiPhase2Clusterizer.phase2TrackerClusterizer_cfi import siPhase2Clusters
    process.reClusters = siPhase2Clusters.clone(src='mix:Tracker')
    process.load('RecoLocalTracker.Phase2TrackerRecHits.Phase2StripCPEESProducer_cfi')
    process.load('RecoLocalTracker.Phase2TrackerRecHits.Phase2StripCPEGeometricESProducer_cfi')
    from RecoLocalTracker.Phase2TrackerRecHits.Phase2TrackerRecHits_cfi import siPhase2RecHits
    process.reRecHits = siPhase2RecHits.clone(src='reClusters')
    pre = process.reClusters * process.reRecHits
else:
    pre = None
if o.chain == 'fw':
    process.trk = cms.Path(process.HybridNewKF + process.TrackTriggerAssociatorTracks + (pre * process.ntuple if pre else process.ntuple))
    process.schedule = cms.Schedule(process.dtc, process.trk)
else:
    process.p = cms.Path((pre * process.ntuple) if pre else process.ntuple)
