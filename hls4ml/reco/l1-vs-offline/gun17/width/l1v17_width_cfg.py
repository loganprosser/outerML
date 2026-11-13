import FWCore.ParameterSet.Config as cms
import sys
# usage: cmsRun l1v17_cfg.py sample=A|B [nev=-1] [nthreads=8]
from FWCore.ParameterSet.VarParsing import VarParsing
o = VarParsing('analysis'); o.register('sample', 'A', VarParsing.multiplicity.singleton, VarParsing.varType.string, 'A or B')
o.register('nev', -1, VarParsing.multiplicity.singleton, VarParsing.varType.int, 'events'); o.register('nthreads', 8, VarParsing.multiplicity.singleton, VarParsing.varType.int, 'threads')
o.parseArguments()
G = '/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/l1-vs-offline/gun17'
from Configuration.Eras.Era_Phase2C22I13M9_cff import Phase2C22I13M9
process = cms.Process('L1V', Phase2C22I13M9)
process.load('Configuration.Geometry.GeometryExtendedRun4D121Reco_cff')   # same as README: ExtendedRun4D121
process.load('Configuration.StandardSequences.MagneticField_cff')
process.load('Configuration.StandardSequences.FrontierConditions_GlobalTag_cff')
from Configuration.AlCa.GlobalTag import GlobalTag
process.GlobalTag = GlobalTag(process.GlobalTag, 'auto:phase2_realistic_T35', '')   # same as step2
process.load('FWCore.MessageService.MessageLogger_cfi'); process.MessageLogger.cerr.FwkReport.reportEvery = 100
process.maxEvents = cms.untracked.PSet(input=cms.untracked.int32(o.nev))
process.options = cms.untracked.PSet(numberOfThreads=cms.untracked.uint32(o.nthreads), numberOfStreams=cms.untracked.uint32(o.nthreads))
process.source = cms.Source('PoolSource', fileNames=cms.untracked.vstring('file:%s/%s_step2.root' % (G, o.sample)))
from RecoLocalTracker.SiPhase2Clusterizer.phase2TrackerClusterizer_cfi import siPhase2Clusters
process.reClusters = siPhase2Clusters.clone(src='mix:Tracker')
process.load('RecoLocalTracker.Phase2TrackerRecHits.Phase2StripCPEESProducer_cfi')
process.load('RecoLocalTracker.Phase2TrackerRecHits.Phase2StripCPEGeometricESProducer_cfi')
from RecoLocalTracker.Phase2TrackerRecHits.Phase2TrackerRecHits_cfi import siPhase2RecHits
process.reRecHits = siPhase2RecHits.clone(src='reClusters')
process.ntuple = cms.EDAnalyzer('L1vsOffline',
    out=cms.string('%s/width/%s_dump.root' % (G, o.sample)), tpMinPt=cms.double(1.0),
    stubAcc=cms.InputTag('TTStubsFromPhase2TrackerDigis', 'StubAccepted'), stubRej=cms.InputTag('TTStubsFromPhase2TrackerDigis', 'StubRejected'),
    stubAssocAcc=cms.InputTag('TTStubAssociatorFromPixelDigis', 'StubAccepted'), stubAssocRej=cms.InputTag('TTStubAssociatorFromPixelDigis', 'StubRejected'),
    clusAssocAcc=cms.InputTag('TTClusterAssociatorFromPixelDigis', 'ClusterAccepted'), clusAssocRej=cms.InputTag('TTClusterAssociatorFromPixelDigis', 'ClusterRejected'),
    tracks=cms.VInputTag(cms.InputTag('l1tTTTracksFromTrackletEmulation', 'Level1TTTracks'), cms.InputTag('l1tTTTracksFromExtendedTrackletEmulation', 'Level1TTTracks')),
    trackAssocs=cms.VInputTag(cms.InputTag('TTTrackAssociatorFromPixelDigis', 'Level1TTTracks'), cms.InputTag('TTTrackAssociatorFromPixelDigisExtended', 'Level1TTTracks')),
    tps=cms.InputTag('mix', 'MergedTrackTruth'), simLinks=cms.InputTag('simSiPixelDigis', 'Tracker'), rechits=cms.InputTag('reRecHits'))
process.p = cms.Path(process.reClusters * process.reRecHits * process.ntuple)
