import FWCore.ParameterSet.Config as cms
import sys
from Configuration.Eras.Era_Phase2C17I13M9_cff import Phase2C17I13M9
process = cms.Process('L1V', Phase2C17I13M9)

# geometry / conditions = those of workflow 21034.1 (cmsDriver: --geometry Extended2026D88 --conditions auto:phase2_realistic_T21 --era Phase2C17I13M9)
process.load('Configuration.Geometry.GeometryExtended2026D88Reco_cff')
process.load('Configuration.StandardSequences.MagneticField_cff')
process.load('Configuration.StandardSequences.FrontierConditions_GlobalTag_cff')
from Configuration.AlCa.GlobalTag import GlobalTag
process.GlobalTag = GlobalTag(process.GlobalTag, 'auto:phase2_realistic_T21', '')

process.load('FWCore.MessageService.MessageLogger_cfi')
process.MessageLogger.cerr.FwkReport.reportEvery = 5

nev = int(sys.argv[2]) if len(sys.argv) > 2 else 100
process.maxEvents = cms.untracked.PSet(input=cms.untracked.int32(nev))
process.options = cms.untracked.PSet(numberOfThreads=cms.untracked.uint32(1), numberOfStreams=cms.untracked.uint32(1))
process.source = cms.Source('PoolSource',
    fileNames=cms.untracked.vstring('file:/data2/segmentlinking/step2_21034.1_100Events.root'),
    inputCommands=cms.untracked.vstring('keep *'),
    # PoolSource would otherwise complain only if branches are missing; nothing is dropped
)

# (a) offline hits re-made from the stored digis (same code/config as siPhase2Clusters/siPhase2RecHits)
from RecoLocalTracker.SiPhase2Clusterizer.phase2TrackerClusterizer_cfi import siPhase2Clusters
process.reClusters = siPhase2Clusters.clone(src='mix:Tracker')
process.load('RecoLocalTracker.Phase2TrackerRecHits.Phase2StripCPEESProducer_cfi')
process.load('RecoLocalTracker.Phase2TrackerRecHits.Phase2StripCPEGeometricESProducer_cfi')
from RecoLocalTracker.Phase2TrackerRecHits.Phase2TrackerRecHits_cfi import siPhase2RecHits
process.reRecHits = siPhase2RecHits.clone(src='reClusters')

# (b) flat tree
process.ntuple = cms.EDAnalyzer('L1vsOffline',
    out=cms.string(sys.argv[3] if len(sys.argv) > 3 else 'l1v.root'),
    tpMinPt=cms.double(1.0),
    stubAcc=cms.InputTag('TTStubsFromPhase2TrackerDigis', 'StubAccepted'),
    stubRej=cms.InputTag('TTStubsFromPhase2TrackerDigis', 'StubRejected'),
    stubAssocAcc=cms.InputTag('TTStubAssociatorFromPixelDigis', 'StubAccepted'),
    stubAssocRej=cms.InputTag('TTStubAssociatorFromPixelDigis', 'StubRejected'),
    clusAssocAcc=cms.InputTag('TTClusterAssociatorFromPixelDigis', 'ClusterAccepted'),
    clusAssocRej=cms.InputTag('TTClusterAssociatorFromPixelDigis', 'ClusterRejected'),
    tracks=cms.VInputTag(cms.InputTag('l1tTTTracksFromTrackletEmulation', 'Level1TTTracks'),
                         cms.InputTag('l1tTTTracksFromExtendedTrackletEmulation', 'Level1TTTracks')),
    trackAssocs=cms.VInputTag(cms.InputTag('TTTrackAssociatorFromPixelDigis', 'Level1TTTracks'),
                              cms.InputTag('TTTrackAssociatorFromPixelDigisExtended', 'Level1TTTracks')),
    tps=cms.InputTag('mix', 'MergedTrackTruth'),
    simLinks=cms.InputTag('simSiPixelDigis', 'Tracker'),
    rechits=cms.InputTag('reRecHits'),
)
process.load('L1Trigger.TrackTrigger.TrackTrigger_cff')  # registers the official stub algorithm ES producer (same cfi as the production)
process.diag = cms.EDAnalyzer('L1vsOfflineDiag',
    out=cms.string(sys.argv[4] if len(sys.argv) > 4 else 'diag_cand.root'),
    tps=cms.InputTag('mix', 'MergedTrackTruth'),
    simLinks=cms.InputTag('simSiPixelDigis', 'Tracker'),
    rechits=cms.InputTag('reRecHits'),
    clusInclusive=cms.InputTag('TTClustersFromPhase2TrackerDigis', 'ClusterInclusive'),
    clusAssocInclusive=cms.InputTag('TTClusterAssociatorFromPixelDigis', 'ClusterInclusive'),
    stubAcc=cms.InputTag('TTStubsFromPhase2TrackerDigis', 'StubAccepted'),
    stubAssocAcc=cms.InputTag('TTStubAssociatorFromPixelDigis', 'StubAccepted'),
)
process.p = cms.Path(process.reClusters * process.reRecHits * (process.diag if len(sys.argv) > 5 else (process.ntuple + process.diag)))
