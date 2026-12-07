import FWCore.ParameterSet.Config as cms
# kf-next/lowpt: cmsRun mu_cfg.py in=<step2.root> out=<musim.root> [nev=-1]   (Geant4 truth of the gun muons, MuSim.cc)
from FWCore.ParameterSet.VarParsing import VarParsing
o = VarParsing('analysis')
o.register('inp', '', VarParsing.multiplicity.singleton, VarParsing.varType.string, 'input step2 file')
o.register('out', 'musim.root', VarParsing.multiplicity.singleton, VarParsing.varType.string, 'output')
o.register('nev', -1, VarParsing.multiplicity.singleton, VarParsing.varType.int, 'events')
o.parseArguments()
from Configuration.Eras.Era_Phase2C22I13M9_cff import Phase2C22I13M9
process = cms.Process('MUSIM', Phase2C22I13M9)
process.load('Configuration.Geometry.GeometryExtendedRun4D121Reco_cff')   # as gun17 (l1v17_cfg.py)
process.load('Configuration.StandardSequences.MagneticField_cff')
process.load('Configuration.StandardSequences.FrontierConditions_GlobalTag_cff')
from Configuration.AlCa.GlobalTag import GlobalTag
process.GlobalTag = GlobalTag(process.GlobalTag, 'auto:phase2_realistic_T35', '')
process.load('FWCore.MessageService.MessageLogger_cfi'); process.MessageLogger.cerr.FwkReport.reportEvery = 500
process.maxEvents = cms.untracked.PSet(input=cms.untracked.int32(o.nev))
process.source = cms.Source('PoolSource', fileNames=cms.untracked.vstring('file:' + o.inp))
col = ['TrackerHitsPixelBarrel', 'TrackerHitsPixelEndcap', 'TrackerHitsTOB', 'TrackerHitsTID', 'TrackerHitsTIB', 'TrackerHitsTEC']
process.musim = cms.EDAnalyzer('MuSim', out=cms.string(o.out),
    simHits=cms.VInputTag([cms.InputTag('g4SimHits', c + t) for c in col for t in ('LowTof', 'HighTof')]),
    simTracks=cms.InputTag('g4SimHits'), tps=cms.InputTag('mix', 'MergedTrackTruth'))
process.p = cms.Path(process.musim)
