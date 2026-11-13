gun17: official L1 track resolution, CMSSW_17_0_0 (el9_amd64_gcc13), geometry ExtendedRun4D121, era Phase2C22I13M9,
no pileup. Template: runTheMatrix workflow 34400.0 (FourMuPt_1_200, Run4D121; dump via runTheMatrix.py -w upgrade -l 34400.0 --dryRun).
Step1 GT auto:phase2_realistic_T35_13TeV, beamspot DBrealisticHLLHC (VtxSmearedRealisticHLLHC); step2/ntuple GT auto:phase2_realistic_T35
(both resolve to 170X_mcRun4_realistic_v1 in 17_0_0). Dir: /nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/l1-vs-offline/gun17/
Commands (all inside: /cvmfs/cms.cern.ch/common/cmssw-el9 -B /nfs -- bash run.sh <cmd>, run.sh sources env.sh = scram p CMSSW_17_0_0 + cmsenv):
 1. bash gen.sh A 2 30 2000 ; bash gen.sh B 30 200 2000
      gen.sh -> mkcfg.sh (cmsDriver step1 GEN,SIM with FlatRandomPtGunProducer PartID=5x(-13), AddAntiParticle=True => 5 mu+mu- pairs/event,
      |eta|<2.4, flat pT; step2 -s DIGI:pdigi_valid,L1TrackTrigger, --nThreads 8) then cmsRun {A,B}_step{1,2}_cfg.py
      (L1TrackTrigger sequence in the phase2_trigger era = TTClusters/TTStubs + associators + DTC + prompt hybrid TTTracks + extended hybrid TTTracks + associators)
 2. bash ntuples.sh   (cmsRun ntuple_cfg.py sample=X algo=HYBRID|HYBRID_DISPLACED loose=0|1 ; official L1TrackNtupleMaker plugin, MyProcess=13; then python3 analyze.py -> results.json)
Not run: L1, L1P2GT, DIGI2RAW, HLT (not needed for TTTracks). Tracking is not re-run in the ntuple step (reads stored step2 tracks).
Collections: l1tTTTracksFromTrackletEmulation:Level1TTTracks (4-par prompt, TTTrackAssociatorFromPixelDigis);
             l1tTTTracksFromExtendedTrackletEmulation:Level1TTTracks (5-par displaced, TTTrackAssociatorFromPixelDigisExtended).
Truth: TrackingParticle mix:MergedTrackTruth, eventId==0, |pdgId|==13; tp pt/eta/phi at production vertex; tp_z0,tp_d0 = extrapolated helix PCA to (0,0) (ntuple maker lines ~1417-1435).
Track: momentum().perp()/eta()/phi(), z0(), d0 = POCA x*sin(phi)-y*cos(phi) (5-par only).
Resolution: sigma=(P84.13-P15.87)/2 of (L1-truth); primary = per-TP best-chi2/dof matched (loosely genuine) track (matchtrk_* vs tp_*);
 secondary "all_primary_matched_tracks" = every trk_fake==1 track vs trk_matchtp_*.
Efficiency = TPs with >=1 loosely-genuine matched L1 track / TPs; TPs pass pT>1.9, |eta|<2.5, |z0|<30cm, >=4 stubs in >=4 layers (std) or >=1 cluster (looseTP).
