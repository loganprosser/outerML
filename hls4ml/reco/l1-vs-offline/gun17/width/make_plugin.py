# Builds width/plugin/L1vsOffline.cc from ../dump/L1V/Ntuple/plugins/L1vsOffline.cc:
#  - rechits table gets ncols, nrows, lx0 (cluster centre, no Lorentz correction), thick
#  - new table 'musim': every signal-muon PSimHit on an Outer Tracker sensor (local entry/exit, direction, p), to be matched geometrically to rechits in python
# (the PixelDigiSimLink CFposition index is NOT usable to find the PSimHit: Phase2TrackerDigitizerAlgorithm::accumulateSimHits counts only the
#  det-matched copies, so the index is wrong; trackId links also include delta-ray hits that carry the muon trackId, hence the geometric match)
import sys
src = open(sys.argv[1]).read(); out = sys.argv[2]
def rep(a, b, cnt=1):
    global src
    assert src.count(a) == cnt, (a, src.count(a)); src = src.replace(a, b)
rep('#include "SimDataFormats/TrackerDigiSimLink/interface/PixelDigiSimLink.h"',
    '#include "SimDataFormats/TrackerDigiSimLink/interface/PixelDigiSimLink.h"\n#include "SimDataFormats/TrackingHit/interface/PSimHit.h"')
rep('  edm::EDGetTokenT<edm::DetSetVector<PixelDigiSimLink> > linkT_;',
    '  edm::EDGetTokenT<edm::DetSetVector<PixelDigiSimLink> > linkT_;\n  std::vector<edm::EDGetTokenT<std::vector<PSimHit> > > shT_;\n  Tab* musim_ = nullptr;')
rep('  geoT_ = esConsumes<TrackerGeometry, TrackerDigiGeometryRecord>();',
    '''  for (auto n : {"TrackerHitsPixelBarrelLowTof", "TrackerHitsPixelBarrelHighTof", "TrackerHitsPixelEndcapLowTof", "TrackerHitsPixelEndcapHighTof"})
    shT_.push_back(consumes<std::vector<PSimHit> >(edm::InputTag("g4SimHits", n)));
  geoT_ = esConsumes<TrackerGeometry, TrackerDigiGeometryRecord>();''')
rep('"tpIdx", "nTrk", "nDigiLinked"})', '"tpIdx", "nTrk", "nDigiLinked", "ncols", "nrows"})')
rep('"pitchx", "pitchy", "tpFrac"})', '"pitchx", "pitchy", "tpFrac", "lx0", "thick"})')
rep('  tps_ = new Tab("tps");',
    '''  musim_ = new Tab("musim");
  for (auto n : {"evt", "detId", "trk", "ptype", "proc", "tpIdx", "isBarrel", "tofBin"}) musim_->I(n);
  for (auto n : {"ex", "ey", "ez", "xx", "xy", "xz", "dx", "dy", "dz", "p", "eloss"}) musim_->F(n);
  tps_ = new Tab("tps");''')
rep('  for (Tab* t : {stubs_, hits_, tps_, trks_}) {\n    for (auto& p : t->f) p.second = -999;',
    '  for (Tab* t : {stubs_, hits_, tps_, trks_, musim_}) {\n    for (auto& p : t->f) p.second = -999;')
rep('  for (Tab* t : {stubs_, hits_, tps_, trks_}) t->t->Write();', '  for (Tab* t : {stubs_, hits_, tps_, trks_, musim_}) t->t->Write();')
rep('  // offline rechits (re-run clusterizer + Phase2StripCPE)',
    '''  // signal-muon simhits on OT sensors
  for (int k = 0; k < 4; k++) {
    auto h = ev.getHandle(shT_[k]);
    if (!h.isValid()) continue;
    for (const auto& s : *h) {
      if (std::abs(s.particleType()) != 13) continue;
      DetId sid(s.detUnitId());
      if (sid.subdetId() != StripSubdetector::TOB && sid.subdetId() != StripSubdetector::TID) continue;
      auto g = g4map.find({s.eventId().rawId(), (unsigned)s.trackId()});
      if (g == g4map.end()) continue;
      Tab& T = *musim_;
      T.i["evt"] = evt; T.i["detId"] = s.detUnitId(); T.i["trk"] = s.trackId(); T.i["ptype"] = s.particleType(); T.i["proc"] = s.processType();
      T.i["tpIdx"] = g->second; T.i["isBarrel"] = sid.subdetId() == StripSubdetector::TOB; T.i["tofBin"] = k % 2;
      LocalPoint e = s.entryPoint(), x = s.exitPoint(); LocalVector d = s.localDirection();
      T.f["ex"] = e.x(); T.f["ey"] = e.y(); T.f["ez"] = e.z(); T.f["xx"] = x.x(); T.f["xy"] = x.y(); T.f["xz"] = x.z();
      T.f["dx"] = d.x(); T.f["dy"] = d.y(); T.f["dz"] = d.z(); T.f["p"] = s.pabs(); T.f["eloss"] = s.energyLoss();
      T.fill();
    }
  }
  // offline rechits (re-run clusterizer + Phase2StripCPE)''')
rep('      T.i["tpIdx"] = best; T.f["tpFrac"] = tot > 0 ? bv / tot : 0;',
    '''      T.i["tpIdx"] = best; T.f["tpFrac"] = tot > 0 ? bv / tot : 0;
      T.i["ncols"] = tp.ncolumns(); T.i["nrows"] = tp.nrows();
      T.f["lx0"] = tp.localX(cl->center());
      T.f["thick"] = du->surface().bounds().thickness();''')
open(out, 'w').write(src)
