// kf-next/lowpt: Geant4 truth of the gun muons along the tracker.
// Tree "simhits": one row per PSimHit of a muon TrackingParticle (eventId 0, |pdgId| 13) in every tracker collection
//   (inner pixel + outer tracker): global entry / exit point, global momentum at entry, |p| at entry, energy deposit, tof,
//   the field (Bx, By, Bz) at the mid point, detId / subdet / layer / isLower.  Join to the stub dump on (evt, tpIdx).
// Tree "simtracks": the muon's SimTrack momentum at its vertex.
#include <cmath>
#include <map>
#include <string>
#include <vector>
#include "TFile.h"
#include "TTree.h"
#include "FWCore/Framework/interface/one/EDAnalyzer.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/EventSetup.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "DataFormats/SiStripDetId/interface/StripSubdetector.h"
#include "DataFormats/TrackerCommon/interface/TrackerTopology.h"
#include "Geometry/Records/interface/TrackerDigiGeometryRecord.h"
#include "Geometry/Records/interface/TrackerTopologyRcd.h"
#include "Geometry/TrackerGeometryBuilder/interface/TrackerGeometry.h"
#include "Geometry/CommonTopologies/interface/GeomDet.h"
#include "MagneticField/Engine/interface/MagneticField.h"
#include "MagneticField/Records/interface/IdealMagneticFieldRecord.h"
#include "SimDataFormats/TrackingHit/interface/PSimHit.h"
#include "SimDataFormats/Track/interface/SimTrack.h"
#include "SimDataFormats/Vertex/interface/SimVertex.h"
#include "SimDataFormats/TrackingAnalysis/interface/TrackingParticle.h"

class MuSim : public edm::one::EDAnalyzer<> {
public:
  explicit MuSim(const edm::ParameterSet&);
  void beginJob() override;
  void analyze(const edm::Event&, const edm::EventSetup&) override;
  void endJob() override;

private:
  std::string outName_;
  TFile* file_ = nullptr;
  TTree *th_ = nullptr, *tt_ = nullptr;
  Long64_t evt_, tp_, trk_, det_, sub_, lay_, low_, proc_, pdg_;
  float v_[22];
  std::vector<edm::EDGetTokenT<std::vector<PSimHit> > > hitT_;
  edm::EDGetTokenT<std::vector<SimTrack> > stT_;
  edm::EDGetTokenT<std::vector<SimVertex> > svT_;
  edm::EDGetTokenT<std::vector<TrackingParticle> > tpT_;
  edm::ESGetToken<TrackerGeometry, TrackerDigiGeometryRecord> geoT_;
  edm::ESGetToken<TrackerTopology, TrackerTopologyRcd> topT_;
  edm::ESGetToken<MagneticField, IdealMagneticFieldRecord> bT_;
};

static const char* HN[] = {"ex", "ey", "ez", "xx", "xy", "xz", "px", "py", "pz", "pabs", "eloss", "tof", "bx", "by", "bz"};
static const char* TN[] = {"vx", "vy", "vz", "px", "py", "pz", "b0z"};

MuSim::MuSim(const edm::ParameterSet& c) : outName_(c.getParameter<std::string>("out")) {
  for (const auto& t : c.getParameter<std::vector<edm::InputTag> >("simHits")) hitT_.push_back(consumes<std::vector<PSimHit> >(t));
  stT_ = consumes<std::vector<SimTrack> >(c.getParameter<edm::InputTag>("simTracks"));
  svT_ = consumes<std::vector<SimVertex> >(c.getParameter<edm::InputTag>("simTracks"));
  tpT_ = consumes<std::vector<TrackingParticle> >(c.getParameter<edm::InputTag>("tps"));
  geoT_ = esConsumes<TrackerGeometry, TrackerDigiGeometryRecord>();
  topT_ = esConsumes<TrackerTopology, TrackerTopologyRcd>();
  bT_ = esConsumes<MagneticField, IdealMagneticFieldRecord>();
}

void MuSim::beginJob() {
  file_ = TFile::Open(outName_.c_str(), "RECREATE");
  th_ = new TTree("simhits", "simhits");
  tt_ = new TTree("simtracks", "simtracks");
  for (TTree* t : {th_, tt_}) {
    t->Branch("evt", &evt_, "evt/L");
    t->Branch("tpIdx", &tp_, "tpIdx/L");
    t->Branch("trackId", &trk_, "trackId/L");
    t->Branch("pdg", &pdg_, "pdg/L");
  }
  th_->Branch("detId", &det_, "detId/L");
  th_->Branch("subdet", &sub_, "subdet/L");
  th_->Branch("layer", &lay_, "layer/L");
  th_->Branch("isLower", &low_, "isLower/L");
  th_->Branch("process", &proc_, "process/L");
  for (int k = 0; k < 15; k++) th_->Branch(HN[k], &v_[k], (std::string(HN[k]) + "/F").c_str());
  for (int k = 0; k < 7; k++) tt_->Branch(TN[k], &v_[15 + k], (std::string(TN[k]) + "/F").c_str());
}

void MuSim::analyze(const edm::Event& ev, const edm::EventSetup& es) {
  const auto* geo = &es.getData(geoT_);
  const auto* tt = &es.getData(topT_);
  const auto& B = es.getData(bT_);
  evt_ = ev.id().event();
  auto tpH = ev.getHandle(tpT_);
  // (eventId raw, g4 trackId) -> TrackingParticle index, gun muons only (signal event, bx 0)
  std::map<std::pair<unsigned, unsigned>, int> mu;
  for (unsigned k = 0; k < tpH->size(); k++) {
    const auto& tp = (*tpH)[k];
    if (std::abs(tp.pdgId()) != 13 || tp.eventId().event() != 0 || tp.eventId().bunchCrossing() != 0) continue;
    for (const auto& s : tp.g4Tracks()) mu[{s.eventId().rawId(), (unsigned)s.trackId()}] = k;
  }
  auto stH = ev.getHandle(stT_);
  auto svH = ev.getHandle(svT_);
  for (const auto& s : *stH) {
    auto f = mu.find({s.eventId().rawId(), s.trackId()});
    if (f == mu.end()) continue;
    tp_ = f->second; trk_ = s.trackId(); pdg_ = s.type();
    const auto& m = s.momentum();
    float vx = -999, vy = -999, vz = -999;
    if (!s.noVertex() && svH.isValid() && s.vertIndex() < (int)svH->size()) {
      const auto& p = (*svH)[s.vertIndex()].position();
      vx = p.x(); vy = p.y(); vz = p.z();
    }
    float tv[7] = {vx, vy, vz, (float)m.px(), (float)m.py(), (float)m.pz(), (float)B.inTesla(GlobalPoint(0, 0, 0)).z()};
    for (int k = 0; k < 7; k++) v_[15 + k] = tv[k];
    tt_->Fill();
  }
  for (auto& tok : hitT_) {
    edm::Handle<std::vector<PSimHit> > h;
    ev.getByToken(tok, h);
    if (!h.isValid()) continue;
    for (const auto& sh : *h) {
      auto f = mu.find({sh.eventId().rawId(), sh.trackId()});
      if (f == mu.end()) continue;
      DetId id(sh.detUnitId());
      const GeomDet* du = geo->idToDetUnit(id);
      if (!du) continue;
      GlobalPoint en = du->surface().toGlobal(sh.entryPoint()), ex = du->surface().toGlobal(sh.exitPoint());
      GlobalVector p = du->surface().toGlobal(sh.momentumAtEntry());
      GlobalPoint mid(0.5 * (en.x() + ex.x()), 0.5 * (en.y() + ex.y()), 0.5 * (en.z() + ex.z()));
      GlobalVector b = B.inTesla(mid);
      tp_ = f->second; trk_ = sh.trackId(); pdg_ = sh.particleType();
      det_ = id.rawId(); sub_ = id.subdetId(); lay_ = tt->layer(id);
      low_ = (sub_ == StripSubdetector::TOB || sub_ == StripSubdetector::TID) ? (Long64_t)tt->isLower(id) : -1;
      proc_ = sh.processType();
      float hv[15] = {en.x(), en.y(), en.z(), ex.x(), ex.y(), ex.z(), p.x(), p.y(), p.z(), sh.pabs(), sh.energyLoss(), sh.tof(), b.x(), b.y(), b.z()};
      for (int k = 0; k < 15; k++) v_[k] = hv[k];
      th_->Fill();
    }
  }
}

void MuSim::endJob() {
  file_->cd();
  th_->Write();
  tt_->Write();
  file_->Close();
}

DEFINE_FWK_MODULE(MuSim);
