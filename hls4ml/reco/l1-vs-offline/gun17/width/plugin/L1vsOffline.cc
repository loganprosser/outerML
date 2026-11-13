// Flat-tree dump: TTStubs, offline Phase2 rechits (re-run), TrackingParticles, TTTracks (+truth).
// One row per object; join on (evt, idx) in python.
#include <cmath>
#include <map>
#include <set>
#include <string>
#include <vector>
#include "TFile.h"
#include "TTree.h"
#include "CLHEP/Units/GlobalPhysicalConstants.h"
#include "FWCore/Framework/interface/one/EDAnalyzer.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/EventSetup.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "DataFormats/Common/interface/DetSetVector.h"
#include "DataFormats/Common/interface/Ref.h"
#include "DataFormats/L1TrackTrigger/interface/TTStub.h"
#include "DataFormats/L1TrackTrigger/interface/TTCluster.h"
#include "DataFormats/L1TrackTrigger/interface/TTTrack.h"
#include "DataFormats/Phase2TrackerCluster/interface/Phase2TrackerCluster1D.h"
#include "DataFormats/Phase2TrackerDigi/interface/Phase2TrackerDigi.h"
#include "DataFormats/TrackerRecHit2D/interface/Phase2TrackerRecHit1D.h"
#include "DataFormats/SiStripDetId/interface/StripSubdetector.h"
#include "DataFormats/GeometryCommonDetAlgo/interface/ErrorFrameTransformer.h"
#include "DataFormats/GeometryCommonDetAlgo/interface/GlobalError.h"
#include "Geometry/Records/interface/TrackerDigiGeometryRecord.h"
#include "Geometry/Records/interface/TrackerTopologyRcd.h"
#include "Geometry/TrackerGeometryBuilder/interface/TrackerGeometry.h"
#include "Geometry/CommonTopologies/interface/PixelGeomDetUnit.h"
#include "Geometry/CommonTopologies/interface/PixelTopology.h"
#include "Geometry/CommonTopologies/interface/GeomDet.h"
#include "DataFormats/TrackerCommon/interface/TrackerTopology.h"
#include "MagneticField/Engine/interface/MagneticField.h"
#include "MagneticField/Records/interface/IdealMagneticFieldRecord.h"
#include "SimDataFormats/TrackerDigiSimLink/interface/PixelDigiSimLink.h"
#include "SimDataFormats/TrackingHit/interface/PSimHit.h"
#include "SimDataFormats/TrackingAnalysis/interface/TrackingParticle.h"
#include "SimDataFormats/Associations/interface/TTStubAssociationMap.h"
#include "SimDataFormats/Associations/interface/TTClusterAssociationMap.h"
#include "SimDataFormats/Associations/interface/TTTrackAssociationMap.h"

typedef edm::Ref<edm::DetSetVector<Phase2TrackerDigi>, Phase2TrackerDigi,
                 edm::refhelper::FindForDetSetVector<Phase2TrackerDigi> > Ref_Digi_;
typedef TTStub<Ref_Digi_> Stub;
typedef TTCluster<Ref_Digi_> Clus;
typedef TTTrack<Ref_Digi_> Trk;
typedef edmNew::DetSetVector<Stub> StubColl;
typedef TTStubAssociationMap<Ref_Digi_> StubAssoc;
typedef TTClusterAssociationMap<Ref_Digi_> ClusAssoc;
typedef TTTrackAssociationMap<Ref_Digi_> TrkAssoc;

// minimal flat table: float columns "F", int columns "I"
struct Tab {
  TTree* t;
  std::map<std::string, float> f;
  std::map<std::string, Long64_t> i;
  std::map<std::string, std::vector<int> > v;
  Tab(const char* name) : t(new TTree(name, name)) {}
  void F(const std::string& n) { f[n] = 0; t->Branch(n.c_str(), &f[n], (n + "/F").c_str()); }
  void I(const std::string& n) { i[n] = 0; t->Branch(n.c_str(), &i[n], (n + "/L").c_str()); }
  void V(const std::string& n) { v[n]; t->Branch(n.c_str(), &v[n]); }
  void fill() { t->Fill(); for (auto& p : f) p.second = -999; for (auto& p : i) p.second = -999; for (auto& p : v) p.second.clear(); }
};

class L1vsOffline : public edm::one::EDAnalyzer<> {
public:
  explicit L1vsOffline(const edm::ParameterSet&);
  void beginJob() override;
  void analyze(const edm::Event&, const edm::EventSetup&) override;
  void endJob() override;

private:
  void sensor(Tab& T, const std::string& p, DetId id, const TrackerGeometry* geo, const TrackerTopology* tt);
  void clusterInfo(Tab& T, const std::string& p, const edm::Ref<edmNew::DetSetVector<Clus>, Clus>& c,
                   const TrackerGeometry* geo, const ClusAssoc* a1, const ClusAssoc* a2);

  std::string outName_;
  TFile* file_ = nullptr;
  Tab *stubs_ = nullptr, *hits_ = nullptr, *tps_ = nullptr, *trks_ = nullptr;

  edm::EDGetTokenT<StubColl> stubAccT_, stubRejT_;
  edm::EDGetTokenT<StubAssoc> stubAAccT_, stubARejT_;
  edm::EDGetTokenT<ClusAssoc> clAAccT_, clARejT_;
  edm::EDGetTokenT<std::vector<Trk> > trkT_[2];
  edm::EDGetTokenT<TrkAssoc> trkAT_[2];
  edm::EDGetTokenT<std::vector<TrackingParticle> > tpT_;
  edm::EDGetTokenT<edm::DetSetVector<PixelDigiSimLink> > linkT_;
  std::vector<edm::EDGetTokenT<std::vector<PSimHit> > > shT_;
  Tab* musim_ = nullptr;
  edm::EDGetTokenT<edmNew::DetSetVector<Phase2TrackerRecHit1D> > hitT_;
  edm::ESGetToken<TrackerGeometry, TrackerDigiGeometryRecord> geoT_;
  edm::ESGetToken<TrackerTopology, TrackerTopologyRcd> topT_;
  edm::ESGetToken<MagneticField, IdealMagneticFieldRecord> bT_;
  double tpMinPt_;
};

L1vsOffline::L1vsOffline(const edm::ParameterSet& c)
    : outName_(c.getParameter<std::string>("out")), tpMinPt_(c.getParameter<double>("tpMinPt")) {
  stubAccT_ = consumes<StubColl>(c.getParameter<edm::InputTag>("stubAcc"));
  stubRejT_ = consumes<StubColl>(c.getParameter<edm::InputTag>("stubRej"));
  stubAAccT_ = consumes<StubAssoc>(c.getParameter<edm::InputTag>("stubAssocAcc"));
  stubARejT_ = consumes<StubAssoc>(c.getParameter<edm::InputTag>("stubAssocRej"));
  clAAccT_ = consumes<ClusAssoc>(c.getParameter<edm::InputTag>("clusAssocAcc"));
  clARejT_ = consumes<ClusAssoc>(c.getParameter<edm::InputTag>("clusAssocRej"));
  auto tt = c.getParameter<std::vector<edm::InputTag> >("tracks");
  auto ta = c.getParameter<std::vector<edm::InputTag> >("trackAssocs");
  for (int k = 0; k < 2; k++) {
    trkT_[k] = consumes<std::vector<Trk> >(tt[k]);
    trkAT_[k] = consumes<TrkAssoc>(ta[k]);
  }
  tpT_ = consumes<std::vector<TrackingParticle> >(c.getParameter<edm::InputTag>("tps"));
  linkT_ = consumes<edm::DetSetVector<PixelDigiSimLink> >(c.getParameter<edm::InputTag>("simLinks"));
  hitT_ = consumes<edmNew::DetSetVector<Phase2TrackerRecHit1D> >(c.getParameter<edm::InputTag>("rechits"));
  for (auto n : {"TrackerHitsPixelBarrelLowTof", "TrackerHitsPixelBarrelHighTof", "TrackerHitsPixelEndcapLowTof", "TrackerHitsPixelEndcapHighTof"})
    shT_.push_back(consumes<std::vector<PSimHit> >(edm::InputTag("g4SimHits", n)));
  geoT_ = esConsumes<TrackerGeometry, TrackerDigiGeometryRecord>();
  topT_ = esConsumes<TrackerTopology, TrackerTopologyRcd>();
  bT_ = esConsumes<MagneticField, IdealMagneticFieldRecord>();
}

void L1vsOffline::beginJob() {
  file_ = TFile::Open(outName_.c_str(), "RECREATE");
  file_->cd();
  const char* pre[2] = {"in_", "out_"};
  stubs_ = new Tab("stubs");
  for (auto n : {"evt", "stubKey", "accepted", "genuine", "tpIdx", "usedPrompt", "usedExt", "isBarrel", "layer", "ring", "isPS", "tilted"})
    stubs_->I(n);
  for (auto n : {"rawBend", "bendOffset", "bendFE", "bendBE", "innerClusPos"})
    stubs_->F(n);
  for (auto p : pre) {
    std::string s(p);
    for (auto n : {"detId", "isBarrel", "layer", "ring", "isPS", "width", "nhits", "minRow", "col", "genuine", "tpIdx"})
      stubs_->I(s + n);
    for (auto n : {"gx", "gy", "gz", "lx", "ly", "pitchx", "pitchy", "mpRow", "mpCol"})
      stubs_->F(s + n);
  }
  hits_ = new Tab("rechits");
  for (auto n : {"evt", "detId", "isBarrel", "isLower", "tilted", "layer", "ring", "isPS", "size", "firstStrip", "col", "tpIdx", "nTrk", "nDigiLinked", "ncols", "nrows"})
    hits_->I(n);
  for (auto n : {"gx", "gy", "gz", "lx", "ly", "exx", "eyy", "exy", "gxx", "gxy", "gyy", "gyz", "gzz", "gzx", "pitchx", "pitchy", "tpFrac", "lx0", "thick"})
    hits_->F(n);
  musim_ = new Tab("musim");
  for (auto n : {"evt", "detId", "trk", "ptype", "proc", "tpIdx", "isBarrel", "tofBin"}) musim_->I(n);
  for (auto n : {"ex", "ey", "ez", "xx", "xy", "xz", "dx", "dy", "dz", "p", "eloss"}) musim_->F(n);
  tps_ = new Tab("tps");
  for (auto n : {"evt", "idx", "pdgId", "charge", "event", "bx", "nG4"})
    tps_->I(n);
  for (auto n : {"pt", "eta", "phi", "vx", "vy", "vz", "dxy_line", "dz_line", "d0_helix", "z0_helix", "d0_prod", "z0_prod"})
    tps_->F(n);
  trks_ = new Tab("tracks");
  for (auto n : {"evt", "coll", "idx", "nstub", "genuine", "looselyGenuine", "combinatoric", "tpIdx", "hitPattern", "phiSector", "etaSector"})
    trks_->I(n);
  for (auto n : {"pt", "eta", "phi", "z0", "d0", "d0_poca", "tanL", "rInv", "chi2", "chi2red", "mva1", "mva2", "mva3", "pocax", "pocay", "pocaz", "chi2xy", "chi2z", "chi2xyred", "chi2zred", "chi2bendred"})
    trks_->F(n);
  trks_->V("stubKeys");
  for (Tab* t : {stubs_, hits_, tps_, trks_, musim_}) {
    for (auto& p : t->f) p.second = -999;
    for (auto& p : t->i) p.second = -999;
  }
}

void L1vsOffline::sensor(Tab& T, const std::string& p, DetId id, const TrackerGeometry* geo, const TrackerTopology* tt) {
  T.i[p + "detId"] = id.rawId();
  bool barrel = id.subdetId() == StripSubdetector::TOB;
  T.i[p + "isBarrel"] = barrel;
  T.i[p + "layer"] = tt->layer(id);
  T.i[p + "ring"] = barrel ? tt->tobModule(id) : tt->tidRing(id);
  const auto* du = dynamic_cast<const PixelGeomDetUnit*>(geo->idToDetUnit(id));
  if (du) {
    const PixelTopology& tp = du->specificTopology();
    T.i[p + "isPS"] = tp.nrows() == 960;
    T.f[p + "pitchx"] = tp.pitch().first;
    T.f[p + "pitchy"] = tp.pitch().second;
  }
}

void L1vsOffline::clusterInfo(Tab& T, const std::string& p, const edm::Ref<edmNew::DetSetVector<Clus>, Clus>& c,
                              const TrackerGeometry* geo, const ClusAssoc* a1, const ClusAssoc* a2) {
  const auto* du = dynamic_cast<const PixelGeomDetUnit*>(geo->idToDetUnit(c->getDetId()));
  const PixelTopology& tp = du->specificTopology();
  MeasurementPoint mp = c->findAverageLocalCoordinatesCentered();
  LocalPoint lp = tp.localPosition(mp);
  GlobalPoint gp = du->surface().toGlobal(lp);
  T.f[p + "gx"] = gp.x(); T.f[p + "gy"] = gp.y(); T.f[p + "gz"] = gp.z();
  T.f[p + "lx"] = lp.x(); T.f[p + "ly"] = lp.y();
  T.f[p + "mpRow"] = mp.x(); T.f[p + "mpCol"] = mp.y();
  T.i[p + "width"] = c->findWidth();
  T.i[p + "nhits"] = c->getHits().size();
  auto rows = c->getRows(); auto cols = c->getCols();
  int mr = 1 << 30; for (int r : rows) mr = std::min(mr, r);
  T.i[p + "minRow"] = mr;
  T.i[p + "col"] = cols.empty() ? -1 : cols[0];
  edm::Ptr<TrackingParticle> tpp;
  bool g = false;
  for (const ClusAssoc* a : {a1, a2}) {
    if (a && tpp.isNull()) { tpp = a->findTrackingParticlePtr(c); g = a->isGenuine(c); }
  }
  T.i[p + "genuine"] = g;
  T.i[p + "tpIdx"] = tpp.isNull() ? -1 : (Long64_t)tpp.key();
}

void L1vsOffline::analyze(const edm::Event& ev, const edm::EventSetup& es) {
  const auto* geo = &es.getData(geoT_);
  const auto* tt = &es.getData(topT_);
  double bz = es.getData(bT_).inTesla(GlobalPoint(0, 0, 0)).z();
  Long64_t evt = ev.id().event();

  auto tpH = ev.getHandle(tpT_);
  auto linkH = ev.getHandle(linkT_);
  auto hitH = ev.getHandle(hitT_);
  auto stAcc = ev.getHandle(stubAccT_), stRej = ev.getHandle(stubRejT_);
  auto saA = ev.getHandle(stubAAccT_), saR = ev.getHandle(stubARejT_);
  auto caA = ev.getHandle(clAAccT_), caR = ev.getHandle(clARejT_);

  // TrackingParticles + (eventId,trackId)->idx map
  std::map<std::pair<unsigned, unsigned>, int> g4map;
  for (unsigned k = 0; k < tpH->size(); k++)
    for (const auto& s : (*tpH)[k].g4Tracks())
      g4map[{s.eventId().rawId(), (unsigned)s.trackId()}] = k;
  for (unsigned k = 0; k < tpH->size(); k++) {
    const auto& tp = (*tpH)[k];
    if (tp.pt() < tpMinPt_ || tp.charge() == 0) continue;
    Tab& T = *tps_;
    T.i["evt"] = evt; T.i["idx"] = k; T.i["pdgId"] = tp.pdgId(); T.i["charge"] = tp.charge();
    T.i["event"] = tp.eventId().event(); T.i["bx"] = tp.eventId().bunchCrossing(); T.i["nG4"] = tp.g4Tracks().size();
    T.f["pt"] = tp.pt(); T.f["eta"] = tp.eta(); T.f["phi"] = tp.phi();
    T.f["vx"] = tp.vx(); T.f["vy"] = tp.vy(); T.f["vz"] = tp.vz();
    T.f["dxy_line"] = tp.dxy(); T.f["dz_line"] = tp.dz();
    // helix propagated to the PCA to the beam line (0,0): same formulas as L1TrackNtupleMaker
    double q = tp.charge(), pt = tp.pt(), phi = tp.phi(), vx = tp.vx(), vy = tp.vy(), vz = tp.vz();
    double t = 1.0 / std::tan(2.0 * std::atan(std::exp(-tp.eta())));
    double r2inv = q * (CLHEP::c_light / 1.0E5) * bz / pt / 2.0;
    double x0p = -vx - sin(phi) / (2. * r2inv), y0p = -vy + cos(phi) / (2. * r2inv);
    double rp = std::sqrt(x0p * x0p + y0p * y0p);
    double delphi = phi - std::atan2(-r2inv * x0p, r2inv * y0p);
    while (delphi < -M_PI) delphi += 2 * M_PI;
    while (delphi > M_PI) delphi -= 2 * M_PI;
    T.f["d0_helix"] = q * rp - 1. / (2. * r2inv);
    T.f["z0_helix"] = vz + t * delphi / (2. * r2inv);
    T.f["d0_prod"] = vx * sin(phi) - vy * cos(phi);
    T.f["z0_prod"] = vz;
    T.fill();
  }

  // stubs
  std::set<unsigned> usedP, usedE;
  for (int k = 0; k < 2; k++) {
    auto h = ev.getHandle(trkT_[k]);
    auto ah = ev.getHandle(trkAT_[k]);
    for (unsigned j = 0; j < h->size(); j++) {
      const Trk& tr = (*h)[j];
      for (auto& r : tr.getStubRefs()) (k == 0 ? usedP : usedE).insert(r.key());
      edm::Ptr<Trk> ptr(h, j);
      Tab& T = *trks_;
      T.i["evt"] = evt; T.i["coll"] = k; T.i["idx"] = j; T.i["nstub"] = tr.getStubRefs().size();
      T.i["genuine"] = ah->isGenuine(ptr); T.i["looselyGenuine"] = ah->isLooselyGenuine(ptr);
      T.i["combinatoric"] = ah->isCombinatoric(ptr);
      auto tp = ah->findTrackingParticlePtr(ptr);
      T.i["tpIdx"] = tp.isNull() ? -1 : (Long64_t)tp.key();
      T.i["hitPattern"] = tr.hitPattern(); T.i["phiSector"] = tr.phiSector(); T.i["etaSector"] = tr.etaSector();
      T.f["pt"] = tr.momentum().perp(); T.f["eta"] = tr.eta(); T.f["phi"] = tr.phi();
      T.f["z0"] = tr.z0(); T.f["d0"] = tr.d0(); T.f["tanL"] = tr.tanL(); T.f["rInv"] = tr.rInv();
      T.f["d0_poca"] = tr.POCA().x() * sin(tr.phi()) - tr.POCA().y() * cos(tr.phi());
      T.f["pocax"] = tr.POCA().x(); T.f["pocay"] = tr.POCA().y(); T.f["pocaz"] = tr.POCA().z();
      T.f["chi2"] = tr.chi2(); T.f["chi2red"] = tr.chi2Red();
      T.f["chi2xy"] = tr.chi2XY(); T.f["chi2z"] = tr.chi2Z(); T.f["chi2xyred"] = tr.chi2XYRed(); T.f["chi2zred"] = tr.chi2ZRed(); T.f["chi2bendred"] = tr.chi2BendRed();
      for (auto& r : tr.getStubRefs()) T.v["stubKeys"].push_back(r.key());
      T.f["mva1"] = tr.trkMVA1(); T.f["mva2"] = tr.trkMVA2(); T.f["mva3"] = tr.trkMVA3();
      T.fill();
    }
  }
  const std::string pre[2] = {"in_", "out_"};
  for (int acc = 1; acc >= 0; acc--) {
    const auto& sc = acc ? stAcc : stRej;
    const StubAssoc* sa = (acc ? saA : saR).product();
    for (auto ds = sc->begin(); ds != sc->end(); ++ds) {
      for (auto it = ds->begin(); it != ds->end(); ++it) {
        auto ref = edmNew::makeRefTo(sc, it);
        Tab& T = *stubs_;
        T.i["evt"] = evt; T.i["stubKey"] = ref.key(); T.i["accepted"] = acc;
        T.i["genuine"] = sa->isGenuine(ref);
        auto tp = sa->findTrackingParticlePtr(ref);
        T.i["tpIdx"] = tp.isNull() ? -1 : (Long64_t)tp.key();
        T.i["usedPrompt"] = usedP.count(ref.key()) && acc; T.i["usedExt"] = usedE.count(ref.key()) && acc;
        T.f["rawBend"] = it->rawBend(); T.f["bendOffset"] = it->bendOffset();
        T.f["bendFE"] = it->bendFE(); T.f["bendBE"] = it->bendBE();
        T.f["innerClusPos"] = it->innerClusterPosition();
        for (int m = 0; m < 2; m++) {
          auto cr = it->clusterRef(m);
          sensor(T, pre[m], cr->getDetId(), geo, tt);
          clusterInfo(T, pre[m], cr, geo, caA.product(), caR.product());
        }
        T.i["isBarrel"] = T.i["in_isBarrel"]; T.i["layer"] = T.i["in_layer"]; T.i["ring"] = T.i["in_ring"];
        T.i["isPS"] = T.i["in_isPS"];
        T.i["tilted"] = T.i["isBarrel"] && tt->tobSide(it->clusterRef(0)->getDetId()) != 3;
        T.fill();
      }
    }
  }

  // signal-muon simhits on OT sensors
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
  // offline rechits (re-run clusterizer + Phase2StripCPE)
  for (auto ds = hitH->begin(); ds != hitH->end(); ++ds) {
    DetId id(ds->detId());
    if (id.subdetId() != StripSubdetector::TOB && id.subdetId() != StripSubdetector::TID) continue;
    const auto* du = dynamic_cast<const PixelGeomDetUnit*>(geo->idToDetUnit(id));
    const edm::DetSet<PixelDigiSimLink>* links = nullptr;
    if (linkH.isValid()) { auto f = linkH->find(id.rawId()); if (f != linkH->end()) links = &*f; }
    for (auto hit = ds->begin(); hit != ds->end(); ++hit) {
      Tab& T = *hits_;
      T.i["evt"] = evt; T.i["detId"] = id.rawId();
      T.i["isBarrel"] = id.subdetId() == StripSubdetector::TOB;
      T.i["isLower"] = tt->isLower(id);
      T.i["layer"] = tt->layer(id);
      T.i["ring"] = T.i["isBarrel"] ? tt->tobModule(id) : tt->tidRing(id);
      const PixelTopology& tp = du->specificTopology();
      T.i["isPS"] = tp.nrows() == 960;
      T.f["pitchx"] = tp.pitch().first; T.f["pitchy"] = tp.pitch().second;
      LocalPoint lp = hit->localPosition();
      GlobalPoint gp = du->surface().toGlobal(lp);
      T.f["gx"] = gp.x(); T.f["gy"] = gp.y(); T.f["gz"] = gp.z();
      T.f["lx"] = lp.x(); T.f["ly"] = lp.y();
      LocalError le = hit->localPositionError();
      GlobalError ge = ErrorFrameTransformer::transform(le, du->surface());
      T.f["gxx"] = ge.cxx(); T.f["gxy"] = ge.cyx(); T.f["gyy"] = ge.cyy(); T.f["gyz"] = ge.czy(); T.f["gzz"] = ge.czz(); T.f["gzx"] = ge.czx();
      T.i["tilted"] = T.i["isBarrel"] && tt->tobSide(id) != 3;
      T.f["exx"] = le.xx(); T.f["eyy"] = le.yy(); T.f["exy"] = le.xy();
      auto cl = hit->cluster();
      T.i["size"] = cl->size(); T.i["firstStrip"] = cl->firstStrip(); T.i["col"] = cl->column();
      // truth: weighted vote of digi sim links over the cluster digis
      std::map<std::pair<unsigned, unsigned>, double> vote;
      int nlinked = 0;
      if (links) {
        for (unsigned r = cl->firstStrip(); r < cl->firstStrip() + cl->size(); r++) {
          unsigned ch = Phase2TrackerDigi(r, cl->column()).channel();
          bool any = false;
          for (const auto& l : *links)
            if (l.channel() == ch) { vote[{l.eventId().rawId(), l.SimTrackId()}] += l.fraction(); any = true; }
          nlinked += any;
        }
      }
      T.i["nDigiLinked"] = nlinked; T.i["nTrk"] = vote.size();
      int best = -1; double bv = 0, tot = 0;
      for (auto& v : vote) {
        tot += v.second;
        auto g = g4map.find(v.first);
        if (g != g4map.end() && v.second > bv) { bv = v.second; best = g->second; }
      }
      T.i["tpIdx"] = best; T.f["tpFrac"] = tot > 0 ? bv / tot : 0;
      T.i["ncols"] = tp.ncolumns(); T.i["nrows"] = tp.nrows();
      T.f["lx0"] = tp.localX(cl->center());
      T.f["thick"] = du->surface().bounds().thickness();
      T.fill();
    }
  }
}

void L1vsOffline::endJob() {
  file_->cd();
  for (Tab* t : {stubs_, hits_, tps_, trks_, musim_}) t->t->Write();
  file_->Close();
}

DEFINE_FWK_MODULE(L1vsOffline);
