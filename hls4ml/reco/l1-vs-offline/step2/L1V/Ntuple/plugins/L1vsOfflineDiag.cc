// Diagnostic: for every TP-matched module pair (TP pT>2, BX 0, both sensors have an offline rechit whose dominant
// digi-sim-link TP is that TP) record what the official stub chain did with the TT clusters of those hits.
#include <cmath>
#include <map>
#include <tuple>
#include <vector>
#include "TFile.h"
#include "TTree.h"
#include "FWCore/Framework/interface/one/EDAnalyzer.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/EventSetup.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "DataFormats/Common/interface/DetSetVector.h"
#include "DataFormats/L1TrackTrigger/interface/TTStub.h"
#include "DataFormats/L1TrackTrigger/interface/TTCluster.h"
#include "DataFormats/Phase2TrackerCluster/interface/Phase2TrackerCluster1D.h"
#include "DataFormats/Phase2TrackerDigi/interface/Phase2TrackerDigi.h"
#include "DataFormats/TrackerRecHit2D/interface/Phase2TrackerRecHit1D.h"
#include "DataFormats/SiStripDetId/interface/StripSubdetector.h"
#include "Geometry/Records/interface/TrackerDigiGeometryRecord.h"
#include "Geometry/Records/interface/TrackerTopologyRcd.h"
#include "Geometry/TrackerGeometryBuilder/interface/TrackerGeometry.h"
#include "Geometry/CommonTopologies/interface/PixelGeomDetUnit.h"
#include "Geometry/CommonTopologies/interface/PixelTopology.h"
#include "DataFormats/TrackerCommon/interface/TrackerTopology.h"
#include "SimDataFormats/TrackerDigiSimLink/interface/PixelDigiSimLink.h"
#include "SimDataFormats/TrackingAnalysis/interface/TrackingParticle.h"
#include "SimTracker/TrackTriggerAssociation/interface/TTStubAssociationMap.h"
#include "SimTracker/TrackTriggerAssociation/interface/TTClusterAssociationMap.h"
#include "L1Trigger/TrackTrigger/interface/TTStubAlgorithm.h"
#include "L1Trigger/TrackTrigger/interface/TTStubAlgorithmRecord.h"

namespace {
typedef edm::Ref<edm::DetSetVector<Phase2TrackerDigi>, Phase2TrackerDigi,
                 edm::refhelper::FindForDetSetVector<Phase2TrackerDigi> > RefD;
typedef TTStub<RefD> Stub;
typedef TTCluster<RefD> Clus;
typedef edmNew::DetSetVector<Clus> ClusColl;
typedef edmNew::DetSetVector<Stub> StubColl;
typedef edm::Ref<ClusColl, Clus> ClusRef;
typedef TTStubAssociationMap<RefD> StubAssoc;
typedef TTClusterAssociationMap<RefD> ClusAssoc;

struct DTab {
  TTree* t = nullptr;
  std::map<std::string, float> f;
  std::map<std::string, Long64_t> i;
  void F(const std::string& n) { f[n] = -999; t->Branch(n.c_str(), &f[n], (n + "/F").c_str()); }
  void I(const std::string& n) { i[n] = -999; t->Branch(n.c_str(), &i[n], (n + "/L").c_str()); }
  void fill() { t->Fill(); for (auto& p : f) p.second = -999; for (auto& p : i) p.second = -999; }
};
struct HitI { unsigned det; int first, size, col; float frac; };
}  // namespace

class L1vsOfflineDiag : public edm::one::EDAnalyzer<> {
public:
  explicit L1vsOfflineDiag(const edm::ParameterSet& c);
  void beginJob() override;
  void analyze(const edm::Event&, const edm::EventSetup&) override;
  void endJob() override { file_->cd(); T_.t->Write(); file_->Close(); }

private:
  std::string out_;
  TFile* file_ = nullptr;
  DTab T_;
  edm::EDGetTokenT<std::vector<TrackingParticle> > tpT_;
  edm::EDGetTokenT<edm::DetSetVector<PixelDigiSimLink> > linkT_;
  edm::EDGetTokenT<edmNew::DetSetVector<Phase2TrackerRecHit1D> > hitT_;
  edm::EDGetTokenT<ClusColl> clT_;
  edm::EDGetTokenT<ClusAssoc> clAT_;
  edm::EDGetTokenT<StubColl> stT_;
  edm::EDGetTokenT<StubAssoc> stAT_;
  edm::ESGetToken<TrackerGeometry, TrackerDigiGeometryRecord> geoT_;
  edm::ESGetToken<TrackerTopology, TrackerTopologyRcd> topT_;
  edm::ESGetToken<TTStubAlgorithm<RefD>, TTStubAlgorithmRecord> algT_;
};

L1vsOfflineDiag::L1vsOfflineDiag(const edm::ParameterSet& c) : out_(c.getParameter<std::string>("out")) {
  tpT_ = consumes<std::vector<TrackingParticle> >(c.getParameter<edm::InputTag>("tps"));
  linkT_ = consumes<edm::DetSetVector<PixelDigiSimLink> >(c.getParameter<edm::InputTag>("simLinks"));
  hitT_ = consumes<edmNew::DetSetVector<Phase2TrackerRecHit1D> >(c.getParameter<edm::InputTag>("rechits"));
  clT_ = consumes<ClusColl>(c.getParameter<edm::InputTag>("clusInclusive"));
  clAT_ = consumes<ClusAssoc>(c.getParameter<edm::InputTag>("clusAssocInclusive"));
  stT_ = consumes<StubColl>(c.getParameter<edm::InputTag>("stubAcc"));
  stAT_ = consumes<StubAssoc>(c.getParameter<edm::InputTag>("stubAssocAcc"));
  geoT_ = esConsumes<TrackerGeometry, TrackerDigiGeometryRecord>();
  topT_ = esConsumes<TrackerTopology, TrackerTopologyRcd>();
  algT_ = esConsumes<TTStubAlgorithm<RefD>, TTStubAlgorithmRecord>();
}

void L1vsOfflineDiag::beginJob() {
  file_ = TFile::Open(out_.c_str(), "RECREATE");
  file_->cd();
  T_.t = new TTree("cand", "cand");
  for (auto n : {"evt", "tpIdx", "module", "isBarrel", "layer", "ring", "isPS", "tpPdg", "tpEvent", "tpBx",
                 "in_first", "in_size", "in_col", "out_first", "out_size", "out_col", "noTT_in", "noTT_out",
                 "cl_in_gen", "cl_out_gen", "cl_in_tp", "cl_out_tp", "algConfirm", "segOK", "dmo_half",
                 "nStubsModule", "exactStub", "exGenuine", "exUnknown", "exComb", "exTp",
                 "nShare", "shGenSameTP", "shGenOtherTP", "shUnknown", "shNonGen", "nCombo"})
    T_.I(n);
  for (auto n : {"tpPt", "tpEta", "tpVx", "tpVy", "tpVz", "in_frac", "out_frac"}) T_.F(n);
}

void L1vsOfflineDiag::analyze(const edm::Event& ev, const edm::EventSetup& es) {
  const auto* geo = &es.getData(geoT_);
  const auto* tt = &es.getData(topT_);
  const auto& alg = es.getData(algT_);
  auto tpH = ev.getHandle(tpT_);
  auto linkH = ev.getHandle(linkT_);
  auto hitH = ev.getHandle(hitT_);
  auto clH = ev.getHandle(clT_);
  auto clA = ev.getHandle(clAT_);
  auto stH = ev.getHandle(stT_);
  auto stA = ev.getHandle(stAT_);
  Long64_t evt = ev.id().event();

  std::map<std::pair<unsigned, unsigned>, int> g4map;
  for (unsigned k = 0; k < tpH->size(); k++)
    for (const auto& s : (*tpH)[k].g4Tracks()) g4map[{s.eventId().rawId(), (unsigned)s.trackId()}] = k;

  // (module, tp) -> lower hits, upper hits
  std::map<std::pair<unsigned, int>, std::pair<std::vector<HitI>, std::vector<HitI> > > pairs;
  for (auto ds = hitH->begin(); ds != hitH->end(); ++ds) {
    DetId id(ds->detId());
    if (id.subdetId() != StripSubdetector::TOB && id.subdetId() != StripSubdetector::TID) continue;
    const edm::DetSet<PixelDigiSimLink>* links = nullptr;
    if (linkH.isValid()) { auto f = linkH->find(id.rawId()); if (f != linkH->end()) links = &*f; }
    if (!links) continue;
    for (auto hit = ds->begin(); hit != ds->end(); ++hit) {
      auto cl = hit->cluster();
      std::map<std::pair<unsigned, unsigned>, double> vote;
      for (unsigned r = cl->firstStrip(); r < cl->firstStrip() + cl->size(); r++) {
        unsigned ch = Phase2TrackerDigi(r, cl->column()).channel();
        for (const auto& l : *links)
          if (l.channel() == ch) vote[{l.eventId().rawId(), l.SimTrackId()}] += l.fraction();
      }
      int best = -1; double bv = 0, tot = 0;
      for (auto& v : vote) {
        tot += v.second;
        auto g = g4map.find(v.first);
        if (g != g4map.end() && v.second > bv) { bv = v.second; best = g->second; }
      }
      if (best < 0) continue;
      const auto& tp = (*tpH)[best];
      if (tp.pt() <= 2.0 || tp.eventId().bunchCrossing() != 0 || tp.charge() == 0) continue;
      bool lower = tt->isLower(id);
      auto& pr = pairs[{id.rawId() & ~3u, best}];
      (lower ? pr.first : pr.second).push_back({id.rawId(), (int)cl->firstStrip(), (int)cl->size(), (int)cl->column(), (float)(tot > 0 ? bv / tot : 0)});
    }
  }

  auto findTT = [&](const HitI& h) -> ClusRef {
    auto f = clH->find(h.det);
    if (f == clH->end()) return ClusRef();
    for (auto it = f->begin(); it != f->end(); ++it) {
      auto rows = it->getRows(); auto cols = it->getCols();
      if (rows.empty() || cols.empty()) continue;
      int mr = *std::min_element(rows.begin(), rows.end());
      if (mr == h.first && cols[0] == h.col && (int)it->findWidth() == h.size) return edmNew::makeRefTo(clH, it);
    }
    return ClusRef();
  };
  auto tup = [](const edm::Ref<edmNew::DetSetVector<Clus>, Clus>& c) {
    auto rows = c->getRows(); auto cols = c->getCols();
    return std::make_tuple(*std::min_element(rows.begin(), rows.end()), cols[0], (int)c->findWidth());
  };

  for (auto& kv : pairs) {
    auto& lo = kv.second.first; auto& up = kv.second.second;
    if (lo.empty() || up.empty()) continue;
    unsigned lowerDet = kv.first.first | 1u;
    int tpi = kv.first.second;
    DetId lid(lowerDet);
    DetId stackId = tt->stack(lid);
    bool barrel = lid.subdetId() == StripSubdetector::TOB;
    const auto* du = dynamic_cast<const PixelGeomDetUnit*>(geo->idToDetUnit(lid));
    bool isPS = du->specificTopology().nrows() == 960;
    const auto& tp = (*tpH)[tpi];
    int nStubsMod = 0;
    auto sf = stH->find(stackId);
    if (sf != stH->end()) nStubsMod = sf->size();
    int combo = 0;
    for (size_t a = 0; a < lo.size() && a < 3; a++)
      for (size_t b = 0; b < up.size() && b < 3; b++) {
        combo++;
        const HitI &hl = lo[a], &hu = up[b];
        auto& T = T_;
        T.i["evt"] = evt; T.i["tpIdx"] = tpi; T.i["module"] = lowerDet; T.i["isBarrel"] = barrel;
        T.i["layer"] = tt->layer(lid); T.i["ring"] = barrel ? tt->tobModule(lid) : tt->tidRing(lid); T.i["isPS"] = isPS;
        T.i["tpPdg"] = tp.pdgId(); T.i["tpEvent"] = tp.eventId().event(); T.i["tpBx"] = tp.eventId().bunchCrossing();
        T.f["tpPt"] = tp.pt(); T.f["tpEta"] = tp.eta(); T.f["tpVx"] = tp.vx(); T.f["tpVy"] = tp.vy(); T.f["tpVz"] = tp.vz();
        T.i["in_first"] = hl.first; T.i["in_size"] = hl.size; T.i["in_col"] = hl.col;
        T.i["out_first"] = hu.first; T.i["out_size"] = hu.size; T.i["out_col"] = hu.col;
        T.f["in_frac"] = hl.frac; T.f["out_frac"] = hu.frac;
        T.i["nStubsModule"] = nStubsMod; T.i["nCombo"] = combo;
        ClusRef cl = findTT(hl), cu = findTT(hu);
        T.i["noTT_in"] = cl.isNull(); T.i["noTT_out"] = cu.isNull();
        if (!cl.isNull() && !cu.isNull()) {
          for (int s = 0; s < 2; s++) {
            auto r = s ? cu : cl;
            T.i[s ? "cl_out_gen" : "cl_in_gen"] = clA->isGenuine(r);
            auto p = clA->findTrackingParticlePtr(r);
            T.i[s ? "cl_out_tp" : "cl_in_tp"] = p.isNull() ? -1 : (Long64_t)p.key();
          }
          // official algorithm on this cluster pair
          Stub st(stackId);
          st.addClusterRef(cl); st.addClusterRef(cu); st.setModuleTypePS(isPS);
          bool conf = false; int disp = 999999, off = 0; float hb = 0;
          alg.PatternHitCorrelation(conf, disp, off, hb, st);
          T.i["algConfirm"] = conf;
          // own copy of the z-segment test and displacement-offset (half strips), identical formulas to TTStubAlgorithm_official
          MeasurementPoint mp0 = cl->findAverageLocalCoordinates(), mp1 = cu->findAverageLocalCoordinates();
          const auto* p0 = dynamic_cast<const PixelGeomDetUnit*>(geo->idToDetUnit(DetId(stackId.rawId() + 1)));
          const auto* p1 = dynamic_cast<const PixelGeomDetUnit*>(geo->idToDetUnit(DetId(stackId.rawId() + 2)));
          const PixelTopology& t0 = p0->specificTopology(); const PixelTopology& t1 = p1->specificTopology();
          int ratio = t0.ncolumns() / t1.ncolumns();
          T.i["segOK"] = (int)std::floor(mp0.y() / ratio) == (int)std::floor(mp1.y());
          double R0 = p0->position().perp(), R1 = p1->position().perp(), Z0 = p0->position().z(), Z1 = p1->position().z();
          double DR = R1 - R0, DZ = Z1 - Z0, alpha = std::atan2(DR, DZ);
          double delta = std::sqrt(DR * DR + DZ * DZ) / (R0 * std::sin(alpha) + Z0 * std::cos(alpha));
          double pr = t0.pitch().first / t1.pitch().first;
          double dispD = 2 * (mp1.x() - mp0.x()) * pr;
          int dispI = ((dispD > 0) - (dispD < 0)) * (int)std::floor(std::abs(dispD));
          double offD = 2 * delta * (mp0.x() - (t0.nrows() / 2 - 0.5)) * pr;
          int offI = ((offD > 0) - (offD < 0)) * (int)std::floor(std::abs(offD));
          T.i["dmo_half"] = dispI - offI;
          // stubs on this module that contain one of these clusters
          auto kl = tup(cl), ku = tup(cu);
          int nShare = 0, shGS = 0, shGO = 0, shL = 0, shN = 0, exact = 0;
          if (sf != stH->end())
            for (auto it = sf->begin(); it != sf->end(); ++it) {
              auto s0 = tup(it->clusterRef(0)), s1 = tup(it->clusterRef(1));
              bool sameIn = s0 == kl, sameOut = s1 == ku;
              if (!sameIn && !sameOut) continue;
              auto ref = edmNew::makeRefTo(stH, it);
              bool gen = stA->isGenuine(ref), comb = stA->isCombinatoric(ref), loose = stA->isUnknown(ref);
              auto sp = stA->findTrackingParticlePtr(ref);
              if (sameIn && sameOut) {
                exact = 1; T.i["exGenuine"] = gen; T.i["exUnknown"] = loose; T.i["exComb"] = comb;
                T.i["exTp"] = sp.isNull() ? -1 : (Long64_t)sp.key();
              } else {
                nShare++;
                if (gen && !sp.isNull() && (int)sp.key() == tpi) shGS++;
                else if (gen) shGO++;
                if (loose) shL++; if (comb) shN++;
                if (!gen && !comb && !loose) shN++; // never true; kept for column
              }
            }
          T.i["exactStub"] = exact; T.i["nShare"] = nShare; T.i["shGenSameTP"] = shGS; T.i["shGenOtherTP"] = shGO;
          T.i["shUnknown"] = shL; T.i["shNonGen"] = shN;
        }
        T.fill();
      }
  }
}

DEFINE_FWK_MODULE(L1vsOfflineDiag);
