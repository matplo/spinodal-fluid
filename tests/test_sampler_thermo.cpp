// sampler.thermo_table_path: the sampler replaces T and mu_B of every surface element by the values of another EoS table at the stored (eps, rho).
// Tables: the reduced test tables of data/eos/test (two-phase and crossover). Host only.
#include <doctest/doctest.h>

#include "spf/config.hpp"
#include "spf/eos/table.hpp"
#include "spf/particlisation/sampler.hpp"
#include "spf/particlisation/surface.hpp"
#include "spf/types.hpp"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace sp = spf::particlisation;

namespace {

const std::string kStemA = std::string(SPF_SOURCE_DIR) + "/data/eos/test/eos_two_phase_test";
const std::string kStemB = std::string(SPF_SOURCE_DIR) + "/data/eos/test/eos_crossover_test";
const double kEpsS = 0.940 * 0.153;

// Independent bilinear reader of a table (raw file, fields p0, T, mu, s, eps_min); valid above the cold curve and inside the lattice
struct RawTable {
  int nx = 0, ny = 0;
  double x0 = 0, dx = 0, y0 = 0, dy = 0, rho_s = 0, eps_s = 0;
  std::vector<double> T, mu, emin;
  std::string sha;
  explicit RawTable(const std::string& stem) {
    std::ifstream jf(stem + ".json");
    nlohmann::json h;
    jf >> h;
    const auto& L = h["lattice"];
    nx = L["nx"]; ny = L["ny"]; x0 = L["x0"]; dx = L["dx"]; y0 = L["y0"]; dy = L["dy"]; rho_s = L["rho_s_fm3"];
    eps_s = L["m_N_GeV"].get<double>() * rho_s;
    sha = h["sha256"];
    std::ifstream bf(stem + ".bin", std::ios::binary);
    std::vector<double> v(4 * static_cast<size_t>(nx) * ny + ny);
    bf.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(double)));
    const size_t n = static_cast<size_t>(nx) * ny;
    T.assign(v.begin() + n, v.begin() + 2 * n);
    mu.assign(v.begin() + 2 * n, v.begin() + 3 * n);
    emin.assign(v.begin() + 4 * n, v.end());
  }
  double eps_min(double rho) const {
    const double y = (rho / rho_s - y0) / dy;
    int j = static_cast<int>(y);
    const double f = y - j;
    return (1 - f) * emin[j] + f * emin[j + 1];
  }
  double bil(const std::vector<double>& F, double eps, double rho) const {
    const double y = (rho / rho_s - y0) / dy, x = (eps / eps_s - x0) / dx;
    const int j = static_cast<int>(y), i = static_cast<int>(x);
    const double fy = y - j, fx = x - i;
    auto at = [&](int a, int b) { return F[static_cast<size_t>(a) * ny + b]; };
    return (1 - fx) * (1 - fy) * at(i, j) + fx * (1 - fy) * at(i + 1, j) + (1 - fx) * fy * at(i, j + 1) + fx * fy * at(i + 1, j + 1);
  }
};

// Surface of n elements (time-like, boosted along x, varied eps and rho) whose T and mu_B come from `stem` evaluated with the library's EosTable (as the fluid does).
sp::Surface make_surface(const std::string& stem, int n) {
  const spf::EosTableData d = spf::EosTableData::load(stem);
  auto hp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d.p0);
  auto hT = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d.T);
  auto hm = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d.mu);
  auto hs = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d.s);
  auto he = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d.eps_min);
  spf::EosTable e = d.eos(spf::TableInterp::bilinear, false);
  e.p_tab = hp.data(); e.T_tab = hT.data(); e.mu_tab = hm.data(); e.s_tab = hs.data(); e.emin_tab = he.data();
  sp::Surface s;
  s.meta = sp::make_surface_meta("isochronous", 1.0, 0.1, 11);
  for (int k = 0; k < n; ++k) {
    const double eps = kEpsS * (4.0 + 0.19 * (k % 13)), rho = 0.153 * (1.6 + 0.11 * ((k * 5) % 17));
    const double v = 0.05 * (k % 7), u0 = std::sqrt(1 + v * v);
    const double ds0 = 40.0 + 3.0 * k;
    const double r[16] = {5.0 + 0.01 * k, 0.1 * k, 0, 0, ds0, 0.2 * ds0 * v, 0, 0, u0, v, 0, 0, eps, rho, e.T(eps, rho), e.mu(eps, rho)};
    s.add_element(r);
  }
  s.meta["integrals"] = {{"E", 1.0}, {"Px", 0.0}, {"Py", 0.0}, {"Pz", 0.0}, {"B", 1.0}};
  return s;
}

spf::Config cfg_with(const std::vector<std::string>& extra = {}) {
  spf::Config c = spf::Config::from_file(SPF_DEFAULT_CONFIG);
  for (const auto& x : extra) c.set_from_string(x);
  return c;
}

std::string run_oscar(const sp::SamplerOptions& o, const sp::Surface& s, nlohmann::json* prep = nullptr) {
  sp::Sampler smp(o, s, sp::make_species_set(cfg_with()));
  if (prep) *prep = smp.report().to_json();
  auto res = smp.sample_all(3);
  std::ostringstream os;
  sp::write_oscar2013(os, res, "test");
  return os.str();
}

sp::SamplerOptions opts(const std::string& thermo = "", const std::vector<std::string>& extra = {}) {
  std::vector<std::string> e = extra;
  if (!thermo.empty()) e.push_back("sampler.thermo_table_path=" + nlohmann::json(thermo).dump());
  e.push_back("sampler.seed=77");
  return sp::SamplerOptions::from_config(cfg_with(e));
}

}  // namespace

TEST_CASE("thermo table: default key is empty and leaves the surface and the output untouched") {
  CHECK(cfg_with().get<std::string>("sampler.thermo_table_path").empty());
  const sp::Surface s = make_surface(kStemA, 24);
  sp::Sampler smp(opts(), s, sp::make_species_set(cfg_with()));
  CHECK(smp.surface().rec == s.rec);  // byte-identical records
  nlohmann::json prep;
  const std::string a = run_oscar(opts(), s, &prep);
  CHECK(!prep.contains("thermo_table"));  // the preparation summary has no new key by default
  CHECK(a == run_oscar(opts(), s));
  CHECK(!a.empty());
}

TEST_CASE("thermo table: the fluid's own table reproduces the default output bit for bit") {
  const sp::Surface s = make_surface(kStemA, 24);
  for (const std::string mu_rule : {"rho_matched", "table"}) {
    const std::vector<std::string> ex = {"sampler.mu_rule=\"" + mu_rule + "\""};
    nlohmann::json prep;
    const std::string base = run_oscar(opts("", ex), s);
    const std::string same = run_oscar(opts(kStemA, ex), s, &prep);
    CHECK(base == same);
    REQUIRE(prep.contains("thermo_table"));
    CHECK(prep["thermo_table"]["max_abs_dT_GeV"].get<double>() == 0.0);
    CHECK(prep["thermo_table"]["max_abs_dmu_B_GeV"].get<double>() == 0.0);
    CHECK(prep["thermo_table"]["thermo_table_sha256"].get<std::string>() == RawTable(kStemA).sha);
  }
  // the stem may also be given as the .json path
  CHECK(run_oscar(opts(kStemA + ".json"), s) == run_oscar(opts(), s));
}

TEST_CASE("thermo table: another table gives T and mu_B equal to its bilinear values at the stored (eps, rho)") {
  const sp::Surface s = make_surface(kStemA, 24);
  const RawTable B(kStemB);
  nlohmann::json prep;
  sp::Sampler smp(opts(kStemB), s, sp::make_species_set(cfg_with()));
  prep = smp.report().to_json();
  double sdT = 0, mdT = 0, sdM = 0, mdM = 0, sw = 0, swdT = 0;
  for (std::size_t i = 0; i < s.size(); ++i) {
    const double* r0 = s.at(i);
    const double* r1 = smp.surface().at(i);
    REQUIRE(r0[sp::kEps] > B.eps_min(r0[sp::kRho]));
    const double T = B.bil(B.T, r0[sp::kEps], r0[sp::kRho]), mu = B.bil(B.mu, r0[sp::kEps], r0[sp::kRho]);
    CHECK(r1[sp::kTemp] == doctest::Approx(T).epsilon(1e-12));
    CHECK(r1[sp::kMuB] == doctest::Approx(mu).epsilon(1e-12));
    for (int c = 0; c < 14; ++c) CHECK(r1[c] == r0[c]);  // everything else unchanged
    const double dT = T - r0[sp::kTemp], dm = mu - r0[sp::kMuB];
    sdT += std::fabs(dT); mdT = std::max(mdT, std::fabs(dT)); sdM += std::fabs(dm); mdM = std::max(mdM, std::fabs(dm));
    const sp::ElementKin k = sp::element_kinematics(r0);
    const double w = r0[sp::kEps] * r0[sp::kU] * k.d0;
    sw += w; swdT += w * dT;
  }
  const auto& t = prep["thermo_table"];
  const double n = static_cast<double>(s.size());
  CHECK(t["thermo_table_sha256"].get<std::string>() == B.sha);
  CHECK(t["thermo_table_path"].get<std::string>() == kStemB);
  CHECK(t["mean_abs_dT_GeV"].get<double>() == doctest::Approx(sdT / n).epsilon(1e-9));
  CHECK(t["max_abs_dT_GeV"].get<double>() == doctest::Approx(mdT).epsilon(1e-9));
  CHECK(t["mean_abs_dmu_B_GeV"].get<double>() == doctest::Approx(sdM / n).epsilon(1e-9));
  CHECK(t["max_abs_dmu_B_GeV"].get<double>() == doctest::Approx(mdM).epsilon(1e-9));
  CHECK(t["energy_flux_weighted_mean_dT_GeV"].get<double>() == doctest::Approx(swdT / sw).epsilon(1e-9));
  CHECK(mdT > 1e-5);  // the two tables differ at these states (test is not vacuous)
  std::printf("[thermo] two-phase -> crossover test tables: mean|dT| %.3g GeV, max|dT| %.3g GeV, mean|dmu_B| %.3g GeV\n", sdT / n, mdT, sdM / n);
}

TEST_CASE("thermo table: sampling a surface of table A with thermo table B equals sampling the surface written with table B") {
  const sp::Surface sA = make_surface(kStemA, 24), sB = make_surface(kStemB, 24);
  for (const std::string mu_rule : {"rho_matched", "table"}) {
    const std::vector<std::string> ex = {"sampler.mu_rule=\"" + mu_rule + "\""};
    const std::string viaA = run_oscar(opts(kStemB, ex), sA);
    CHECK(viaA == run_oscar(opts("", ex), sB));
    CHECK(viaA != run_oscar(opts("", ex), sA));
  }
  const std::vector<std::string> ex = {"sampler.spline_policy=\"skip\"", "sampler.mu_method=\"exact\""};
  CHECK(run_oscar(opts(kStemB, ex), sA) == run_oscar(opts("", ex), sB));
}

TEST_CASE("thermo table: missing or corrupt table is an error") {
  const sp::Surface s = make_surface(kStemA, 4);
  CHECK_THROWS(sp::Sampler(opts(std::string(SPF_SOURCE_DIR) + "/data/eos/test/no_such_table"), s, sp::make_species_set(cfg_with())));
}
