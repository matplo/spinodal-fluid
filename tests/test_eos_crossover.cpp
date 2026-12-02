// Tests of the crossover equation-of-state table (WP11, decision S35), reduced test table data/eos/test/eos_crossover_test.{json,bin}
// (lattice step 0.2 in eps/eps_s, 0.08 in rho/rho_s) and data/eos/test/crossover_reference.json, both written by
// tools/eos/finite_T/make_finite_T_table.py --model crossover.  Every value is evaluated in a Kokkos kernel (functors).
// Measured numbers are printed as "[D2.x] ...".
#include <doctest/doctest.h>

#include "spf/config.hpp"
#include "spf/eos/eos.hpp"
#include "spf/eos/model.hpp"
#include "spf/types.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

using spf::EosTable;
using spf::EosTableData;
using spf::Real;
using spf::TableInterp;

namespace {

const std::string kDir = std::string(SPF_SOURCE_DIR) + "/data/eos/test/";
using DView = Kokkos::View<Real*>;
using VecD = std::vector<Real>;

DView upload(const VecD& v) {
  DView d("in", v.size());
  auto h = Kokkos::create_mirror_view(d);
  for (size_t i = 0; i < v.size(); ++i) h(i) = v[i];
  Kokkos::deep_copy(d, h);
  return d;
}
VecD download(const DView& d) {
  auto h = Kokkos::create_mirror_view(d);
  Kokkos::deep_copy(h, d);
  return VecD(h.data(), h.data() + h.extent(0));
}

struct CrossoverPointK {
  EosTable eos;
  DView eps, rho, p, T, mu, s, vs;
  KOKKOS_INLINE_FUNCTION void operator()(const int i) const {
    p(i) = eos.p0(eps(i), rho(i));
    T(i) = eos.T(eps(i), rho(i));
    mu(i) = eos.mu(eps(i), rho(i));
    s(i) = eos.s(eps(i), rho(i));
    vs(i) = eos.vs2(eps(i), rho(i));
  }
};
struct CrossoverOut {
  VecD p, T, mu, s, vs;
};
CrossoverOut eval_crossover(const EosTable& eos, const VecD& eps, const VecD& rho) {
  const int n = static_cast<int>(eps.size());
  CrossoverPointK k{eos, upload(eps), upload(rho), DView("p", n), DView("T", n), DView("mu", n), DView("s", n), DView("v", n)};
  Kokkos::parallel_for("eval_crossover", Kokkos::RangePolicy<spf::ExecSpace>(0, n), k);
  return {download(k.p), download(k.T), download(k.mu), download(k.s), download(k.vs)};
}
Real relerr(Real a, Real b) { return a == b ? 0.0 : std::abs(a - b) / std::abs(b); }

nlohmann::json reference() {
  std::ifstream in(kDir + "crossover_reference.json");
  REQUIRE(in.good());
  return nlohmann::json::parse(in);
}

}  // namespace

TEST_CASE("D2.T3a eos.model table_crossover is parsed and uses a table") {
  CHECK(spf::parse_eos_model("table_crossover") == spf::EosModel::table_crossover);
  CHECK(std::string(spf::eos_model_name(spf::EosModel::table_crossover)) == "table_crossover");
  CHECK(spf::eos_model_uses_table(spf::EosModel::table_crossover));
  auto cfg = spf::Config::from_file(std::string(SPF_SOURCE_DIR) + "/config/defaults.json");
  CHECK(cfg.get<std::string>("eos.table_path_crossover") == "data/eos/generated/eos_crossover");
  cfg.set_from_string("eos.model=table_crossover");
  cfg.set_from_string("eos.table_path=\"" + kDir + "eos_crossover_test\"");
  const EosTableData d = EosTableData::from_config(cfg);
  CHECK(d.lat.nx == 201);
  CHECK(d.lat.ny == 201);
}

TEST_CASE("D2.T3b crossover test table: lattice values (p0, T, mu, s) equal the Python values to 1e-10") {
  const nlohmann::json ref = reference();
  const EosTableData d = EosTableData::load(kDir + "eos_crossover_test");
  const EosTable eos = d.eos(TableInterp::bilinear, false);
  VecD eps, rho;
  for (const auto& pt : ref.at("lattice_points")) {
    eps.push_back(pt.at("eps_GeV_fm3").get<Real>());
    rho.push_back(pt.at("rho_fm3").get<Real>());
  }
  REQUIRE(eps.size() == 5);
  const CrossoverOut o = eval_crossover(eos, eps, rho);
  Real worst = 0.0;
  for (size_t i = 0; i < eps.size(); ++i) {
    const auto& pt = ref.at("lattice_points")[i];
    worst = std::max({worst, relerr(o.p[i], pt.at("p0").get<Real>()), relerr(o.T[i], pt.at("T").get<Real>()), relerr(o.mu[i], pt.at("mu").get<Real>()),
                      relerr(o.s[i], pt.at("s").get<Real>())});
  }
  std::printf("[D2.T3b] 5 lattice points of eos_crossover_test: max relative deviation of p0, T, mu, s from the Python values %.3e (tolerance 1e-10)\n", worst);
  CHECK(worst <= 1e-10);
}

namespace {
struct VsSet {
  VecD eps, rho;
};
// lattice nodes (cells = false) or cell centres (cells = true) with rho >= rho_s on or above the cold curve (same selection as
// make_finite_T_table.py write_reference_crossover)
VsSet crossover_points(const EosTableData& d, bool cells) {
  const Real eps_s = d.lat.m_N * d.lat.rho_s;
  const VecD emin = download(d.eps_min);
  VsSet out;
  for (int j = 0; j + (cells ? 1 : 0) < d.lat.ny; ++j) {
    if (j * d.lat.dy < 1.0) continue;
    const Real em = cells ? std::max(emin[j], emin[j + 1]) : emin[j];
    for (int i = 0; i + (cells ? 1 : 0) < d.lat.nx; ++i)
      if (i * d.lat.dx * eps_s >= em) {
        out.eps.push_back((i + (cells ? 0.5 : 0.0)) * d.lat.dx * eps_s);
        out.rho.push_back((j + (cells ? 0.5 : 0.0)) * d.lat.dy * d.lat.rho_s);
      }
  }
  return out;
}
}  // namespace

TEST_CASE("D2.T3c crossover test table: vs2 > 0 at every lattice node with rho >= rho_s on or above the cold curve (bicubic reader)") {
  const nlohmann::json ref = reference();
  const EosTableData d = EosTableData::load(kDir + "eos_crossover_test");
  const EosTable eos = d.eos(TableInterp::bicubic, false);
  const VsSet P = crossover_points(d, false);
  const CrossoverOut o = eval_crossover(eos, P.eps, P.rho);
  size_t k = 0;
  int n_nonpos = 0;
  for (size_t i = 0; i < o.vs.size(); ++i) {
    if (o.vs[i] < o.vs[k]) k = i;
    if (!(o.vs[i] > 0.0)) ++n_nonpos;
  }
  const auto& vc = ref.at("vs2_nodes");
  std::printf("[D2.T3c] %zu lattice nodes: min vs2 = %.6f at eps = %.5f GeV/fm^3, rho = %.4f fm^-3 (Python %.6f, %d nodes); vs2 <= 0 at %d nodes\n", o.vs.size(),
              o.vs[k], P.eps[k], P.rho[k], vc.at("min").get<Real>(), vc.at("n_points").get<int>(), n_nonpos);
  CHECK(static_cast<int>(o.vs.size()) == vc.at("n_points").get<int>());
  CHECK(n_nonpos == 0);
  CHECK(o.vs[k] > 0.0);
  CHECK(relerr(o.vs[k], vc.at("min").get<Real>()) <= 1e-8);
}

// Cell centres of the reduced lattice (dy = 0.08): the bicubic interpolation has 2 centres with vs2 < 0 next to the cold curve at the
// hadron-side onset of the transition (rho = 4.28, 4.36 rho_s, eps = 5.5 eps_s); the full table (dy = 0.02) has none (docs/validation.md, D2).
// The test checks the count and the minimum against the Python reader.
TEST_CASE("D2.T3d crossover test table: vs2 at the cell centres (coarse-lattice interpolation, count of vs2 <= 0 declared)") {
  const nlohmann::json ref = reference();
  const EosTableData d = EosTableData::load(kDir + "eos_crossover_test");
  const EosTable eos = d.eos(TableInterp::bicubic, false);
  const VsSet P = crossover_points(d, true);
  const CrossoverOut o = eval_crossover(eos, P.eps, P.rho);
  size_t k = 0;
  int n_nonpos = 0;
  for (size_t i = 0; i < o.vs.size(); ++i) {
    if (o.vs[i] < o.vs[k]) k = i;
    if (!(o.vs[i] > 0.0)) ++n_nonpos;
  }
  const auto& vc = ref.at("vs2_cells");
  std::printf("[D2.T3d] %zu cell centres: min vs2 = %.6f at eps = %.5f GeV/fm^3, rho = %.4f fm^-3 (Python %.6f); vs2 <= 0 at %d centres (Python %d)\n", o.vs.size(),
              o.vs[k], P.eps[k], P.rho[k], vc.at("min").get<Real>(), n_nonpos, vc.at("n_nonpositive").get<int>());
  CHECK(static_cast<int>(o.vs.size()) == vc.at("n_points").get<int>());
  CHECK(n_nonpos == vc.at("n_nonpositive").get<int>());
  CHECK(relerr(o.vs[k], vc.at("min").get<Real>()) <= 1e-8);
}
