// WP10d follow-up R1: tabulated chemical potential and densities of the sampler preparation against the exact quadrature.
#include <doctest/doctest.h>

#include "spf/config.hpp"
#include "spf/particlisation/sampler.hpp"
#include "spf/particlisation/surface.hpp"
#include "spf/particlisation/thermal_table.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>

using namespace spf::particlisation;

TEST_CASE("R1.1 mu_kin(T, rho) table: net density at the interpolated mu against the exact solve, random points over the table domain") {
  NucleonTableParams p;
  NucleonTable tab(p);
  std::mt19937_64 gen(12345);
  std::uniform_real_distribution<double> U(0.0, 1.0);
  const int N = 4000;
  int n_ok = 0, n_fallback = 0;
  double worst_net = 0, worst_nb = 0, worst_mu_abs = 0;
  for (int i = 0; i < N; ++i) {
    const double T = std::exp(std::log(0.005) + U(gen) * (std::log(0.4) - std::log(0.005)));
    const double rho = std::exp(std::log(1e-8) + U(gen) * (std::log(3.5) - std::log(1e-8)));
    double mu, q;
    if (!tab.eval(T, rho, mu, q)) { ++n_fallback; continue; }
    ++n_ok;
    const MuSolve ms = solve_mu_net_density(p.m, p.g, T, rho, p.st, p.quad_nodes, p.m, 1e-13);
    REQUIRE(ms.status == 0);
    const double net = thermal_density(p.m, p.g, T, mu, p.st, p.quad_nodes) - thermal_density(p.m, p.g, T, -mu, p.st, p.quad_nodes);
    worst_net = std::max(worst_net, std::fabs(net / rho - 1.0));
    const double nb = thermal_density(p.m, p.g, T, -ms.mu, p.st, p.quad_nodes);
    worst_nb = std::max(worst_nb, std::fabs(std::exp(q) - nb) / (rho + nb));
    worst_mu_abs = std::max(worst_mu_abs, std::fabs(mu - ms.mu));
  }
  std::printf("[R1.1] %d points (T 5 MeV - 400 MeV, rho 1e-8 - 3.5 fm^-3): table %d, outside or invalid patch %d; max |net(mu_tab)/rho - 1| = %.3e, max antinucleon error / (rho + n) = %.3e, max |mu_tab - mu_exact| = %.3e GeV; patches built %ld, invalid %ld\n",
              N, n_ok, n_fallback, worst_net, worst_nb, worst_mu_abs, tab.patches_built(), tab.patches_invalid());
  // hot dilute gas (T > 100 MeV, rho << n_pair): the quadrature noise of the exact solve exceeds 1e-10 there; those patches fail the validation and the sampler uses the exact solve
  CHECK(n_ok > 0.8 * N);
  CHECK(worst_net < 1e-10);
  CHECK(worst_nb < 1e-10);
  CHECK(tab.max_error() < 1e-10);
}

TEST_CASE("R1.2 mu table at T below the floor (spline-region test): net density error") {
  NucleonTableParams p;
  NucleonTable tab(p);
  std::mt19937_64 gen(777);
  std::uniform_real_distribution<double> U(0.0, 1.0);
  double worst = 0;
  int n = 0;
  for (int i = 0; i < 1500; ++i) {
    const double T = std::exp(std::log(1.2e-3) + U(gen) * (std::log(0.0049) - std::log(1.2e-3)));
    const double rho = std::exp(std::log(1e-7) + U(gen) * (std::log(2.0) - std::log(1e-7)));
    double mu;
    if (!tab.eval_mu(T, rho, mu)) continue;
    ++n;
    const double net = thermal_density(p.m, p.g, T, mu, p.st, p.quad_nodes) - thermal_density(p.m, p.g, T, -mu, p.st, p.quad_nodes);
    worst = std::max(worst, std::fabs(net / rho - 1.0));
  }
  std::printf("[R1.2] %d points (T 1.2 - 4.9 MeV): max |net(mu_tab)/rho - 1| = %.3e\n", n, worst);
  CHECK(n > 1000);
  CHECK(worst < 1e-10);
}

TEST_CASE("R1.3 pion density table against the exact quadrature") {
  DensityTable1D tab(0.14, 3, Stat::bose, 16);
  std::mt19937_64 gen(5);
  std::uniform_real_distribution<double> U(0.0, 1.0);
  double worst = 0;
  for (int i = 0; i < 2000; ++i) {
    const double T = std::exp(std::log(2e-3) + U(gen) * (std::log(0.45) - std::log(2e-3)));
    double n;
    REQUIRE(tab.eval(T, n));
    const double ex = thermal_density(0.14, 3, T, 0.0, Stat::bose, 16);
    worst = std::max(worst, std::fabs(n / ex - 1.0));
  }
  std::printf("[R1.3] 2000 points: max relative error %.3e, all patches valid %d\n", worst, tab.all_valid() ? 1 : 0);
  CHECK(worst < 1e-10);
  CHECK(tab.all_valid());
}

TEST_CASE("R1.4 evaluation cost of the table against the exact solve (single thread)") {
  NucleonTableParams p;
  NucleonTable tab(p);
  std::mt19937_64 gen(9);
  std::uniform_real_distribution<double> U(0.0, 1.0);
  std::vector<double> Ts, rs;
  for (int i = 0; i < 3000; ++i) {
    Ts.push_back(std::exp(std::log(0.01) + U(gen) * (std::log(0.2) - std::log(0.01))));
    rs.push_back(std::exp(std::log(1e-4) + U(gen) * (std::log(1.5) - std::log(1e-4))));
  }
  double mu, q, sink = 0;
  for (std::size_t i = 0; i < Ts.size(); ++i) tab.eval(Ts[i], rs[i], mu, q);  // fill the patches
  auto t0 = std::chrono::steady_clock::now();
  const int rep = 20;
  for (int r = 0; r < rep; ++r)
    for (std::size_t i = 0; i < Ts.size(); ++i) { if (tab.eval(Ts[i], rs[i], mu, q)) sink += mu; }
  auto t1 = std::chrono::steady_clock::now();
  for (std::size_t i = 0; i < 300; ++i) sink += solve_mu_net_density(p.m, p.g, Ts[i], rs[i], p.st, p.quad_nodes, p.m).mu;
  auto t2 = std::chrono::steady_clock::now();
  const double us_tab = std::chrono::duration<double>(t1 - t0).count() / (rep * Ts.size()) * 1e6;
  const double us_ex = std::chrono::duration<double>(t2 - t1).count() / 300 * 1e6;
  std::printf("[R1.4] per element: table %.3f us, exact solve %.1f us (speed-up %.0f), sink %.3f\n", us_tab, us_ex, us_ex / us_tab, sink);
  CHECK(us_tab < us_ex);
}

namespace {
// synthetic surface: initial-slice-like (time-like) and surface-like (space-like) elements over a wide range of (T, rho)
spf::particlisation::Surface synth_surface(std::size_t n, unsigned long long seed) {
  namespace sp = spf::particlisation;
  std::mt19937_64 gen(seed);
  std::uniform_real_distribution<double> U(0.0, 1.0);
  const sp::MeanField mf = sp::MeanField::make(0.153, 0.94, 300.0);
  sp::Surface s;
  s.meta = sp::make_surface_meta("isoenergy", 0.5, 0.1, 5);
  for (std::size_t i = 0; i < n; ++i) {
    const double T = std::exp(std::log(0.004) + U(gen) * (std::log(0.145) - std::log(0.004)));
    const double rho = std::exp(std::log(1e-6) + U(gen) * (std::log(0.55) - std::log(1e-6)));
    const double muB = 0.94 + 0.1 * U(gen) + mf.dw(rho);
    const double dV = 0.125;
    const bool spacelike = i % 3 == 0;
    const double ds[4] = {spacelike ? 0.2 * dV : dV, spacelike ? -0.6 * dV : 0.0, spacelike ? 0.1 * dV : 0.0, 0.0};
    const double v = spacelike ? 0.3 * (U(gen) - 0.5) : 0.0, gam = 1.0 / std::sqrt(1.0 - v * v);
    const double u[4] = {gam, gam * v, 0, 0};
    const double r[16] = {5.0 + 4 * U(gen), 10 * U(gen), 10 * U(gen), 10 * U(gen), ds[0], ds[1], ds[2], ds[3], u[0], u[1], u[2], u[3], 0.3, rho, T, muB};
    s.add_element(r);
  }
  return s;
}
}  // namespace

TEST_CASE("R1.5 sampler preparation: tabulated against exact quadrature on a synthetic surface (sampling, B and Q exactness)") {
  namespace sp = spf::particlisation;
  auto make = [&](const std::string& method, const std::string& cons) {
    spf::Config c = spf::Config::from_file(SPF_DEFAULT_CONFIG);
    c.set_from_string("sampler.conservation=" + cons);
    c.set_from_string("sampler.mu_method=" + method);
    return std::make_unique<sp::Sampler>(sp::SamplerOptions::from_config(c), synth_surface(30000, 4), sp::make_species_set(c));
  };
  auto ex = make("exact", "global_B_Q"), tb = make("tabulated", "global_B_Q");
  const auto& re = ex->report();
  const auto& rt = tb->report();
  REQUIRE(rt.mu_method == "tabulated");
  double worst_lam = 0, worst_acc = 0, worst_mu = 0;
  for (std::size_t s = 0; s < ex->species().species.size(); ++s) {
    worst_lam = std::max(worst_lam, std::fabs(tb->candidates_mean(s) / ex->candidates_mean(s) - 1.0));
    worst_acc = std::max(worst_acc, std::fabs(rt.expected_accepted[s] / re.expected_accepted[s] - 1.0));
  }
  std::size_t n_mu = 0;
  for (std::size_t i = 0; i < ex->surface().size(); ++i) {
    const double a = ex->element_mu_kin(i), b = tb->element_mu_kin(i);
    if (a == 0.0 && b == 0.0) continue;
    ++n_mu;
    worst_mu = std::max(worst_mu, std::fabs(a - b));
  }
  std::printf("[R1.5] 30000 elements: tabulated %zu, exact path %zu; candidates per species max rel diff %.2e, expected accepted max rel diff %.2e, max |mu_kin diff| %.2e GeV over %zu elements; B_target %lld / %lld, Q_target %lld / %lld, spline-flagged %zu / %zu, table error bound %.2e\n",
              rt.n_tabulated, rt.n_exact_path, worst_lam, worst_acc, worst_mu, n_mu, rt.B_target, re.B_target, rt.Q_target, re.Q_target, rt.n_spline_flagged, re.n_spline_flagged,
              rt.mu_table_max_error);
  CHECK(rt.n_tabulated > 0.6 * (rt.n_tabulated + rt.n_exact_path));
  CHECK(worst_lam < 1e-8);
  CHECK(worst_acc < 1e-8);
  CHECK(worst_mu < 1e-9);
  CHECK(rt.B_target == re.B_target);
  CHECK(rt.Q_target == re.Q_target);
  CHECK(rt.n_spline_flagged == re.n_spline_flagged);
  CHECK(rt.n_skipped_cold == re.n_skipped_cold);
  // global_B_Q: exact B and Q in every sample
  int viol = 0;
  const auto res = tb->sample_all(20);
  for (const auto& r : res) {
    long long B = 0, Q = 0;
    for (const auto& p : r.particles) { B += p.baryon; Q += p.charge; }
    if (!r.ok || B != rt.B_target || Q != rt.Q_target) ++viol;
  }
  std::printf("[R1.5] tabulated sampler, global_B_Q: 20 samples, violations of B = %lld or Q = %lld: %d\n", rt.B_target, rt.Q_target, viol);
  CHECK(viol == 0);
}

TEST_CASE("R1.6 unbiasedness of the tabulated preparation: mean multiplicities of the poisson mode against the expected accepted numbers") {
  namespace sp = spf::particlisation;
  spf::Config c = spf::Config::from_file(SPF_DEFAULT_CONFIG);
  c.set_from_string("sampler.conservation=poisson");
  c.set_from_string("sampler.mu_method=tabulated");
  sp::Sampler tb(sp::SamplerOptions::from_config(c), synth_surface(4000, 11), sp::make_species_set(c));
  const int N = 400;
  const auto res = tb.sample_all(N);
  const std::size_t ns = tb.species().species.size();
  std::vector<double> mean(ns, 0.0), m2(ns, 0.0);
  for (const auto& r : res) {
    std::vector<double> cnt(ns, 0.0);
    for (const auto& p : r.particles) cnt[p.species] += 1.0;
    for (std::size_t s = 0; s < ns; ++s) { mean[s] += cnt[s] / N; m2[s] += cnt[s] * cnt[s] / N; }
  }
  double worst_sigma = 0;
  for (std::size_t s = 0; s < ns; ++s) {
    const double expct = tb.report().expected_accepted[s], var = std::max(m2[s] - mean[s] * mean[s], 1e-12), err = std::sqrt(var / N);
    const double z = std::fabs(mean[s] - expct) / std::max(err, 1e-9);
    std::printf("[R1.6] species %zu: mean %.3f, expected %.3f, deviation %.2f sigma\n", s, mean[s], expct, z);
    if (expct > 1.0) worst_sigma = std::max(worst_sigma, z);
  }
  CHECK(worst_sigma < 4.5);
}
