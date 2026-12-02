#pragma once
// Tabulated thermal functions of the sampler preparation (WP10d follow-up R1, decision S38).
//
// The per-element work of the sampler preparation is dominated by quadratures: the chemical potential mu_kin(T, rho) of the nucleon gas whose net density equals
// the element's baryon density (sampler.mu_rule = rho_matched, a root search with about 20 densities), the densities of the species at (T, mu_kin) and the
// spline-region test. Those are functions of two variables (T, rho). They are tabulated once per process, lazily, in tensor-product Chebyshev patches
// of (ln T, ln rho):
//   w(T, rho) = (mu_kin - m) / T         (mu_kin from the exact solve to 1e-13 relative in the net density)
//   q(T, rho) = ln n(T, -mu_kin)         (antinucleon density; the nucleon density is rho + exp(q) by construction)
// Every patch is validated when it is built against the exact quadrature at points between the nodes: |net(mu_interp)/rho - 1| <= tol (default 1e-10)
// for the chemical potential and |exp(q_interp) - n_exact| <= tol (rho + n_exact) for the antinucleon density. A patch that fails is marked invalid and
// the sampler uses the exact quadrature for its elements (reported). The exact solve stays available (sampler.mu_method = exact) and is the reference.
#include "spf/particlisation/thermal.hpp"

#include <atomic>
#include <memory>
#include <mutex>
#include <vector>

namespace spf::particlisation {

struct NucleonTableParams {
  double m = 0.94, g = 4;
  Stat st = Stat::fermi;
  int quad_nodes = 16;
  double T_lo = 1e-3, T_hi = 0.5;      // GeV
  double rho_lo = 1e-9, rho_hi = 4.0;  // fm^-3
  double hu = 0.1, hv = 1.0;           // patch widths in ln T, ln rho (hot dilute gas: mu(T, rho) has a singularity at about 1.6 T/m in ln T, hence narrow patches)
  int degree = 14;                     // nodes per direction (at most 40)
  double tol = 1e-10;
  bool operator==(const NucleonTableParams& o) const {
    return m == o.m && g == o.g && st == o.st && quad_nodes == o.quad_nodes && T_lo == o.T_lo && T_hi == o.T_hi && rho_lo == o.rho_lo && rho_hi == o.rho_hi &&
           hu == o.hu && hv == o.hv && degree == o.degree && tol == o.tol;
  }
};

class NucleonTable {
 public:
  explicit NucleonTable(const NucleonTableParams& p);
  // mu (GeV) with n(T, mu) - n(T, -mu) = rho and ln n(T, -mu); false when (T, rho) is outside the table or the patch failed its validation.
  // err (optional): validated error bound of the patch.
  bool eval(double T, double rho, double& mu, double& ln_nbar, double* err = nullptr) const;
  bool eval_mu(double T, double rho, double& mu, double* err = nullptr) const;
  const NucleonTableParams& params() const { return p_; }
  // Diagnostics: validation errors of the patch containing (T, rho) (builds it if needed); false outside the table.
  bool probe(double T, double rho, double& err_mu, double& err_nb, bool& valid_mu, bool& valid_nb) const;
  // Largest validated error over the patches built so far; number of patches built, of invalid patches.
  double max_error() const;
  long patches_built() const { return built_.load(); }
  long patches_invalid() const { return invalid_.load(); }
  // Process-wide cache: one table per parameter set (the patches are filled on first use, thread safe).
  static std::shared_ptr<const NucleonTable> get(const NucleonTableParams& p);

 private:
  struct Patch {
    std::once_flag once;
    bool valid_mu = false, valid_nb = false;
    double err_mu = 0, err_nb = 0;
    std::vector<double> cw, cq;  // Chebyshev coefficients [j * n + k], j along ln T, k along ln rho
  };
  const Patch* patch(int iu, int iv) const;
  void fill(Patch& pt, int iu, int iv) const;
  bool locate(double T, double rho, int& iu, int& iv, double& x, double& y) const;
  NucleonTableParams p_;
  int nu_ = 0, nv_ = 0;
  double u0_, v0_;
  mutable std::unique_ptr<Patch[]> patches_;
  mutable std::atomic<long> built_{0}, invalid_{0};
  mutable std::atomic<double> maxerr_{0};
};

// ln n(T, mu = 0) of one species (e.g. the pions): one-dimensional Chebyshev patches in ln T, validated against the exact density.
class DensityTable1D {
 public:
  DensityTable1D(double m, double g, Stat st, int quad_nodes, double T_lo = 1e-3, double T_hi = 0.5, double hu = 0.5, int degree = 24, double tol = 1e-10);
  bool eval(double T, double& n) const;  // false outside the range or when a patch failed validation
  double max_error() const { return maxerr_; }
  bool all_valid() const { return all_valid_; }

 private:
  double u0_, hu_, maxerr_ = 0;
  int n_ = 0, np_ = 0;
  bool all_valid_ = true;
  std::vector<double> c_;  // [patch * degree + j]
  std::vector<char> ok_;
};

}  // namespace spf::particlisation
