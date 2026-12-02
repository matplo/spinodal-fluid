#include "spf/particlisation/thermal_table.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

namespace spf::particlisation {

namespace {
const double kPi = 3.14159265358979323846;

// Chebyshev nodes of the first kind and the values T_j(x) by recurrence.
void cheb_t(double x, int n, double* t) {
  t[0] = 1.0;
  if (n > 1) t[1] = x;
  for (int j = 2; j < n; ++j) t[j] = 2.0 * x * t[j - 1] - t[j - 2];
}

// Deterministic points strictly between the nodes (golden-ratio sequence).
double frac(double a) { return a - std::floor(a); }
}  // namespace

NucleonTable::NucleonTable(const NucleonTableParams& p) : p_(p) {
  if (p.degree < 2 || p.degree > 40) throw std::invalid_argument("NucleonTable: degree must be in 2 ... 40");
  u0_ = std::log(p.T_lo);
  v0_ = std::log(p.rho_lo);
  nu_ = std::max(1, static_cast<int>(std::ceil((std::log(p.T_hi) - u0_) / p.hu - 1e-12)));
  nv_ = std::max(1, static_cast<int>(std::ceil((std::log(p.rho_hi) - v0_) / p.hv - 1e-12)));
  patches_.reset(new Patch[static_cast<std::size_t>(nu_) * nv_]);
}

bool NucleonTable::locate(double T, double rho, int& iu, int& iv, double& x, double& y) const {
  if (!(T >= p_.T_lo) || !(T < p_.T_hi) || !(rho >= p_.rho_lo) || !(rho < p_.rho_hi)) return false;
  const double u = std::log(T) - u0_, v = std::log(rho) - v0_;
  iu = std::min(static_cast<int>(u / p_.hu), nu_ - 1);
  iv = std::min(static_cast<int>(v / p_.hv), nv_ - 1);
  x = 2.0 * (u - iu * p_.hu) / p_.hu - 1.0;
  y = 2.0 * (v - iv * p_.hv) / p_.hv - 1.0;
  return true;
}

void NucleonTable::fill(Patch& pt, int iu, int iv) const {
  const int n = p_.degree;
  std::vector<double> xs(n);
  for (int a = 0; a < n; ++a) xs[a] = std::cos(kPi * (a + 0.5) / n);
  std::vector<double> fw(static_cast<std::size_t>(n) * n), fq(static_cast<std::size_t>(n) * n);
  auto point = [&](double x, double y, double& w, double& q, double& nnb_exact, double& rho, double& T) {
    const double u = u0_ + iu * p_.hu + 0.5 * p_.hu * (x + 1.0), v = v0_ + iv * p_.hv + 0.5 * p_.hv * (y + 1.0);
    T = std::exp(u);
    rho = std::exp(v);
    const MuSolve ms = solve_mu_net_density(p_.m, p_.g, T, rho, p_.st, p_.quad_nodes, p_.m, 1e-13);
    if (ms.status == 2) { w = q = nnb_exact = std::nan(""); return; }
    w = (ms.mu - p_.m) / T;
    nnb_exact = thermal_density(p_.m, p_.g, T, -ms.mu, p_.st, p_.quad_nodes);
    q = std::log(std::max(nnb_exact, 1e-300));
  };
  bool ok = true;
  for (int a = 0; a < n && ok; ++a)
    for (int b = 0; b < n; ++b) {
      double w, q, nb, rho, T;
      point(xs[a], xs[b], w, q, nb, rho, T);
      if (!std::isfinite(w) || !std::isfinite(q)) { ok = false; break; }
      fw[static_cast<std::size_t>(a) * n + b] = w;
      fq[static_cast<std::size_t>(a) * n + b] = q;
    }
  pt.cw.assign(static_cast<std::size_t>(n) * n, 0.0);
  pt.cq.assign(static_cast<std::size_t>(n) * n, 0.0);
  if (ok) {
    std::vector<double> tj(n);
    std::vector<double> Tx(static_cast<std::size_t>(n) * n);  // Tx[a * n + j] = T_j(x_a)
    for (int a = 0; a < n; ++a) cheb_t(xs[a], n, &Tx[static_cast<std::size_t>(a) * n]);
    for (int j = 0; j < n; ++j)
      for (int k = 0; k < n; ++k) {
        double sw = 0, sq = 0;
        for (int a = 0; a < n; ++a)
          for (int b = 0; b < n; ++b) {
            const double tt = Tx[static_cast<std::size_t>(a) * n + j] * Tx[static_cast<std::size_t>(b) * n + k];
            sw += fw[static_cast<std::size_t>(a) * n + b] * tt;
            sq += fq[static_cast<std::size_t>(a) * n + b] * tt;
          }
        const double f = (2.0 / n) * (2.0 / n) * (j == 0 ? 0.5 : 1.0) * (k == 0 ? 0.5 : 1.0);
        pt.cw[static_cast<std::size_t>(j) * n + k] = f * sw;
        pt.cq[static_cast<std::size_t>(j) * n + k] = f * sq;
      }
    // validation between the nodes
    std::vector<double> tx(n), ty(n);
    double emu = 0, enb = 0;
    const int nt = 16;
    for (int s = 0; s < nt && ok; ++s) {
      const double x = 2.0 * frac(0.5 + 0.6180339887498949 * (s + 1) * 1.37) - 1.0, y = 2.0 * frac(0.3 + 0.7548776662466927 * (s + 1) * 1.11) - 1.0;
      double w, q, nb, rho, T;
      point(x, y, w, q, nb, rho, T);
      cheb_t(x, n, tx.data());
      cheb_t(y, n, ty.data());
      double wi = 0, qi = 0;
      for (int j = 0; j < n; ++j)
        for (int k = 0; k < n; ++k) {
          wi += pt.cw[static_cast<std::size_t>(j) * n + k] * tx[j] * ty[k];
          qi += pt.cq[static_cast<std::size_t>(j) * n + k] * tx[j] * ty[k];
        }
      const double mu = p_.m + T * wi;
      const double net = thermal_density(p_.m, p_.g, T, mu, p_.st, p_.quad_nodes) - thermal_density(p_.m, p_.g, T, -mu, p_.st, p_.quad_nodes);
      emu = std::max(emu, std::fabs(net / rho - 1.0));
      enb = std::max(enb, std::fabs(std::exp(qi) - nb) / (rho + nb));
    }
    pt.err_mu = emu;
    pt.err_nb = enb;
    // validity needs a safety margin: the 16 test points are a sample, the table must stay below tol at every other point
    pt.valid_mu = emu <= 0.3 * p_.tol;
    pt.valid_nb = enb <= 0.3 * p_.tol;
  }
  built_.fetch_add(1);
  if (!pt.valid_mu || !pt.valid_nb) invalid_.fetch_add(1);
  if (pt.valid_mu && pt.valid_nb) {  // bound of the patches that are used
    double cur = maxerr_.load();
    const double e = std::max(pt.err_mu, pt.err_nb);
    while (e > cur && !maxerr_.compare_exchange_weak(cur, e)) {}
  }
}

const NucleonTable::Patch* NucleonTable::patch(int iu, int iv) const {
  Patch& pt = patches_[static_cast<std::size_t>(iu) * nv_ + iv];
  std::call_once(pt.once, [&] { fill(pt, iu, iv); });
  return &pt;
}

bool NucleonTable::eval(double T, double rho, double& mu, double& ln_nbar, double* err) const {
  int iu, iv;
  double x, y;
  if (!locate(T, rho, iu, iv, x, y)) return false;
  const Patch* pt = patch(iu, iv);
  if (!pt->valid_mu || !pt->valid_nb) return false;
  const int n = p_.degree;
  double tx[64], ty[64];
  cheb_t(x, n, tx);
  cheb_t(y, n, ty);
  double w = 0, q = 0;
  for (int j = 0; j < n; ++j) {
    double rw = 0, rq = 0;
    const double* cw = &pt->cw[static_cast<std::size_t>(j) * n];
    const double* cq = &pt->cq[static_cast<std::size_t>(j) * n];
    for (int k = 0; k < n; ++k) { rw += cw[k] * ty[k]; rq += cq[k] * ty[k]; }
    w += rw * tx[j];
    q += rq * tx[j];
  }
  mu = p_.m + T * w;
  ln_nbar = q;
  if (err) *err = std::max(pt->err_mu, pt->err_nb);
  return true;
}

bool NucleonTable::eval_mu(double T, double rho, double& mu, double* err) const {
  int iu, iv;
  double x, y;
  if (!locate(T, rho, iu, iv, x, y)) return false;
  const Patch* pt = patch(iu, iv);
  if (!pt->valid_mu) return false;
  const int n = p_.degree;
  double tx[64], ty[64];
  cheb_t(x, n, tx);
  cheb_t(y, n, ty);
  double w = 0;
  for (int j = 0; j < n; ++j) {
    double rw = 0;
    const double* cw = &pt->cw[static_cast<std::size_t>(j) * n];
    for (int k = 0; k < n; ++k) rw += cw[k] * ty[k];
    w += rw * tx[j];
  }
  mu = p_.m + T * w;
  if (err) *err = pt->err_mu;
  return true;
}

bool NucleonTable::probe(double T, double rho, double& err_mu, double& err_nb, bool& valid_mu, bool& valid_nb) const {
  int iu, iv;
  double x, y;
  if (!locate(T, rho, iu, iv, x, y)) return false;
  const Patch* pt = patch(iu, iv);
  err_mu = pt->err_mu;
  err_nb = pt->err_nb;
  valid_mu = pt->valid_mu;
  valid_nb = pt->valid_nb;
  return true;
}

double NucleonTable::max_error() const { return maxerr_.load(); }

std::shared_ptr<const NucleonTable> NucleonTable::get(const NucleonTableParams& p) {
  static std::mutex mtx;
  static std::vector<std::shared_ptr<const NucleonTable>> cache;
  std::lock_guard<std::mutex> lk(mtx);
  for (const auto& t : cache)
    if (t->params() == p) return t;
  cache.push_back(std::make_shared<const NucleonTable>(p));
  return cache.back();
}

DensityTable1D::DensityTable1D(double m, double g, Stat st, int quad_nodes, double T_lo, double T_hi, double hu, int degree, double tol) {
  u0_ = std::log(T_lo);
  hu_ = hu;
  n_ = degree;
  np_ = std::max(1, static_cast<int>(std::ceil((std::log(T_hi) - u0_) / hu - 1e-12)));
  c_.assign(static_cast<std::size_t>(np_) * n_, 0.0);
  ok_.assign(np_, 0);
  std::vector<double> xs(n_), tx(n_);
  for (int a = 0; a < n_; ++a) xs[a] = std::cos(kPi * (a + 0.5) / n_);
  for (int p = 0; p < np_; ++p) {
    auto dens = [&](double x) { return thermal_density(m, g, std::exp(u0_ + p * hu + 0.5 * hu * (x + 1.0)), 0.0, st, quad_nodes); };
    std::vector<double> f(n_);
    for (int a = 0; a < n_; ++a) f[a] = std::log(std::max(dens(xs[a]), 1e-300));
    for (int j = 0; j < n_; ++j) {
      double s = 0;
      for (int a = 0; a < n_; ++a) s += f[a] * std::cos(j * kPi * (a + 0.5) / n_);
      c_[static_cast<std::size_t>(p) * n_ + j] = (2.0 / n_) * (j == 0 ? 0.5 : 1.0) * s;
    }
    double e = 0;
    for (int s = 0; s < 8; ++s) {
      const double x = 2.0 * frac(0.5 + 0.6180339887498949 * (s + 1) * 1.37) - 1.0;
      cheb_t(x, n_, tx.data());
      double qi = 0;
      for (int j = 0; j < n_; ++j) qi += c_[static_cast<std::size_t>(p) * n_ + j] * tx[j];
      const double ex = dens(x);
      e = std::max(e, std::fabs(std::exp(qi) - ex) / ex);
    }
    maxerr_ = std::max(maxerr_, e);
    ok_[p] = e <= tol;
    if (!ok_[p]) all_valid_ = false;
  }
}

bool DensityTable1D::eval(double T, double& n) const {
  if (!(T > 0)) return false;
  const double u = std::log(T) - u0_;
  if (u < 0) return false;
  const int p = static_cast<int>(u / hu_);
  if (p >= np_ || !ok_[p]) return false;
  const double x = 2.0 * (u - p * hu_) / hu_ - 1.0;
  double tx[64];
  cheb_t(x, n_, tx);
  double q = 0;
  for (int j = 0; j < n_; ++j) q += c_[static_cast<std::size_t>(p) * n_ + j] * tx[j];
  n = std::exp(q);
  return true;
}

}  // namespace spf::particlisation
