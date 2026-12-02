#include "spf/particlisation/run.hpp"

#include <chrono>
#include <cmath>
#include <fstream>
#include <stdexcept>

namespace spf::particlisation {

SamplingRun sample_surface_to_files(const Config& cfg, Surface surf, const std::string& surface_label, const std::string& corona_file,
                                    const std::string& out_dir) {
  using clock = std::chrono::steady_clock;
  auto secs = [](clock::time_point a, clock::time_point b) { return std::chrono::duration<double>(b - a).count(); };
  if (!surf.meta.contains("n_elements") || static_cast<std::size_t>(surf.meta["n_elements"].get<long long>()) != surf.size())
    throw SurfaceError("surface record count does not match n_elements");
  for (double v : surf.rec)
    if (!std::isfinite(v)) throw SurfaceError("non-finite value in the surface records");
  const auto t0 = clock::now();
  Sampler sampler(SamplerOptions::from_config(cfg), std::move(surf), make_species_set(cfg));
  const auto t1 = clock::now();
  const int n = cfg.get<int>("sampler.n_samples");
  auto res = sampler.sample_all(n);
  const std::string corona_mode = cfg.get<std::string>("sampler.corona");
  if (corona_mode != "append" && corona_mode != "omit") throw ConfigError("sampler.corona must be 'append' or 'omit', got '" + corona_mode + "'");
  long n_corona_sidecar = 0;
  {
    const auto& m = sampler.surface().meta;
    if (m.contains("corona") && m["corona"].is_object() && m["corona"].contains("n_corona")) n_corona_sidecar = m["corona"]["n_corona"].get<long>();
  }
  std::vector<Particle> corona;
  if (corona_mode == "append" && n_corona_sidecar > 0) {
    corona = read_corona_oscar(corona_file);
    if (static_cast<long>(corona.size()) != n_corona_sidecar)
      throw std::runtime_error("corona file holds " + std::to_string(corona.size()) + " hadrons, the surface sidecar reports " + std::to_string(n_corona_sidecar));
    for (auto& r : res) append_corona(r, corona);
  }
  const auto t2 = clock::now();
  SamplingRun R;
  const std::string prefix = out_dir + "/" + cfg.get<std::string>("sampler.output_prefix");
  R.oscar_path = prefix + ".oscar";
  R.json_path = prefix + ".json";
  {
    std::ofstream os(R.oscar_path);
    if (!os) throw std::runtime_error("cannot open " + R.oscar_path);
    write_oscar2013(os, res, "spf_sample (spinodal-fluid WP10b)");
  }
  const auto t3 = clock::now();
  R.seconds_preparation = secs(t0, t1);
  R.seconds_sampling = secs(t1, t2);
  R.seconds_write = secs(t2, t3);
  nlohmann::json& j = R.summary;
  j["surface"] = surface_label;
  j["preparation"] = sampler.report().to_json();
  j["threads"] = max_threads();
  j["seconds_preparation"] = R.seconds_preparation;
  j["seconds_sampling"] = R.seconds_sampling;
  j["corona"] = {{"mode", corona_mode}, {"n_corona_sidecar", n_corona_sidecar}, {"n_appended", corona.size()}};
  j["samples"] = nlohmann::json::array();
  for (auto& r : res) {
    j["samples"].push_back(r.summary);
    if (!r.ok) ++R.n_failed;
  }
  R.n_samples = n;
  R.B_target = sampler.report().B_target;
  R.Q_target = sampler.report().Q_target;
  std::ofstream(R.json_path) << j.dump(2) << "\n";
  return R;
}

}  // namespace spf::particlisation
