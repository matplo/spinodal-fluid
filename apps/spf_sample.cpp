// WP10b: Cooper-Frye particle sampler.
//   spf_sample --surface BASE [--out DIR] [--config FILE] [--override FILE]... [key=value ...]
// Reads <BASE>.surface.bin/.json (docs/particlisation_format.md) and writes <DIR>/<sampler.output_prefix>.oscar (OSCAR2013, one event block per
// sample) and <DIR>/<sampler.output_prefix>.json (per-sample summaries, preparation report, effective configuration is in config_used.json).
#include "spf/config.hpp"
#include "spf/particlisation/run.hpp"
#include "spf/particlisation/sampler.hpp"
#include "spf/types.hpp"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  Kokkos::ScopeGuard guard(argc, argv);
  std::string defaults = SPF_DEFAULT_CONFIG, out = "out_sample", surface;
  std::vector<std::string> override_files, assignments;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--config" && i + 1 < argc) defaults = argv[++i];
    else if (a == "--override" && i + 1 < argc) override_files.push_back(argv[++i]);
    else if (a == "--out" && i + 1 < argc) out = argv[++i];
    else if (a == "--surface" && i + 1 < argc) surface = argv[++i];
    else if (a.find('=') != std::string::npos && a.rfind("--", 0) != 0) assignments.push_back(a);
    else {
      std::cerr << "usage: spf_sample --surface BASE [--out DIR] [--config FILE] [--override FILE]... [key=value ...]\nunrecognised argument: " << a << "\n";
      return 2;
    }
  }
  try {
    namespace sp = spf::particlisation;
    spf::Config cfg = spf::Config::from_file(defaults);
    for (const auto& f : override_files) cfg.merge_file(f);
    for (const auto& s : assignments) cfg.set_from_string(s);
    if (surface.empty()) surface = cfg.get<std::string>("sampler.surface");
    if (surface.empty()) throw spf::ConfigError("no surface: pass --surface BASE or set sampler.surface");
    cfg.echo(out);
    if (const int th = cfg.get<int>("sampler.threads"); th > 0) sp::set_threads(th);
    const auto run = sp::sample_surface_to_files(cfg, sp::read_surface(surface), surface, sp::corona_path(surface), out);
    const std::string prefix = out + "/" + cfg.get<std::string>("sampler.output_prefix");
    std::printf("spf_sample: %d samples (%d failed), prep %.2f s, sampling %.2f s, B_target %lld, Q_target %lld -> %s.oscar\n", run.n_samples, run.n_failed,
                run.seconds_preparation, run.seconds_sampling, run.B_target, run.Q_target, prefix.c_str());
    const int nfail = run.n_failed;
    return nfail ? 3 : 0;
  } catch (const std::exception& e) {
    std::cerr << "spf_sample: " << e.what() << "\n";
    return 1;
  }
}
