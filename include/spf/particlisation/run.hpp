#pragma once
// One sampling job of a surface (decision S38): the Sampler, the corona hadrons, the OSCAR2013 file and the JSON summary.
// Shared by spf_sample (surface read from a file) and spf_collide (particlisation.sample_in_place: surface taken from host memory), so that both
// routes run the same code on the same records and give identical particle lists for the same sampler.seed.
#include "spf/config.hpp"
#include "spf/particlisation/sampler.hpp"

#include <string>

namespace spf::particlisation {

struct SamplingRun {
  nlohmann::json summary;  // content of <prefix>.json
  std::string oscar_path, json_path;
  int n_samples = 0, n_failed = 0;
  double seconds_preparation = 0, seconds_sampling = 0, seconds_write = 0;
  long long B_target = 0, Q_target = 0;
};

// Samples sampler.n_samples events of `surf` and writes <out_dir>/<sampler.output_prefix>.oscar and .json. `surface_label` is stored in the json
// ("surface"); `corona_file` is the corona OSCAR file of the event (read when sampler.corona = append and the sidecar reports n_corona > 0).
// Throws on an invalid surface or a corona count mismatch.
SamplingRun sample_surface_to_files(const Config& cfg, Surface surf, const std::string& surface_label, const std::string& corona_file,
                                    const std::string& out_dir);

}  // namespace spf::particlisation
