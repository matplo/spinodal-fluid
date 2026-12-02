// WP10d (decision S38): sampling in the fluid process (particlisation.sample_in_place) against the file route (spf_collide writes the surface,
// spf_sample reads it). Run as programs on a small Glauber-Gaussians event with the test table (data/eos/test), thermal corona.
#include <doctest/doctest.h>

#include "spf/config.hpp"

#include <sys/wait.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

namespace {
namespace fs = std::filesystem;

std::string slurp(const std::string& p) {
  std::ifstream in(p, std::ios::binary);
  REQUIRE(in.good());
  return std::string(std::istreambuf_iterator<char>(in), {});
}

int sh(const std::string& cmd) {
  const int st = std::system(cmd.c_str());
  return WIFEXITED(st) ? WEXITSTATUS(st) : -1;
}
}  // namespace

TEST_CASE("P1 in-place sampling is byte-identical to the file route") {
  const std::string d = (fs::temp_directory_path() / "spf_wp10d_p1").string();
  fs::remove_all(d);
  fs::create_directories(d);
  const std::string table = std::string(SPF_SOURCE_DIR) + "/data/eos/test/eos_two_phase_test";
  const std::string common = std::string(" ic.generator=glauber_gaussians ic.e_lab_gev=3 eos.model=table_two_phase eos.table_path=") + table +
                             " grid.dx_fm=0.5 grid.Lx_fm=24 grid.Ly_fm=24 grid.Lz_fm=24 run.n_events=1 particlisation.corona.mode=thermal";
  const std::string smp = " sampler.n_samples=4 sampler.seed=99";
  const std::string cf = std::string(" --config ") + SPF_SOURCE_DIR + "/config/collisions/common.json";
  // in place, surface file also written for the comparison
  REQUIRE(sh(std::string("\"") + SPF_COLLIDE_EXE + "\" --out " + d + "/a" + cf + common + smp + " particlisation.keep_surface_file=true > " + d + "/a.log 2>&1") == 0);
  const std::string ev = d + "/a/event_000/";
  REQUIRE(fs::exists(ev + "sampled.oscar"));
  REQUIRE(fs::exists(ev + "event_000.surface.bin"));
  REQUIRE(sh(std::string("\"") + SPF_SAMPLE_EXE + "\" --surface " + ev + "event_000 --out " + d + "/b" + smp + " > " + d + "/b.log 2>&1") == 0);
  const std::string a = slurp(ev + "sampled.oscar"), b = slurp(d + "/b/sampled.oscar");
  CHECK(a.size() > 1000);  // non-trivial: a baryon-rich event
  CHECK(a == b);
  // default of the in-place mode: no surface file
  REQUIRE(sh(std::string("\"") + SPF_COLLIDE_EXE + "\" --out " + d + "/c" + cf + common + smp + " > " + d + "/c.log 2>&1") == 0);
  CHECK(!fs::exists(d + "/c/event_000/event_000.surface.bin"));
  REQUIRE(fs::exists(d + "/c/event_000/sampled.oscar"));
  // two fluid runs agree bit by bit only on a deterministic backend (Serial); OpenMP reductions and atomics change the last digits from run to run
  const std::string sum = slurp(d + "/c/event_000/summary.json");
  if (sum.find("\"backend\": \"Serial\"") != std::string::npos) CHECK(slurp(d + "/c/event_000/sampled.oscar") == a);
  else MESSAGE("backend is not Serial: second fluid run compared only for existence");
  fs::remove_all(d);
}
