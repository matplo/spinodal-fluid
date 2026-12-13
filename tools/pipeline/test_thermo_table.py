#!/usr/bin/env python3
"""Tests of the sampler thermodynamics table (sampler.thermo_table_path) and of the scenario eos entries that select it.

  python3 tools/pipeline/test_thermo_table.py [-v]

Environment: SPF_SAMPLE_BIN (path of spf_sample; default build/cpu-openmp/spf_sample or build/cpu-serial/spf_sample of this checkout; the C-level tests
are skipped when no binary exists).  Requires numpy; the dataset test also h5py.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "tools", "eos"))
import ingest  # noqa: E402
import pipeline_common as pc  # noqa: E402
import write_table  # noqa: E402

STEM_A = os.path.join(ROOT, "data", "eos", "test", "eos_two_phase_test")
STEM_B = os.path.join(ROOT, "data", "eos", "test", "eos_crossover_test")
SCENARIO = os.path.join(HERE, "scenarios", "e3_central_thermo2x2_sw4.json")


def find_sample_bin():
    p = os.environ.get("SPF_SAMPLE_BIN")
    if p:
        return p if os.path.exists(p) else None
    for preset in ("cpu-openmp", "cpu-serial"):
        c = os.path.join(ROOT, "build", preset, "spf_sample")
        if os.path.exists(c):
            return c
    return None


class Bilinear:
    """T and mu_B of a table by the bilinear rule of the C++ reader (clamp to the lattice and to the cold curve), from tools/eos/write_table.read_table."""

    def __init__(self, stem):
        h, a = write_table.read_table(stem)
        L = h["lattice"]
        self.h, self.a, self.L = h, a, L
        self.eps_s = L["m_N_GeV"] * L["rho_s_fm3"]

    def __call__(self, name, eps, rho):
        L, F = self.L, self.a[name]
        nx, ny = L["nx"], L["ny"]
        y = np.clip((rho / L["rho_s_fm3"] - L["y0"]) / L["dy"], 0, ny - 1)
        j = np.minimum(np.floor(y).astype(int), ny - 2)
        fy = y - j
        emin = (1 - fy) * self.a["eps_min"][j] + fy * self.a["eps_min"][j + 1]
        x = np.clip((np.maximum(eps, emin) / self.eps_s - L["x0"]) / L["dx"], 0, nx - 1)
        i = np.minimum(np.floor(x).astype(int), nx - 2)
        fx = x - i
        return (1 - fx) * (1 - fy) * F[i, j] + fx * (1 - fy) * F[i + 1, j] + (1 - fx) * fy * F[i, j + 1] + fx * fy * F[i + 1, j + 1]


def read_oscar(data):
    """Particle rows of an OSCAR2013 byte string as an array (comment lines dropped)."""
    rows = [l.split() for l in data.decode().splitlines() if l and not l.startswith("#")]
    return np.array([[float(x) for x in r] for r in rows])


def write_surface(base, tab, n=30):
    """Surface file of n time-like elements; T and mu_B from `tab`."""
    k = np.arange(n)
    eps = 0.14382 * (4.0 + 0.19 * (k % 13))
    rho = 0.153 * (1.6 + 0.11 * ((k * 5) % 17))
    v = 0.05 * (k % 7)
    u0 = np.sqrt(1 + v * v)
    ds0 = 40.0 + 3.0 * k
    rec = np.zeros((n, 16))
    rec[:, 0], rec[:, 1] = 5.0 + 0.01 * k, 0.1 * k
    rec[:, 4], rec[:, 5] = ds0, 0.2 * ds0 * v
    rec[:, 8], rec[:, 9] = u0, v
    rec[:, 12], rec[:, 13] = eps, rho
    rec[:, 14], rec[:, 15] = tab("T", eps, rho), tab("mu", eps, rho)
    rec.astype("<f8").tofile(base + ".surface.bin")
    with open(base + ".surface.json", "w") as fh:
        json.dump({"format_version": 1, "method": "isochronous", "dx": 1.0, "dt": 0.1, "event_id": 11, "n_elements": n,
                   "integrals": {"E": 1.0, "Px": 0.0, "Py": 0.0, "Pz": 0.0, "B": 1.0}}, fh)
    return rec


@unittest.skipUnless(find_sample_bin(), "spf_sample not built (set SPF_SAMPLE_BIN)")
class SamplerThermoTable(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.A, cls.B = Bilinear(STEM_A), Bilinear(STEM_B)
        cls.base = os.path.join(cls.tmp.name, "surf")
        cls.rec = write_surface(cls.base, cls.A)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_sample(self, name, *extra):
        out = os.path.join(self.tmp.name, name)
        cmd = [find_sample_bin(), "--surface", self.base, "--out", out, "sampler.n_samples=3", "sampler.seed=5", "sampler.threads=1"] + list(extra)
        r = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, OMP_PROC_BIND="false"))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        with open(os.path.join(out, "sampled.oscar"), "rb") as f:
            data = f.read()
        with open(os.path.join(out, "sampled.json")) as f:
            return data, json.load(f), out

    def assert_same_list(self, a, b):
        """Same particle list up to rounding: the surface written by Python differs from the C++ evaluation of the table in the last digit of T and mu_B
        (the exact bit-for-bit statements are tested in tests/test_sampler_thermo.cpp, where the surface is written by the library)."""
        x, y = read_oscar(a), read_oscar(b)
        self.assertEqual(x.shape, y.shape)
        np.testing.assert_allclose(x, y, rtol=1e-9, atol=1e-12)

    def test_default_and_own_table_identical(self):
        d0, j0, _ = self.run_sample("default")
        d1, j1, _ = self.run_sample("empty", 'sampler.thermo_table_path=""')
        d2, j2, _ = self.run_sample("own", 'sampler.thermo_table_path="%s"' % STEM_A)
        self.assertEqual(d0, d1)  # an empty key is the default (bit-identical)
        self.assert_same_list(d0, d2)  # (b): the fluid's own table changes nothing (to rounding, see assert_same_list)
        self.assertNotIn("thermo_table", j0["preparation"])
        self.assertLess(j2["preparation"]["thermo_table"]["max_abs_dT_GeV"], 1e-12)

    def test_other_table_values_and_summary(self):
        d0, _, _ = self.run_sample("default2")
        d1, j1, out = self.run_sample("other", 'sampler.thermo_table_path="%s"' % STEM_B)
        self.assertGreater(np.abs(read_oscar(d0) - read_oscar(d1)).max() if read_oscar(d0).shape == read_oscar(d1).shape else 1.0, 1e-6)
        t = j1["preparation"]["thermo_table"]
        eps, rho = self.rec[:, 12], self.rec[:, 13]
        T1, m1 = self.B("T", eps, rho), self.B("mu", eps, rho)
        dT, dm = T1 - self.rec[:, 14], m1 - self.rec[:, 15]
        u, ds = self.rec[:, 8:12], self.rec[:, 4:8]
        d0_ = u[:, 0] * ds[:, 0] - (u[:, 1:] * (-ds[:, 1:])).sum(1)  # u.dsigma
        w = eps * u[:, 0] * d0_
        self.assertAlmostEqual(t["mean_abs_dT_GeV"], np.abs(dT).mean(), delta=1e-12)
        self.assertAlmostEqual(t["max_abs_dT_GeV"], np.abs(dT).max(), delta=1e-12)
        self.assertAlmostEqual(t["mean_abs_dmu_B_GeV"], np.abs(dm).mean(), delta=1e-12)
        self.assertAlmostEqual(t["max_abs_dmu_B_GeV"], np.abs(dm).max(), delta=1e-12)
        self.assertAlmostEqual(t["energy_flux_weighted_mean_dT_GeV"], (w * dT).sum() / w.sum(), delta=1e-12)
        self.assertEqual(t["thermo_table_sha256"], self.B.h["sha256"])
        self.assertEqual(t["thermo_table_path"], STEM_B)
        self.assertGreater(np.abs(dT).max(), 1e-5)
        # the values the sampler used are those of the other table: sampling the surface written with that table gives the same particle list
        base_b = os.path.join(self.tmp.name, "surf_b")
        write_surface(base_b, self.B)
        old, self.base = self.base, base_b
        try:
            d2, _, _ = self.run_sample("viaB")
        finally:
            self.base = old
        self.assert_same_list(d1, d2)


class EosEntries(unittest.TestCase):
    def test_production_scenario_2x2(self):
        sc = pc.normalize_scenario(pc.load_scenario(SCENARIO))
        self.assertEqual(sc["eos"], ["table_two_phase", "two_phase_Tcrossover", "crossover_Ttwo_phase", "table_crossover"])
        self.assertEqual(len(set(sc["eos"])), 4)
        ent = {e["label"]: e for e in sc["eos_entries"]}
        self.assertEqual((ent["two_phase_Tcrossover"]["model"], ent["two_phase_Tcrossover"]["sampler_thermo_table"]), ("table_two_phase", "table_crossover"))
        self.assertEqual((ent["crossover_Ttwo_phase"]["model"], ent["crossover_Ttwo_phase"]["sampler_thermo_table"]), ("table_crossover", "table_two_phase"))
        self.assertEqual(ent["table_two_phase"]["sampler_thermo_table"], "")
        self.assertEqual(sc["eps_sw"], [4])
        self.assertEqual(sc["initial_states"], {"first": 0, "n": 200})
        self.assertEqual(sc["n_samples"], 5)
        self.assertEqual(len(ingest.scenario_state_ids(sc)), 200)

    def test_old_form_unchanged(self):
        e = pc.normalize_eos(["table_two_phase", "table_maxwell"])
        self.assertEqual([x["label"] for x in e], ["table_two_phase", "table_maxwell"])
        self.assertEqual([x["model"] for x in e], ["table_two_phase", "table_maxwell"])
        self.assertTrue(all(x["sampler_thermo_table"] == "" for x in e))
        smoke = pc.normalize_scenario(pc.load_scenario(os.path.join(HERE, "scenarios", "smoke_cpu.json")))
        self.assertEqual(smoke["eos"], ["table_two_phase", "table_maxwell"])

    def test_default_label_and_errors(self):
        e = pc.normalize_eos([{"model": "table_maxwell", "sampler_thermo_table": "table_crossover"}, {"model": "table_maxwell", "sampler_thermo_table": "/x/y/my_table.json"}])
        self.assertEqual([x["label"] for x in e], ["table_maxwell_Ts_crossover", "table_maxwell_Ts_my_table"])
        with self.assertRaises(ValueError):
            pc.normalize_eos(["table_two_phase", {"model": "table_two_phase", "label": "table_two_phase"}])  # duplicate label
        with self.assertRaises(ValueError):
            pc.normalize_eos([{"model": "table_two_phase", "label": "a b"}])
        with self.assertRaises(ValueError):
            pc.normalize_eos([{"model": "table_two_phase", "sampler_table": "x"}])  # unknown key
        with self.assertRaises(ValueError):
            pc.normalize_eos([{"label": "x"}])

    def test_seeds_differ_per_combination(self):
        sc = pc.normalize_scenario(pc.load_scenario(SCENARIO))
        seeds = {pc.config_seed(sc["seed"], l, 4) for l in sc["eos"]}
        self.assertEqual(len(seeds), 4)

    def test_command_line_and_config_record(self):
        import run_units
        sc = pc.load_scenario(SCENARIO)
        with tempfile.TemporaryDirectory() as d:
            args = argparse.Namespace(units_dir=None, task_index=0, task_count=1, gpus=None, fluid_per_gpu=None, sampler_threads=None, bin=None, no_retry=False)
            os.environ["SPF_PIPELINE_OSCAR"] = os.path.join(d, "particle_lists.oscar")
            P = run_units.Pipeline(sc, os.path.join(d, "w"), os.path.join(d, "o"), args)
            self.assertEqual(P.eos_labels, ["table_two_phase", "two_phase_Tcrossover", "crossover_Ttwo_phase", "table_crossover"])
            P.oscar = os.path.join(d, "particle_lists.oscar")
            argv = {l: P.config_args(l, 4.0, 0, 5, 1, d) for l in P.eos_labels}
            def keyval(a, key):
                return [x for x in a if x.startswith(key + "=")]
            self.assertEqual(keyval(argv["table_two_phase"], "sampler.thermo_table_path"), [])
            self.assertEqual(keyval(argv["table_crossover"], "sampler.thermo_table_path"), [])
            self.assertEqual(keyval(argv["two_phase_Tcrossover"], "eos.model"), ["eos.model=table_two_phase"])
            self.assertEqual(keyval(argv["two_phase_Tcrossover"], "sampler.thermo_table_path"), ['sampler.thermo_table_path="table_crossover"'])
            self.assertEqual(keyval(argv["crossover_Ttwo_phase"], "eos.model"), ["eos.model=table_crossover"])
            self.assertEqual(keyval(argv["crossover_Ttwo_phase"], "sampler.thermo_table_path"), ['sampler.thermo_table_path="table_two_phase"'])
            # the scenario stored in the dataset keeps "eos" = labels (readers) and the entries
            ra = P.root_attrs()
            self.assertEqual(ra["scenario"]["eos"], P.eos_labels)
            self.assertEqual(json.loads(ra["eos_labels"]), P.eos_labels)
            self.assertEqual(ra["scenario"]["eos_entries"][1]["sampler_thermo_table"], "table_crossover")
            for f in (P.logf, P.ujson, P.fail):
                f.close()

    def test_ingest_records_sampler_table(self):
        cfg = {"config": {"eos": {"model": "table_two_phase", "table_path": STEM_A}, "sampler": {"thermo_table_path": STEM_B}}}
        p, sha = ingest.thermo_table_info(cfg)
        self.assertEqual(p, STEM_B)
        self.assertEqual(sha, json.load(open(STEM_B + ".json"))["sha256"])
        self.assertEqual(ingest.thermo_table_info({"config": {"sampler": {"thermo_table_path": ""}}}), ("", ""))
        self.assertEqual(ingest.thermo_table_info({"sampler": {}}), ("", ""))

    def test_dataset_labels_and_entries(self):
        try:
            import h5py  # noqa: F401
        except ImportError:
            self.skipTest("h5py missing")
        import dataset as ds
        from test_pipeline import synthetic_event
        sc = pc.normalize_scenario(pc.load_scenario(SCENARIO))
        rng = np.random.default_rng(1)
        evs, cfgs = [], {}
        for i, l in enumerate(sc["eos"]):
            evs += [synthetic_event(s, l, i, 4, 0, rng) for s in range(2)]
            cfgs["%s_sw4" % l] = {"config_used": {"sampler": {"thermo_table_path": sc["eos_entries"][i]["sampler_thermo_table"]}}, "eos_label": l,
                                  "sampler_thermo_table": sc["eos_entries"][i]["sampler_thermo_table"]}
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "a.h5")
            ds.write_events(path, evs, cfgs, {"scenario": sc, "afterburner": {"mode": "off"}, "acceptance": ds.DEFAULT_ACCEPTANCE, "eos_labels": json.dumps(sc["eos"])})
            r = ds.Dataset(path)
            self.assertEqual(sorted(r.configs), sorted("%s_sw4" % l for l in sc["eos"]))
            for l in sc["eos"]:
                self.assertEqual(len(r.select(eos=l)), 2)  # selectable by label
            self.assertEqual([e["label"] for e in r.eos_entries()], sc["eos"])
            self.assertEqual(r.configs["two_phase_Tcrossover_sw4"]["sampler_thermo_table"], "table_crossover")


if __name__ == "__main__":
    unittest.main()
