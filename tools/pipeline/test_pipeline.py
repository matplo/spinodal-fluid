#!/usr/bin/env python3
"""Tests P2 - P5 of the dataset pipeline (WP10d) and the unit tests of the seed and split rules.

  python3 tools/pipeline/test_pipeline.py [-v]

Environment: SPF_PIPELINE_BIN (directory with spf_collide, enables P2), SPF_PIPELINE_OSCAR (OSCAR2013 file with >= 3 events of a 3 A GeV SMASH run, needed
for P2), OMNILEARNED_SRC (path of the fork's src/ directory; with torch installed the fork's own loader is used in P5, otherwise the reader
reimplementation in this file; the test prints which one ran). Requires numpy and h5py.
"""
import glob
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dataset as ds  # noqa: E402
import export_omnilearned as ex  # noqa: E402
import pipeline_common as pc  # noqa: E402


def synthetic_event(state, eos, eos_id, eps, sample, rng, n=None):
    n = n if n is not None else int(rng.integers(20, 60))
    pdg = rng.choice([2212, 2112, 211, -211, 111, 321, -321, -2212], size=n, p=[.25, .25, .15, .15, .1, .04, .03, .03]).astype(np.int32)
    m = np.where(np.abs(pdg) > 1000, 0.938, np.where(np.abs(pdg) == 321, 0.494, 0.138))
    p = rng.normal(0, 0.4, size=(n, 3))
    E = np.sqrt((p ** 2).sum(1) + m ** 2)
    part = {"px": p[:, 0], "py": p[:, 1], "pz": p[:, 2], "E": E, "mass": m, "pdg": pdg,
            "charge": np.where(np.isin(pdg, [2212, 211, 321]), 1, np.where(np.isin(pdg, [-2212, -211, -321]), -1, 0)).astype(np.int32),
            "baryon": pc.baryon_number_vec(pdg), "origin": rng.integers(0, 3, size=n).astype(np.int32)}
    e = {k: 0 for k in ds.EVENT_COLUMNS}
    e.update(state_id=state, eos_id=eos_id, eps_sw=eps, e_lab_gev=3.0, impact_fm=0.0, sample=sample, seed=pc.sample_seed(1, state, eos, eps, sample),
          split=pc.split_of_state(state), surface_closed=1, n_total=n, n_thermal=int((part["origin"] == 0).sum()), n_corona=int((part["origin"] == 1).sum()),
          n_afterburner=int((part["origin"] == 2).sum()), B_net=int(part["baryon"].sum()), Q_net=int(part["charge"].sum()),
          truth_mom5_max=1.5 + state, truth_mom7_max=2.5, truth_enh5=3.0, truth_enh7=4.0, truth_clumps_max=2, truth_clumps_end=1, truth_t_end_fm=4.3,
          truth_t_fluid_end_fm=float("nan"))
    for name, code in pc.MULT_PDG.items():
        e[name] = int((pdg == code).sum())
    e["eos_label"] = eos
    e["unit"] = "s%05d_%s_sw%s" % (state, eos, pc.eps_tag(eps))
    e["particles"] = part
    return e


SCEN = {"name": "synthetic", "eos": ["table_two_phase", "table_maxwell"], "eps_sw": [3, 4], "energy_gev": 3.0, "seed": 1,
        "split": {"rule": "hash", "seed": 1, "fractions": [0.7, 0.15, 0.15]}}


def make_unit_files(folder, states, rng):
    files = []
    for s in states:
        for ei, e in enumerate(SCEN["eos"]):
            for x in SCEN["eps_sw"]:
                evs = [synthetic_event(s, e, ei, x, k, rng) for k in range(3)]
                p = os.path.join(folder, "u_%d_%s_%g.h5" % (s, e, x))
                ds.write_events(p, evs, {"%s_sw%s" % (e, pc.eps_tag(x)): {"config_used": {"a": 1}, "eos_table_sha256": "abc"}},
                                {"scenario": SCEN, "afterburner": {"mode": "off"}, "acceptance": ds.DEFAULT_ACCEPTANCE})
                files.append(p)
    return files


class SeedAndSplitRules(unittest.TestCase):
    def test_python_derive_seed_matches_cpp(self):
        # sample 0 of event 0 for sampler.seed = 4242, measured in the sampler summary of a collision run (samples[0].seed)
        self.assertEqual(pc.derive_seed(4242, 0, 0), 11616691006767344255)
        self.assertEqual(pc.derive_seed(4242, 0, 1), 3741524634985903965)
        self.assertEqual(pc.derive_seed(4242, 0, 2), 6448441746386732052)

    def test_seeds_independent_between_configurations(self):
        seen = {}
        for s in range(20):
            for e in ("table_two_phase", "table_maxwell", "crossover"):
                for x in (2, 3, 4, 5):
                    for k in range(10):
                        v = pc.sample_seed(1, s, e, x, k)
                        self.assertNotIn(v, seen)
                        seen[v] = (s, e, x, k)
        self.assertEqual(len(seen), 20 * 3 * 4 * 10)
        self.assertNotEqual(pc.sample_seed(1, 0, "a", 4, 0), pc.sample_seed(2, 0, "a", 4, 0))


class P3RoundTrip(unittest.TestCase):
    def test_round_trip(self):
        rng = np.random.default_rng(5)
        with tempfile.TemporaryDirectory() as d:
            evs = [synthetic_event(s, "table_two_phase", 0, 4, k, rng) for s in range(4) for k in range(3)]
            p = os.path.join(d, "a.h5")
            ds.write_events(p, evs, {"table_two_phase_sw4": {"config_used": {"x": [1, 2]}, "eos_table_sha256": "deadbeef", "code_version": "v1"}},
                            {"scenario": SCEN, "afterburner": {"mode": "off"}, "acceptance": ds.DEFAULT_ACCEPTANCE})
            r = ds.Dataset(p)
            self.assertEqual(len(r), len(evs))
            n_checked = 0
            for i, e in enumerate(evs):
                q = r.event(i, "all")
                self.assertEqual(len(q["px"]), e["n_total"])
                self.assertEqual(int(q["baryon"].sum()), e["B_net"])
                self.assertEqual(int(q["charge"].sum()), e["Q_net"])
                self.assertEqual(int(r.table["B_net"][i]), e["B_net"])
                self.assertEqual(int(r.table["Q_net"][i]), e["Q_net"])
                for k in ds.PARTICLE_INTS:
                    np.testing.assert_array_equal(q[k], e["particles"][k])
                for k in ds.PARTICLE_FLOATS:
                    np.testing.assert_array_equal(q[k], e["particles"][k].astype(np.float32))
                self.assertEqual(int(r.table["seed"][i]), e["seed"])
                n_checked += 1
            self.assertEqual(r.table["eos_label"][0], "table_two_phase")
            self.assertEqual(json.loads(r.configs["table_two_phase_sw4"]["config_used"]), {"x": [1, 2]})
            self.assertEqual(r.configs["table_two_phase_sw4"]["eos_table_sha256"], "deadbeef")
            print("[P3] %d events, particles, B and Q per sample, seeds and metadata equal after the round trip" % n_checked)

    def test_views(self):
        rng = np.random.default_rng(6)
        with tempfile.TemporaryDirectory() as d:
            evs = [synthetic_event(0, "table_two_phase", 0, 4, k, rng, n=400) for k in range(2)]
            p = os.path.join(d, "a.h5")
            ds.write_events(p, evs, {"c": {}}, {"scenario": SCEN, "afterburner": {"mode": "off"}, "acceptance": ds.DEFAULT_ACCEPTANCE})
            r = ds.Dataset(p)
            v = r.event(0, "detectable")
            self.assertTrue(np.all(~np.isin(v["pdg"], [2112, -2112, 111])))
            pt = np.hypot(v["px"], v["py"])
            self.assertTrue(np.all((pt >= 0.05 - 1e-6) & (pt <= 3.0 + 1e-6)))
            self.assertTrue(np.all(np.abs(ds.rapidity(v["E"], v["pz"])) <= 1.0 + 1e-6))
            self.assertLess(len(v["px"]), len(r.event(0, "all")["px"]))
            w = r.event(0, "detectable", y_max=0.3)
            self.assertLess(len(w["px"]), len(v["px"]))


class P4Split(unittest.TestCase):
    def test_no_state_in_two_splits(self):
        rng = np.random.default_rng(7)
        with tempfile.TemporaryDirectory() as d:
            files = make_unit_files(d, range(40), rng)
            merged = []
            for c in range(0, 40, 10):
                sub = [f for f in files if int(os.path.basename(f).split("_")[1]) in range(c, c + 10)]
                out = os.path.join(d, "chunk%d.h5" % c)
                ds.merge_files(sub, out)
                merged.append(ds.Dataset(out))
            where = {}
            for m in merged:
                for s, sp in zip(m.table["state_id"], m.table["split"]):
                    where.setdefault(int(s), set()).add(int(sp))
            self.assertEqual(len(where), 40)
            self.assertTrue(all(len(v) == 1 for v in where.values()))
            counts = np.bincount([next(iter(v)) for v in where.values()], minlength=3)
            print("[P4] 40 states x 2 EoS x 2 eps_sw x 3 samples in 4 chunks: states per split (train/val/test) = %s, no state in two splits" % counts.tolist())
            # rank rule: quotas, every split non-empty for 10 states
            rk = pc.split_rank(range(10), (0.7, 0.15, 0.15), 1)
            self.assertEqual(sorted(np.bincount(list(rk.values()), minlength=3).tolist()), [1, 2, 7])
            self.assertEqual(pc.split_rank(range(10), (0.7, 0.15, 0.15), 1), rk)  # deterministic
            self.assertNotEqual(pc.split_rank(range(10), (0.7, 0.15, 0.15), 2), rk)


def read_like_fork(folder):
    """Reimplementation of the fork's reader (omnilearned.dataloader: _prepare_locked + HEPDataset._sample, use_pid, use_cond) without torch."""
    import h5py
    files = sorted(glob.glob(os.path.join(folder, "*.h5")) + glob.glob(os.path.join(folder, "*.hdf5")))
    out = []
    for fn in files:
        with h5py.File(fn) as f:
            assert "data" in f and "pid" in f
            assert f["data"].ndim == 3 and f["data"].shape[-1] >= 3 and len(f["pid"]) == len(f["data"])
            for row in range(len(f["data"])):
                x = np.asarray(f["data"][row], dtype=np.float32)
                mask = x[:, 2] != 0
                x = x[mask]
                pid_idx = 4 % x.shape[-1]
                out.append({"y": float(f["pid"][row]), "X": x[:, [i for i in range(x.shape[-1]) if i != pid_idx]], "pid": x[:, pid_idx].astype(np.int64),
                            "cond": np.asarray(f["global"][row], dtype=np.float32) if "global" in f else None})
    return out


class P5OmniLearned(unittest.TestCase):
    def test_export_and_read(self):
        rng = np.random.default_rng(8)
        with tempfile.TemporaryDirectory() as d:
            files = make_unit_files(d, range(10), rng)
            chunk = os.path.join(d, "chunk0.h5")
            ds.merge_files(files, chunk)
            root = os.path.join(d, "omni")
            meta = ex.export([chunk], root, "custom", view="detectable", label="eos")
            reader, n_read = "reimplementation of the fork reader (no torch here)", 0
            src = os.environ.get("OMNILEARNED_SRC")
            loader = None
            if src:
                sys.path.insert(0, src)
                try:
                    import torch  # noqa: F401
                    from omnilearned.dataloader import load_data
                    loader = load_data
                except Exception as exn:  # noqa: BLE001
                    print("[P5] the fork's loader cannot be imported (%s); using the reimplementation" % exn)
            total = 0
            for split in pc.SPLIT_NAMES:
                folder = os.path.join(root, "custom", split)
                files_s = glob.glob(os.path.join(folder, "*.h5"))
                if not files_s:
                    continue
                ev = read_like_fork(folder)
                total += len(ev)
                for e in ev:
                    self.assertTrue(np.all(e["pid"] >= 1) and np.all(e["pid"] <= ex.PID_DIM - 1))  # 0 is padding, ids 1..8
                    self.assertEqual(e["X"].shape[1], 4)
                if loader is not None:
                    dl = loader("custom", root, batch=8, dataset_type=split, distributed=False, use_cond=True, use_pid=True, pid_idx=4, shuffle=False, check_remote=False)
                    batch = next(iter(dl))
                    self.assertIn("X", batch)
                    reader = "the fork's own omnilearned.dataloader.load_data"
                    n_read += sum(len(b) for b in [batch["y"]])
            r = ds.Dataset(chunk)
            self.assertEqual(total, len(r))
            # species separation: protons, pbar, pi+-, K+-, n distinct ids
            f = ex.event_features({"px": np.array([.3] * 7), "py": np.array([.1] * 7), "pz": np.array([.2] * 7), "E": np.array([1.] * 7),
                                   "pdg": np.array([2212, -2212, 211, -211, 321, -321, 2112])}, "rapidity")
            self.assertEqual(f[:, 4].tolist(), [1, 2, 3, 4, 5, 6, 7])
            print("[P5] exported %d events (view detectable, label eos); read with %s" % (total, reader))


class P2Resume(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("SPF_PIPELINE_BIN") and os.environ.get("SPF_PIPELINE_OSCAR"), "needs SPF_PIPELINE_BIN and SPF_PIPELINE_OSCAR")
    def test_kill_and_restart(self):
        scen = {"name": "p2", "energy_gev": 3.0, "eos": ["table_two_phase", "table_maxwell"], "eps_sw": [4], "corona": "core_corona", "n_samples": 2,
                "initial_states": {"ids": [0, 1, 2]}, "smash": {"oscar_path": os.environ["SPF_PIPELINE_OSCAR"]}, "afterburner": {"mode": "off"}, "seed": 1,
                "chunk_states": 3, "spf": {"overrides": [os.environ.get("SPF_PIPELINE_DX", "grid.dx_fm=0.5")], "block_events": 1},
                "resources": {"gpus": [], "fluid_per_gpu": 1, "sampler_threads": 4}}
        with tempfile.TemporaryDirectory() as d:
            sc = os.path.join(d, "s.json")
            json.dump(scen, open(sc, "w"))
            cmd = [sys.executable, os.path.join(HERE, "run_units.py"), sc, "--work", os.path.join(d, "w"), "--out", os.path.join(d, "o"), "--bin", os.environ["SPF_PIPELINE_BIN"]]
            ref = subprocess.run(cmd[:-4] + ["--work", os.path.join(d, "wref"), "--out", os.path.join(d, "oref"), "--bin", os.environ["SPF_PIPELINE_BIN"]], capture_output=True, text=True)
            self.assertEqual(ref.returncode, 0, ref.stdout[-800:] + ref.stderr[-800:])
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
            ud = os.path.join(d, "w", "units")
            t0 = time.time()
            while time.time() - t0 < 600 and len(glob.glob(os.path.join(ud, "*.h5"))) < 2:
                time.sleep(0.1)
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
            before = {f: os.path.getmtime(f) for f in glob.glob(os.path.join(ud, "*.h5"))}
            n_before = len(before)
            self.assertGreaterEqual(n_before, 2)
            self.assertLess(n_before, 6, "the run finished before it was killed")
            r = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout[-800:] + r.stderr[-800:])
            after = {f: os.path.getmtime(f) for f in glob.glob(os.path.join(ud, "*.h5"))}
            self.assertEqual(len(after), 6)
            for f, t in before.items():
                self.assertEqual(after[f], t, "finished unit %s was recomputed" % f)
            rep = json.load(open(os.path.join(d, "w", "run_report.json")))
            self.assertEqual(rep["units_failed"], 0)
            self.assertEqual(rep["units_done"], 6)
            a, b = ds.Dataset(os.path.join(d, "o", "p2_chunk0000.h5")), ds.Dataset(os.path.join(d, "oref", "p2_chunk0000.h5"))
            self.assertEqual(len(a), len(b))
            same_counts = bool(np.all(np.sort(a.table["n_total"]) == np.sort(b.table["n_total"])))
            backend = [v for v in a.configs.values()][0].get("backend")
            if backend == "Serial":
                oa = np.argsort(a.table["unit"].astype(str) + np.array(["%03d" % s for s in a.table["sample"]]))
                ob = np.argsort(b.table["unit"].astype(str) + np.array(["%03d" % s for s in b.table["sample"]]))
                for i, j in zip(oa, ob):
                    for k in ds.PARTICLE_FLOATS + ds.PARTICLE_INTS:
                        np.testing.assert_array_equal(a.event(i)[k], b.event(j)[k])
            print("[P2] killed with %d of 6 units finished; restart ran the remaining %d, %d finished units untouched; backend %s; total events %d, "
                  "multiplicities equal to the uninterrupted run: %s (particle arrays compared: %s)" % (n_before, 6 - n_before, n_before, backend, len(a), same_counts, backend == "Serial"))


if __name__ == "__main__":
    unittest.main()
