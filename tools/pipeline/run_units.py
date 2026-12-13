#!/usr/bin/env python3
"""Dataset pipeline driver (WP10d): scenario -> SMASH events -> spf_collide with in-place sampling for every (EoS, eps_sw) -> afterburner hook -> HDF5.

  run_units.py SCENARIO.json --work WORK_DIR --out DATASET_DIR [--bin build/cuda-turing75] [--gpus 0,1,2,3] [--fluid-per-gpu 2]
               [--sampler-threads 8] [--no-retry] [--keep-raw] [--monitor] [--max-units N] [--merge-only]

A unit is one (initial state, EoS label, eps_sw): K samples of the final state of one fluid run. Finished units are stored in WORK_DIR/units/<unit>.h5 and
skipped when the driver is started again; raw event directories left by a killed run are ingested before anything is recomputed. One log line per unit
(WORK_DIR/run.log, WORK_DIR/units.jsonl with the stage times), failures in WORK_DIR/failed.jsonl, summary in WORK_DIR/run_report.json.
Exit code: 0 all units done, 3 some unit failed, 1 error. Documentation: docs/pipeline.md. Python 3.9+, numpy, h5py (PyYAML for .yaml scenarios).
"""
import argparse
import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))

import dataset as ds  # noqa: E402
import ingest  # noqa: E402
import pipeline_common as pc  # noqa: E402

CHILDREN = set()
CHILD_LOCK = threading.Lock()
STOP = threading.Event()


def log(msg, fh=None):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    if fh:
        fh.write(line + "\n")
        fh.flush()


def unit_id(state, eos, eps):
    return "s%05d_%s_sw%s" % (state, eos, pc.eps_tag(eps))


class Pipeline:
    def __init__(self, scen, work, out, args):
        scen = pc.normalize_scenario(scen)  # "eos" = labels, "eos_entries" = {label, model, sampler_thermo_table}
        self.scen, self.work, self.out, self.args = scen, os.path.abspath(work), os.path.abspath(out), args
        self.eos_entry = {e["label"]: e for e in scen["eos_entries"]}
        self.name = scen.get("name", "scenario")
        self.units_dir = os.path.abspath(args.units_dir) if args.units_dir else os.path.join(self.work, "units")
        self.raw_dir = os.path.join(self.work, "raw")
        for d in (self.units_dir, self.raw_dir, self.out):
            os.makedirs(d, exist_ok=True)
        self.logf = open(os.path.join(self.work, "run.log"), "a")
        self.ujson = open(os.path.join(self.work, "units.jsonl"), "a")
        self.fail = open(os.path.join(self.work, "failed.jsonl"), "a")
        self.lock = threading.Lock()
        self.eos_labels = list(scen["eos"])
        self.eps_list = [float(x) for x in scen["eps_sw"]]
        self.ids = ingest.scenario_state_ids(scen)
        # array tasks (Slurm): this process runs the states ids[task_index::task_count]; units, chunks and the report refer to all states
        self.run_ids = self.ids[args.task_index::args.task_count] if args.task_count > 1 else list(self.ids)
        res = scen.get("resources", {})
        self.gpus = [int(g) for g in str(args.gpus if args.gpus is not None else ",".join(map(str, res.get("gpus", [])))).split(",") if g != ""]
        self.per_gpu = int(args.fluid_per_gpu or res.get("fluid_per_gpu", 1))
        self.sampler_threads = int(args.sampler_threads or res.get("sampler_threads", 4))
        spf = scen.get("spf", {})
        self.bin = os.path.abspath(args.bin or spf.get("bin", os.path.join(ROOT, "build", "cpu-openmp")))
        self.block = int(spf.get("block_events", 5))
        self.done_this_session = 0
        self.failed = {}
        self.timing_sum = {}
        self.bytes_sum = 0
        self.t_start = time.time()

    # ---------------------------------------------------------------------------------------- initial states
    def prepare_oscar(self):
        sm = self.scen.get("smash", {})
        path = sm.get("oscar_path")
        if path:
            path = os.path.expandvars(path)  # e.g. "$SPF_PIPELINE_OSCAR"
        if not path:
            g = sm["generate"]
            need = max(self.ids) + 1
            outdir = os.path.join(self.work, "smash")
            path = os.path.join(outdir, "smash_data", "particle_lists.oscar")
            have = len(pc.oscar_event_numbers(path)) if os.path.exists(path) else 0
            if have < need:
                cmd = [sys.executable, os.path.join(ROOT, "tools", "collisions", "gen_events.py"), "--ekin", str(self.scen["energy_gev"]), "--nevents", str(need),
                       "--seed", str(g.get("seed", 1)), "--smash", g["smash_exe"], "--out", outdir]
                if g.get("wrapper"):
                    cmd += ["--smash-wrapper", g["wrapper"]]
                cmd += ["--extra", "--radius-mode", "fixed"]
                log("generating %d SMASH events: %s" % (need, " ".join(cmd)), self.logf)
                if subprocess.call(cmd) != 0:
                    raise RuntimeError("SMASH event generation failed")
        self.oscar = os.path.abspath(path)
        self.event_numbers = pc.oscar_event_numbers(self.oscar)
        self.impacts = pc.oscar_event_impacts(self.oscar)
        missing = [i for i in self.ids if i not in self.event_numbers]
        if missing:
            raise RuntimeError("initial states %s are not in %s" % (missing[:5], self.oscar))

    # ---------------------------------------------------------------------------------------- units
    def unit_path(self, state, eos, eps):
        return os.path.join(self.units_dir, unit_id(state, eos, eps) + ".h5")

    def unit_done(self, state, eos, eps):
        p = self.unit_path(state, eos, eps)
        if not os.path.exists(p):
            return False
        try:
            import h5py
            with h5py.File(p, "r") as f:
                return int(f.attrs.get("complete", 0)) == 1
        except Exception:
            return False

    def all_units(self):
        return [(s, e, x) for s in self.ids for e in self.eos_labels for x in self.eps_list]

    def config_args(self, eos, eps, first_pos, n, seed_base, outdir):
        spf = self.scen.get("spf", {})
        cfgs = spf.get("configs")
        if cfgs is None:
            E = self.scen.get("energy_gev", 3)
            cfgs = ["config/collisions/common.json"]
            e = "config/collisions/e%g.json" % E
            if os.path.exists(os.path.join(ROOT, e)):
                cfgs.append(e)
            cfgs.append("config/collisions/t_init_fixed.json")
        a = [os.path.join(self.bin, "spf_collide"), "--out", outdir]
        for c in cfgs:
            a += ["--config", c if os.path.isabs(c) else os.path.join(ROOT, c)]
        entry = self.eos_entry[eos]
        model = self.scen.get("eos_models", {}).get(eos, ["eos.model=%s" % entry["model"]])
        a += list(model)
        if entry["sampler_thermo_table"]:  # sampler.thermo_table_path: model name (-> eos.table_path_<model>) or table path; the sampler takes T, mu_B from it
            a.append("sampler.thermo_table_path=" + json.dumps(os.path.expandvars(entry["sampler_thermo_table"])))
        a += ["ic.generator=oscar_file", "ic.oscar_path=" + self.oscar, "ic.e_lab_gev=%g" % self.scen.get("energy_gev", 3),
              "particlisation.enabled=true", "particlisation.eps_sw_eps_s=%g" % eps,
              "particlisation.corona.mode=" + self.scen.get("corona", "core_corona"),
              "particlisation.sample_in_place=true", "particlisation.keep_surface_file=false",
              "sampler.n_samples=%d" % self.scen.get("n_samples", 1), "sampler.seed=%d" % seed_base, "sampler.threads=%d" % self.sampler_threads,
              "run.event_first=%d" % first_pos, "run.n_events=%d" % n, "run.resume=true", "run.retry_failed=%s" % ("false" if self.args.no_retry else "true")]
        a += list(spf.get("overrides", []))
        return a

    def ingest_unit(self, state, eos, eps, edir):
        eos_id = self.eos_labels.index(eos)
        impact = self.impacts.get(state, float("nan"))
        wd = os.path.join(self.work, "tmp", unit_id(state, eos, eps))
        os.makedirs(wd, exist_ok=True)
        events, cname, attrs, tim = ingest.build_unit(edir, state, eos, eos_id, eps, self.scen, impact, wd)
        t0 = time.time()
        path = self.unit_path(state, eos, eps)
        ds.write_events(path, events, {cname: attrs}, self.root_attrs())
        tim["write_s"] = time.time() - t0
        nbytes = os.path.getsize(path)
        n_part = sum(len(e["particles"]["px"]) for e in events)
        if not self.args.keep_raw:
            import shutil
            shutil.rmtree(edir, ignore_errors=True)
        shutil_tmp = wd
        try:
            import shutil
            shutil.rmtree(shutil_tmp, ignore_errors=True)
        except Exception:
            pass
        return tim, nbytes, n_part

    def root_attrs(self):
        sc = dict(self.scen)
        return {"scenario": sc, "afterburner": self.scen.get("afterburner", {"mode": "off"}),
                "acceptance": self.scen.get("acceptance", ds.DEFAULT_ACCEPTANCE), "split_rule": json.dumps(self.scen.get("split", {})),
                "eos_labels": json.dumps(self.eos_labels)}

    def record_unit(self, state, eos, eps, status, wall, extra):
        rec = {"unit": unit_id(state, eos, eps), "status": status, "wall_s": round(wall, 3)}
        rec.update(extra)
        with self.lock:
            self.ujson.write(json.dumps(rec) + "\n")
            self.ujson.flush()
            if status != "ok":
                self.fail.write(json.dumps(rec) + "\n")
                self.fail.flush()
                self.failed[rec["unit"]] = rec
            else:
                self.done_this_session += 1
                self.failed.pop(rec["unit"], None)
                for k, v in extra.get("stage_s", {}).items():
                    self.timing_sum[k] = self.timing_sum.get(k, 0.0) + float(v)
                self.bytes_sum += extra.get("bytes", 0)
            log("unit %s %s wall=%.1fs %s" % (rec["unit"], status, wall, extra.get("msg", "") or ("bytes=%d" % extra.get("bytes", 0))), self.logf)

    def try_ingest(self, state, eos, eps, edir, t_job_start):
        try:
            tim, nbytes, npart = self.ingest_unit(state, eos, eps, edir)
            wall = time.time() - t_job_start
            self.record_unit(state, eos, eps, "ok", tim["fluid_total_s"] + tim["ingest_s"] + tim["afterburner_s"] + tim["write_s"],
                             {"stage_s": tim, "bytes": nbytes, "n_particles": npart, "n_samples": self.scen.get("n_samples", 1)})
            return True
        except Exception as ex:
            self.record_unit(state, eos, eps, "failed", time.time() - t_job_start, {"msg": "ingest: %s" % ex})
            return False

    # ---------------------------------------------------------------------------------------- jobs
    def recover_raw(self):
        """Ingest event directories of earlier (killed) runs whose summary.json is complete."""
        n = 0
        if not os.path.isdir(self.raw_dir):
            return 0
        for cfgd in sorted(os.listdir(self.raw_dir)):
            for blk in sorted(os.listdir(os.path.join(self.raw_dir, cfgd))):
                bd = os.path.join(self.raw_dir, cfgd, blk)
                if not os.path.isdir(bd):
                    continue
                for ev in sorted(os.listdir(bd)):
                    if not ev.startswith("event_") or not os.path.exists(os.path.join(bd, ev, "summary.json")):
                        continue
                    try:
                        state = int(ev.split("_")[1])
                        eos, eps = self.cfg_of_dir(cfgd)
                    except Exception:
                        continue
                    if state in self.ids and not self.unit_done(state, eos, eps):
                        if self.try_ingest(state, eos, eps, os.path.join(bd, ev), time.time()):
                            n += 1
        return n

    def cfg_of_dir(self, name):
        for e in self.eos_labels:
            for x in self.eps_list:
                if name == "%s_sw%s" % (e, pc.eps_tag(x)):
                    return e, x
        raise KeyError(name)

    def make_jobs(self):
        jobs = []
        for e in self.eos_labels:
            for x in self.eps_list:
                pending = [s for s in self.run_ids if not self.unit_done(s, e, x) and (not self.args.no_retry or unit_id(s, e, x) not in self.failed)]
                blocks, cur = [], []
                for s in pending:
                    pos = self.event_numbers.index(s)
                    if cur and (pos != cur[-1][1] + 1 or len(cur) >= self.block):
                        blocks.append(cur)
                        cur = []
                    cur.append((s, pos))
                if cur:
                    blocks.append(cur)
                for b in blocks:
                    jobs.append((e, x, b))
        return jobs

    def run_job(self, job, slot):
        eos, eps, blk = job
        first_pos, n = blk[0][1], len(blk)
        tag = "%s_sw%s" % (eos, pc.eps_tag(eps))
        outdir = os.path.join(self.raw_dir, tag, "blk_%05d_%d" % (blk[0][0], n))
        os.makedirs(outdir, exist_ok=True)
        base = pc.config_seed(self.scen.get("seed", 1), eos, eps)
        argv = self.config_args(eos, eps, first_pos, n, base, outdir)
        env = dict(os.environ)
        if slot is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(slot)
        env["OMP_NUM_THREADS"] = str(self.sampler_threads)
        env.setdefault("OMP_PROC_BIND", "false")
        t0 = time.time()
        if STOP.is_set():
            return
        with open(os.path.join(outdir, "stdout.log"), "w") as lf:
            p = subprocess.Popen(argv, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=ROOT, start_new_session=True)
            with CHILD_LOCK:
                CHILDREN.add(p)
            rc = p.wait()
            with CHILD_LOCK:
                CHILDREN.discard(p)
        if STOP.is_set():
            return
        for s, _ in blk:
            edir = os.path.join(outdir, "event_%03d" % s)
            if os.path.exists(os.path.join(edir, "summary.json")):
                self.try_ingest(s, eos, eps, edir, t0)
            else:
                self.record_unit(s, eos, eps, "failed", time.time() - t0, {"msg": "spf_collide exit %d, no summary.json for the event" % rc})

    def run(self):
        self.prepare_oscar()
        n_rec = self.recover_raw()
        if n_rec:
            log("recovered %d finished event directories of an earlier run" % n_rec, self.logf)
        total = len(self.all_units())
        todo = sum(1 for u in self.all_units() if not self.unit_done(*u))
        log("scenario %s: %d units, %d done, %d to run, GPUs %s x %d" % (self.name, total, total - todo, todo, self.gpus or "none (CPU)", self.per_gpu), self.logf)
        jobs = [] if self.args.merge_only else self.make_jobs()
        if self.args.max_units:
            keep, cnt = [], 0
            for j in jobs:
                if cnt >= self.args.max_units:
                    break
                keep.append(j)
                cnt += len(j[2])
            jobs = keep
        slots = queue.Queue()
        for g in (self.gpus or [None]):
            for _ in range(self.per_gpu):
                slots.put(g)
        mon = Monitor(os.path.join(self.work, "monitor.csv"), self.gpus) if self.args.monitor else None
        if mon:
            mon.start()

        def work(job):
            slot = slots.get()
            try:
                self.run_job(job, slot)
            except Exception as ex:
                for s, _ in job[2]:
                    self.record_unit(s, job[0], job[1], "failed", 0.0, {"msg": "driver: %s" % ex})
            finally:
                slots.put(slot)

        with ThreadPoolExecutor(max_workers=max(1, slots.qsize())) as ex:
            list(ex.map(work, jobs))
        if mon:
            mon.stop()
        self.merge_chunks()
        return self.report(total, mon)

    # ---------------------------------------------------------------------------------------- chunks and report
    def merge_chunks(self):
        cs = int(self.scen.get("chunk_states", 5))
        ids = sorted(self.ids)
        for c in range(0, len(ids), cs):
            states = ids[c:c + cs]
            files = [self.unit_path(s, e, x) for s in states for e in self.eos_labels for x in self.eps_list]
            if not all(self.unit_done(s, e, x) for s in states for e in self.eos_labels for x in self.eps_list):
                continue
            out = os.path.join(self.out, "%s_chunk%04d.h5" % (self.name, c // cs))
            if os.path.exists(out) and os.path.getmtime(out) >= max(os.path.getmtime(f) for f in files):
                continue
            ds.merge_files(files, out + ".part")
            os.replace(out + ".part", out)
            log("chunk %s: %d units, %d bytes" % (os.path.basename(out), len(files), os.path.getsize(out)), self.logf)

    def report(self, total, mon):
        wall = time.time() - self.t_start
        n_done = sum(1 for u in self.all_units() if self.unit_done(*u))
        rep = {"scenario": self.name, "units_total": total, "units_done": n_done, "units_done_this_session": self.done_this_session,
               "units_failed": len(self.failed), "failed": sorted(self.failed), "wall_s": round(wall, 2),
               "units_per_hour_this_session": round(3600.0 * self.done_this_session / wall, 2) if wall > 0 else None,
               "bytes_per_unit_mean": (self.bytes_sum / self.done_this_session) if self.done_this_session else None,
               "stage_seconds_sum_this_session": {k: round(v, 3) for k, v in self.timing_sum.items()},
               "stage_seconds_mean_per_unit": {k: round(v / self.done_this_session, 3) for k, v in self.timing_sum.items()} if self.done_this_session else {},
               "gpus": self.gpus, "fluid_per_gpu": self.per_gpu, "sampler_threads": self.sampler_threads}
        if mon:
            rep["utilisation"] = mon.summary()
        for name in ("run_report.json", "run_report_%s.json" % time.strftime("%Y%m%d_%H%M%S")):
            with open(os.path.join(self.work, name), "w") as f:
                json.dump(rep, f, indent=1)
        log("done: %d/%d units, %d failed, %.1f units/hour this session" % (n_done, total, len(self.failed), rep["units_per_hour_this_session"] or 0), self.logf)
        return rep


class Monitor(threading.Thread):
    """Samples GPU utilisation (nvidia-smi) and CPU utilisation (/proc/stat) every 2 s into a CSV file."""

    def __init__(self, path, gpus):
        super().__init__(daemon=True)
        self.path, self.gpus, self.stop_ev, self.rows = path, gpus, threading.Event(), []

    def cpu(self):
        try:
            with open("/proc/stat") as f:
                v = [float(x) for x in f.readline().split()[1:]]
            return sum(v), v[3] + v[4]
        except Exception:
            return None

    def run(self):
        prev = self.cpu()
        t0 = time.time()
        while not self.stop_ev.wait(2.0):
            cur = self.cpu()
            cpu = None
            if prev and cur and cur[0] > prev[0]:
                cpu = 100.0 * (1.0 - (cur[1] - prev[1]) / (cur[0] - prev[0]))
            prev = cur
            g = []
            try:
                r = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
                for line in r.stdout.strip().splitlines():
                    i, u, m = [x.strip() for x in line.split(",")]
                    if not self.gpus or int(i) in self.gpus:
                        g.append((int(i), float(u), float(m)))
            except Exception:
                pass
            self.rows.append((time.time() - t0, cpu, g))
        with open(self.path, "w") as f:
            f.write("t_s,cpu_percent,gpu_index,gpu_util_percent,gpu_mem_MiB\n")
            for t, c, g in self.rows:
                for i, u, m in g or [(-1, "", "")]:
                    f.write("%.1f,%s,%s,%s,%s\n" % (t, "" if c is None else "%.1f" % c, i, u, m))

    def stop(self):
        self.stop_ev.set()
        self.join(timeout=10)

    def summary(self):
        import statistics as st
        out = {"samples": len(self.rows)}
        cpu = [c for _, c, _ in self.rows if c is not None]
        if cpu:
            out["cpu_percent_mean"], out["cpu_percent_max"] = round(st.mean(cpu), 1), round(max(cpu), 1)
        gu = {}
        for _, _, g in self.rows:
            for i, u, m in g:
                gu.setdefault(i, []).append((u, m))
        for i, v in gu.items():
            out["gpu%d_util_percent_mean" % i] = round(st.mean(x[0] for x in v), 1)
            out["gpu%d_util_percent_max" % i] = max(x[0] for x in v)
            out["gpu%d_mem_MiB_max" % i] = max(x[1] for x in v)
        return out


def kill_children(*_):
    STOP.set()
    with CHILD_LOCK:
        for p in list(CHILDREN):
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except Exception:
                pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scenario")
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bin", default=None, help="directory with spf_collide (default: scenario spf.bin or build/cpu-openmp)")
    ap.add_argument("--gpus", default=None, help="comma-separated GPU indices (default: scenario resources.gpus; none = CPU backend)")
    ap.add_argument("--fluid-per-gpu", type=int, default=None)
    ap.add_argument("--sampler-threads", type=int, default=None)
    ap.add_argument("--no-retry", action="store_true", help="do not rerun units that failed in an earlier session")
    ap.add_argument("--keep-raw", action="store_true", help="keep the spf_collide event directories (observables, histograms)")
    ap.add_argument("--monitor", action="store_true")
    ap.add_argument("--max-units", type=int, default=0, help="stop after launching jobs for about this many units (tests)")
    ap.add_argument("--merge-only", action="store_true")
    ap.add_argument("--units-dir", default=None, help="directory of the per-unit files (default WORK/units); share it between array tasks")
    ap.add_argument("--task-index", type=int, default=0, help="array task index: run the initial states ids[index::count]")
    ap.add_argument("--task-count", type=int, default=1)
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, kill_children)
    signal.signal(signal.SIGINT, kill_children)
    scen = pc.load_scenario(a.scenario)
    P = Pipeline(scen, a.work, a.out, a)
    rep = P.run()
    return 0 if rep["units_failed"] == 0 and rep["units_done"] == rep["units_total"] else 3


if __name__ == "__main__":
    sys.exit(main())
