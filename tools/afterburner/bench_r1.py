#!/usr/bin/env python3
"""R1 benchmark of the afterburner start-up (WP10c follow-up). Needs SPF_SMASH. Runs on the node that has SMASH.

  bench_r1.py --sampler-root DIR --out DIR --json OUT [--parallel 19]

Matrix (event 0, K = 10 samples unless stated; wall times are SMASH wall times of the whole process, `startup_s` is SMASH's own computing time
printed at its first time step):
  cold      : full, 1 sample, empty tabulation cache (what every sample paid before: the cache default is next to the output directory)
  warm_k1   : full / decays_only, one process per sample, shared warm cache, 1 core
  warm_k10  : full / decays_only, one process for all 10 samples, shared warm cache, 1 core
  par19_k10 : 19 concurrent runners (events 0-4 cycled, own seeds), each one process with 10 samples, shared warm cache
"""
import argparse, json, os, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spf_afterburner as ab


def summarize(o):
    S = [s for s in o["samples"] if s["ok"]]
    chunks = {}
    for s in S:
        chunks.setdefault(round(s["chunk_wall_s"], 6), s)
    return {"n_ok": len(S), "n": len(o["samples"]), "wall_total_s": o["wall_total_s"], "per_sample_wall_s": o["wall_total_s"] / max(len(S), 1),
            "chunks": [{"n": s["chunk_n"], "wall_s": s["chunk_wall_s"], "startup_s": s["startup_s"], "tab_found": s["tabulations_found"],
                        "tab_calculated": s["tabulations_calculated"]} for s in chunks.values()]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sampler-root", required=True); ap.add_argument("--out", required=True); ap.add_argument("--json", required=True)
    ap.add_argument("--parallel", type=int, default=19); ap.add_argument("--smash", default=os.environ.get("SPF_SMASH", ""))
    a = ap.parse_args()
    sd = lambda ev: os.path.join(a.sampler_root, f"event_{ev:03d}")
    cache = os.path.join(a.out, "cache_warm"); R = {}
    base = {"jobs": 1, "provenance": True}
    # cold: separate empty cache, one sample
    t = time.time()
    R["cold_full_k1"] = summarize(ab.afterburn(sd(0), os.path.join(a.out, "cold"), {**base, "mode": "full", "cache_dir": os.path.join(a.out, "cache_cold"), "samples_per_process": 1}, a.smash, samples_subset={0}))
    # fill the shared cache (one run), then warm runs
    R["fill_cache"] = summarize(ab.afterburn(sd(0), os.path.join(a.out, "fill"), {**base, "mode": "full", "cache_dir": cache, "samples_per_process": 1}, a.smash, samples_subset={0}))
    for mode in ("full", "decays_only"):
        R[f"warm_k1_{mode}"] = summarize(ab.afterburn(sd(0), os.path.join(a.out, f"w1_{mode}"), {**base, "mode": mode, "cache_dir": cache, "samples_per_process": 1}, a.smash))
        R[f"warm_k10_{mode}"] = summarize(ab.afterburn(sd(0), os.path.join(a.out, f"w10_{mode}"), {**base, "mode": mode, "cache_dir": cache, "samples_per_process": 0}, a.smash))
    for mode in ("full", "decays_only"):
        t0 = time.time(); procs = []
        for i in range(a.parallel):
            od = os.path.join(a.out, f"par_{mode}_{i:02d}")
            procs.append((od, subprocess.Popen([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "spf_afterburner.py"), "--sampler-dir", sd(i % 5), "--out", od,
                                                "--smash", a.smash, f"afterburner.mode={mode}", "afterburner.jobs=1", f"afterburner.cache_dir={cache}", f"afterburner.seed={100 + i}"],
                                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)))
        rcs = [p.wait() for _, p in procs]; wall = time.time() - t0
        ch = []
        for od, _ in procs:
            o = json.load(open(os.path.join(od, "afterburner.json"))); s0 = o["samples"][0]
            ch.append({"wall_s": s0["chunk_wall_s"], "startup_s": s0["startup_s"], "n": s0["chunk_n"], "ok": o["n_ok"]})
        R[f"par{a.parallel}_k10_{mode}"] = {"wall_total_s": wall, "n_processes": a.parallel, "rc": rcs, "n_samples": sum(c["n"] for c in ch), "samples_per_s_total": sum(c["n"] for c in ch) / wall,
                                            "core_s_per_sample_mean": sum(c["wall_s"] for c in ch) / sum(c["n"] for c in ch), "startup_s_mean": sum(c["startup_s"] for c in ch) / len(ch), "chunks": ch}
    json.dump(R, open(a.json, "w"), indent=1)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ("per_sample_wall_s", "core_s_per_sample_mean", "startup_s_mean", "wall_total_s")} for k, v in R.items()}, indent=1))


if __name__ == "__main__":
    main()
