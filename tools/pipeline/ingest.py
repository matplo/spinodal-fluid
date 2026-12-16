"""Converts the output of one spf_collide event directory (in-place sampling) into dataset events (WP10d)."""
import json
import os
import time

import numpy as np

import afterburner_hook
import dataset as ds
import pipeline_common as pc


def _csv_max(path, cols):
    """Maximum over the rows of the named columns of observables.csv."""
    with open(path) as f:
        head = f.readline().strip().split(",")
    arr = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    return {c: float(arr[:, head.index(c)].max()) for c in cols}


def truth_of_event(edir, summary):
    """Per-event truth from the fluid observables: maximum of the normalised density moments N = 5, 7 (observables.csv), maximum enhancement
    (summary.json, relative to the first record), clump counts (clumps_step*.json, recorded at obs.hist_times_fm), fluid end times."""
    t = {}
    m = _csv_max(os.path.join(edir, "observables.csv"), ["mom5", "mom7"])
    t["truth_mom5_max"], t["truth_mom7_max"] = m["mom5"], m["mom7"]
    me = summary.get("max_enhancement", {})
    t["truth_enh5"] = float(me.get("N5", {}).get("value", np.nan))
    t["truth_enh7"] = float(me.get("N7", {}).get("value", np.nan))
    cl = []
    for fn in os.listdir(edir):
        if fn.startswith("clumps_step") and fn.endswith(".json"):
            j = json.load(open(os.path.join(edir, fn)))
            cl.append((j["time_fm"], int(j["n_clumps"])))
    cl.sort()
    t["truth_clumps_max"] = max((c for _, c in cl), default=-1)
    t["truth_clumps_end"] = cl[-1][1] if cl else -1
    t["truth_t_end_fm"] = float(summary.get("time_after_init_fm", np.nan))
    fe = summary.get("fluid_end_time_fm")
    t["truth_t_fluid_end_fm"] = float(fe) if fe is not None else float("nan")
    return t


def table_sha256(cfg_used):
    eos = cfg_used.get("config", cfg_used).get("eos", {})
    model = eos.get("model", "")
    p = eos.get("table_path", "") if model.startswith("table_") else ""
    if not p:
        return ""
    if p.endswith(".json"):
        p = p[:-5]
    try:
        return json.load(open(p + ".json")).get("sha256", "")
    except Exception:
        return ""


def thermo_table_info(cfg_used):
    """(path, sha256 of the header) of the sampler's thermodynamics table (sampler.thermo_table_path), ("", "") when the sampler uses the fluid's table."""
    p = cfg_used.get("config", cfg_used).get("sampler", {}).get("thermo_table_path", "") or ""
    if not p:
        return "", ""
    stem = p[:-5] if p.endswith(".json") else p
    try:
        with open(stem + ".json") as f:
            return p, json.load(f).get("sha256", "")
    except Exception:
        return p, ""


def build_unit(edir, state_id, eos_label, eos_id, eps_sw, scenario, impact, workdir):
    """Returns (events, config_name, config_attrs, timings). Raises on a failed unit."""
    t_all = time.time()
    summary = json.load(open(os.path.join(edir, "summary.json")))
    st = summary.get("status")
    if st not in ("fluid_end", "t_max"):
        raise RuntimeError("fluid status %s: %s" % (st, summary.get("message", "")))
    smp = summary.get("sampling") or {}
    if smp.get("status") != "ok":
        raise RuntimeError("sampling status %s: %s" % (smp.get("status"), smp.get("message", "")))
    sj = json.load(open(os.path.join(edir, "sampled.json")))
    pre = pc.read_oscar_events(os.path.join(edir, "sampled.oscar"))
    ab_cfg = scenario.get("afterburner") or {"mode": "off"}
    ab_seed = pc.derive_seed(pc.config_seed(scenario.get("seed", 1), eos_label, eps_sw), state_id, 0xAB)
    t_ab = time.time()
    post_path, ab_info = afterburner_hook.run_afterburner(ab_cfg, os.path.join(edir, "sampled.oscar"), workdir, ab_seed)
    t_ab = time.time() - t_ab
    post = pre if post_path == os.path.join(edir, "sampled.oscar") else pc.read_oscar_events(post_path)
    prov = np.load(ab_info["provenance_npz"]) if ab_info.get("provenance_npz") else None
    if len(post) != len(pre):
        raise RuntimeError("afterburner returned %d event blocks for %d samples" % (len(post), len(pre)))
    cfg_used = json.load(open(os.path.join(edir, "config_used.json")))
    truth = truth_of_event(edir, summary)
    split_cfg = scenario.get("split", {})
    fr = tuple(split_cfg.get("fractions", (0.7, 0.15, 0.15)))
    ssd = int(split_cfg.get("seed", 1))
    if split_cfg.get("rule", "hash") == "rank":
        ids = scenario_state_ids(scenario)
        split = pc.split_rank(ids, fr, ssd)[state_id]
    else:
        split = pc.split_of_state(state_id, fr, ssd)
    closed = bool(summary.get("particlisation", {}).get("closed", True))
    events = []
    for k, (a, b) in enumerate(zip(pre, post)):
        samp = sj["samples"][k]
        c = a["cols"]
        t0, t1 = samp["thermal_range"]["first_index"], samp["thermal_range"]["end_index"]
        cor = samp.get("corona", {})
        thermal_ids = set(c["id"][t0:t1].astype(np.int64).tolist())
        corona_ids = set(c["id"][t1:].astype(np.int64).tolist()) if cor.get("appended") else set()
        d = b["cols"]
        ids = d["id"].astype(np.int64)
        if prov is not None and ("origin_%d" % k) in prov:
            origin = np.asarray(prov["origin_%d" % k], dtype=np.int32)
            if len(origin) != len(ids):
                raise RuntimeError("provenance of sample %d has %d entries for %d particles" % (k, len(origin), len(ids)))
        else:
            origin = np.full(len(ids), pc.ORIGIN_AFTERBURNER, dtype=np.int32)
            origin[np.isin(ids, list(thermal_ids))] = pc.ORIGIN_THERMAL
            origin[np.isin(ids, list(corona_ids))] = pc.ORIGIN_CORONA
        pdg = d["pdg"].astype(np.int32)
        part = {"px": d["px"], "py": d["py"], "pz": d["pz"], "E": d["p0"], "mass": d["mass"], "pdg": pdg,
                "charge": d["charge"].astype(np.int32), "baryon": pc.baryon_number_vec(pdg) if len(pdg) else np.zeros(0, np.int32), "origin": origin}
        e = {"state_id": state_id, "eos_id": eos_id, "eps_sw": eps_sw, "e_lab_gev": scenario.get("energy_gev", np.nan), "impact_fm": impact,
             "sample": k, "seed": int(samp["seed"]), "split": split, "surface_closed": int(closed),
             "n_total": len(pdg), "n_thermal": int((origin == 0).sum()), "n_corona": int((origin == 1).sum()), "n_afterburner": int((origin >= 2).sum()),
             "B_net": int(part["baryon"].sum()), "Q_net": int(part["charge"].sum()), "eos_label": eos_label,
             "unit": "s%05d_%s_sw%s" % (state_id, eos_label, pc.eps_tag(eps_sw)), "particles": part}
        for name, code in pc.MULT_PDG.items():
            e[name] = int((pdg == code).sum())
        e.update(truth)
        events.append(e)
    name = "%s_sw%s" % (eos_label, pc.eps_tag(eps_sw))
    tpath, tsha = thermo_table_info(cfg_used)
    entry = next((x for x in scenario.get("eos_entries", []) if x["label"] == eos_label), {})
    attrs = {"config_used": cfg_used, "eos_table_sha256": table_sha256(cfg_used), "eos_model": cfg_used.get("config", cfg_used).get("eos", {}).get("model", entry.get("model", "")),
             "sampler_thermo_table": entry.get("sampler_thermo_table", ""), "sampler_thermo_table_path": tpath, "sampler_thermo_table_sha256": tsha, "code_version": summary.get("code", {}).get("git", ""),
             "backend": summary.get("backend", ""), "sampler_seed_base": pc.config_seed(scenario.get("seed", 1), eos_label, eps_sw),
             "eos_label": eos_label, "eps_sw_eps_s": eps_sw, "afterburner": ab_info, "corona_mode": summary.get("corona", {}).get("mode", "")}
    tim = {"fluid_total_s": summary.get("wall_total_s", 0), "ic_s": summary.get("wall_ic_s", 0), "corona_s": summary.get("wall_corona_s", 0),
           "surface_begin_s": summary.get("wall_surface_begin_s", 0), "evolve_s": summary.get("wall_evolve_s", 0), "observe_s": summary.get("wall_observe_s", 0),
           "surface_s": summary.get("particlisation", {}).get("wall_surface_s", 0), "sampling_s": smp.get("wall_s", 0),
           "afterburner_s": t_ab, "ingest_s": time.time() - t_all - t_ab, "steps": summary.get("steps", 0), "peak_rss_MB": summary.get("peak_rss_MB", 0),
           "n_elements": summary.get("particlisation", {}).get("n_elements", 0)}
    prep = sj.get("preparation", {})
    sec = prep.get("seconds", {})
    tim.update({"sampler_prep_s": sj.get("seconds_preparation", 0.0), "sampler_draw_s": sj.get("seconds_sampling", 0.0),
                "sampler_loop_wall_s": sec.get("element_loop_wall", 0.0), "sampler_mu_cpu_s": sec.get("mu_solve_thread_sum", 0.0),
                "sampler_acceptance_cpu_s": sec.get("acceptance_thread_sum", 0.0), "sampler_tabulated": prep.get("n_elements_tabulated", 0),
                "sampler_exact_path": prep.get("n_elements_exact_quadrature", 0), "sampler_table_error": prep.get("mu_table_max_validated_error", 0.0)})
    return events, name, attrs, tim


def scenario_state_ids(scenario):
    s = scenario.get("initial_states", {})
    if "ids" in s:
        return [int(i) for i in s["ids"]]
    return list(range(int(s.get("first", 0)), int(s.get("first", 0)) + int(s["n"])))
