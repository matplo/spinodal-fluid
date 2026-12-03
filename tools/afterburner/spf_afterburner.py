#!/usr/bin/env python3
"""SMASH hadronic afterburner for the particle lists of spf_sample (WP10c, decisions S32 - S34).

Takes the sampler output of ONE fluid event (OSCAR2013 file with K blocks, one per sample, plus the JSON summary), runs SMASH 3.4.2
(List modus, one SMASH process per sample, processes run in parallel) and converts the final particle lists back into the
per-sample format of the sampler. Standard library + numpy only. Documentation: docs/afterburner.md.

  spf_afterburner.py --sampler-dir DIR --out OUT [--smash PATH] [afterburner.key=value ...]

SMASH path: --smash or the environment variable SPF_SMASH (the executable). Tool paths are never hard-coded.
"""
import argparse, concurrent.futures as cf, json, os, re, subprocess, sys, time
import numpy as np

COLS = ["t", "x", "y", "z", "mass", "p0", "px", "py", "pz", "pdg", "ID", "charge"]
ORIGIN_NAMES = {0: "thermal", 1: "corona", 2: "mixed", 3: "unknown"}
NONCOLLISION_TYPES = {5, 6}            # SMASH process types: 5 decay, 6 wall crossing; other actions with 2+ incoming are collisions

DEFAULTS = {
    "mode": "full", "potentials": "none", "end_time_fm": -1.0, "end_time_after_last_fm": 80.0, "time_step_fm": 0.1,
    "em_decays": "off", "seed": 1, "jobs": 0, "provenance": True, "smash_particles_file": "",
    "skyrme_A_MeV": -209.2, "skyrme_B_MeV": 156.4, "skyrme_tau": 1.35, "symmetry_S_pot_MeV": 18.0,
    "lattice_half_size_fm": [40.0, 40.0, 50.0], "lattice_cell_fm": 1.0, "keep_smash_files": False,
    "samples_per_process": 0, "cache_dir": "",
}


def pdg_baryon(pdg):
    a = abs(int(pdg))
    if a > 1000000000:                                  # nucleus 10LZZZAAAI
        return int(np.sign(pdg)) * ((a // 10) % 1000)
    if a >= 1000 and (a // 1000) % 10 != 0 and (a // 10) % 10 != 0:   # three quark digits: baryon
        return int(np.sign(pdg))
    return 0


def read_oscar_blocks(path):
    """Return (header_columns, [((k, kind), array(n, ncol))...]) for an OSCAR2013 particle-list file."""
    cols, blocks, cur, label = None, [], None, None
    with open(path) as f:
        for line in f:
            if line.startswith("#!OSCAR"):
                cols = line.split()[2:]
                if cols and cols[0] == "particle_lists":
                    cols = cols[1:]
            elif line.startswith("#"):
                tok = line.split()
                if len(tok) >= 5 and tok[1] == "event" and tok[3] == "ensemble":
                    kind = tok[5] if len(tok) > 5 else ""
                    if kind in ("out", "in"):
                        cur, label = [], (int(tok[2]), kind)
                    elif kind == "end" and cur is not None:
                        blocks.append((label, np.array(cur, dtype=float).reshape(len(cur), -1) if cur else np.zeros((0, len(cols or COLS)))))
                        cur = None
            elif cur is not None and line.strip():
                cur.append([float(v) for v in line.split()])
    return cols or COLS, blocks


def write_oscar_blocks(path, blocks, generator="spf_afterburner"):
    with open(path, "w") as f:
        f.write("#!OSCAR2013 particle_lists " + " ".join(COLS) + "\n# Units: fm fm fm fm GeV GeV GeV GeV GeV none none e\n# " + generator + "\n")
        for lab, arr in blocks:
            f.write(f"# event {lab} ensemble 0 out {len(arr)}\n")
            for r in arr:
                f.write("%.15g %.15g %.15g %.15g %.15g %.15g %.15g %.15g %.15g %d %d %d\n" % (*r[:9], int(r[9]), int(r[10]), int(round(r[11]))))
            f.write(f"# event {lab} ensemble 0 end 0 impact   0.000 scattering_projectile_target yes\n")


class SmashTable:
    """Masses and widths of SMASH's particles.txt (multiplet members share mass and width; antiparticles likewise)."""
    def __init__(self, path):
        self.mass, self.width = {}, {}
        if not path or not os.path.exists(path):
            return
        for line in open(path, encoding="utf-8"):
            tok = line.split("#")[0].split()
            try:
                m, w = float(tok[1]), float(tok[2])
                pdgs = [int(t) for t in tok[4:] if re.fullmatch(r"-?\d+", t)]
            except (ValueError, IndexError):
                continue
            for p in pdgs:
                self.mass[p] = m; self.mass[-p] = m; self.width[p] = w; self.width[-p] = w

    def m(self, pdg):
        return self.mass.get(int(pdg), float("nan"))


def default_particles_file(smash):
    d = os.path.dirname(os.path.abspath(smash))
    for c in (os.path.join(d, "..", "input", "particles.txt"), os.path.join(d, "input", "particles.txt")):
        if os.path.exists(c):
            return os.path.normpath(c)
    return ""


def totals(arr):
    if len(arr) == 0:
        return {"E": 0.0, "Px": 0.0, "Py": 0.0, "Pz": 0.0, "B": 0, "Q": 0, "N": 0}
    return {"E": float(arr[:, 5].sum()), "Px": float(arr[:, 6].sum()), "Py": float(arr[:, 7].sum()), "Pz": float(arr[:, 8].sum()),
            "B": int(sum(pdg_baryon(p) for p in arr[:, 9])), "Q": int(round(arr[:, 11].sum())), "N": int(len(arr))}


def counts_by_pdg(arr):
    if len(arr) == 0:
        return {}
    u, c = np.unique(arr[:, 9].astype(np.int64), return_counts=True)
    return {str(int(a)): int(b) for a, b in zip(u, c)}


def energy_on_smash_masses(arr, table):
    """Energy if the particles are put on the SMASH mass shell with unchanged momenta (what the List modus does)."""
    if not table.mass or len(arr) == 0:
        return None
    # listmodus / particledata.cc: only STABLE particles (width < 1e-5 GeV, ParticleType::width_cutoff) are put on the pole-mass shell;
    # resonances keep the four-momentum of the file (they are only re-set to the file mass if off the file's own mass shell)
    pdg = arr[:, 9].astype(int)
    m = np.array([table.m(p) for p in pdg])
    w = np.array([table.width.get(int(p), 1.0) for p in pdg])
    stable = (w < 1.0e-5) & ~np.isnan(m)
    e_shell = np.sqrt(np.where(stable, m, 0.0) ** 2 + arr[:, 6] ** 2 + arr[:, 7] ** 2 + arr[:, 8] ** 2)
    return float(np.where(stable, e_shell, arr[:, 5]).sum())


def same_position_groups(arr):
    """Number of 4-positions shared by more than 2 particles (SMASH rejects the event, listmodus.cc is_list_of_particles_invalid)."""
    keys = {}
    for r in arr:
        k = "%f %f %f %f" % (r[0], r[1], r[2], r[3])
        keys[k] = keys.get(k, 0) + 1
    return sum(1 for v in keys.values() if v > 2)


def smash_config(c, in_dir, in_name, end_time, seed, nevents=1):
    L = ["Logging:", "    default: INFO", "General:", "    Modus: List", "    Time_Step_Mode: Fixed",
         f"    Delta_Time: {c['time_step_fm']}", f"    End_Time: {end_time:.6f}", f"    Randomseed: {seed}", f"    Nevents: {nevents}",
         "Collision_Term:", "    Force_Decays_At_End: true"]
    if c["mode"] == "decays_only":
        L.append("    No_Collisions: true")
    if c["em_decays"] == "on":
        L.append("    Ignore_Minimum_Decay_Width_For_Decays_At_The_End: true")
    L += ["Modi:", "    List:", f"        File_Directory: \"{in_dir}\"", f"        Filename: \"{in_name}\"",
          "Output:", "    Particles:", "        Format: [\"Oscar2013\"]", "        Only_Final: \"Yes\"", "        Extended: true"]
    if c["provenance"]:
        L += ["    Collisions:", "        Format: [\"Oscar2013\"]", "        Print_Start_End: true"]
    if c["potentials"] == "skyrme_symmetry" and c["mode"] == "full":
        h, cell = c["lattice_half_size_fm"], c["lattice_cell_fm"]
        L += ["Potentials:", "    Skyrme:", f"        Skyrme_A: {c['skyrme_A_MeV']}", f"        Skyrme_B: {c['skyrme_B_MeV']}",
              f"        Skyrme_Tau: {c['skyrme_tau']}", "    Symmetry:", f"        S_Pot: {c['symmetry_S_pot_MeV']}",
              "Lattice:", "    Automatic: false", f"    Origin: [{-h[0]}, {-h[1]}, {-h[2]}]", f"    Sizes: [{2*h[0]}, {2*h[1]}, {2*h[2]}]",
              f"    Cell_Number: [{int(2*h[0]/cell)}, {int(2*h[1]/cell)}, {int(2*h[2]/cell)}]"]
    return "\n".join(L) + "\n"


def parse_collisions(path):
    """Per event of a SMASH OSCAR2013 collisions file (Print_Start_End): list of (start, interactions); start = (ids, pdgs, p3),
    interactions = (type, time, in_ids, out_ids). Particle ids restart at 0 in every event (Particles::reset); the caller checks this."""
    events, start, inter = [], None, []
    lines = open(path).read().splitlines()
    i, n = 0, len(lines)
    while i < n:
        ln = lines[i]
        if ln.startswith("# event") and " in " in ln:
            if start is not None:
                events.append((start, inter)); inter = []
            k = int(ln.split()[-1]); rows = [lines[i + 1 + j].split() for j in range(k)]
            start = (np.array([int(r[10]) for r in rows]), np.array([int(r[9]) for r in rows]),
                     np.array([[float(r[6]), float(r[7]), float(r[8])] for r in rows]).reshape(-1, 3))
            i += 1 + k
        elif ln.startswith("# interaction"):
            tok = ln.split()
            nin, nout, typ = int(tok[3]), int(tok[5]), int(tok[-1])
            rows = [lines[i + 1 + j].split() for j in range(nin + nout)]
            ins, outs = rows[:nin], rows[nin:]
            t = float(outs[0][0]) if outs else float(ins[0][0])
            inter.append((typ, t, [int(r[10]) for r in ins], [int(r[10]) for r in outs]))
            i += 1 + nin + nout
        else:
            i += 1
    if start is not None:
        events.append((start, inter))
    return events


def trace_origin(n_in, n_thermal, inter):
    """Origin code per particle id: 0 thermal, 1 corona, 2 mixed ancestry. Ids 0..n_in-1 are the input rows (checked by the caller)."""
    org = {i: (0 if i < n_thermal else 1) for i in range(n_in)}
    for typ, t, ins, outs in inter:
        o = {org.get(i, 3) for i in ins}
        code = o.pop() if len(o) == 1 else 2
        for j in outs:
            org[j] = code
    return org


def run_chunk(args):
    """One SMASH process for the samples `ks` (List modus, one event per sample, Nevents = len(ks)). Returns one result dict per sample."""
    ks, arrs, nths, c, smash, workdir, end_time, cache = args
    d = os.path.join(workdir, f"chunk_{ks[0]:03d}")
    os.makedirs(d, exist_ok=True)
    t0 = time.time()
    write_oscar_blocks(os.path.join(d, "in.oscar"), [(i, a) for i, a in enumerate(arrs)], generator="spf_afterburner input")
    open(os.path.join(d, "config.yaml"), "w").write(smash_config(c, d, "in.oscar", end_time, int(c["seed"]) * 100003 + ks[0], len(ks)))
    out = os.path.join(d, "smash_out")
    cmd = [smash, "-i", os.path.join(d, "config.yaml"), "-o", out, "-f"] + (["-t", cache] if cache else [])
    with open(os.path.join(d, "smash.log"), "w") as log:
        t1 = time.time()
        rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=os.path.dirname(os.path.abspath(smash)))
        wall_smash = time.time() - t1
    logtxt = open(os.path.join(d, "smash.log"), errors="replace").read()
    rows = re.findall(r"INFO\s+Experiment\s+:\s+[-\d.]+\s+[-\d.]+\s+[-\d.]+\s+[-\d.]+\s+[-\d.]+\s+[-\d.]+\s+\d+\s+\d+\s+([\d.]+) \[s\]", logtxt)
    startup = float(rows[0]) if rows else None          # SMASH's own computing time at the first printed time step of the first event
    base = {"rc": rc, "chunk_wall_s": wall_smash, "chunk_n": len(ks), "startup_s": startup, "log_n_error": len(re.findall(r"\bERROR\b|\bFATAL\b", logtxt)),
            "log_n_same_position": len(re.findall(r"same position|same 4-position", logtxt)),
            "log_n_unknown_pdg": len(re.findall(r"does not recognize pdg", logtxt)), "log_unformed_warning": "unformed particles" in logtxt,
            "tabulations_found": len(re.findall(r"Tabulation found", logtxt)), "tabulations_calculated": len(re.findall(r"Calculating integral", logtxt))}
    res = []
    fin_blocks = []
    if rc == 0 and os.path.exists(os.path.join(out, "particle_lists.oscar")):
        cols, blocks = read_oscar_blocks(os.path.join(out, "particle_lists.oscar"))
        fin_blocks = [b for (lab, kind), b in blocks if kind == "out"]
    events = []
    if c["provenance"] and os.path.exists(os.path.join(out, "full_event_history.oscar")):
        events = parse_collisions(os.path.join(out, "full_event_history.oscar"))
    for i, k in enumerate(ks):
        r = dict(base); r["k"] = k
        r["wall_smash_s"] = wall_smash / len(ks); r["wall_total_s"] = (time.time() - t0) / len(ks)
        r["ok"] = bool(rc == 0 and len(fin_blocks) == len(ks))
        if not r["ok"]:
            r["log_tail"] = logtxt[-1500:]
            res.append(r); continue
        r["cols"] = cols; r["final"] = fin_blocks[i]
        if i < len(events):
            (ids, pdgs, p3), inter = events[i]
            arr_in = arrs[i]
            r["start_ok"] = bool(len(ids) == len(arr_in) and np.array_equal(ids, np.arange(len(arr_in)))
                                 and np.array_equal(pdgs, arr_in[:, 9].astype(int)) and np.allclose(p3, arr_in[:, 6:9], rtol=0, atol=1e-6))
            r["inter"] = inter
            r["origin"] = trace_origin(len(arr_in), nths[i], inter) if r["start_ok"] else None
        res.append(r)
    if not c["keep_smash_files"] and os.path.exists(os.path.join(out, "full_event_history.oscar")):
        os.remove(os.path.join(out, "full_event_history.oscar"))
    return res


def thermal_count(sample_meta, n):
    tr = sample_meta.get("thermal_range")
    if tr:
        return int(tr["end_index"])
    cor = sample_meta.get("corona") or {}
    if cor.get("appended"):
        return int(cor["first_index"])
    return int(n)


def afterburn(sampler_dir, out_dir, cfg=None, smash=None, prefix="sampled", samples_subset=None):
    c = dict(DEFAULTS); c.update(cfg or {})
    if c["mode"] not in ("full", "decays_only", "off"):
        raise ValueError("afterburner.mode must be full, decays_only or off")
    smash = smash or os.environ.get("SPF_SMASH", "")
    if c["mode"] != "off" and (not smash or not os.path.exists(smash)):
        raise SystemExit("SMASH executable not found: pass --smash or set SPF_SMASH")
    os.makedirs(out_dir, exist_ok=True)
    _, blocks = read_oscar_blocks(os.path.join(sampler_dir, prefix + ".oscar"))
    smeta = json.load(open(os.path.join(sampler_dir, prefix + ".json")))["samples"]
    table = SmashTable(c["smash_particles_file"] or (default_particles_file(smash) if smash else ""))
    order, last_form, bypass, full_in = [], 0.0, {}, {}
    for (k, kind), arr in blocks:
        if samples_subset is not None and k not in samples_subset:
            continue
        nth_k = thermal_count(smeta[k] if k < len(smeta) else {}, len(arr))
        # SMASH's List modus accepts hadrons only: photons and leptons (|pdg| < 100) bypass the transport and are appended unchanged
        had = np.abs(arr[:, 9].astype(np.int64)) >= 100 if len(arr) else np.zeros(0, bool)
        bypass[k] = (arr[~had], np.flatnonzero(~had) < nth_k)
        full_in[k] = (arr, nth_k)
        order.append((k, arr[had], int(had[:nth_k].sum())))
        if len(arr):
            last_form = max(last_form, float(arr[:, 0].max()))
    end_time = float(c["end_time_fm"]) if c["end_time_fm"] > 0 else last_form + float(c["end_time_after_last_fm"])
    njobs = int(c["jobs"]) or max(1, (os.cpu_count() or 2) - 1)
    t_start = time.time()
    if c["mode"] == "off":
        results = [{"k": k, "ok": True, "final": np.column_stack([arr[:, :10], np.arange(len(arr)), arr[:, 11:12]]), "cols": COLS, "origin": {i: (0 if i < nth else 1) for i in range(len(arr))},
                    "inter": [], "wall_smash_s": 0.0, "wall_total_s": 0.0, "rc": 0} for k, arr, nth in order]
    else:
        work = os.path.join(out_dir, "smash_work")
        cache = c["cache_dir"] or os.environ.get("SPF_SMASH_CACHE", "") or os.path.join(out_dir, "smash_tabulations")
        os.makedirs(cache, exist_ok=True)
        n_per = int(c["samples_per_process"]) or len(order)
        chunks = [order[i:i + n_per] for i in range(0, len(order), n_per)]
        a_list = [([x[0] for x in ch], [x[1] for x in ch], [x[2] for x in ch], c, smash, work, end_time, os.path.abspath(cache)) for ch in chunks]
        with cf.ProcessPoolExecutor(max_workers=njobs) as ex:
            results = [r for rr in ex.map(run_chunk, a_list) for r in rr]
    wall = time.time() - t_start
    final_blocks, summaries, prov = [], [], {}
    for r in results:
        k = r["k"]; arr_in, nth = full_in[k]
        byp, byp_thermal = bypass[k]
        s = {"k": k, "ok": bool(r["ok"]), "rc": r.get("rc")}
        for key in ("log_n_error", "log_n_same_position", "log_n_unknown_pdg", "log_unformed_warning", "wall_smash_s", "wall_total_s", "log_tail", "chunk_wall_s", "chunk_n", "startup_s", "tabulations_found", "tabulations_calculated"):
            if key in r:
                s[key] = r[key]
        s["input"] = {**totals(arr_in), "E_on_smash_masses": energy_on_smash_masses(arr_in, table), "n_thermal": nth,
                      "n_corona": len(arr_in) - nth, "counts": counts_by_pdg(arr_in), "n_same_position_groups": same_position_groups(arr_in)}
        if not r["ok"]:
            summaries.append(s); continue
        fin = r["final"]; cols = r["cols"]; fin12 = fin[:, :12].copy()
        s["n_bypass"] = int(len(byp))
        if len(byp):
            add = byp[:, :12].copy()
            add[:, 10] = (fin12[:, 10].max() + 1 if len(fin12) else 0) + np.arange(len(add))   # fresh ids after SMASH's
            fin12 = np.vstack([fin12, add])
        s["final"] = {**totals(fin12), "counts": counts_by_pdg(fin12)}
        ein = s["input"]["E_on_smash_masses"]
        s["conservation"] = {"dB": s["final"]["B"] - s["input"]["B"], "dQ": s["final"]["Q"] - s["input"]["Q"],
                             "dE_vs_file": s["final"]["E"] - s["input"]["E"],
                             "dE_vs_smash_masses": (s["final"]["E"] - ein) if ein is not None else None,
                             "dPx": s["final"]["Px"] - s["input"]["Px"], "dPy": s["final"]["Py"] - s["input"]["Py"],
                             "dPz": s["final"]["Pz"] - s["input"]["Pz"]}
        inter = r.get("inter", [])
        is_coll = lambda it: it[0] not in NONCOLLISION_TYPES and len(it[2]) >= 2
        ncoll = sum(1 for it in inter if is_coll(it)); ndec = sum(1 for it in inter if it[0] == 5)
        dts = (0, 10, 20, 30, 40, 60, 80, 100)
        s["interactions"] = {"n_collisions": ncoll, "n_decays": ndec, "n_other": len(inter) - ncoll - ndec,
                             "collisions_after_last_formation_plus_dt": {str(dt): sum(1 for it in inter if is_coll(it) and it[1] > last_form + dt) for dt in dts},
                             "decays_after_last_formation_plus_dt": {str(dt): sum(1 for it in inter if it[0] == 5 and it[1] > last_form + dt) for dt in dts},
                             "collisions_per_input_particle": 2.0 * ncoll / max(len(arr_in), 1)}
        if "ncoll" in cols and len(fin):
            s["interactions"]["mean_ncoll_final_particles"] = float(fin[:, cols.index("ncoll")].mean())
        org = r.get("origin")
        if org is not None:
            nb = len(byp)
            code = np.array([org.get(int(i), 3) for i in fin12[:len(fin12) - nb, 10]] + [0 if t else 1 for t in byp_thermal], dtype=np.int8)
            s["provenance"] = {"available": True, **{f"n_{ORIGIN_NAMES[v]}": int((code == v).sum()) for v in range(4)}}
            prov[f"origin_{k}"] = code
        else:
            s["provenance"] = {"available": False, "reason": "collisions output missing or start list does not match the input rows"}
        prov[f"time_inter_{k}"] = np.array([it[1] for it in inter])
        prov[f"type_inter_{k}"] = np.array([it[0] for it in inter], dtype=np.int16)
        prov[f"id_{k}"] = fin12[:, 10].astype(np.int64)
        final_blocks.append((k, fin12))
        summaries.append(s)
    write_oscar_blocks(os.path.join(out_dir, "afterburner.oscar"), final_blocks, generator=f"spf_afterburner mode={c['mode']} end_time={end_time}")
    if prov:
        np.savez_compressed(os.path.join(out_dir, "afterburner_provenance.npz"), **prov)
    out = {"config": c, "end_time_fm": end_time, "last_formation_time_fm": last_form, "smash_particles_file_used": bool(table.mass),
           "jobs": njobs, "wall_total_s": wall, "n_samples": len(summaries), "n_ok": sum(1 for s in summaries if s["ok"]),
           "wall_per_sample_mean_s": float(np.mean([r.get("wall_total_s", 0) for r in results])) if results else 0.0,
           "samples": summaries, "origin_codes": ORIGIN_NAMES,
           "origin_note": "origin_<k> arrays in afterburner_provenance.npz are aligned with the rows of block k of afterburner.oscar"}
    json.dump(out, open(os.path.join(out_dir, "afterburner.json"), "w"), indent=1)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sampler-dir", required=True)
    ap.add_argument("--prefix", default="sampled")
    ap.add_argument("--out", required=True)
    ap.add_argument("--smash", default="")
    ap.add_argument("--config", default="", help="JSON file with an 'afterburner' block (default: config/defaults.json of the repository)")
    ap.add_argument("overrides", nargs="*", help="afterburner.key=value")
    a = ap.parse_args()
    cfg = {}
    cpath = a.config or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "config", "defaults.json")
    if os.path.exists(cpath):
        cfg.update(json.load(open(cpath)).get("afterburner", {}))
    for o in a.overrides:
        key, val = o.split("=", 1)
        key = key.replace("afterburner.", "")
        if key not in DEFAULTS:
            raise SystemExit(f"unknown key afterburner.{key}")
        try:
            cfg[key] = json.loads(val)
        except ValueError:
            cfg[key] = val
    out = afterburn(a.sampler_dir, a.out, cfg, a.smash or None, a.prefix)
    print(json.dumps({k: out[k] for k in ("end_time_fm", "jobs", "wall_total_s", "n_samples", "n_ok")}))
    return 0 if out["n_ok"] == out["n_samples"] else 1


if __name__ == "__main__":
    sys.exit(main())
