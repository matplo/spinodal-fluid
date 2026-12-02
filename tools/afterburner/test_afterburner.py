#!/usr/bin/env python3
"""Acceptance tests A1 - A3 of the afterburner (WP10c). Run where SMASH lives (environment variable SPF_SMASH).

  test_afterburner.py --sampler-root DIR --events 0 1 2 3 4 --out DIR --json result.json

DIR/event_NNN/ holds sampled.oscar and sampled.json of each event. Runs the three modes on every event and checks:
A1  mode off: count in = count out; SMASH (mode full) reads every sample: rc 0, no 'same position' message, no unknown-PDG message.
A2  mode full: B and Q exact per sample; E and P to SMASH precision (reported: relative to the energy on the SMASH mass shell).
A3  mode decays_only: no particle with a strong-decay width (> 1e-5 GeV in SMASH's particles.txt) left; remaining PDGs listed.
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import spf_afterburner as ab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sampler-root", required=True); ap.add_argument("--events", type=int, nargs="+", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--json", required=True)
    ap.add_argument("--smash", default=os.environ.get("SPF_SMASH", ""))
    ap.add_argument("--jobs", type=int, default=0)
    a = ap.parse_args()
    table = ab.SmashTable(ab.default_particles_file(a.smash))
    R = {"A1": {}, "A2": {}, "A3": {}, "timing": {}}
    res = {m: {} for m in ("off", "decays_only", "full")}
    for ev in a.events:
        sd = os.path.join(a.sampler_root, f"event_{ev:03d}")
        for m in res:
            res[m][ev] = ab.afterburn(sd, os.path.join(a.out, m, f"event_{ev:03d}"), {"mode": m, "jobs": a.jobs}, a.smash)
            R["timing"].setdefault(m, {})[ev] = {"wall_s": res[m][ev]["wall_total_s"], "jobs": res[m][ev]["jobs"], "n_samples": res[m][ev]["n_samples"],
                                                  "wall_per_sample_mean_s": res[m][ev]["wall_per_sample_mean_s"], "end_time_fm": res[m][ev]["end_time_fm"]}
    # A1
    n_in = n_out = n_samples = n_ok_full = 0; same_pos = unknown = errors = rc_bad = 0; same_pos_in = 0
    for ev in a.events:
        for so, sf in zip(res["off"][ev]["samples"], res["full"][ev]["samples"]):
            n_samples += 1; n_in += so["input"]["N"]; n_out += so["final"]["N"]
            same_pos_in += so["input"]["n_same_position_groups"]
            n_ok_full += int(sf["ok"]); rc_bad += int(sf["rc"] != 0)
            same_pos += sf.get("log_n_same_position", 0); unknown += sf.get("log_n_unknown_pdg", 0); errors += sf.get("log_n_error", 0)
    R["A1"] = {"samples": n_samples, "mode_off_n_in": n_in, "mode_off_n_out": n_out, "smash_read_ok_samples": n_ok_full, "smash_rc_nonzero": rc_bad,
               "same_position_messages": same_pos, "input_groups_with_more_than_2_at_one_position": same_pos_in, "unknown_pdg_messages": unknown,
               "log_ERROR_or_FATAL_lines": errors,
               "pass": bool(n_in == n_out and n_ok_full == n_samples and same_pos == 0 and same_pos_in == 0 and unknown == 0 and rc_bad == 0)}
    # A2
    dB = dQ = 0; dE = []; dEf = []; dP = []; frac_ok = 0
    for ev in a.events:
        for s in res["full"][ev]["samples"]:
            c = s["conservation"]; dB = max(dB, abs(c["dB"])); dQ = max(dQ, abs(c["dQ"]))
            den = s["input"]["E_on_smash_masses"] or s["input"]["E"]
            dE.append(abs(c["dE_vs_smash_masses"]) / den if c["dE_vs_smash_masses"] is not None else np.nan)
            dEf.append(abs(c["dE_vs_file"]) / s["input"]["E"])
            dP.append(max(abs(c["dPx"]), abs(c["dPy"]), abs(c["dPz"])))
    R["A2"] = {"max_abs_dB": int(dB), "max_abs_dQ": int(dQ), "max_rel_dE_vs_smash_mass_shell": float(np.nanmax(dE)), "median_rel_dE_vs_smash_mass_shell": float(np.nanmedian(dE)),
               "max_rel_dE_vs_file_masses": float(np.max(dEf)), "max_abs_dP_GeV": float(np.max(dP)),
               "note": "E is compared with the input energy recomputed on SMASH pole masses (the list modus resets masses); the file-mass value is also given",
               "pass_BQ": bool(dB == 0 and dQ == 0)}
    # A3
    left = {}; bad = 0; summary = {}
    for ev in a.events:
        for s in res["decays_only"][ev]["samples"]:
            for p, n in s["final"]["counts"].items():
                w = table.width.get(int(p), 0.0)
                left[p] = left.get(p, 0) + n
                if w > 1e-5:
                    bad += n
    keys = {"p": 2212, "n": 2112, "pi+": 211, "pi-": -211, "pi0": 111, "K+": 321, "K-": -321, "K0": 311, "K0bar": -311, "K0S": 310, "K0L": 130, "Lambda": 3122, "Sigma0": 3212}
    ns = sum(len(res["decays_only"][ev]["samples"]) for ev in a.events)
    R["A3"] = {"n_particles_with_width_above_1e-5_GeV_left": int(bad), "remaining_pdgs_total_counts": {k: int(v) for k, v in sorted(left.items(), key=lambda kv: -kv[1])},
               "mean_per_sample": {n: left.get(str(c), 0) / ns for n, c in keys.items()}, "n_samples": ns, "pass": bool(bad == 0)}
    json.dump(R, open(a.json, "w"), indent=1)
    print(json.dumps({k: R[k].get("pass", None) for k in ("A1", "A2", "A3")}), json.dumps(R["A1"]), json.dumps(R["A2"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
