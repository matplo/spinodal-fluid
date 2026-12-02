#!/usr/bin/env python3
"""Recompute test A2 from stored afterburner outputs (no SMASH run): input energy on the SMASH mass shell of the stable particles
(see energy_on_smash_masses) against the final energy of mode full, per sample. Needs SPF_PARTICLES (SMASH particles.txt).

  recompute_A2.py --sampler-root DIR --ab-root DIR/ab --particles PATH --events 0 1 2 3 4 --json OUT
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import spf_afterburner as ab

ap = argparse.ArgumentParser()
ap.add_argument("--sampler-root", required=True); ap.add_argument("--ab-root", required=True); ap.add_argument("--particles", required=True)
ap.add_argument("--events", type=int, nargs="+", required=True); ap.add_argument("--json", required=True)
a = ap.parse_args()
table = ab.SmashTable(a.particles)
out = {}
for mode in ("decays_only", "full"):
    rel, dP, dB, dQ = [], [], 0, 0
    for ev in a.events:
        _, blocks = ab.read_oscar_blocks(os.path.join(a.sampler_root, f"event_{ev:03d}", "sampled.oscar"))
        j = json.load(open(os.path.join(a.ab_root, mode, f"event_{ev:03d}", "afterburner.json")))
        for (k, kind), arr in blocks:
            s = j["samples"][k]; ein = ab.energy_on_smash_masses(arr, table)
            rel.append(abs(s["final"]["E"] - ein) / ein)
            dP.append(max(abs(s["conservation"][c]) for c in ("dPx", "dPy", "dPz")))
            dB = max(dB, abs(s["conservation"]["dB"])); dQ = max(dQ, abs(s["conservation"]["dQ"]))
    out[mode] = {"n_samples": len(rel), "max_rel_dE": float(max(rel)), "median_rel_dE": float(np.median(rel)), "max_abs_dP_GeV": float(max(dP)),
                 "max_abs_dB": int(dB), "max_abs_dQ": int(dQ)}
json.dump(out, open(a.json, "w"), indent=1); print(json.dumps(out, indent=1))
