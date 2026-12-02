#!/usr/bin/env python3
"""Density-moment enhancement of one event run with several equations of state (WP11 checks T4, T5).

  plot_d2_event.py --out d2_event0.png --json d2_event0.json --run crossover=runs/table_crossover --run two_phase=runs/table_two_phase ...

Reads <dir>/event_000/observables.csv and summary.json of each run; the enhancement is mom_N(t) / mom_N(t = 0) (t after t_init) for N = 5, 7.
Writes the figure (two panels, N = 5 and 7) and a JSON with per run: status, steps, recovery failures, fluid end time, unstable_fraction_peak,
maximum enhancement and its time for N = 5, 7 (whole event and t - t_init <= --window), surface closure (baryon, energy).  numpy and matplotlib.
"""
import argparse, csv, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

STYLE = {"crossover": ("#d95f02", "-"), "two_phase": ("#1f4e9c", "-"), "maxwell": ("#7f7f7f", ":"), "cp_Tc120": ("#1b9e77", "--"), "cp_Tc107": ("#7570b3", "--")}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--json", required=True)
    ap.add_argument("--run", action="append", required=True); ap.add_argument("--event", type=int, default=0)
    ap.add_argument("--window", type=float, default=2.5, help="also report the maximum for t - t_init <= window (fm/c)"); a = ap.parse_args()
    plt.rcParams.update({"font.size": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7})
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8), gridspec_kw=dict(wspace=0.25)); res = {}
    for spec in a.run:
        lab, d = spec.split("=", 1); ed = os.path.join(d, "event_%03d" % a.event)
        rows = list(csv.DictReader(open(os.path.join(ed, "observables.csv")))); s = json.load(open(os.path.join(ed, "summary.json")))
        t = np.array([float(r["t_fm"]) for r in rows]); out = dict(status=s["status"], steps=s["steps"], recovery_failures=s["recovery_failures"],
            fluid_end_time_fm=s.get("fluid_end_time_fm"), unstable_fraction_peak=s.get("unstable_fraction_peak"), eos_model=s.get("eos_model"),
            closure_B=s.get("particlisation", {}).get("closure", {}).get("B"), closure_E=s.get("particlisation", {}).get("closure", {}).get("E"))
        c, ls = STYLE.get(lab, ("k", "-"))
        for ax, n in zip(axs, (5, 7)):
            m = np.array([float(r["mom%d" % n]) for r in rows]); en = m/m[0]; k = int(np.argmax(en))
            out["N%d_max_enhancement" % n] = float(en[k]); out["N%d_time_of_max_fm" % n] = float(t[k])
            w = t <= a.window; kw = int(np.argmax(np.where(w, en, -np.inf))); out["N%d_max_enhancement_t_le_window" % n] = float(en[kw]); out["N%d_time_of_max_in_window_fm" % n] = float(t[kw])
            ax.plot(t, en, color=c, ls=ls, lw=1.3, label=lab.replace("_", " "))
        res[lab] = out
    for ax, n in zip(axs, (5, 7)):
        ax.set_xlabel("t - t_init (fm/c)"); ax.set_ylabel("mom_%d(t) / mom_%d(t_init)" % (n, n)); ax.axhline(1, color="k", lw=0.4)
        ax.set_title("N = %d, 3 A GeV event %d, dx = 0.2 fm" % (n, a.event), loc="left")
    axs[1].legend(frameon=False, loc="upper left"); fig.subplots_adjust(left=0.08, right=0.99, bottom=0.17, top=0.9); fig.savefig(a.out, dpi=200)
    json.dump(res, open(a.json, "w"), indent=1); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
