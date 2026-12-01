#!/usr/bin/env python3
"""Test A4 of WP10c: full vs decays_only vs off on the same sampled events.

  analyse_d1.py ROOT --json OUT.json --fig OUT.png [--events 0 1 2 3 4]

ROOT/ab/<mode>/event_NNN/afterburner.{oscar,json} as written by test_afterburner.py. Computes per-sample multiplicities, the mean number of
collisions per particle, pT and rapidity spectra of p and pi-, and the proton pair correlation C(k*) at small relative momentum
(same-sample pairs / pairs mixed between different events, same-charge protons, no quantum or final-state interaction in the input).
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import spf_afterburner as ab

SPECIES = {"p": 2212, "n": 2112, "pi+": 211, "pi-": -211, "pi0": 111, "K+": 321, "K-": -321, "K0": 311, "K0bar": -311, "K0S": 310, "K0L": 130,
           "Lambda": 3122, "Sigma0": 3212, "d": 1000010020}
MODES = ["off", "decays_only", "full"]
LABEL = {"off": "off (pass-through)", "decays_only": "decays only", "full": "full (collisions + decays)"}


def kstar(p1, p2, m=0.938272):
    """Pair rest-frame relative momentum k* for arrays (n,4) of (E, px, py, pz) of two equal-mass particles."""
    P = p1 + p2
    s = P[:, 0] ** 2 - (P[:, 1:] ** 2).sum(1)
    q = p1 - p2
    qP = (q[:, 0] * P[:, 0] - (q[:, 1:] * P[:, 1:]).sum(1))
    q2 = q[:, 0] ** 2 - (q[:, 1:] ** 2).sum(1)
    return 0.5 * np.sqrt(np.maximum(-(q2 - qP ** 2 / s), 0.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("--json", required=True); ap.add_argument("--fig", required=True)
    ap.add_argument("--events", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    a = ap.parse_args()
    D = {m: {} for m in MODES}
    for m in MODES:
        for ev in a.events:
            d = os.path.join(a.root, "ab", m, f"event_{ev:03d}")
            _, blocks = ab.read_oscar_blocks(os.path.join(d, "afterburner.oscar"))
            D[m][ev] = {"blocks": [b for _, b in blocks], "meta": json.load(open(os.path.join(d, "afterburner.json")))}
    R = {"multiplicity_per_sample": {}, "collisions": {}, "provenance": {}, "correlation": {}}
    for m in MODES:
        R["multiplicity_per_sample"][m] = {}
        for name, pdg in SPECIES.items():
            v = np.array([(b[:, 9] == pdg).sum() for ev in a.events for b in D[m][ev]["blocks"]], float)
            R["multiplicity_per_sample"][m][name] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)), "n_samples": int(len(v))}
        tot = np.array([len(b) for ev in a.events for b in D[m][ev]["blocks"]], float)
        R["multiplicity_per_sample"][m]["all_particles"] = {"mean": float(tot.mean()), "std": float(tot.std(ddof=1))}
        per_event = {ev: {n: float(np.mean([(b[:, 9] == p).sum() for b in D[m][ev]["blocks"]])) for n, p in (("p", 2212), ("n", 2112), ("pi-", -211))} for ev in a.events}
        R["multiplicity_per_sample"][m]["per_event_mean"] = per_event
    for m in ("decays_only", "full"):
        S = [s for ev in a.events for s in D[m][ev]["meta"]["samples"]]
        R["collisions"][m] = {"mean_n_collisions": float(np.mean([s["interactions"]["n_collisions"] for s in S])),
                              "mean_n_decays": float(np.mean([s["interactions"]["n_decays"] for s in S])),
                              "mean_collisions_per_input_particle": float(np.mean([s["interactions"]["collisions_per_input_particle"] for s in S])),
                              "mean_ncoll_of_final_particles": float(np.mean([s["interactions"].get("mean_ncoll_final_particles", np.nan) for s in S]))}
        pr = [s["provenance"] for s in S if s["provenance"]["available"]]
        if pr:
            R["provenance"][m] = {k: float(np.mean([p[k] for p in pr])) for k in ("n_thermal", "n_corona", "n_mixed", "n_unknown")}
    # spectra
    ybins = np.linspace(-2.0, 2.0, 21); ptb = np.linspace(0.0, 1.6, 17)
    sp = {}
    for m in MODES:
        for name, pdg in (("p", 2212), ("pi-", -211)):
            P = np.concatenate([b[b[:, 9] == pdg] for ev in a.events for b in D[m][ev]["blocks"]])
            ns = sum(len(D[m][ev]["blocks"]) for ev in a.events)
            y = 0.5 * np.log((P[:, 5] + P[:, 8]) / (P[:, 5] - P[:, 8])); pt = np.hypot(P[:, 6], P[:, 7])
            hy, _ = np.histogram(y, ybins); w = np.diff(ybins)
            sel = np.abs(y) < 0.5
            hp, _ = np.histogram(pt[sel], ptb)
            pc = 0.5 * (ptb[1:] + ptb[:-1])
            sp[(m, name)] = (hy / ns / w, hp / ns / np.diff(ptb) / (2 * np.pi * pc) / 1.0, hy, hp)
    # correlation of protons: same-sample pairs vs pairs from different events (mixed), |y| < 1
    kb = np.linspace(0, 0.5, 11)
    def protons(m, ev):
        out = []
        for b in D[m][ev]["blocks"]:
            P = b[b[:, 9] == 2212]
            y = 0.5 * np.log((P[:, 5] + P[:, 8]) / (P[:, 5] - P[:, 8]))
            P = P[np.abs(y) < 1.0]
            out.append(P[:, [5, 6, 7, 8]])
        return out
    corr = {}
    for m in MODES:
        pl = {ev: protons(m, ev) for ev in a.events}
        same = []; mixed = []
        for ev in a.events:
            for P in pl[ev]:
                i, j = np.triu_indices(len(P), 1)
                if len(i): same.append(kstar(P[i], P[j]))
        rng = np.random.default_rng(1)
        for ev in a.events:
            for P in pl[ev]:
                ev2 = [e for e in a.events if e != ev]
                for _ in range(3):
                    Q = pl[int(rng.choice(ev2))][int(rng.integers(len(pl[ev2[0]])))]
                    n = min(len(P), len(Q))
                    # all pairs between the two lists
                    ii, jj = np.meshgrid(np.arange(len(P)), np.arange(len(Q)), indexing="ij")
                    mixed.append(kstar(P[ii.ravel()], Q[jj.ravel()]))
        s = np.concatenate(same); mx = np.concatenate(mixed)
        hs, _ = np.histogram(s, kb); hm, _ = np.histogram(mx, kb)
        ns_ = len(s); nm_ = len(mx)
        C = (hs / ns_) / np.maximum(hm / nm_, 1e-300)
        Cerr = C * np.sqrt(1 / np.maximum(hs, 1) + 1 / np.maximum(hm, 1))
        corr[m] = {"kstar_edges": kb.tolist(), "C": C.tolist(), "err": Cerr.tolist(), "pairs_same": int(ns_), "pairs_mixed": int(nm_),
                   "C_first_bin(k*<0.05)": float(C[0]), "C_first_bin_err": float(Cerr[0])}
    R["correlation"] = corr
    json.dump(R, open(a.json, "w"), indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(14, 8))
    col = {"off": "C0", "decays_only": "C1", "full": "C3"}
    yc = 0.5 * (ybins[1:] + ybins[:-1]); pc = 0.5 * (ptb[1:] + ptb[:-1])
    for r, name in enumerate(("p", "pi-")):
        for m in MODES:
            hy, hp, ny, npt = sp[(m, name)]
            ax[r, 0].errorbar(yc, hy, yerr=np.sqrt(ny) / (sum(len(D[m][ev]["blocks"]) for ev in a.events) * np.diff(ybins)), fmt="o-", color=col[m], ms=3, label=LABEL[m])
            ax[r, 1].errorbar(pc, hp, fmt="o-", color=col[m], ms=3, label=LABEL[m])
        ax[r, 0].set_xlabel("rapidity y (CM frame)"); ax[r, 0].set_ylabel(f"dN/dy of {name} per sample"); ax[r, 0].set_title(f"{name}: rapidity")
        ax[r, 1].set_xlabel("$p_T$ [GeV]"); ax[r, 1].set_ylabel(r"$d^2N/(2\pi p_T dp_T dy)$ [GeV$^{-2}$], |y|<0.5"); ax[r, 1].set_yscale("log"); ax[r, 1].set_title(f"{name}: $p_T$")
        ax[r, 0].legend(fontsize=8); ax[r, 1].legend(fontsize=8)
    kc = 0.5 * (kb[1:] + kb[:-1])
    for m in MODES:
        ax[0, 2].errorbar(kc, corr[m]["C"], yerr=corr[m]["err"], fmt="o-", color=col[m], ms=3, label=LABEL[m])
    ax[0, 2].axhline(1, color="gray", lw=0.5); ax[0, 2].set_xlabel("$k^*$ [GeV]"); ax[0, 2].set_ylabel("C($k^*$) = same-sample / mixed"); ax[0, 2].set_title("pp pair ratio, |y|<1 (5 events x 10 samples)")
    ax[0, 2].legend(fontsize=8)
    names = ["p", "n", "pi+", "pi-", "pi0", "K+", "K-", "K0", "K0bar", "Lambda"]
    xs = np.arange(len(names)); wd = 0.27
    for i, m in enumerate(MODES):
        ax[1, 2].bar(xs + (i - 1) * wd, [R["multiplicity_per_sample"][m][n]["mean"] for n in names], wd, color=col[m], label=LABEL[m])
    ax[1, 2].set_xticks(xs); ax[1, 2].set_xticklabels(names, rotation=45); ax[1, 2].set_yscale("log"); ax[1, 2].set_ylabel("mean multiplicity per sample"); ax[1, 2].set_title("multiplicities")
    ax[1, 2].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(a.fig, dpi=130)
    print(json.dumps({"mult": {m: {n: round(R["multiplicity_per_sample"][m][n]["mean"], 2) for n in names} for m in MODES}, "coll": R["collisions"], "C0": {m: corr[m]["C_first_bin(k*<0.05)"] for m in MODES}}, indent=1))


if __name__ == "__main__":
    main()
