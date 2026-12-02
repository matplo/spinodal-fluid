#!/usr/bin/env python3
"""Figures and numbers of WP11 (crossover EoS and critical-point family; docs/eos_finite_T.md sections 7 - 8).

  python plot_d2.py --scan scan.npz [--work data/eos/generated] [--out docs/figures] [--json d2_figures.json] [--nproc 16]

  eos_crossover_phase_T_rho.png   (rho/rho_s, T): two-phase coexistence (binodal; the mixed-phase region of the Maxwell table) and isothermal
                                  spinodal, crossover pseudo-transition line (maximum of chi_B = (d rho/d mu)_T) with the half-maximum band
  eos_cp_family_T_rho.png         isothermal and isentropic spinodals and binodals of the two-phase table and of the two critical-point-family tables
  eos_crossover_vs2_isentropes.png  v_s^2 along isentropes (fixed s/rho) through the starting points of 2, 3, 4 A GeV, five tables
  eos_crossover_p_eps.png         p(eps) at rho = 3, 6, 9 rho_s for the two-phase, Maxwell and crossover tables
Starting points (rho/rho_s, eps/eps_s): densest-energy bin of the (rho, eps) histogram at t_init of event 0 of the Stage B pilot
(two-phase run): 2 A GeV (5.65, 8.125), 3 A GeV (7.35, 11.625), 4 A GeV (7.55, 13.875) (bin centres, bin size 0.1 rho_s x 0.25 eps_s).
"""
import argparse, json, multiprocessing as mp, os, sys, warnings
import numpy as np
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here); sys.path.insert(0, os.path.join(here, ".."))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import eos2b as E
from check_tables import Tab
from check_d2 import canonical_vs2, CP
warnings.filterwarnings("ignore")
ROOT = os.path.abspath(os.path.join(here, "..", "..", ".."))
RHO_S, EPS_S = 0.153, 0.153*0.940
STARTS = {2: (5.65, 8.125), 3: (7.35, 11.625), 4: (7.55, 13.875)}
COL = {"eos_two_phase": "#1f4e9c", "eos_maxwell": "#7f7f7f", "eos_crossover": "#d95f02", "eos_cp_Tc120": "#1b9e77", "eos_cp_Tc107": "#7570b3"}
LAB = {"eos_two_phase": "two-phase (T_c = 142.5 MeV)", "eos_maxwell": "Maxwell", "eos_crossover": "crossover",
       "eos_cp_Tc120": "CP family, T_c = 120 MeV", "eos_cp_Tc107": "CP family, T_c = 107.4 MeV (c_v < 0)"}


def pseudo_line(z):
    """per T: rho/rho_s at the maximum of chi_B over rho >= rho_s (local maximum), half-maximum band; nan when there is no local maximum."""
    from scipy.signal import argrelmax
    out = []
    for i, T in enumerate(z["T"]):
        sel = z["y"] >= 1.0; yy = z["y"][sel]; cc = z["chi"][i][sel]; k = argrelmax(cc)[0]
        if len(k) == 0: out.append((T, np.nan, np.nan, np.nan)); continue
        k = k[np.argmax(cc[k])]; half = 0.5*cc[k]; l = k; r = k
        while l > 0 and cc[l] > half: l -= 1
        while r < len(cc) - 1 and cc[r] > half: r += 1
        out.append((T, yy[k], yy[l] if cc[l] <= half else np.nan, yy[r] if cc[r] <= half else np.nan))
    return np.array(out)


def _binodal(args):
    name, T = args
    import make_finite_T_table as Mk
    M = E.TwoPhase(os.path.join(ROOT, "data", "eos", "finite_T", "coex_pure.npz"), B_f=CP[name]); pr = Mk.maxwell_pair(M, float(T))
    return (np.nan, np.nan) if pr is None else (pr[0], pr[1])


def isentrope(t, rho0, eps0, ygrid):
    """eps(rho) along s/rho = s/rho at the start (bisection on the table field s); returns eps (GeV/fm^3) and v_s^2."""
    sig = t.field("s", np.array(eps0), np.array(rho0))/rho0; rho = ygrid*RHO_S
    lo = np.interp(ygrid, np.arange(t.ny)*t.dy, t.emin) + 1e-9; hi = np.full_like(rho, 39.0*EPS_S)
    for _ in range(60):
        m = 0.5*(lo + hi); up = t.field("s", m, rho)/rho < sig; lo = np.where(up, m, lo); hi = np.where(up, hi, m)
    e = 0.5*(lo + hi); v, _ = t.vs2_h(e, rho); return e, v, float(sig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--scan", required=True); ap.add_argument("--work", default=os.path.join(ROOT, "data", "eos", "generated"))
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "figures")); ap.add_argument("--json"); ap.add_argument("--nproc", type=int, default=16)
    a = ap.parse_args(); plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7})
    z = dict(np.load(a.scan)); num = {}
    tabs = {k: Tab(os.path.join(a.work, k)) for k in COL}
    # ---------------------------------------------------------------- phase diagram
    PL = pseudo_line(z); co = z["coex"]; Tc = z["Tcoex"]
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    ok = np.isfinite(co[:, 0])
    ax.fill_betweenx(Tc[ok], co[ok, 0], co[ok, 1], color=COL["eos_two_phase"], alpha=0.15, lw=0)
    ax.plot(co[ok, 0], Tc[ok], color=COL["eos_two_phase"], lw=1.4, label="two-phase coexistence = Maxwell mixed phase")
    ax.plot(co[ok, 1], Tc[ok], color=COL["eos_two_phase"], lw=1.4)
    sk = np.isfinite(co[:, 2])
    ax.plot(co[sk, 2], Tc[sk], color=COL["eos_two_phase"], lw=1.0, ls="--", label="two-phase isothermal spinodal")
    ax.plot(co[sk, 3], Tc[sk], color=COL["eos_two_phase"], lw=1.0, ls="--")
    ax.plot([2.93], [142.5], "o", color=COL["eos_two_phase"], ms=4)
    g = np.isfinite(PL[:, 1]); b = g & np.isfinite(PL[:, 2]) & np.isfinite(PL[:, 3])
    ax.fill_betweenx(PL[b, 0], PL[b, 2], PL[b, 3], color=COL["eos_crossover"], alpha=0.15, lw=0, label="crossover: chi_B above half maximum")
    ax.plot(PL[g, 1], PL[g, 0], color=COL["eos_crossover"], lw=1.6, label="crossover pseudo-transition (max chi_B)")
    ax.set_xlim(0, 12.5); ax.set_ylim(0, 175); ax.set_xlabel("rho / rho_s"); ax.set_ylabel("T (MeV)")
    ax.set_title("Crossover line runs through the two-phase coexistence region", loc="left")
    ax.legend(frameon=False, loc="upper right"); fig.tight_layout(); fig.savefig(os.path.join(a.out, "eos_crossover_phase_T_rho.png"), dpi=200); plt.close(fig)
    num["pseudo_line"] = {f"{T:g}": dict(y_peak=float(y1), y_half_lo=float(y2), y_half_hi=float(y3)) for T, y1, y2, y3 in PL if T in (0.5, 30, 60, 90, 110, 120, 130, 135, 140, 145, 150, 155)}
    num["pseudo_line_last_T_MeV"] = float(PL[g, 0].max())
    num["coexistence_two_phase"] = {f"{T:g}": [float(v) for v in c] for T, c in zip(Tc, co) if T in (0, 60, 90, 110, 120, 130, 140)}
    # ---------------------------------------------------------------- CP family
    Tb = np.arange(0.0, 143.0, 2.0)
    with mp.get_context("fork").Pool(a.nproc) as pool:
        BN = {k: np.array(pool.map(_binodal, [(k, T) for T in Tb], chunksize=1)) for k in ("eos_cp_Tc120", "eos_cp_Tc107")}
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    ax.plot(co[ok, 0], Tc[ok], color=COL["eos_two_phase"], lw=1.3, label=LAB["eos_two_phase"]); ax.plot(co[ok, 1], Tc[ok], color=COL["eos_two_phase"], lw=1.3)
    for k in ("eos_cp_Tc120", "eos_cp_Tc107"):
        m = np.isfinite(BN[k][:, 0]); ax.plot(BN[k][m, 0], Tb[m], color=COL[k], lw=1.3, label=LAB[k]); ax.plot(BN[k][m, 1], Tb[m], color=COL[k], lw=1.3)
        num.setdefault("binodal", {})[k] = {f"{T:g}": [float(v) for v in BN[k][i]] for i, T in enumerate(Tb) if T % 20 == 0}
    for k in ("eos_two_phase", "eos_cp_Tc120", "eos_cp_Tc107"):        # isentropic spinodal from the table nodes (v_s^2 < 0, rho >= rho_s)
        t = tabs[k]; x = np.arange(t.nx)*t.dx; y = np.arange(t.ny)*t.dy
        e = np.broadcast_to(x[:, None]*EPS_S, (t.nx, t.ny)); r = np.broadcast_to(y[None, :]*RHO_S, (t.nx, t.ny)); v, _ = t.vs2_h(e, r)
        ab = (e >= t.emin[None, :]) & (y[None, :] >= 1.0); T = t.F["T"]*1000
        neg = ab & (v < 0); sel = neg & (T < 175)
        ax.scatter(np.broadcast_to(y[None, :], v.shape)[sel][::7], T[sel][::7], s=0.6, color=COL[k], alpha=0.35, lw=0)
    for k in ("eos_cp_Tc120", "eos_cp_Tc107"):
        c = dict(np.load(os.path.join(a.work, "canonical_" + k[4:] + ".npz"))); _, fpp, _ = canonical_vs2(c); yy = c["y"]
        rows = [(T, yy[(fpp[i] < 0) & (yy >= 1)].min(), yy[(fpp[i] < 0) & (yy >= 1)].max()) for i, T in enumerate(c["T"]) if ((fpp[i] < 0) & (yy >= 1)).any() and i % 4 == 0]
        rows = np.array(rows); ax.plot(rows[:, 1], rows[:, 0], color=COL[k], ls="--", lw=0.9); ax.plot(rows[:, 2], rows[:, 0], color=COL[k], ls="--", lw=0.9)
    ax.plot(co[sk, 2], Tc[sk], color=COL["eos_two_phase"], ls="--", lw=0.9); ax.plot(co[sk, 3], Tc[sk], color=COL["eos_two_phase"], ls="--", lw=0.9)
    ax.plot([], [], color="k", lw=1.3, label="binodal (solid)"); ax.plot([], [], color="k", ls="--", lw=0.9, label="isothermal spinodal (dashed)")
    ax.scatter([], [], s=6, color="k", alpha=0.5, label="isentropic spinodal, table nodes (dots)")
    ax.set_xlim(0, 12.5); ax.set_ylim(0, 160); ax.set_xlabel("rho / rho_s"); ax.set_ylabel("T (MeV)")
    ax.set_title("One parameter (plasma floor B_f) lowers the critical point", loc="left"); ax.legend(frameon=False, loc="lower left", fontsize=6)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "eos_cp_family_T_rho.png"), dpi=200); plt.close(fig)
    # ---------------------------------------------------------------- isentropes
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.8), sharey=True, gridspec_kw=dict(wspace=0.06))
    num["isentropes"] = {}
    for ax, (Eb, (y0, x0)) in zip(axs, STARTS.items()):
        yg = np.linspace(y0, 1.0, 400)
        for k in COL:
            e, v, sig = isentrope(tabs[k], y0*RHO_S, x0*EPS_S, yg)
            ax.plot(yg, v, color=COL[k], lw=1.2 if k in ("eos_two_phase", "eos_crossover") else 0.9, ls="-" if k != "eos_maxwell" else ":", label=LAB[k])
            num["isentropes"].setdefault(f"{Eb}AGeV", {})[k] = dict(s_over_rho=sig, vs2_min=float(v.min()), y_at_min=float(yg[v.argmin()]),
                                                                  vs2_lt0_y_range=[float(yg[v < 0].min()), float(yg[v < 0].max())] if (v < 0).any() else None, T_start_MeV=float(tabs[k].field("T", np.array(x0*EPS_S), np.array(y0*RHO_S))*1000))
        ax.axhline(0, color="k", lw=0.5); ax.set_xlim(1.0, 7.8); ax.set_ylim(-0.6, 1.0)
        ax.set_title(f"{Eb} A GeV", loc="left"); ax.text(0.03, 0.04, f"start ({y0}, {x0})", transform=ax.transAxes, fontsize=6)
        ax.set_xlabel("rho / rho_s (expansion: right to left)")
    axs[0].set_ylabel("v_s^2 at fixed s/rho"); axs[2].legend(frameon=False, loc="upper left", fontsize=5.5)
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.17, top=0.9); fig.savefig(os.path.join(a.out, "eos_crossover_vs2_isentropes.png"), dpi=200); plt.close(fig)
    # ---------------------------------------------------------------- p(eps)
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw=dict(wspace=0.28))
    for ax, yv in zip(axs, (3.0, 6.0, 9.0)):
        for k in ("eos_two_phase", "eos_maxwell", "eos_crossover"):
            t = tabs[k]; j = int(round(yv/t.dy)); em = t.emin[j]; e = np.linspace(em, 20*EPS_S, 400); p = t.field("p0", e, np.full_like(e, yv*RHO_S))
            ax.plot(e/EPS_S, p, color=COL[k], lw=1.2, ls="-" if k != "eos_maxwell" else ":", label=LAB[k])
        ax.set_title(f"rho = {yv:g} rho_s", loc="left"); ax.set_xlabel("eps / eps_s")
    axs[0].set_ylabel("p (GeV/fm^3)"); axs[0].legend(frameon=False, loc="upper left", fontsize=6)
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.17, top=0.9); fig.savefig(os.path.join(a.out, "eos_crossover_p_eps.png"), dpi=200); plt.close(fig)
    if a.json: json.dump(num, open(a.json, "w"), indent=1)
    print(json.dumps(num, indent=1)[:4000])


if __name__ == "__main__":
    main()
