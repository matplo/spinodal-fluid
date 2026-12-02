#!/usr/bin/env python3
"""Acceptance checks of the crossover table and of the critical-point family (WP11; docs/validation.md, section D2).

  python check_d2.py --work data/eos/generated --scan scan.npz --json d2_checks.json [--nproc 16]

--work holds eos_crossover, eos_cp_Tc120, eos_cp_Tc107 (.json/.bin), their canonical_*.npz, eos_two_phase and eos_maxwell; --scan is the dense
(T, rho) scan of crossover_scan.py (with --coex).  Checks:
  T1   table against the exact model at nodes: thermodynamic identity (C1 of WP2b) and the exact construction evaluated at the tabulated T
       (eps, p0, mu, s at 150 random nodes above the cold curve and the 24 nodes with the largest change under halving of the T grid; C2b of WP2b)
  T2   crossover stability: on the dense scan chi = d rho/d mu > 0, c_v = T ds/dT > 0, v_s^2 at fixed s/rho > 0 (outside the nuclear liquid-gas
       region of the hadron phase, which the crossover inherits unchanged); on the table: v_s^2 (bicubic reader port) at every node above the cold
       curve, T(eps) and s(eps) increasing in every column; cold curve equal to the two-phase table away from the transition
  CP   critical point (canonical lattice: highest T with f'' < 0), isentropic spinodal (v_s^2 < 0 on the canonical lattice, rho >= 1.5 rho_s:
       T intervals and end point), T = 0 isothermal spinodal densities
Units: tables GeV, fm; model MeV, fm.
"""
import argparse, json, multiprocessing as mp, os, sys, warnings
import numpy as np
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here); sys.path.insert(0, os.path.join(here, ".."))
import eos2b as E
from check_tables import Tab
warnings.filterwarnings("ignore")
ROOT = os.path.abspath(os.path.join(here, "..", "..", ".."))
RHO_S, M_N = 0.153, 0.940; EPS_S = RHO_S*M_N
CP = {"eos_cp_Tc120": 6.928857, "eos_cp_Tc107": 9.0}
_MODELS = {}


def model(name):
    if name not in _MODELS:
        if name == "eos_crossover":
            import eos_crossover as XC; _MODELS[name] = XC.Crossover()
        else:
            _MODELS[name] = E.TwoPhase(os.path.join(ROOT, "data", "eos", "finite_T", "coex_pure.npz"), B_f=CP[name])
    return _MODELS[name]


def _exact(args):
    name, T, rho = args; g = model(name).fs(float(T), np.array([rho])); f, mu, s = g["f"][0], g["mu"][0], g["s"][0]
    return dict(eps=(f + T*s)*1e-3, p=(mu*rho - f)*1e-3, mu=mu*1e-3, s=s)


def canonical_vs2(c):
    """v_s^2 at fixed s/rho, f'' and c_v on the canonical (T, rho) lattice (MeV, fm)."""
    Tg = c["T"]; rr = c["y"]*RHO_S; P = c["mu"]*rr - c["f"]; Ec = c["f"] + Tg[:, None]*c["s"]
    dT = lambda A: np.gradient(A, Tg, axis=0); dR = lambda A: np.gradient(A, rr, axis=1)
    with np.errstate(all="ignore"):
        vs = dT(P)/dT(Ec) + (rr[None, :]/(Ec + P))*(dR(P) - dT(P)*dR(Ec)/dT(Ec))
    return vs, dR(c["mu"]), Tg[:, None]*dT(c["s"])


def t1(name, t, work, nproc, rng):
    R = {}; x = np.arange(t.nx)*t.dx; y = np.arange(t.ny)*t.dy
    eps = x[:, None]*EPS_S + 0*y[None, :]; rho = y[None, :]*RHO_S + 0*x[:, None]; ab = eps >= t.emin[None, :]
    res = t.F["T"]*t.F["s"] - eps + t.F["mu"]*rho - t.F["p0"]
    R["identity_max_ratio"] = float((np.abs(res)/np.maximum(np.abs(t.F["p0"]), 1e-3))[ab].max())
    cand = np.argwhere(ab & (t.F["T"] > 0.002) & (t.F["T"] < 0.249)); sel = cand[rng.choice(len(cand), 150, replace=False)]
    import make_finite_T_table as Mk
    Mk.SPEC.update(model="crossover" if name == "eos_crossover" else "cp", name=name, B_f=CP.get(name))
    zc = dict(np.load(os.path.join(work, "canonical_" + name[4:] + ".npz"))); dm = Mk.dmu_dT_two_phase(zc)
    kc = Mk._kink_columns(work, name[4:], 1)
    idx = np.r_[np.arange(0, len(zc["T"]) - 1, 2), len(zc["T"]) - 1]; zh = {q: (zc[q][idx] if q in ("T", "f", "mu", "s") else zc[q]) for q in zc}
    A_ = Mk.build_arrays(zh, t.dx, t.nx, dm[idx], kc)
    r_ = np.where(ab, np.abs(t.F["p0"] - A_[0])/np.maximum(np.abs(t.F["p0"]), 1e-3), 0.0); top = np.argsort(r_.ravel())[-24:]
    stress = np.array([np.unravel_index(q, r_.shape) for q in top]); allsel = np.vstack([sel, stress])
    with mp.get_context("fork").Pool(nproc) as pool:
        ex = pool.map(_exact, [(name, t.F["T"][i, j]*1000, y[j]*RHO_S) for i, j in allsel], chunksize=1)
    def stats(ids):
        e = [ex[q] for q in ids]; nodes = [tuple(allsel[q]) for q in ids]
        er = max(abs(v["eps"] - i*t.dx*EPS_S)/(i*t.dx*EPS_S) for v, (i, j) in zip(e, nodes))
        pe = max(abs(v["p"] - t.F["p0"][i, j])/max(abs(v["p"]), 1e-3) for v, (i, j) in zip(e, nodes))
        me = max(abs(v["mu"] - t.F["mu"][i, j])/max(abs(v["mu"]), 1e-3) for v, (i, j) in zip(e, nodes))
        se = max(abs(v["s"] - t.F["s"][i, j])/abs(v["s"]) for v, (i, j) in zip(e, nodes))
        return dict(n=len(ids), eps_rel=float(er), p0_rel=float(pe), mu_rel=float(me), s_rel=float(se))
    R["exact_random"] = stats(range(len(sel))); R["exact_stress"] = stats(range(len(sel), len(allsel)))
    R["halving_change_max_after_refinement"] = {k: float(np.where(ab, np.abs(t.F[k] - A_[q])/np.maximum(np.abs(t.F[k]), fl if fl else 1e-300), 0).max())
                                                for q, k, fl in ((0, "p0", 1e-3), (1, "T", 0.0), (2, "mu", 1e-3), (3, "s", 0.0))}
    R["refinement_report"] = t.h.get("generator", {}).get("exact_refinement")
    return R


def table_vs2(t):
    x = np.arange(t.nx)*t.dx; y = np.arange(t.ny)*t.dy
    eps = np.broadcast_to(x[:, None]*EPS_S, (t.nx, t.ny)); rho = np.broadcast_to(y[None, :]*RHO_S, (t.nx, t.ny))
    v, _ = t.vs2_h(eps, rho); ab = eps >= t.emin[None, :]; return v, ab, y


def monotone(t, ab):
    both = ab[1:] & ab[:-1]; dT = np.diff(t.F["T"], axis=0); ds = np.diff(t.F["s"], axis=0)
    return dict(nodes_dT_deps_le0=int(((dT <= 0) & both).sum()), nodes_ds_deps_le0=int(((ds <= 0) & both).sum()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=os.path.join(ROOT, "data", "eos", "generated")); ap.add_argument("--scan", required=True)
    ap.add_argument("--json", required=True); ap.add_argument("--nproc", type=int, default=16)
    ap.add_argument("--skip", nargs="*", default=[], help="table stems to leave out"); a = ap.parse_args()
    R = {}; rng = np.random.default_rng(2026)
    tabs = {k: Tab(os.path.join(a.work, k)) for k in ("eos_crossover", "eos_cp_Tc120", "eos_cp_Tc107", "eos_two_phase", "eos_maxwell")
            if os.path.exists(os.path.join(a.work, k + ".json")) and k not in a.skip}
    for k in [q for q in ("eos_crossover", "eos_cp_Tc120", "eos_cp_Tc107") if q in tabs]:
        R.setdefault("T1", {})[k] = t1(k, tabs[k], a.work, a.nproc, rng); print(k, "T1", json.dumps(R["T1"][k]))
    # ---------------- T2: crossover stability
    z = dict(np.load(a.scan)); T = z["T"]; y = z["y"]; rho = y*RHO_S; hT = float(z["hT"])
    sT = (z["s_p"] - z["s_m"])/(2*hT); muT = (z["mu_p"] - z["mu_m"])/(2*hT); cv = T[:, None]*sT; chi = z["chi"]
    sr = np.gradient(z["s"], rho, axis=1); p = z["mu"]*rho - z["f"]; w = z["f"] + T[:, None]*z["s"] + p
    with np.errstate(all="ignore"):
        dTdr = (np.where(rho > 0, z["s"]/np.where(rho > 0, rho, 1), 0) - sr)/sT; vs2 = rho/w*(z["s"]*dTdr + rho*(1/chi + muT*dTdr))
    lg = chi <= 0; ok = ~lg & (y[None, :] > 0)
    ii, jj = np.where(lg)
    i_, j_ = np.unravel_index(np.argmin(np.where(ok, vs2, np.inf)), vs2.shape)
    R["T2_scan"] = dict(grid=dict(T_rows=int(len(T)), T_min=float(T[0]), T_max=float(T[-1]), rho_step_rhos=float(y[1] - y[0]), points=int(chi.size)),
        chi_le0_nodes=int(lg.sum()), chi_le0_region=dict(y_max=float(y[jj].max()) if len(jj) else None, T_max_MeV=float(T[ii].max()) if len(ii) else None),
        chi_min_outside=float(chi[ok].min()), cv_min=float(cv[:, 1:].min()), cv_min_rho_gt0_nodes_le0=int((cv[:, 1:] <= 0).sum()),
        vs2_min_outside_liquid_gas=float(vs2[i_, j_]), vs2_min_at=dict(T_MeV=float(T[i_]), y=float(y[j_])),
        vs2_le0_nodes_outside_liquid_gas=int(((vs2 <= 0) & ok).sum()),
        vs2_min_y_ge_1=float(np.where(ok & (y[None, :] >= 1), vs2, np.inf).min()))
    print("T2_scan", json.dumps(R["T2_scan"]))
    c = dict(np.load(os.path.join(a.work, "canonical_crossover.npz"))); vsc, fpp, cvc = canonical_vs2(c)
    hi = c["y"] >= 1.0
    R["T2_canonical"] = dict(fpp_min_y_ge_1=float(fpp[:, hi].min()), vs2_min_y_ge_1=float(np.nanmin(vsc[1:-1, hi][:, 1:-1])), cv_min=float(np.nanmin(cvc[1:-1, 1:])))
    t = tabs["eos_crossover"]; v, ab, yt = table_vs2(t); hiT = yt >= 1.0
    first = np.zeros_like(ab)
    for j in range(t.ny):
        w_ = np.where(ab[:, j])[0]
        if len(w_): first[w_[0], j] = True
    R["T2_table"] = dict(nodes_above_cold_curve=int(ab.sum()), vs2_min_y_ge_1=float(v[ab & hiT[None, :]].min()), vs2_neg_nodes_y_ge_1=int(((v <= 0) & ab & hiT[None, :]).sum()),
        vs2_min_y_lt_1=float(v[ab & ~hiT[None, :] & (yt[None, :] > 0)].min()), vs2_neg_nodes_y_lt_1=int(((v <= 0) & ab & ~hiT[None, :] & (yt[None, :] > 0)).sum()),
        vs2_min_excluding_first_node=float(v[ab & hiT[None, :] & ~first].min()), vs2_max=float(v[ab].max()), **monotone(t, ab))
    i_, j_ = np.unravel_index(np.argmin(np.where(ab & hiT[None, :], v, np.inf)), v.shape)
    R["T2_table"]["vs2_min_at"] = dict(x=float(i_*t.dx), y=float(j_*t.dy), T_MeV=float(t.F["T"][i_, j_]*1000))
    tp = tabs["eos_two_phase"]; d = np.abs(t.emin - tp.emin)
    R["T2_cold_curve"] = dict(max_abs_diff_y_le_4p2_GeV_fm3=float(d[yt <= 4.2 + 1e-9].max()), max_abs_diff_y_ge_10p86_GeV_fm3=float(d[yt >= 10.86 - 1e-9].max()),
                              support_of_diff_gt_1e12_y=[float(yt[d > 1e-12].min()), float(yt[d > 1e-12].max())],
                              max_abs_diff_GeV_fm3=float(d.max()), at_y=float(yt[d.argmax()]))
    lo = {}
    for k in ("eos_two_phase", "eos_maxwell", "eos_crossover"):
        v, ab, yt = table_vs2(tabs[k]); m = ab & (yt[None, :] < 1) & (yt[None, :] > 0); lo[k] = dict(vs2_min=float(v[m].min()), vs2_neg_nodes=int(((v <= 0) & m).sum()))
    R["T2_table_rho_lt_rhos_all_tables"] = lo
    print("T2", json.dumps({k: R[k] for k in ("T2_canonical", "T2_table", "T2_cold_curve")}))
    # ---------------- CP family
    for k in [q for q in ("eos_cp_Tc120", "eos_cp_Tc107") if q in tabs]:
        c = dict(np.load(os.path.join(a.work, "canonical_" + k[4:] + ".npz"))); vsc, fpp, cvc = canonical_vs2(c); Tg = c["T"]; yy = c["y"]
        sel = (yy >= 1.5) & (yy <= 12.0); mn = fpp[:, sel].min(axis=1); iT = int(np.where(mn < 0)[0].max())
        neg = np.array([(vsc[i, yy >= 1.5] < 0).any() for i in range(len(Tg))]); iv = []
        for i in range(len(Tg)):
            if neg[i] and (i == 0 or not neg[i - 1]): a0 = Tg[i]
            if neg[i] and (i == len(Tg) - 1 or not neg[i + 1]): iv.append([float(a0), float(Tg[i])])
        main_end = max(q[1] for q in iv if q[0] <= 1.0) if iv else float("nan")
        ie = int(np.where(np.isclose(Tg, main_end))[0][0]); ye = float(yy[yy >= 1.5][np.argmin(vsc[ie, yy >= 1.5])])
        s0 = yy[(fpp[0] < 0) & (yy >= 1.0)]
        v, ab, yt = table_vs2(tabs[k])
        R.setdefault("CP", {})[k] = dict(B_f=CP[k], Tc_canonical_MeV=float(Tg[iT]), Tc_next_grid_T_MeV=float(Tg[iT + 1]), rho_c_rhos=float(yy[sel][fpp[iT, sel].argmin()]),
            isentropic_spinodal_T_intervals_MeV=iv, isentropic_spinodal_end_T_MeV=main_end, isentropic_spinodal_end_y=ye,
            T0_isothermal_spinodal_y=[float(s0.min()), float(s0.max())], cv_min=float(np.nanmin(cvc[1:-1, 1:])),
            cv_neg_nodes=int((cvc[1:-1, 1:] < 0).sum()), table_vs2_min=float(v[ab & (yt[None, :] >= 1)].min()), **monotone(tabs[k], ab))
        print(k, json.dumps(R["CP"][k]))
    json.dump(R, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
