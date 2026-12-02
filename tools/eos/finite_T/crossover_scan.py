#!/usr/bin/env python3
"""Dense-grid scan of the crossover construction (WP11 check T2) and of the two-phase coexistence curve.

  python crossover_scan.py --out scan.npz [--L0 20] [--dT 1] [--dy 0.01] [--nproc 16] [--coex]

For every T on the grid (0.5 ... 250 MeV) and rho/rho_s = 0 ... 16 (step dy): f, mu, s, chi = d rho/d mu (analytic), the mixing derivative
F1 = dPhi/dz, and s, mu at T +- hT (hT = 0.02 MeV) for c_v = T ds/dT and dmu/dT.  With --coex the binodal rho_1(T), rho_2(T) of the two-phase
construction (eos2b.TwoPhase, lower convex hull over rho >= rho_s) and its isothermal spinodal (f'' < 0 interval) are added.
"""
import argparse, multiprocessing as mp, os, sys, time, warnings
import numpy as np
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here); sys.path.insert(0, os.path.join(here, ".."))
import eos2b as E, eos_crossover as X
warnings.filterwarnings("ignore")
ROOT = os.path.abspath(os.path.join(here, "..", "..", ".."))
HT = 0.02
_C = None; _ARGS = {}


def _row(T):
    C = _C; rho = _ARGS["rho"]; g = C.state(T, rho); gp = C.state(T + HT, rho); gm = C.state(T - HT, rho)
    return g["f"], g["mu"], g["s"], g["chi"], g["F1"], gp["s"], gm["s"], gp["mu"], gm["mu"]


def _coex(T):
    import make_finite_T_table as MT
    M = MT._model(); pr = MT.maxwell_pair(M, float(T)); r1 = r2 = sp1 = sp2 = np.nan
    if pr is not None: r1, r2 = pr[0], pr[1]
    yy = np.arange(1.0, 16.0, 0.005); h = 0.002*E.rhos
    if T >= E.T_LOW:
        f = lambda v: M.f(float(T), v)[0]
    else:
        f = lambda v: M.fs(float(T), v)["f"]
    r = yy*E.rhos; f2 = (f(r + h) - 2*f(r) + f(r - h))/h**2; neg = f2 < 0
    if neg.any(): sp1, sp2 = yy[neg].min(), yy[neg].max()
    return r1, r2, sp1, sp2


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--L0", type=float, default=X.DEFAULT_PARAMS["L0"])
    ap.add_argument("--dT", type=float, default=1.0); ap.add_argument("--dy", type=float, default=0.01); ap.add_argument("--nproc", type=int, default=16)
    ap.add_argument("--coex", action="store_true"); a = ap.parse_args()
    global _C; _C = X.Crossover(L0=a.L0)
    y = np.arange(int(round(16/a.dy)) + 1)*a.dy; _ARGS["rho"] = y*E.rhos
    Tg = np.unique(np.r_[0.5, np.arange(a.dT, 250.0 + 1e-9, a.dT)]); t0 = time.time()
    with mp.get_context("fork").Pool(a.nproc) as pool:
        R = pool.map(_row, Tg, chunksize=1)
        out = {k: np.array([r[i] for r in R]) for i, k in enumerate(("f", "mu", "s", "chi", "F1", "s_p", "s_m", "mu_p", "mu_m"))}
        if a.coex:
            Tc = np.unique(np.r_[np.arange(0.0, 140.0, 2.0), np.arange(140.0, 143.01, 0.25)])
            Rc = np.array(pool.map(_coex, Tc, chunksize=1)); out.update(Tcoex=Tc, coex=Rc)
    np.savez(a.out, T=Tg, y=y, hT=HT, L0=a.L0, **out)
    print("scan: %d T rows x %d rho in %.0f s -> %s" % (len(Tg), len(y), time.time() - t0, a.out))


if __name__ == "__main__":
    main()
