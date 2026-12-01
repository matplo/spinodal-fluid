"""Crossover equation of state (WP11, decision S35).  Units: MeV, fm.

Same pure phases as the two-phase construction (eos2b: hadron gas with mean field, bag-model plasma).  At every temperature the pressure
of the crossover branch is

    p_X(T, mu) = p_H + Phi(p_Q - p_H; delta(T), L0),     Phi = max(0, .) convolved with K_delta and with K_L0,

where K_delta(z) = delta^2 / (2 (z^2 + delta^2)^(3/2)) is the kernel of the smooth maximum of the two-phase low-density branch
((z + sqrt(z^2 + delta^2))/2 = max(0, .) * K_delta; delta(T) as in eos2b) and K_L0(t) = 35/(32 L0) (1 - (t/L0)^2)^3 (|t| < L0) is a compact
triweight kernel of half width L0.  Phi is convex in z, 0 <= dPhi/dz <= 1, jointly convex and non-decreasing in (z, delta); with delta(T) convex
and p_H, p_Q convex in (T, mu) the pressure p_X is convex in (T, mu) (thermodynamically stable) wherever the hadron phase is.  At T = 0 (delta = 0)
p_X equals p_H exactly for p_Q - p_H <= -L0 and p_Q exactly for p_Q - p_H >= L0: the cold curve coincides with the pure phases away from the
transition (no vacuum offset, which a constant floor in the square-root smooth maximum would produce).  There is no first-order transition at any T.

The branch is the Legendre transform of p_X in mu, computed parametrically: for T > 0 the hadron state is parametrised by the kinetic chemical
potential mu0 (no inversion of n(mu0)); for T = 0 by the hadron density.  rho_X(q) is monotone in the parameter q (also in the nuclear
liquid-gas region, where Phi = 0); f(T, rho) = mu rho - p_X at the q with rho_X(q) = rho (bracketed Newton iteration).
"""
import numpy as np
from numpy.polynomial import polynomial as P
import eos2b as E

# triweight kernel K(u) = 35/32 (1 - u^2)^3 on [-1, 1]; g(v) = int_{-1}^{v} K(u) (v - u) du  (Phi for delta = 0, L0 = 1)
_K = np.array([1, 0, -3, 0, 3, 0, -1])*35/32
_KI = P.polyint(_K, lbnd=-1)
_G = P.polysub(P.polymul([0, 1], _KI), P.polyint(P.polymul([0, 1], _K), lbnd=-1))
_XG, _WG = np.polynomial.legendre.leggauss(48)


def phi0(z, L):
    """Phi, dPhi/dz, d2Phi/dz2 for delta = 0 (triweight smoothing of max(0, z) with half width L)."""
    v = np.clip(z/L, -1.0, 1.0); inside = np.abs(z) < L
    g = np.where(z >= L, z, np.where(z <= -L, 0.0, L*P.polyval(v, _G)))
    g1 = np.where(z >= L, 1.0, np.where(z <= -L, 0.0, P.polyval(v, _KI)))
    g2 = np.where(inside, P.polyval(v, _K)/L, 0.0)
    return g, g1, g2


def phi(z, d, L):
    """Phi, dPhi/dz, d2Phi/dz2, dPhi/d delta of the kernel K_delta * K_L at z (array).  Phi(z) = int K_delta(s) phi0(z - s) ds with
    s = delta tan(theta): Phi = int_{-pi/2}^{pi/2} cos(theta)/2 phi0(z - delta tan theta) d theta, Gauss-Legendre (48 nodes) on the three
    panels separated by z - delta tan theta = +-L (phi0 is polynomial on each)."""
    z = np.atleast_1d(np.asarray(z, float))
    if d < 1e-9*L:
        g, g1, g2 = phi0(z, L); return g, g1, g2, np.zeros_like(z)
    h = 0.5*np.pi
    e = np.stack([np.full_like(z, -h), np.arctan((z - L)/d), np.arctan((z + L)/d), np.full_like(z, h)], 1)
    a, b = e[:, :-1, None], e[:, 1:, None]
    th = (0.5*(b - a)*_XG + 0.5*(b + a)).reshape(len(z), -1); w = (0.5*(b - a)*_WG).reshape(len(z), -1)
    c = 0.5*np.cos(th)*w; g, g1, g2 = phi0(z[:, None] - d*np.tan(th), L)
    return (c*g).sum(1), (c*g1).sum(1), (c*g2).sum(1), (-0.5*np.sin(th)*w*g1).sum(1)


def hadron_mu0(T, m0):
    """grand-canonical hadron phase parametrised by the kinetic chemical potential mu0 (T > 0)."""
    n, pN, sN, chi = E.nucleon_gc(T, m0); ppi, spi = E.pion(T)
    return dict(rho=n, mu=m0 + E.dw(n), p=pN + ppi + n*E.dw(n) - E.w(n), s=sN + spi, chiN=chi, J=1.0 + E.d2w(n)*chi)


DEFAULT_PARAMS = dict(L0=20.0, k_delta=2.0, T_delta=135.0, w_delta=5.0)


class Crossover:
    """Crossover construction; parameters L0 [MeV/fm^3] and delta(T) = k_delta w_delta ln(1 + exp((T - T_delta)/w_delta)) (eos2b values)."""
    def __init__(self, ngrid=3000, **kw):
        self.p = dict(DEFAULT_PARAMS); self.p.update(kw); self.ng = ngrid

    def delta(self, T):
        p = self.p; x = (T - p["T_delta"])/p["w_delta"]
        return p["k_delta"]*p["w_delta"]*np.logaddexp(0, x), p["k_delta"]/(1 + np.exp(-x))

    def gc(self, T, q):
        """grand-canonical state of the crossover branch at parameter q (mu0 for T > 0, hadron density for T = 0) and d rho_X / dq."""
        q = np.atleast_1d(np.asarray(q, float))
        with np.errstate(all="ignore"):
            if T <= 0:
                H0 = E.hadron0(q); ri, mu, pH, sH, dri, J = q, H0["mu"], H0["p"], 0*q, np.ones_like(q), H0["d2f"]; d = dd = 0.0
            else:
                H = hadron_mu0(T, q); ri, mu, pH, sH, dri, J = H["rho"], H["mu"], H["p"], H["s"], H["chiN"], H["J"]; d, dd = self.delta(T)
            pq, nq, cq = E.pQ(T, mu), E.nQ(T, mu), E.chiQ(T, mu); sq = E.sQ(T, mu) if T > 0 else 0*mu
            z = pq - pH; F, F1, F2, Fd = phi(z, d, self.p["L0"]); dr = nq - ri
            return dict(mu=mu, p=pH + F, rho=ri + F1*dr, s=sH + F1*(sq - sH) + Fd*dd, drho=(1 - F1)*dri + J*(F1*cq + F2*dr*dr),
                        dmu=J, chi=(1 - F1)*np.where(J != 0, dri/np.where(J != 0, J, 1), 0) + F1*cq + F2*dr*dr, z=z, F1=F1, rhoH=ri, rhoQ=nq)

    def state(self, T, rho, tol=1e-14):
        """canonical state at (T, rho[]): f, mu, p, s, chi = d rho / d mu, mixing derivative F1 = dPhi/dz and z = p_Q - p_H."""
        rho = np.atleast_1d(np.asarray(rho, float)); qmax = 8.0*E.rhos if T <= 0 else 2500.0
        while True:
            q = np.linspace(0.0, qmax, self.ng); G = self.gc(T, q)
            if G["rho"][-1] > rho.max()*1.001 + 1e-12: break
            qmax *= 1.3
        if np.any(np.diff(G["rho"]) < 0): raise RuntimeError("rho_X not monotone at T = %g" % T)
        k = np.clip(np.searchsorted(G["rho"], rho) - 1, 0, len(q) - 2); lo, hi = q[k], q[k + 1]; rl, rh = G["rho"][k], G["rho"][k + 1]
        x = lo + (hi - lo)*np.clip((rho - rl)/np.where(rh > rl, rh - rl, 1.0), 0.0, 1.0)
        for _ in range(80):
            X = self.gc(T, x); r = X["rho"] - rho
            if np.all(np.abs(r) <= tol*np.maximum(rho, 1e-3)): break
            lo = np.where(r < 0, x, lo); hi = np.where(r < 0, hi, x)
            with np.errstate(all="ignore"):
                xn = x - r/X["drho"]
            bad = ~np.isfinite(xn) | (xn <= lo) | (xn >= hi); x = np.where(bad, 0.5*(lo + hi), xn)
        X = self.gc(T, x)
        return dict(f=X["mu"]*rho - X["p"], mu=X["mu"], p=X["p"], s=X["s"], chi=X["chi"], F1=X["F1"], z=X["z"], resid=X["rho"] - rho)

    def f0(self, rho):
        g = self.state(0.0, rho); return g["f"], g["mu"]

    def fs(self, T, rho):
        """f, mu, s at (T, rho[]); T = 0 exact (s = 0); 0 < T < T_LOW Sommerfeld form as eos2b (f = f0 - alpha T^2/2)."""
        rho = np.atleast_1d(np.asarray(rho, float))
        if T <= 0.0:
            g = self.state(0.0, rho); return dict(f=g["f"], mu=g["mu"], s=np.zeros_like(rho))
        if T < E.T_LOW:
            f0, mu0 = self.f0(rho); r = self.fs(E.T_LOW, rho); qq = (T/E.T_LOW)**2; alpha = -2.0*(r["f"] - f0)/E.T_LOW**2
            return dict(f=f0 - 0.5*alpha*T*T, mu=mu0 + (r["mu"] - mu0)*qq, s=alpha*T)
        g = self.state(T, rho); return dict(f=g["f"], mu=g["mu"], s=g["s"])
