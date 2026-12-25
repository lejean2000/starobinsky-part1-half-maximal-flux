#!/usr/bin/env python3
"""KK window for stabilisers of the chiral-Z3 slice, uniformly in the monodromy order N.

Inputs (all from the paper):
  * Starobinsky plateau V = V_0 (1 - t_0/t)^2 with K = -3 log(-i(T - Tb)), canonical
    phi = sqrt(3/2) log t. N_* e-folds before the end of inflation (eps = 1) fix t_*/t_0 and
    t_end/t_0 (numerical integration here, not the large-N approximation).
  * Prop. tfold-kk: H^2/M_KK,base^2 = (1/8)(theta/2pi)^2 (t - t_0)^2/(t t_0), theta = 2 pi/N,
    so M_KK,base(t)/H(t) = sqrt(8) N sqrt(t t_0)/(t - t_0).
  * Prop. deficit: a stabiliser of weight deficit p shifts n_s by -c_p kappa_*,
    c_p = (4/3) p (p + 1/(p+2)), with kappa = eps_held * 3 H^2/m^2 (eps_U = 4/3 for U alone,
    eps_S + eps_U = 7/3 for S and U); |dn_s| < 0.003 gives m(t_*)/H > sqrt(3 eps_held c_p/0.003).
    In absolute units m ~ t^{-p/2} and M_KK,base ~ t^{-1/2} along the plateau.
  * Packing bound N <= 18 (phi(N) <= 6).
  * p = 0: the explicit weight-matched witness (four stabilisers Y_a with K^{YY} = 4tu,
    W = mu Y T h(S,U)). Locate the zero of the lightest covariant saxion doublet
    along the valley. The crossing is specific to this witness.

Runtime: about 10 seconds.
"""
import math

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq


DELTA = 0.003
NSTAR = 55.0


def efolds(t):
    # dN = V/V_phi dphi, phi = sqrt(3/2) log t, V ~ (1 - 1/t)^2 (t in units of t_0)
    # V_phi/V = sqrt(2/3) * 2/(t - 1);  dphi = sqrt(3/2) dt/t
    return 0.75 * (t - 1) / t


t_end = 1 + 2 / math.sqrt(3)                                  # eps = (4/3)/(t-1)^2 = 1
N_of = lambda t: quad(efolds, t_end, t)[0]
t_star = brentq(lambda t: N_of(t) - NSTAR, 2.5, 1e4)
print(f"plateau: t_end/t_0 = {t_end:.4f}, t_*/t_0 = {t_star:.2f} at N_* = {NSTAR:.0f}")
print(f"r_end = {1/t_end:.4f}, open-singlet zero r = {(math.sqrt(41)-5)/2:.5f}")


def kk_over_H(N, t):
    return math.sqrt(8) * N * math.sqrt(t) / (t - 1)


def c_p(p):
    return 4 / 3 * p * (p + 1 / (p + 2))


print(f"M_KK,base(t_*)/H_* = {kk_over_H(1, t_star):.4f} N")
for N in (12, 18):
    print(f"  N = {N}: M_KK,base(t_*)/H_* = {kk_over_H(N, t_star):.3f}")

print("\nRequired stabiliser masses at |dn_s| = 0.003 and the KK ratio (N = 12 | N = 18)")
print("In absolute units M_KK,base(t) = sqrt(8) N H_0 sqrt(t_0/t) exactly (H_0^2 = V_0/3, the plateau")
print("height), and m(t) ~ t^{-p/2}, so m/M_KK,base ~ t^{-(p-1)/2}.")
print("   p  held   m(t_*)/H_*   m/M_KK(t_*)      m/M_KK(t_end)")
H_star_over_H0 = 1 - 1 / t_star
rows = {}
for held, eps in (("U", 4 / 3), ("S+U", 7 / 3)):
    for p in (1, 2, 3):
        m_star = math.sqrt(3 * eps * c_p(p) / DELTA)            # in units of H_*
        r_star, r_end = [], []
        for N in (12, 18):
            ratio = lambda t: (m_star * H_star_over_H0 * (t_star / t) ** (p / 2)) / (math.sqrt(8) * N / math.sqrt(t))
            r_star.append(ratio(t_star))
            r_end.append(ratio(t_end))
        rows[(held, p)] = (m_star, r_star, r_end)
        print(f"   {p}  {held:4s} {m_star:8.1f}     {r_star[0]:5.1f} | {r_star[1]:5.1f}     "
              f"{r_end[0]:7.0f} | {r_end[1]:6.0f}")
assert abs(rows[("U", 1)][1][0] - 48.7 / 3.865) < 0.1

# ---------------------------------------------------------------------------------------------
# p = 0: explicit weight-matched witness. The witness is cyclic in the plane label, so its
# spectrum splits into Z3 singlets and doublets; the relative Kahler saxions are the lightest
# saxionic doublet. Solve the generalised eigenproblem H v = m^2 G v restricted to the
# saxionic doublet subspace (the Re/Im blocks decouple exactly at the background).
# ---------------------------------------------------------------------------------------------
import scipy.linalg as sl
import verify_z3_stabilisation as vz


def doublet_min(mu, t, part="Im"):
    x, _ = vz.newton_min(vz.slice_fn("C"), np.array([1.0, 1.0]), t, mu)
    model, names = vz.model_full("C", mu)
    n = len(names)
    zv = np.zeros(n, complex)
    zv[0] = 1j * x[0]; zv[1:4] = 1j * t; zv[4:7] = 1j * x[1]
    keep = [a for a in range(2 * n) if a % n != names.index("X")]   # X nilpotent: no scalar
    x0 = np.concatenate([zv.real, zv.imag])
    Vr = lambda xx: model.V(xx[:n] + 1j * xx[n:])
    m = len(keep)
    H = np.zeros((m, m))
    for a_, a in enumerate(keep):
        for b_ in range(a_, m):
            b = keep[b_]
            ha, hb = 1e-4 * max(1, abs(x0[a])), 1e-4 * max(1, abs(x0[b]))
            ea = np.zeros(2 * n); eb = np.zeros(2 * n); ea[a] = ha; eb[b] = hb
            H[a_, b_] = H[b_, a_] = (Vr(x0 + ea + eb) - Vr(x0 + ea - eb) - Vr(x0 - ea + eb)
                                     + Vr(x0 - ea - eb)) / (4 * ha * hb)
    # At the valley minimum only the three equal t gradients survive.
    # Gamma^t_tt = -1/t and Gamma^t_theta,theta = 1/t. K contains
    # Y only via Y*Ybar, so Gamma^t_YY vanishes at Y = 0.
    s, u = x
    dV_dt_i = (u - 1 / t) / (16 * s * t**2)  # one third of dV/dt
    for i in range(1, 4):
        ax, sax = keep.index(i), keep.index(n + i)
        H[sax, sax] += dV_dt_i / t
        H[ax, ax] -= dV_dt_i / t
    _, M, _, _ = model.parts(zv)
    G = 2 * np.block([[M.real, M.imag], [-M.imag, M.real]])
    G = 0.5 * (G + G.T)[np.ix_(keep, keep)]
    perm = list(range(n))
    for grp in (["T1", "T2", "T3"], ["U1", "U2", "U3"], ["Y1", "Y2", "Y3"]):
        idx = [names.index(g) for g in grp]
        for k in range(3):
            perm[idx[k]] = idx[(k + 1) % 3]
    P = np.zeros((2 * n, 2 * n))
    for i in range(n):
        P[perm[i], i] = 1
        P[n + perm[i], n + i] = 1
    P = P[np.ix_(keep, keep)]
    assert np.allclose(P.T @ H @ P, H, atol=1e-6 * np.abs(H).max()) and np.allclose(P.T @ G @ P, G)
    isim = np.array([k >= n for k in keep])
    assert np.max(np.abs(H[np.ix_(isim, ~isim)])) < 1e-8 * np.abs(H).max()
    sel = isim if part == "Im" else ~isim
    B = sl.orth((np.eye(m) - (np.eye(m) + P + P @ P) / 3)[:, sel])
    ev = sl.eigh(B.T @ H @ B, B.T @ G @ B, eigvals_only=True) / (Vr(x0) / 3)
    return ev.min()


for t in (t_star, 30.0):
    mu_c = brentq(lambda mu: doublet_min(mu, t), 1.0, 3.0, xtol=1e-5)
    mS, mU = math.sqrt(16 * mu_c**2 / 3), 4 * mu_c
    ax = doublet_min(mu_c, t, "Re")
    print(f"\np = 0 witness at t = {t:.2f} t_0: covariant saxion crossing at mu = {mu_c:.4f}, "
          f"i.e. m_U = {mU:.2f} H_0, m_S = {mS:.2f} H_0 (relative axions at mu_c: {ax:+.4f} H^2)")
    if t == t_star:
        assert abs(mu_c - 1.629) < 0.001 and abs(ax + 0.095) < 0.001
        for mu in (1, 3, 10):
            print(f"  mu = {mu}: covariant doublets (saxion, axion) in H^2: "
                  f"{doublet_min(mu, t):+.4f}, {doublet_min(mu, t, 'Re'):+.4f}")
        for N in (12, 18):
            kk_over_H0 = kk_over_H(N, t_star) * H_star_over_H0
            print(f"  N = {N}: m_U/M_KK,base(t_*) = {mU / kk_over_H0:.2f}, "
                  f"m_S/M_KK,base(t_*) = {mS / kk_over_H0:.2f}")
print("  (p = 0: m ~ t^0 while M_KK,base ~ t^{-1/2}, so m/M_KK,base grows ~ t^{1/2} towards the start of"
      " the window; the binding point is horizon exit.)")
