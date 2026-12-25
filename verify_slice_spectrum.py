#!/usr/bin/env python3
"""The chiral-Z3 slice: potential at A = 0 and the closed-modulus spectrum, exact in r = t_0/t.

1. From K (eq. K-aniso) and W = sum_x A_{x+2} U_{x+1} (c_0 + c_1 T_x U_x - c_1 A_x^2/2) (eq. W-z3):
       V|_{A=0} = sum_x |U_{x+1}|^2 |c_0 + c_1 T_x U_x|^2 / (32 s t_x t_{x+1} u_x u_{x+1}),
   checked against the full N=1 potential at random complex points (axions of T and U included).
2. Covariant Hessian nabla_i d_j V = d_i d_j V - Gamma^k_{ij} d_k V at the isotropic point
   S = is, T_x = it, U_x = iu, split into Z3 singlets and doublets (the slice is invariant under
   the cyclic permutation of the planes), in canonical normalisation, divided by H^2 = V/3:
     (a) S, U held:  relative T saxions 2(r^2 - 2r + 3)/(1-r)^2 -> 6,
                     T axions 4(r^2 - r + 1)/(1-r)^2 -> 4 (matching the Cecotti axion mass);
     (b) U free:     the relative T and U saxions mix; one doublet is
                     -8r / (r^2 - r + 1 + sqrt(r^4 - r^2 + 1)) ~ -4r (flat at leading order),
                     the other 4(r^2 - r + 1 + sqrt(r^4 - r^2 + 1))/(1-r)^2 -> 8;
                     axion doublets 4 and 4(r^2 + 1)/(1-r)^2 -> 4, 4.
   In log-saxion coordinates (rho_x, sig_x) the saxion metric is flat (Gamma = 0), while for the
   axions Gamma^{rho_x}_{th_x th_x} = Gamma^{sig_x}_{ch_x ch_x} = +1 at rho_x = sig_x = 0.
   In units of H^2 the masses depend only on r = c_0/(c_1 u t).
3. Single diagonal nilpotent goldstino (A_x = X): V = e^K |W_1|^2 / Z, Z = sum_x 1/(4 t_x u_x):
   relative T saxions 2(1+r)/(1-r) H^2 -> +2 H^2 (S, U held), and at U_x = iu the potential depends
   on the T axions only through theta_1 + theta_2 + theta_3.

Runtime: about 10 s.
"""
import random
import sys
import time

import mpmath as mp
import sympy as sp

T0 = time.time()
FAILS = []


def check(cond, msg):
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


# ---------------------------------------------------------------------------------------------
# 1. V at A = 0 from K and W
# ---------------------------------------------------------------------------------------------
c0, c1 = sp.symbols("c0 c1", real=True)
S, Sb = sp.symbols("S Sb")
T = sp.symbols("T1:4"); Tb = sp.symbols("Tb1:4")
U = sp.symbols("U1:4"); Ub = sp.symbols("Ub1:4")
A = sp.symbols("A1:4"); Ab = sp.symbols("Ab1:4")
flds = [S, *T, *U, *A]
bfld = [Sb, *Tb, *Ub, *Ab]
K = -sp.log(-sp.I * (S - Sb)) - sum(sp.log(-(T[x] - Tb[x]) * (U[x] - Ub[x]) + (A[x] - Ab[x])**2 / 2) for x in range(3))
W = sum(A[(x + 2) % 3] * U[(x + 1) % 3] * (c0 + c1 * T[x] * U[x] - c1 * A[x]**2 / 2) for x in range(3))
lK = sp.lambdify(flds + bfld + [c0, c1], K, "mpmath")
lKI = sp.lambdify(flds + bfld + [c0, c1], [sp.diff(K, v) for v in flds], "mpmath")
lKIJ = sp.lambdify(flds + bfld + [c0, c1], sp.Matrix(10, 10, lambda i, j: sp.diff(K, flds[i], bfld[j])), "mpmath")
lW = sp.lambdify(flds + [c0, c1], W, "mpmath")
lWI = sp.lambdify(flds + [c0, c1], [sp.diff(W, v) for v in flds], "mpmath")
mp.mp.dps = 30
rng = random.Random(7)
worst = 0
for _ in range(10):
    zc = [mp.mpc(rng.uniform(-1, 1), rng.uniform(0.3, 3)) for _ in range(7)] + [mp.mpc(0)] * 3
    c0v, c1v = mp.mpf(rng.uniform(-2, 2)), mp.mpf(rng.uniform(-2, 2))
    zb = [mp.conj(v) for v in zc]
    args = zc + zb + [c0v, c1v]
    Kv, Ki, Kij, Wv, Wi = lK(*args), lKI(*args), mp.matrix(lKIJ(*args)), lW(*zc, c0v, c1v), lWI(*zc, c0v, c1v)
    DW = [Wi[i] + Ki[i] * Wv for i in range(10)]
    Ginv = Kij**-1
    Vfull = mp.re(mp.e**Kv * (sum(Ginv[j, i] * DW[i] * mp.conj(DW[j]) for i in range(10) for j in range(10)) - 3 * abs(Wv)**2))
    s, t, u = mp.im(zc[0]), [mp.im(zc[1 + x]) for x in range(3)], [mp.im(zc[4 + x]) for x in range(3)]
    Vform = sum(abs(zc[4 + (x + 1) % 3])**2 * abs(c0v + c1v * zc[1 + x] * zc[4 + x])**2
                / (32 * s * t[x] * t[(x + 1) % 3] * u[x] * u[(x + 1) % 3]) for x in range(3))
    worst = max(worst, abs(Vfull - Vform) / Vform)
check(worst < 1e-25, f"V|_(A=0) = sum_x |U_(x+1)|^2 |c0 + c1 T_x U_x|^2 / (32 s t_x t_(x+1) u_x u_(x+1))  (rel. err {mp.nstr(worst, 3)})")

# ---------------------------------------------------------------------------------------------
# 2. Spectrum at the isotropic point (units s = u = c1 = t = 1, c0 = r)
# ---------------------------------------------------------------------------------------------
r = sp.symbols("r", positive=True)
rho = sp.symbols("rho1:4", real=True); sig = sp.symbols("sig1:4", real=True)
th = sp.symbols("th1:4", real=True); ch = sp.symbols("ch1:4", real=True)
tt = [sp.exp(v) for v in rho]; uu = [sp.exp(v) for v in sig]
TT = [th[x] + sp.I * tt[x] for x in range(3)]; UU = [ch[x] + sp.I * uu[x] for x in range(3)]


def absq(z):
    return sp.expand(z * sp.conjugate(z))


V = sum(absq(UU[(x + 1) % 3]) * absq(r + TT[x] * UU[x]) / (32 * tt[x] * tt[(x + 1) % 3] * uu[x] * uu[(x + 1) % 3])
        for x in range(3))
allv = [*rho, *sig, *th, *ch]
z0 = {v: 0 for v in allv}
V0 = sp.simplify(V.subs(z0))
check(sp.simplify(V0 - sp.Rational(3, 32) * (1 - r)**2) == 0, "isotropic plateau V = (3 c1^2 u^2/(32 s)) (1 - t0/t)^2")
# canonical normalisation at t = u = 1: ds^2 = (1/2)[d rho^2 + e^{-2 rho} d theta^2 + d sig^2 + e^{-2 sig} d chi^2]
# Christoffel terms at rho = sig = 0: Gamma^{rho_x}_{th_x th_x} = +1, Gamma^{sig_x}_{ch_x ch_x} = +1 (saxion Gammas = 0).
M_plain = (2 * sp.Matrix(12, 12, lambda i, j: sp.diff(V, allv[i], allv[j]).subs(z0)) / (V0 / 3)).applyfunc(sp.simplify)
M_held = M_plain.copy()
M_free = M_plain.copy()
for x in range(3):
    drho = sp.simplify(sp.diff(V, rho[x]).subs(z0) / (V0 / 3))
    dsig = sp.simplify(sp.diff(V, sig[x]).subs(z0) / (V0 / 3))
    M_held[6 + x, 6 + x] = sp.simplify(M_held[6 + x, 6 + x] - 2 * drho)
    M_free[6 + x, 6 + x] = sp.simplify(M_free[6 + x, 6 + x] - 2 * drho)
    M_free[9 + x, 9 + x] = sp.simplify(M_free[9 + x, 9 + x] - 2 * dsig)
e1 = sp.Matrix([1, -1, 0]) / sp.sqrt(2); e2 = sp.Matrix([1, 1, -2]) / sp.sqrt(6); e0 = sp.Matrix([1, 1, 1]) / sp.sqrt(3)


def proj(blocks, vecs):
    cols = []
    for b in blocks:
        for v in vecs:
            c = sp.zeros(12, 1); c[3 * b:3 * b + 3, 0] = v; cols.append(c)
    return sp.Matrix.hstack(*cols)


def spec(Mmat, blocks, vecs):
    P = proj(blocks, vecs)
    ev = (P.T * Mmat * P).applyfunc(sp.simplify).eigenvals()
    spectrum = {}
    for k, m in ev.items():
        mass = sp.factor(sp.simplify(k))
        spectrum[mass] = spectrum.get(mass, 0) + m
    return spectrum


a = r**2 - r + 1; b = r**4 - r**2 + 1
held_sax = spec(M_held, [0], [e1, e2]); held_ax = spec(M_held, [2], [e1, e2, e0])
check(held_sax == {sp.factor(2 * (r**2 - 2 * r + 3) / (1 - r)**2): 2},
      f"(a) S, U held: relative T saxions {list(held_sax)} -> 6")
check(held_ax == {sp.factor(4 * (r**2 - r + 1) / (1 - r)**2): 3},
      f"(a) S, U held: covariant T axions {list(held_ax)} -> 4")
free_sax = spec(M_free, [0, 1], [e1, e2])
lo = [k for k in free_sax if sp.limit(k, r, 0) == 0][0]
hi = [k for k in free_sax if k != lo][0]
check(free_sax == {lo: 2, hi: 2} and sp.simplify(lo + 8 * r / (a + sp.sqrt(b))) == 0
      and sp.simplify(hi - 4 * (a + sp.sqrt(b)) / (1 - r)**2) == 0,
      "(b) U free: saxion doublets -8r/(a + sqrt b) and 4(a + sqrt b)/(1-r)^2, a = r^2-r+1, b = r^4-r^2+1")
for rv in (sp.Rational(1, 79), sp.Rational(1, 10)):
    print(f"        at t0/t = {rv}: light doublet {float(lo.subs(r, rv)):+.4f} H^2 (-4r = {float(-4 * rv):+.4f}),"
          f" heavy {float(hi.subs(r, rv)):.3f} H^2")
free_ax = spec(M_free, [2, 3], [e1, e2])
expected_ax = {sp.Integer(4): 2, sp.factor(4 * (r**2 + 1) / (1 - r)**2): 2}
check(free_ax == expected_ax,
      f"(b) U free: covariant axion doublets {list(free_ax)} -> 4, 4")

# ---------------------------------------------------------------------------------------------
# 3. single diagonal nilpotent goldstino
# ---------------------------------------------------------------------------------------------
W1 = sum(UU[(x + 1) % 3] * (r + TT[x] * UU[x]) for x in range(3))
eK = 1 / (128 * sp.prod(tt) * sp.prod(uu))
Z = sum(1 / (4 * tt[x] * uu[x]) for x in range(3))
Vd = eK * absq(W1) / Z
Vd0 = sp.simplify(Vd.subs(z0))
check(sp.simplify(Vd0 - V0) == 0, "diagonal goldstino: same plateau")
Md = (2 * sp.Matrix(3, 3, lambda i, j: sp.diff(Vd, rho[i], rho[j]).subs(z0)) / (Vd0 / 3)).applyfunc(sp.simplify)
Pd = sp.Matrix.hstack(e1, e2)
evd = (Pd.T * Md * Pd).applyfunc(sp.simplify).eigenvals()
check(all(sp.limit(k, r, 0) == 2 for k in evd), f"diagonal goldstino, S, U held: relative T saxions {list(evd)} -> 2")
d = sp.symbols("d", real=True)
shift = {th[0]: th[0] + d, th[1]: th[1] - d}
Uiso = {**{v: 0 for v in sig}, **{v: 0 for v in ch}}
Vdi = Vd.subs(Uiso)
check(sp.simplify(sp.expand(Vdi.subs(shift, simultaneous=True) - Vdi)) == 0,
      "diagonal goldstino at U_x = iu: V invariant under theta_1 -> theta_1 + d, theta_2 -> theta_2 - d (relative axions flat)")

print(f"\n{len(FAILS)} failures; runtime {time.time() - T0:.1f} s")
sys.exit(1 if FAILS else 0)
