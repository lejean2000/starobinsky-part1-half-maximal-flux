#!/usr/bin/env python3
"""Sgoldstino trace on the three-plane geometry, for any set of light closed moduli.

Kahler potential (eq. K-aniso):
    K = -log(-i(S - Sb)) - sum_x log[ Y_x + (A_x - Ab_x)^2 / 2 ],  Y_x = -(T_x - Tb_x)(U_x - Ub_x).
Superpotential: W = sum_x A_x f_x(S, T, U) + sum_{x<=y<=z} g_xyz A_x A_y A_z, with W|_{A=0} = 0.
Light-field theory: a subset L of the closed moduli is dynamical; the others are held at a
supersymmetric point of a heavy sector, i.e. their F-terms are dropped and the metric is that of
the light fields. Let c_x in {0, 1, 2} count the light fields among (T_x, U_x).

Claim (proved analytically in the paper): along the canonical sgoldstino direction
eta ~ sum_x e^{K/2} sqrt(K^{A_x Ab_x}) fbar_x Ahat_x at A = 0,
    (m^2_{Re eta} + m^2_{Im eta}) / H^2 = 6 eps_{V0} - 6 sum_x (3 - c_x) (V_x/V0)^2,
with V_x = e^K K^{A_x Ab_x} |f_x|^2, V0 = sum_x V_x = 3 H^2 and eps_{V0} = sum_{k in L} K^{k kb}|d_k log V0|^2.

Check: random polynomial f_x (degree <= 2 in the seven closed fields, random complex coefficients),
random cubic g, random point, several light sets L; masses from a finite-difference Hessian of the
full light-field potential in 50-digit arithmetic. Also checks the isotropic chiral-Z3 value
-4 + 6 eps_T (S, U held) against the exact A-spectrum of verify_A_spectrum.py.

Runtime: about 5 s.
"""
import itertools
import random
import sys
import time

import mpmath as mp
import sympy as sp

T0 = time.time()
mp.mp.dps = 50
FAILS = []


def check(cond, msg):
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


S, Sb = sp.symbols("S Sb")
T = sp.symbols("T1:4"); Tb = sp.symbols("Tb1:4")
U = sp.symbols("U1:4"); Ub = sp.symbols("Ub1:4")
A = sp.symbols("A1:4"); Ab = sp.symbols("Ab1:4")
closed = [S, *T, *U]
closedb = [Sb, *Tb, *Ub]
flds = closed + [*A]
bfld = closedb + [*Ab]
Y = [-(T[x] - Tb[x]) * (U[x] - Ub[x]) for x in range(3)]
K = -sp.log(-sp.I * (S - Sb)) - sum(sp.log(Y[x] + sp.Rational(1, 2) * (A[x] - Ab[x])**2) for x in range(3))

rng = random.Random(20261212)


def rc():
    return sp.Rational(rng.randint(-9, 9), rng.randint(1, 5)) + sp.I * sp.Rational(rng.randint(-9, 9), rng.randint(1, 5))


def random_poly():
    terms = [sp.Integer(1)] + closed + [a * b for a, b in itertools.combinations_with_replacement(closed, 2)]
    pick = rng.sample(terms, 9)
    return sum(rc() * m for m in pick)


def make_model(f, g):
    W = sum(A[x] * f[x] for x in range(3)) + sum(g[(x, y, z)] * A[x] * A[y] * A[z] for (x, y, z) in g)
    lam = {}
    lam["K"] = sp.lambdify(flds + bfld, K, "mpmath")
    lam["KI"] = sp.lambdify(flds + bfld, [sp.diff(K, v) for v in flds], "mpmath")
    lam["KIJ"] = sp.lambdify(flds + bfld, sp.Matrix(10, 10, lambda i, j: sp.diff(K, flds[i], bfld[j])), "mpmath")
    lam["W"] = sp.lambdify(flds, W, "mpmath")
    lam["WI"] = sp.lambdify(flds, [sp.diff(W, v) for v in flds], "mpmath")
    lam["f"] = [sp.lambdify(closed, fx, "mpmath") for fx in f]
    return lam


def V_light(lam, z, light):
    zb = [mp.conj(v) for v in z]
    Kv = lam["K"](*z, *zb)
    Ki = lam["KI"](*z, *zb)
    Kij = mp.matrix(lam["KIJ"](*z, *zb))
    Wv = lam["W"](*z)
    Wi = lam["WI"](*z)
    n = len(light)
    G = mp.matrix(n, n)
    for p, i in enumerate(light):
        for q, j in enumerate(light):
            G[p, q] = Kij[i, j]
    Gi = G**-1
    DW = [Wi[i] + Ki[i] * Wv for i in light]
    F2 = sum(Gi[q, p] * DW[p] * mp.conj(DW[q]) for p in range(n) for q in range(n))
    return mp.re(mp.e**Kv * (F2 - 3 * abs(Wv)**2))


def trace_and_prediction(lam, zc, light_closed):
    light = light_closed + [7, 8, 9]
    z0 = list(zc) + [mp.mpc(0)] * 3
    zb0 = [mp.conj(v) for v in z0]
    K0 = mp.re(lam["K"](*z0, *zb0))
    Yv = [mp.re(-(zc[1 + x] - mp.conj(zc[1 + x])) * (zc[4 + x] - mp.conj(zc[4 + x]))) for x in range(3)]
    fv = [lam["f"][x](*zc) for x in range(3)]
    Vx = [mp.e**K0 * Yv[x] * abs(fv[x])**2 for x in range(3)]
    V0 = sum(Vx)
    H2 = V0 / 3
    # canonical sgoldstino direction: Ahat_x = A_x/sqrt(Y_x) = n_x eta,  n_x = e^{K/2} sqrt(Y_x) fbar_x / sqrt(V0)
    nvec = [mp.e**(K0 / 2) * mp.sqrt(Yv[x]) * mp.conj(fv[x]) / mp.sqrt(V0) for x in range(3)]
    h = mp.mpf("1e-18")

    def Vd(p, q):
        eta = (p + 1j * q) / mp.sqrt(2)
        z = list(zc) + [mp.sqrt(Yv[x]) * nvec[x] * eta for x in range(3)]
        return V_light(lam, z, light)
    v0 = Vd(0, 0)
    m2p = (Vd(h, 0) - 2 * v0 + Vd(-h, 0)) / h**2
    m2q = (Vd(0, h) - 2 * v0 + Vd(0, -h)) / h**2
    trace = (m2p + m2q) / H2
    # eps over light closed fields: K^{k kb} = 4 (Im z_k)^2, d_k = (d_x - i d_y)/2 on V0(z) = V at A = 0
    eps = 0
    for k in light_closed:
        def V0at(dz):
            z = list(zc); z[k] = z[k] + dz
            zz = z + [mp.mpc(0)] * 3
            return V_light(lam, zz, light)
        hk = mp.mpf("1e-20")
        dx = (V0at(hk) - V0at(-hk)) / (2 * hk)
        dy = (V0at(1j * hk) - V0at(-1j * hk)) / (2 * hk)
        dk = (dx - 1j * dy) / 2
        eps += 4 * mp.im(zc[k])**2 * abs(dk)**2 / V0**2
    cx = [sum(1 for k in (1 + x, 4 + x) if k in light_closed) for x in range(3)]
    pred = 6 * eps - 6 * sum((3 - cx[x]) * (Vx[x] / V0)**2 for x in range(3))
    return trace, pred, cx, abs(v0 - V0) / V0


print("Random superpotentials, random points, light sets L (indices: 0=S, 1-3=T, 4-6=U)")
light_sets = [list(range(7)), [0, 1, 2, 3], [1, 2, 3], [0], [0, 1, 2, 3, 4], [1, 2, 3, 5, 6], []]
worst = 0
for trial in range(3):
    f = [random_poly() for _ in range(3)]
    g = {key: rc() for key in [(0, 1, 2), (0, 0, 1), (2, 2, 2)]}
    lam = make_model(f, g)
    zc = [mp.mpc(rng.uniform(-0.5, 0.5), rng.uniform(0.6, 2.0)) for _ in range(7)]
    for L in light_sets:
        tr, pr, cx, dv = trace_and_prediction(lam, zc, L)
        err = abs(tr - pr) / max(1, abs(pr))
        worst = max(worst, float(err))
        print(f"    trial {trial}, L = {str(L):22s} c_x = {cx}: trace = {mp.nstr(tr, 12):>18s}, "
              f"formula = {mp.nstr(pr, 12):>18s}")
check(worst < 1e-12, f"trace = 6 eps_V0 - 6 sum_x (3 - c_x)(V_x/V0)^2 in all cases (max rel. error {worst:.1e})")

# Isotropic chiral-Z3 point with S, U held: c_x = 1, sum (V_x/V0)^2 = 1/3, eps_T = (4/3) r^2/(1-r)^2,
# so trace = -4 + 8 r^2/(1-r)^2 = 4(r^2 + 2r - 1)/(1-r)^2, the sum of the covariant singlet pair
# 2(r^2 + 5r - 4)/(1-r)^2 and 2(r^2 - r + 2)/(1-r)^2 of the exact A-spectrum (verify_A_spectrum.py, case b).
r = sp.symbols("r", positive=True)
lhs = 6 * sp.Rational(4, 3) * r**2 / (1 - r)**2 - 6 * 2 * sp.Rational(1, 3)
rhs = 2 * (r**2 + 5 * r - 4) / (1 - r)**2 + 2 * (r**2 - r + 2) / (1 - r)**2
check(sp.simplify(lhs - rhs) == 0, "isotropic slice, S and U held: -4 + 6 eps_T equals the exact singlet pair of the A-spectrum")
# all fields free: c_x = 2, eps = eps_S + eps_U + eps_T -> 1 + 4/3 at r -> 0: trace -> 12 = 6 + 6
check(6 * (1 + sp.Rational(4, 3)) - 6 * sp.Rational(1, 3) == 12, "isotropic slice, all fields free, r -> 0: 6(7/3) - 2 = 12 = 6 + 6")

print(f"\n{len(FAILS)} failures; runtime {time.time() - T0:.1f} s")
sys.exit(1 if FAILS else 0)
