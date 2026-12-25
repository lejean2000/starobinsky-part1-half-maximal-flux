#!/usr/bin/env python3
"""Tree-level masses of the open-string scalars A_x on the chiral-Z3 slice, with c_0 != 0.

Setup (eqs. K-aniso and W-z3 of the paper):
    K = -log(-i(S - Sb)) - sum_x log[-(T_x - Tb_x)(U_x - Ub_x) + (A_x - Ab_x)^2 / 2],
    W = sum_x A_{x+2} U_{x+1} (c_0 + c_1 T_x U_x - c_1 A_x^2 / 2)      (indices mod 3).
Background: the isotropic plateau point S = i s, T_x = i t, U_x = i u, A_x = 0, where
    V = (3 c_1^2 u^2 / (32 s)) (1 - t_0/t)^2,   t_0 = c_0 / (c_1 u),   H^2 = V / 3.

Since W is odd under A -> -A, V is even in A, so A_x does not mix with the closed moduli at
A = 0 (neither in K nor in the Hessian of V). The covariant A-block of the Hessian,
nabla_i d_j V = d_i d_j V - Gamma^k_{ij} d_k V, divided by the canonical normalisation
2 K_{A Ab} = 1/(2 t u) per real component, gives the six masses. At A = 0, the nonzero
Christoffel symbols along the gradient are Gamma^{log t_x}_{a_x a_x} = Gamma^{log u_x}_{a_x a_x} = +1/(2tu)
and Gamma^{log t_x}_{b_x b_x} = Gamma^{log u_x}_{b_x b_x} = -1/(2tu) (contributing opposite shifts to
Re A_x and Im A_x, so the sgoldstino trace is unchanged).

Two cases:
  (a) all ten chiral fields dynamical;
  (b) S and U_x held supersymmetrically by a heavy sector: their F-terms and connection terms
      are omitted (D_S W = D_{U_x} W = 0), i.e. the light fields are T_x and A_x only.

The covariant Hessian is computed exactly in SymPy as a function of r = t_0/t (it depends on s, t, u,
c_1 only through r). Expected leading order (r -> 0): (a) {6,6,6,6,6,6} H^2;
(b) {-8,4,4,4,4,4} H^2. The script prints the exact r-dependence and cross-checks it
against a finite-difference covariant Hessian of the full ten-field potential at random points.

Runtime: about 3 min (SymPy eigenvalues and limits).
"""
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
# Fields, Kahler potential, superpotential
# ---------------------------------------------------------------------------------------------
c0, c1 = sp.symbols("c0 c1", real=True)
S, Sb = sp.symbols("S Sb")
T = sp.symbols("T1:4")
Tb = sp.symbols("Tb1:4")
U = sp.symbols("U1:4")
Ub = sp.symbols("Ub1:4")
A = sp.symbols("A1:4")
Ab = sp.symbols("Ab1:4")
flds = [S, *T, *U, *A]
bfld = [Sb, *Tb, *Ub, *Ab]

Yx = [-(T[x] - Tb[x]) * (U[x] - Ub[x]) + sp.Rational(1, 2) * (A[x] - Ab[x])**2 for x in range(3)]
K = -sp.log(-sp.I * (S - Sb)) - sum(sp.log(y) for y in Yx)
W = sum(A[(x + 2) % 3] * U[(x + 1) % 3] * (c0 + c1 * T[x] * U[x] - sp.Rational(1, 2) * c1 * A[x]**2)
        for x in range(3))
Wb = W.subs({f: fb for f, fb in zip(flds, bfld)}, simultaneous=True).subs(sp.I, -sp.I)

# Background and fluctuations A_x = a_x + i b_x. V is proportional to 1/s exactly (S does not
# enter W), and the scaling symmetries T_x -> l T_x, U_x -> U_x/l', A_x -> ... leave the mass
# ratios depending on r = t_0/t only (checked numerically at generic (s, t, u, c_1) below).
# So set s = t = u = c_1 = 1 and c_0 = r, which makes t_0/t = c_0/(c_1 u t) = r.
r = sp.symbols("r", positive=True)
a = sp.symbols("a1:4", real=True)
b = sp.symbols("b1:4", real=True)
real_vars = [*a, *b]
num = {c1: 1, c0: r}
bg = {S: sp.I, Sb: -sp.I}
for x in range(3):
    bg.update({T[x]: sp.I, Tb[x]: -sp.I, U[x]: sp.I, Ub[x]: -sp.I,
               A[x]: a[x] + sp.I * b[x], Ab[x]: a[x] - sp.I * b[x]})


def potential(light):
    """V = e^K (K^{IJb} D_I W D_Jb Wb - 3|W|^2) with the F-term sum over `light` only.

    Holding S and U_x supersymmetrically by a heavy sector and integrating them out at that
    point leaves the light theory with the same K and W at fixed S, U: the sum then runs over
    the light fields with the inverse of the light-field metric. For light = all fields this is
    the ordinary ten-field potential.
    """
    lb = [bfld[flds.index(f)] for f in light]
    n = len(light)
    Kl = sp.Matrix(n, n, lambda i, j: sp.diff(K, light[i], lb[j])).subs(bg)
    Klinv = Kl.inv()
    DW = [(sp.diff(W, f) + sp.diff(K, f) * W).subs(num).subs(bg) for f in light]
    DWb = [(sp.diff(Wb, fb) + sp.diff(K, fb) * Wb).subs(num).subs(bg) for fb in lb]
    F2 = sum(Klinv[j, i] * DW[i] * DWb[j] for i in range(n) for j in range(n))
    return sp.exp(K.subs(bg)) * (F2 - 3 * (W * Wb).subs(num).subs(bg))


def a_masses(V, u_dynamical):
    zero = {v: 0 for v in real_vars}
    V0 = sp.simplify(sp.expand_complex(V.subs(zero)))
    Hs = sp.Matrix(6, 6, lambda i, j: sp.diff(V, real_vars[i], real_vars[j]).subs(zero))
    # canonical normalisation: K_{A Ab} = 1/(4 t u) = 1/4 at A = 0, so G_{aa} = 1/2, m^2 = 2 nabla_a d_a V.
    # Covariant shift: -2 Gamma^{log t}_{aa} d_{log t} V = -(d_{log t} V) for a_x, +(d_{log t} V) for b_x,
    # and the same for log u_x when U_x is dynamical. On the slice d_{log t_x} V / H^2 = 2r/(1-r), d_{log u_x} V / H^2 = 2/(1-r).
    M2 = (2 * Hs / (V0 / 3)).applyfunc(lambda e: sp.factor(sp.simplify(sp.expand_complex(e))))
    shift = 2 * r / (1 - r) + (2 / (1 - r) if u_dynamical else 0)
    for x in range(3):
        M2[x, x] = sp.factor(sp.simplify(M2[x, x] - shift))
        M2[3 + x, 3 + x] = sp.factor(sp.simplify(M2[3 + x, 3 + x] + shift))
    return V0, M2


print("Background potential and covariant A-mass matrices (exact in r = t_0/t)")
V0_expect = sp.Rational(3, 32) * (1 - r)**2
spectra = {}
for name, light, udyn in [("(a) all ten fields dynamical", flds, True), ("(b) S, U_x held supersymmetrically", [*T, *A], False)]:
    V = potential(light)
    V0, M2 = a_masses(V, udyn)
    check(sp.simplify(V0 - V0_expect) == 0, f"{name}: V|_(A=0) = (3 c1^2 u^2/(32 s)) (1 - t0/t)^2")
    ev = {}
    for expr, multiplicity in M2.eigenvals().items():
        mass = sp.factor(sp.simplify(expr))
        ev[mass] = ev.get(mass, 0) + multiplicity
    expected = ({2 * (3*r**2 - 2*r + 3) / (1-r)**2: 6} if udyn else
                {2 * (r**2 - r + 2) / (1-r)**2: 5, 2 * (r**2 + 5*r - 4) / (1-r)**2: 1})
    check(ev == {sp.factor(e): n for e, n in expected.items()},
          f"{name}: exact eigenvalues and multiplicities")
    print(f"  {name}, m^2/H^2:")
    for e, mult in ev.items():
        print(f"        {sp.factor(sp.simplify(e))}   (x{mult}),   r -> 0: {sp.limit(e, r, 0)}")
    lead = sorted(sum([[sp.limit(e, r, 0)] * m for e, m in ev.items()], []))
    spectra[name] = (M2, lead)
M_all_r, lead_all = spectra["(a) all ten fields dynamical"]
M_l_r, lead_l = spectra["(b) S, U_x held supersymmetrically"]
# Z3 singlet sector (A_1 = A_2 = A_3): the sgoldstino direction at the isotropic point
Ps = sp.Matrix([[1, 0], [1, 0], [1, 0], [0, 1], [0, 1], [0, 1]]) / sp.sqrt(3)
for name, (M2, _) in spectra.items():
    sing = (Ps.T * M2 * Ps).applyfunc(sp.simplify)
    print(f"  {name}: singlet (Re A, Im A) masses {[sp.factor(e) for e in sing.eigenvals()]}, trace {sp.factor(sing.trace())}")
    spectra[name] = (M2, spectra[name][1], sp.simplify(sing.trace()))
tr_a = spectra["(a) all ten fields dynamical"][2]
tr_b = spectra["(b) S, U_x held supersymmetrically"][2]
eps_all = 1 + 4 * (1 + r**2) / (3 * (1 - r)**2)          # eps_S + eps_U + eps_T on the isotropic slice
eps_T = 4 * r**2 / (3 * (1 - r)**2)
check(sp.simplify(tr_a - (6 * eps_all - 2)) == 0, "(a) singlet trace = 6 eps - 2 (sgoldstino trace formula, c_x = 2)")
check(sp.simplify(tr_b - (6 * eps_T - 4)) == 0, "(b) singlet trace = 6 eps_T - 4 (sgoldstino trace formula, c_x = 1)")
check(lead_all == [6, 6, 6, 6, 6, 6], f"(a) leading order {lead_all} H^2")
check(lead_l == [-8, 4, 4, 4, 4, 4], f"(b) leading order {lead_l} H^2")

# ---------------------------------------------------------------------------------------------
# Independent numerical cross-check: finite-difference Hessian of the full complex potential
# ---------------------------------------------------------------------------------------------
print("Finite-difference cross-check at generic points (mpmath, 30 digits)")
mp.mp.dps = 30
KI = [sp.diff(K, f) for f in flds]
KIJ = sp.Matrix(10, 10, lambda i, j: sp.diff(K, flds[i], bfld[j]))
WI = [sp.diff(W, f) for f in flds]
args = flds + bfld + [c0, c1]
lK, lKI, lKIJ, lW, lWI = [sp.lambdify(args, e, "mpmath") for e in (K, KI, KIJ, W, WI)]


def V_num(av, sv, tv, uv, c0v, c1v, active):
    z = [mp.mpc(0, sv)] + [mp.mpc(0, tv)] * 3 + [mp.mpc(0, uv)] * 3 + \
        [mp.mpc(av[0], av[3]), mp.mpc(av[1], av[4]), mp.mpc(av[2], av[5])]
    inp = z + [mp.conj(v) for v in z] + [c0v, c1v]
    Kv, Ki, Kij, Wv, Wi = lK(*inp), lKI(*inp), mp.matrix(lKIJ(*inp)), lW(*inp), lWI(*inp)
    idx = active
    Ksub = mp.matrix(len(idx), len(idx))
    for p, i in enumerate(idx):
        for q, j in enumerate(idx):
            Ksub[p, q] = Kij[i, j]
    Kinv = Ksub**-1
    DW = [Wi[i] + Ki[i] * Wv for i in idx]
    F2 = sum(Kinv[q, p] * DW[p] * mp.conj(DW[q]) for p in range(len(idx)) for q in range(len(idx)))
    return mp.re(mp.e**Kv * (F2 - 3 * abs(Wv)**2))


def fd_masses(sv, tv, uv, c0v, c1v, active):
    h = mp.mpf("1e-8")
    H2 = V_num([0] * 6, sv, tv, uv, c0v, c1v, active) / 3
    Hs = mp.matrix(6, 6)
    for i in range(6):
        for j in range(i, 6):
            def e(s1, s2):
                v = [mp.mpf(0)] * 6
                v[i] += s1 * h
                v[j] += s2 * h
                return V_num(v, sv, tv, uv, c0v, c1v, active)
            Hs[i, j] = Hs[j, i] = (e(1, 1) - e(1, -1) - e(-1, 1) + e(-1, -1)) / (4 * h * h)
    M = Hs * (2 * tv * uv) / H2
    # Differentiate the numerical background along the active log saxions.
    # The common rescaling varies all three planes, so divide by three.
    def background(l):
        scale = mp.exp(l)
        return V_num([0] * 6, sv, tv * scale, uv * scale if 4 in active else uv, c0v, c1v, active)
    shift = mp.diff(background, 0) / (3 * H2)
    for x in range(3):
        M[x, x] -= shift
        M[3 + x, 3 + x] += shift
    return sorted(float(x) for x in mp.eigsy(M)[0])


for (sv, tv, uv, c1v, rv) in [(2.0, 50.0, 3.0, 1.0, 0.2), (0.7, 13.0, 0.4, 2.5, 0.05)]:
    c0v = rv * c1v * uv * tv
    for name, active, Mexact in [("all", list(range(10)), M_all_r), ("S,U held", [1, 2, 3, 7, 8, 9], M_l_r)]:
        fd = fd_masses(sv, tv, uv, c0v, c1v, active)
        ex = sorted(float(x) for x in mp.eigsy(mp.matrix(Mexact.subs(r, rv).tolist()))[0])
        check(max(abs(p - q) for p, q in zip(fd, ex)) < 1e-6,
              f"s={sv}, t={tv}, u={uv}, t0/t={rv}, {name}: FD {[round(v, 4) for v in fd]} = exact")

print("Spectrum along the plateau, t0/t = 1/79 (horizon exit at N = 55) and 1/10")
for rv in [sp.Rational(1, 79), sp.Rational(1, 10)]:
    for name, Mx in [("all", M_all_r), ("S,U held", M_l_r)]:
        ev = sorted(float(x) for x in mp.eigsy(mp.matrix(Mx.subs(r, rv).evalf(30).tolist()))[0])
        print(f"    t0/t = {float(rv):.4f}, {name:9s}: {[round(v, 3) for v in ev]}")

print(f"\n{len(FAILS)} failures; runtime {time.time() - T0:.1f} s")
sys.exit(1 if FAILS else 0)
