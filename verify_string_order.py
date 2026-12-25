#!/usr/bin/env python3
"""Dilaton orders, the BBDFS scaling table, duality maps and polynomial parity."""
import sys
import time
from itertools import product

import numpy as np
import sympy as sp

T0 = time.time()


def stamp():
    return f"[{time.time() - T0:6.1f} s]"


def header(s):
    print("\n" + "=" * 100 + f"\n{s}  {stamp()}\n" + "=" * 100)


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        sys.exit(1)


# ===========================================================================
# Exponent rule (exact) for a single coupling
# ===========================================================================
def rule_exponents(var):
    """(e_s, e_t[3], e_u[3]) of V|_{A=0, axions=0} for one coupling, or None if it vanishes there."""
    al, abc = var
    opens = [x for x in range(3) if abc[x] == 4]
    if len(opens) >= 2:
        return None
    e_s = -1 + 2 * (al == 1)
    e_t, e_u = [], []
    for x in range(3):
        a = abc[x]
        if a == 4:
            e_t.append(0); e_u.append(0)        # e^K K^{AA} cancels the plane-x factor
        else:
            e_t.append(-1 + 2 * (a in (0, 1)))
            e_u.append(-1 + 2 * (a in (0, 3)))
    return e_s, e_t, e_u


def order(e):
    e_s, e_t, _ = e
    return 4 + e_s + sum(e_t)


def to_10d(e):
    """isotropic (tau, sigma, rho) exponents of a term s^e_s t^sum(e_t) u^sum(e_u)."""
    e_s, e_t, e_u = e
    et = sum(e_t)
    return (e_s + et, 3 * e_s - et, sum(e_u))


def deg_ST(var):
    al, abc = var
    return (al == 1) + sum(1 for a in abc if a in (0, 1))


ALL_VARS = [(al, abc) for al in (0, 1) for abc in product(range(5), repeat=3)]


# ===========================================================================
# Independent N=1 evaluator (k = 1): V for W = sum_v p_v W_v
# ===========================================================================
class N1:
    def __init__(self):
        names = "S T1 U1 A1 T2 U2 A2 T3 U3 A3".split()
        z = list(sp.symbols(" ".join(names))); zb = list(sp.symbols(" ".join(n + "b" for n in names)))
        S, Sb = z[0], zb[0]
        T = [z[1 + 3 * x] for x in range(3)]; U = [z[2 + 3 * x] for x in range(3)]; A = [z[3 + 3 * x] for x in range(3)]
        Tb = [zb[1 + 3 * x] for x in range(3)]; Ub = [zb[2 + 3 * x] for x in range(3)]; Ab = [zb[3 + 3 * x] for x in range(3)]
        K = -sp.log(-sp.I * (S - Sb)) - sum(sp.log(-(T[x] - Tb[x]) * (U[x] - Ub[x]) + (A[x] - Ab[x]) ** 2 / 2)
                                             for x in range(3))
        X = [[T[x] * U[x] - A[x] ** 2 / 2, -T[x], 1, U[x], -A[x]] for x in range(3)]
        p = sp.symbols(f"p0:{len(ALL_VARS)}")
        W = sum(p[i] * (-1 if al == 0 else S) * X[0][abc[0]] * X[1][abc[1]] * X[2][abc[2]]
                for i, (al, abc) in enumerate(ALL_VARS))
        n = len(z)
        self.fK = sp.lambdify([z, zb], [K, [sp.diff(K, a) for a in z],
                                        [[sp.diff(K, z[i], zb[j]) for j in range(n)] for i in range(n)]], "numpy")
        self.fW = sp.lambdify([z, p], [W, [sp.diff(W, a) for a in z]], "numpy")

    def V(self, zv, pv):
        zv = np.asarray(zv, complex)
        Kv, Ki, Kij = self.fK(list(zv), list(np.conj(zv)))
        Wv, Wi = self.fW(list(zv), list(pv))
        M = np.array(Kij, complex)
        DW = np.array(Wi, complex) + np.array(Ki, complex) * complex(Wv)
        return float(np.real(np.exp(Kv) * (np.conj(DW) @ np.linalg.solve(M, DW) - 3 * abs(Wv) ** 2)))


def point(s, t, u, A=(0, 0, 0)):
    zv = [1j * s]
    for x in range(3):
        zv += [1j * t[x], 1j * u[x], A[x]]
    return np.array(zv, complex)


# ===========================================================================
def part1(n1):
    header("Part 1: the 10D map reproduces the BBDFS scaling table")
    # map from first principles (symbolic): radii^2 = rho sigma^2 (O6-parallel a), rho sigma^-2 (transverse i)
    tau, sig, rho = sp.symbols("tau sigma rho", positive=True)
    emPhi = tau * rho ** sp.Rational(-3, 2)              # e^{-Phi}, from e^{2 Phi} = tau^-2 rho^3
    Ra, Ri = sp.sqrt(rho * sig ** 2), sp.sqrt(rho / sig ** 2)
    s_, t_, u_ = sp.simplify(emPhi * Ra ** 3), sp.simplify(emPhi * Ra * Ri ** 2), sp.simplify(Ra * Ri)
    print(f"  s = e^-Phi vol(a1a2a3) = {s_},  t = e^-Phi vol(a_r b b) = {t_},  u = area = {u_}")
    check(sp.simplify(s_ - tau * sig ** 3) == 0 and sp.simplify(t_ - tau / sig) == 0 and u_ == rho,
          "s = tau sigma^3, t = tau/sigma, u = rho")
    check(sp.simplify(s_ * t_ ** 3 - tau ** 4) == 0, "e^{-K_Q} = s t^3 = tau^4 (4D dilaton)")

    # BBDFS Table (Scaling of fluxes) and eq. (openstring): isotropic Lambda -> anisotropic representative
    table = [("F6  a0", (0, (2, 2, 2)), (-4, 0, -3)), ("F4  a1", (0, (2, 2, 3)), (-4, 0, -1)),
             ("F2  a2", (0, (2, 3, 3)), (-4, 0, 1)), ("F0  a3", (0, (3, 3, 3)), (-4, 0, 3)),
             ("H_ijk b0", (1, (2, 2, 2)), (-2, 6, -3)), ("H_abk c0", (0, (1, 2, 2)), (-2, -2, -3)),
             ("w_ij^c b1", (1, (2, 2, 3)), (-2, 6, -1)), ("w_ka^j c1", (0, (1, 2, 3)), (-2, -2, -1)),
             ("w_bc^a cb1", (0, (0, 2, 2)), (-2, -2, -1)), ("F_ab g0", (0, (2, 2, 4)), (-3, -1, -2))]
    print(f"  {'flux':12s} {'Lambda(TeX)':14s} {'(tau,sigma,rho) from V':24s} {'BBDFS':14s} n")
    for name, var, bb in table:
        coeff = np.zeros(len(ALL_VARS))
        coeff[ALL_VARS.index(var)] = 1.
        s0, t0, u0 = 1.3, 0.8, 1.7

        def Vat(s, t, u):
            return n1.V(point(s, [t]*3, [u]*3), coeff)
        base = Vat(s0, t0, u0)
        es = np.log2(Vat(2 * s0, t0, u0) / base)
        et = np.log2(Vat(s0, 2 * t0, u0) / base)
        eu = np.log2(Vat(s0, t0, 2 * u0) / base)
        e10 = (es + et, 3 * es - et, eu)
        lab = (var[0], tuple(a + 1 for a in var[1]))
        ok = np.allclose(e10, bb, atol=2e-3)
        print(f"  {name:12s} {('+' if lab[0] == 0 else '-') + ''.join(map(str, lab[1])):14s} "
              f"({e10[0]:+.3f},{e10[1]:+.3f},{e10[2]:+.3f})   {str(bb):14s} {4 + es + et:.0f}  {'ok' if ok else 'MISMATCH'}")
        check(ok, f"{name}: tau^{bb[0]} sigma^{bb[1]} rho^{bb[2]}")


def part2(n1):
    header("Part 2: all 250 couplings of the k = 1 algebra: order n, weights w_T, w_U")
    rng = np.random.default_rng(7)
    s0 = 1.1; t0 = rng.uniform(0.6, 1.6, 3); u0 = rng.uniform(0.6, 1.6, 3)
    nvar = len(ALL_VARS)
    rows = []
    worst = 0.0
    for i, var in enumerate(ALL_VARS):
        p = np.zeros(nvar); p[i] = 1.0
        base = n1.V(point(s0, t0, u0), p)
        rule = rule_exponents(var)
        if rule is None:
            if abs(base) > 1e-14:
                check(False, f"{var}: expected V = 0 at A = 0, got {base}")
            continue
        es = np.log2(n1.V(point(2 * s0, t0, u0), p) / base)
        et, eu = [], []
        for x in range(3):
            tt = t0.copy(); tt[x] *= 2; et.append(np.log2(n1.V(point(s0, tt, u0), p) / base))
            uu = u0.copy(); uu[x] *= 2; eu.append(np.log2(n1.V(point(s0, t0, uu), p) / base))
        num = np.array([es] + et + eu)
        exact = np.array([rule[0]] + rule[1] + rule[2], float)
        worst = max(worst, np.max(abs(num - exact)))
        rows.append((var, rule))
    print(f"  couplings contributing at A = 0: {len(rows)} of {nvar} (closed {sum(1 for v, _ in rows if 4 not in v[1])},"
          f" one-open {sum(1 for v, _ in rows if 4 in v[1])}); two-/three-open give V = 0 there")
    check(worst < 1e-9, f"numerical exponents (independent N=1 evaluator) = exact rule, max dev {worst:.1e}")

    # bookkeeping identities
    ok_n = all(order(e) == 2 * deg_ST(v) + (4 in v[1]) for v, e in rows)
    check(ok_n, "n = 2 deg_(S,T)(monomial) + (#open) for every contributing coupling")
    stats = {}
    for v, e in rows:
        key = (int(4 in v[1]), v[0], order(e), sum(e[1]))
        stats[key] = stats.get(key, 0) + 1
    print(f"\n  {'open':>4s} {'alpha':>5s} {'n':>3s} {'w_T':>4s} {'count':>5s}   10D type in the IIA frame")
    names = {(0, 0): "RR (F0..F6)", (0, 2): "NSNS: H, omega and T-dual Q, R", (1, 1): "D6 (world-volume flux type)"}
    for key in sorted(stats):
        o, al, n, wT = key
        lab = names.get((o, n), "no perturbative IIA source (n >= 3)")
        print(f"  {o:4d} {'+-'[al]:>5s} {n:3d} {wT:+4d} {stats[key]:5d}   {lab}")
    pert = [(v, e) for v, e in rows if order(e) <= 2]
    assert len(rows) == 224 and len(pert) == 52
    check(all(sum(e[1]) <= -1 for v, e in pert),
          f"every perturbative coupling (n <= 2, {len(pert)} of them) has T-boost weight w_T <= -1")
    flat = [(v, e) for v, e in rows if sum(e[1]) == 0]
    check(all(order(e) in (3, 5) for v, e in flat),
          f"every coupling with w_T = 0 ({len(flat)}) has n in {{3, 5}} (n = 4 + e_s, e_s = -1 or +1)")

def part3(n1):
    header("Part 3: the three terms of the cyclic potential")
    c1 = (0, (0, 3, 4))      # Ltilde_{+145}: A3 U2 T1 U1
    c0 = (0, (2, 3, 4))      # Ltilde_{+345}: A3 U2
    for name, v in [("c1 = Ltilde_+145 (plateau)", c1), ("c0 = Ltilde_+345", c0)]:
        e = rule_exponents(v)
        print(f"  {name:28s} V ~ s^{e[0]} t^{e[1]} u^{e[2]}: n = {order(e)}, w_T = {sum(e[1])}, (tau,sigma,rho) = {to_10d(e)}")
    check(order(rule_exponents(c1)) == 3 and sum(rule_exponents(c1)[1]) == 0, "plateau coupling: n = 3, w_T = 0")
    check(order(rule_exponents(c0)) == 1, "c0 coupling: n = 1 (D6 order; constant in T)")
    # cross term on the slice: V_3 = u2 (c0 - c1 t1 u1)^2 / (32 s t1 t2 u1)
    s, t1, t2, u1, u2, c0s, c1s = sp.symbols("s t1 t2 u1 u2 c0 c1", positive=True)
    V3 = u2 * (c0s - c1s * t1 * u1) ** 2 / (32 * s * t1 * t2 * u1)
    nvar = len(ALL_VARS); p = np.zeros(nvar)
    p[ALL_VARS.index(c1)] = 0.7; p[ALL_VARS.index(c0)] = 1.3
    sv, tv, uv = 1.2, [0.9, 1.4, 1.1], [1.3, 0.8, 1.6]
    Vnum = n1.V(point(sv, tv, uv), p)
    Vsym = float(V3.subs({s: sv, t1: tv[0], t2: tv[1], u1: uv[0], u2: uv[1], c0s: 1.3, c1s: 0.7}))
    check(abs(Vnum - Vsym) < 1e-12 * abs(Vsym), f"V = V_3 = u2 (c0 - c1 t1 u1)^2/(32 s t1 t2 u1) (rel. dev {abs(Vnum - Vsym) / Vsym:.1e})")
    terms = sp.Poly(sp.expand(V3 * 32 * s * t1 * t2 * u1 / u2), c0s, c1s).terms()
    for (a, b), coef in terms:
        mono = sp.factor(coef * u2 / (s * t1 * t2 * u1))
        e_s = sp.degree(sp.numer(mono), s) - sp.degree(sp.denom(mono), s)
        e_t = sum(sp.degree(sp.numer(mono), q) - sp.degree(sp.denom(mono), q) for q in (t1, t2))
        print(f"    c0^{a} c1^{b}: {mono}   n = {4 + e_s + e_t}")
    print("  => V = (n=3 plateau) - 2 (n=2) + (n=1): along the valley the Starobinsky correction t0/t is a\n"
          "     relative g_s correction to an e^{-3 Phi} plateau.")

def part4():
    header("Part 4: duality frames (radii bookkeeping, string units)")
    rng = np.random.default_rng(3)
    ok_all = True
    for trial in range(5):
        Ra, Rb = rng.uniform(0.5, 3, 3), rng.uniform(0.5, 3, 3)     # IIA radii: a = O6-parallel, b = transverse
        ePhi = rng.uniform(0.05, 0.5)
        s = Ra.prod() / ePhi
        t = np.array([Ra[r] * Rb[(r + 1) % 3] * Rb[(r + 2) % 3] / ePhi for r in range(3)])
        u = Ra * Rb
        # IIB O3/O7: T-dual along a1 a2 a3 (R -> 1/R, e^{-Phi} -> e^{-Phi} R)
        RaB = 1 / Ra; emPB = Ra.prod() / ePhi
        sB = emPB
        tB = np.array([emPB * (RaB[(r + 1) % 3] * Rb[(r + 1) % 3]) * (RaB[(r + 2) % 3] * Rb[(r + 2) % 3]) for r in range(3)])
        uB = Rb / RaB                                               # complex structure of T^2_r
        # type I: T-dual along b1 b2 b3
        RbI = 1 / Rb; emPI = Rb.prod() / ePhi
        sI = emPI * Ra.prod() * RbI.prod()                          # D9 coupling e^-Phi vol
        tI = np.array([emPI * Ra[r] * RbI[r] for r in range(3)])    # D5 on T^2_r
        uI = Ra / RbI                                               # complex structure of T^2_r
        # heterotic SO(32): Phi_h = -Phi_I, G_h = e^{-Phi_I} G_I
        Phi_I = -np.log(emPI); Phi_h = -Phi_I
        areah = np.array([np.exp(-Phi_I) * Ra[r] * RbI[r] for r in range(3)])
        volh = np.exp(-3 * Phi_I) * Ra.prod() * RbI.prod()
        sh = np.exp(-2 * Phi_h) * volh
        ok = (np.allclose([sB, sI, sh], s) and np.allclose(tB, t) and np.allclose(tI, t) and np.allclose(areah, t)
              and np.allclose(uB, u) and np.allclose(uI, u))
        ok_all &= ok
    check(ok_all, "IIA (s, t_r, u_r) = IIB (e^-Phi_B, e^-Phi_B x 4-cycle, cs) = type I (D9, D5 couplings, cs)"
                  " = heterotic (e^{-2Phi_h} vol_h, Kahler areas, cs)")
    print("  In IIA, IIB and type I, s and t_r are proportional to e^{-Phi'} at fixed string-frame metric and u_r is\n"
          "  Phi'-independent: the g_s scaling is (s, t) -> lam (s, t) in all three, so n = 4 + e_s + sum e_t is the\n"
          "  same (T-duality preserves the loop order).  In the heterotic frame e^{-Phi_h} -> lam gives s -> lam^2 s\n"
          "  with t, u fixed: n_het = 4 + 2 e_s, tree level <=> e_s = -1 <=> alpha = +.  The chiral-Z3 slice\n"
          "  (Lambda_- = 0) is heterotic tree level; its plateau has heterotic volume weight w_T = 0.")

def part5():
    header("Part 5: the Kahler direction (lab K, open F-term polynomial in U with real coefficients)")
    u1, u2, u3, B1, B2, a, b1, b2, s, t1, t2, t3, lam = sp.symbols("u1 u2 u3 B1 B2 a b1 b2 s t1 t2 t3 lam", positive=True)
    # A3 F-term on the lab K: V = e^K K^{A3A3} |F|^2 = |F|^2 / (32 s t1 t2 u1 u2)
    F = a + b1 * (B1 + sp.I * u1) + b2 * (B2 + sp.I * u2)
    absF2 = sp.expand((a + b1 * B1 + b2 * B2) ** 2 + (b1 * u1 + b2 * u2) ** 2)
    check(sp.simplify(sp.expand(F * sp.conjugate(F)) - absF2) == 0, "|a + b1 U1 + b2 U2|^2 = (a + b.B)^2 + (b.u)^2")
    Vmin = (b1 * u1 + b2 * u2) ** 2 / (32 * s * t1 * t2 * u1 * u2)     # at the axion minimum a + b.B = 0
    hom = sp.simplify(Vmin.subs({u1: lam * u1, u2: lam * u2}) / Vmin)
    check(hom == 1, "affine F-term: at the B-minimum V is homogeneous of degree 0 in u (no slope along the U-boost)")
    Vfix = ((a + b1 * B1 + b2 * B2) ** 2 + (b1 * u1 + b2 * u2) ** 2) / (32 * s * t1 * t2 * u1 * u2)
    print(f"  axion held elsewhere: V(u1 = u2 = lam) = {sp.simplify(Vfix.subs({u1: lam, u2: lam}))}  (plateau + lam^-2, no lam^-1)")
    # general: a real-coefficient polynomial F(U1, U2, U3) on the ray U_x = B_x + i lam ubar_x has |F|^2 even in lam
    rng = np.random.default_rng(5)
    Us = sp.symbols("U1:4")
    Bs = [sp.Rational(int(x), 7) for x in rng.integers(-9, 9, 3)]
    ub = [sp.Rational(int(x), 5) for x in rng.integers(1, 9, 3)]
    allodd = True
    for trial in range(4):
        F = sum(int(rng.integers(-5, 6)) * Us[0] ** i * Us[1] ** j * Us[2] ** k
                for i in range(3) for j in range(3) for k in range(3) if i + j + k <= 3)
        Fl = sp.expand(F.subs({Us[x]: Bs[x] + sp.I * lam * ub[x] for x in range(3)}))
        A2 = sp.expand(Fl * Fl.subs(sp.I, -sp.I))
        odd = [c for (e,), c in sp.Poly(A2, lam).terms() if e % 2 == 1]
        allodd &= (len(odd) == 0)
    check(allodd, "real-coefficient F(U) (random cubics in U1, U2, U3, axions B != 0): |F|^2 has only even powers of"
                  " lam on the Kahler ray, so V = lam^(m-3) E(lam^2) corrects a plateau only at lam^-2 (alpha <= 1/4)")
if __name__ == "__main__":
    print(__doc__.split("\n\n")[0])
    print(f"\n  building the 250-coupling N=1 evaluator ... {stamp()}")
    n1 = N1()
    part1(n1)
    part2(n1)
    part3(n1)
    part4()
    part5()
    print(f"\nAll checks passed.  {stamp()}")
