#!/usr/bin/env python3
"""Additivity, tilt and loss of the racetrack minimum for a stabilising energy proportional to t^(-p)."""
import time
import numpy as np
import sympy as sp
from scipy.optimize import root

import verify_z3_stabilisation as vz

I = sp.I
T0 = time.time()
rng = np.random.default_rng(11)
A_RT, B_RT = 3.0, 4.0
C_RT = float(np.exp(B_RT - A_RT))          # g(i) = 0
DELTA = 0.003                              # |dn_s| target


def stamp():
    return f"[{time.time() - T0:.0f}s]"


def c_p(p):
    return 4.0 / 3.0 * p * (p + 1.0 / (p + 2.0))


# --------------------------------------------------------------------------- #
def full_model(weights, gs, mu=1.0):
    """chiral-Z3 + nilpotent X + Y_alpha with K_Y = prod_x (2 t_x)^{-w_x} |Y|^2, W ⊃ mu Y g(S,U)."""
    names, z, zb = vz.chiral_z3_fields(tuple(f"Y{k}" for k in range(len(gs))))
    K, W1, D, Z = vz.chiral_z3_K_W1(z, zb, 1.0, 1.0)
    T, Tb = z[1:4], zb[1:4]
    W = z[7] * W1
    for k, (w, g) in enumerate(zip(weights, gs)):
        Y, Yb = z[8 + k], zb[8 + k]
        K = K + sp.Mul(*[(-I * (T[x] - Tb[x])) ** (-w[x]) for x in range(3)]) * Y * Yb
        W = W + mu * Y * g(z)
    return vz.N1Model(K, W, z, zb), names, z, zb


def g_rt(Zs):
    return sp.exp(I * A_RT * Zs) - C_RT * sp.exp(I * B_RT * Zs)


def part1():
    print("=" * 76)
    print("PART 1: ADDITIVITY ON X = Y = 0 AND THE t^{-p} SCALING OF THE STABILISER ENERGY")
    print("=" * 76)
    a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    gs = [lambda z, c=a[k]: c[0] + c[1] * z[0] * z[4] + c[2] * sp.exp(I * 2.0 * z[0]) + c[3] * sp.exp(I * 1.3 * (z[5] + z[6]))
          for k in range(4)]
    weights = [rng.uniform(0, 1.2, 3) for _ in range(4)]
    model, names, z, zb = full_model(weights, gs)
    K0 = -sp.log(-I * (z[0] - zb[0])) - sum(sp.log(-(z[1 + x] - zb[1 + x]) * (z[4 + x] - zb[4 + x])) for x in range(3))
    _, W1, _, Z = vz.chiral_z3_K_W1(z, zb, 1.0, 1.0)
    KY = [sp.Mul(*[(-I * (z[1 + x] - zb[1 + x])) ** (-w[x]) for x in range(3)]) for w in weights]
    pred = sp.lambdify([z, zb], [K0, W1, Z, [g(z) for g in gs], KY], "numpy")
    n = len(names)
    mrel = mgrad = 0.0
    for _ in range(10):
        zv = np.zeros(n, complex)
        zv[:7] = rng.uniform(-1, 1, 7) + 1j * rng.uniform(0.5, 2.5, 7)
        Kv, W1v, Zv, gv, KYv = pred(list(zv), list(np.conj(zv)))
        Vp = np.exp(Kv).real * (sum(abs(gv[k]) ** 2 / KYv[k].real for k in range(4)) + abs(W1v) ** 2 / Zv.real)
        mrel = max(mrel, abs(model.V(zv) - Vp) / Vp)
        h = 1e-6
        for k in range(4):
            for e in (1.0, 1j):
                dz = np.zeros(n, complex); dz[8 + k] = h * e
                mgrad = max(mgrad, abs(model.V(zv + dz) - model.V(zv - dz)) / (2 * h) / Vp)
    assert mrel < 1e-10 and mgrad < 1e-6
    print(f"  random g_alpha (polynomial + e^(2iS) + e^(1.3i(U2+U3))) and weights: max rel. error of the split"
          f" {mrel:.1e}; |dV/dY|/V <= {mgrad:.1e} (Y = 0 stationary) [OK]")
    # scaling: V_stab(lambda t) = lambda^{m_Y - 3} V_stab(t)
    worst = 0.0
    for _ in range(6):
        zv = np.zeros(n, complex); zv[:7] = rng.uniform(-1, 1, 7) + 1j * rng.uniform(0.5, 2.5, 7)
        lam = rng.uniform(2, 50)
        z2 = zv.copy(); z2[1:4] = zv[1:4].real + 1j * lam * zv[1:4].imag
        for k in range(4):
            Kv, _, _, gv, KYv = pred(list(zv), list(np.conj(zv)))
            Kv2, _, _, gv2, KYv2 = pred(list(z2), list(np.conj(z2)))
            r = (np.exp(Kv2).real * abs(gv2[k]) ** 2 / KYv2[k].real) / (np.exp(Kv).real * abs(gv[k]) ** 2 / KYv[k].real)
            worst = max(worst, abs(np.log(r) / np.log(lam) - (sum(weights[k]) - 3)))
    assert worst < 1e-10
    print(f"  V_stab(lambda t) = lambda^(m_Y - 3) V_stab(t), m_Y = sum_x w_x: max exponent error {worst:.1e} [OK]")
    # isotropic slice formula of part 2 against the full model
    for mY in (0, 1, 2, 3):
        w = [np.full(3, mY / 3.0)] * 4
        gsl = [lambda z: g_rt(z[0])] + [lambda z, x=x: g_rt(z[4 + x]) for x in range(3)]
        mdl, _, _, _ = full_model(w, gsl, mu=7.0)
        f = slice_fn(mY)
        for (s, u, t) in [(1.2, 0.9, 3.0), (0.8, 1.1, 40.0)]:
            zv = np.zeros(12, complex); zv[0] = 1j * s; zv[1:4] = 1j * t; zv[4:7] = 1j * u
            v_sl = f(s, u, t, 7.0)[0]
            assert abs(mdl.V(zv) / v_sl - 1) < 1e-12
    print(f"  isotropic slice formula = full N=1 potential (m_Y = 0..3) [OK] {stamp()}")


# --------------------------------------------------------------------------- #
_SLICE = {}


def slice_fn(mY):
    if mY not in _SLICE:
        s, u, t, mu = sp.symbols("s u t mu", positive=True)
        eK = 1 / (128 * s * t ** 3 * u ** 3)
        g = lambda x: sp.exp(-A_RT * x) - C_RT * sp.exp(-B_RT * x)
        Vi = 3 * (1 - t * u) ** 2 / (32 * s * t ** 2)
        Vs = eK * (2 * t) ** mY * mu ** 2 * (g(s) ** 2 + 3 * g(u) ** 2)
        _SLICE[mY] = (vz._vgh(Vs + Vi, s, u, t, mu), sp.lambdify([s, u, t], Vi, "numpy"),
                      sp.lambdify([s, u, t], [sp.diff(Vi, s), sp.diff(Vi, u)], "numpy"))
    return _SLICE[mY][0]


def valley(mY, mu, npts=2400):
    f = slice_fn(mY)
    lt = np.linspace(np.log(1.0 + 1e-3), np.log(400.0), npts)
    x = np.array([1.0, 1.0]); S_, U_, V_ = [], [], []
    for l in lt:
        r = vz.newton_min(f, x, np.exp(l), mu)
        if r is None:
            break
        x, v = r; S_.append(x[0]); U_.append(x[1]); V_.append(v)
    k = len(V_)
    return lt[:k], np.array(S_), np.array(U_), np.array(V_)


def canonical_masses(Hs, s, u):
    G = np.diag([1 / (2 * s ** 2), 3 / (2 * u ** 2)])      # K_{SSb} = 1/(4s^2), three U's: 3/(4u^2); real fields x2
    Li = np.linalg.inv(np.linalg.cholesky(G))
    return np.sort(np.linalg.eigvalsh(Li @ np.array(Hs) @ Li.T))


def part2():
    print("=" * 76)
    print("PART 2: RACETRACK STABILISERS WITH WEIGHT DEFICIT p: BACKREACTION AND n_s")
    print("=" * 76)
    lt = np.linspace(np.log(1.0 + 1e-3), np.log(400.0), 2400)
    base = vz.observables(lt, 3 * (1 - np.exp(-lt)) ** 2 / 32, 0 * lt, 0 * lt)[55.0]
    lam = 2.1e-9 * 24 * np.pi ** 2 * base["eps"] / base["V"]
    Hst = np.sqrt(lam * base["V"] / 3)
    tst = base["t"]
    print(f"  baseline: n_s = {base['ns']:.5f}, t_*/t_0 = {tst:.1f}, H_* = {Hst:.2e} M_P;"
          f" racetrack a = {A_RT}, b = {B_RT}, zero at Im Z = 1")
    runs = {0: (70.0, 100.0, 1e3), 1: (3e3, 1e4, 3e4), 2: (3e4, 1e5, 3e5, 1e6), 3: (1e6, 3e6, 1e7)}
    table = []
    for p, mus in runs.items():
        mY = 3 - p
        f = slice_fn(mY); Vi_f, gVi_f = _SLICE[mY][1], _SLICE[mY][2]
        best = None; nok = 0
        for mu in mus:
            lt_m, s_, u_, V_ = valley(mY, mu)
            if lt_m[-1] < np.log(399.0):
                tl = np.exp(lt_m[-1])
                _, _, Hl = f(1.0, 1.0, tl, mu)
                ml = np.sqrt(canonical_masses(Hl, 1.0, 1.0)[0] / (3 * (1 - 1 / tl) ** 2 / 32 / 3))
                assert ml < 15
                print(f"  p={p} mu={mu:7.0e}: moving minimum lost at t = {tl:.1f}, where m/H = {ml:.0f}"
                      " (pushed over the racetrack barrier)")
                continue
            nok += 1
            o = vz.observables(lt_m, V_, np.log(s_), np.log(u_))[55.0]
            dns = o["ns"] - base["ns"]
            V0t = 3 * (1 - 1 / o["t"]) ** 2 / 32
            kap = 1 - np.interp(np.log(o["t"]), lt_m, V_) / V0t
            # second-order prediction at the unperturbed point (s, u) = (1, 1)
            _, _, Hs = f(1.0, 1.0, o["t"], mu)
            gv = np.array(gVi_f(1.0, 1.0, o["t"]), float)
            kap2 = 0.5 * gv @ np.linalg.solve(np.array(Hs, float), gv) / V0t
            ms2 = canonical_masses(Hs, 1.0, 1.0) / (V0t / 3)              # m^2/H^2 at t_*
            _, _, Hs0 = f(1.0, 1.0, 1.0 + 1e-9, mu)
            m_end = np.sqrt(lam * canonical_masses(Hs0, 1.0, 1.0)[0])     # M_P units, at t_0
            assert abs(kap2 / kap - 1) < 0.05
            assert abs(kap * ms2.mean() / 7 - 1) < 0.06
            assert ms2[0] < 1e3 or abs(ms2[1] / ms2[0] - 1) < 0.03
            if p > 0:
                assert abs(dns / (-c_p(p) * kap) - 1) < 0.08
            else:
                assert abs(dns) < 2e-4
            print(f"  p={p} mu={mu:7.0e}: dn_s = {dns:+.6f}  [-c_p kappa_* = {-c_p(p) * kap:+.6f}]"
                  f"  kappa_* = {kap:.2e} (2nd order {kap2:.2e}, 7H^2/m^2 = {7 / ms2.mean():.2e})"
                  f"  m(t_*)/H = {np.sqrt(ms2[0]):6.1f}  m(t_0) = {m_end:.2e} M_P")
            if p > 0 and (best is None or abs(np.log(abs(dns) / DELTA)) < abs(np.log(abs(best[0]) / DELTA))):
                best = (dns, mu, m_end)
        assert nok >= 2
        if p > 0:
            dns, mu, m_end = best
            m_num = m_end * np.sqrt(abs(dns) / DELTA)                     # dn_s ~ mu^-2, m ~ mu
            mst = np.sqrt(7 * c_p(p) / DELTA)
            m_an = mst * tst ** (p / 2) * Hst
            assert abs(m_num / m_an - 1) < 0.12
            table.append((p, c_p(p), mst, m_an, m_num))
    print("  |dn_s| < 0.003 needs:")
    print("    p   c_p     m(t_*)/H   m(t_0)/M_P (formula)   m(t_0)/M_P (numerical)")
    for p, c, mst, m_an, m_num in table:
        print(f"    {p}   {c:5.2f}   {mst:7.1f}    {m_an:.2e}               {m_num:.2e}")
    print(f"  [OK] {stamp()}")


def barrier():
    """Locate the fold of the p=2 valley at the equal-mass tilt threshold."""
    # At s=u=1 the stabilising part alone gives
    # m/H(t) = sqrt(2) mu |g'(i)| / (t-1), with t_0=1.
    t_star = 79.09
    slope = (B_RT - A_RT) * np.exp(-A_RT)
    m_star = np.sqrt(7 * c_p(2) / DELTA)
    mu = m_star * (t_star - 1) / (np.sqrt(2) * slope)
    f = slice_fn(1)

    def conditions(z):
        s, u, t = z
        _, grad, hess = f(s, u, t, mu)
        return [*grad, np.linalg.eigvalsh(hess)[0]]

    start, _ = vz.newton_min(f, np.ones(2), 680, mu)
    fold = root(conditions, [*start, 720], tol=1e-11)
    assert fold.success and np.max(np.abs(fold.fun)) < 1e-9
    s, u, t = fold.x
    ratio = np.sqrt(2) * mu * slope / (t - 1)
    assert 700 < t < 740 and 12.5 < ratio < 13.5
    print(f"p=2 fold: s={s:.5f}, u={u:.5f}, t/t_0={t:.2f}, m/H={ratio:.2f}")


if __name__ == "__main__":
    part1()
    part2()
    barrier()
