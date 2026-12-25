#!/usr/bin/env python3
"""Cecotti potential, covariant transverse spectrum and quartic stabilisation."""
import sympy as s


def f_potential(K, W, Wb, z, zb):
    g = s.Matrix([[s.diff(K, zi, zj) for zj in zb] for zi in z])
    dw = s.Matrix([s.diff(W, zi) + s.diff(K, zi) * W for zi in z])
    dwb = s.Matrix([s.diff(Wb, zi) + s.diff(K, zi) * Wb for zi in zb])
    return g, s.exp(K) * ((dwb.T * g.inv() * dw)[0] - 3 * W * Wb)


def check_cecotti():
    T, Tb, C, Cb = s.symbols('T Tb C Cb')
    t, theta, M = s.symbols('t theta M', real=True, positive=True)
    z, zb = (T, C), (Tb, Cb)
    K = -3 * s.log(T + Tb - C * Cb)
    W, Wb = 3*M*C*(T-1/s.Integer(2)), 3*M*Cb*(Tb-1/s.Integer(2))
    g, V = f_potential(K, W, Wb, z, zb)
    g, V = g.applyfunc(s.factor), s.factor(V)
    ray = {C: 0, Cb: 0, T: t/2, Tb: t/2}
    off_axion = ray | {T: t/2 + s.I*theta, Tb: t/2 - s.I*theta}
    expected = 3*M**2/4*((1-1/t)**2+4*theta**2/t**2)
    assert s.simplify(V.subs(off_axion) - expected) == 0
    assert all(s.simplify(s.diff(V, c).subs(ray)) == 0 for c in [C, Cb])
    assert s.simplify(V.diff(C, 2).subs(ray)) == 0
    christoffel_t_cc = sum(g.inv()[j, 0] * g[1, j].diff(C) for j in range(2))
    assert s.simplify(christoffel_t_cc.subs(ray)) == 0
    Z = g[1, 1].subs(ray)
    V0 = s.factor(V.subs(ray))
    m_c = s.factor(V.diff(C, Cb).subs(ray) / Z)
    H2 = V0/3
    assert s.simplify(s.diff(W, C).subs(ray) - 3*M*(t-1)/2) == 0
    assert s.simplify(Z - 3/t) == 0
    assert s.simplify(m_c/H2 - (4/(t-1)**2-2)) == 0
    assert s.limit(m_c, t, 1) == M**2
    axion_mass = (expected.diff(theta, 2) - 4/t*V0.diff(t)) / (6/t**2)
    assert s.limit(axion_mass/H2, t, s.oo) == 4
    assert s.simplify(axion_mass/H2 - 4*(t**2-t+1)/(t-1)**2) == 0
    assert s.limit(axion_mass, t, 1) == M**2
    assert s.limit(V0.diff(t,2) * 2*t**2/3, t, 1) == M**2
    assert s.simplify(m_c.subs(t, 1 + s.sqrt(2))) == 0
    print("Covariant masses in H^2 units:", s.factor(m_c/H2), s.factor(axion_mass/H2))
    print("Stabiliser zero at 1 + sqrt(2), all four vacuum masses equal M.")
    gamma = s.symbols('gamma', real=True)
    # Along the real C line the O(C^2) inverse-metric change is
    # delta K^{C Cbar} = +4 gamma C Cbar / Z^2. Cross terms are unchanged
    # at the relevant order. Check the curvature directly from K.
    K_stab = K - gamma*(C*Cb)**2
    assert s.simplify((K_stab-K).subs(ray)) == 0
    assert s.simplify(s.diff(K_stab,C,Cb).subs(ray) - Z) == 0
    curvature_shift = (K_stab-K).diff(C,Cb,C,Cb).subs(ray)
    assert s.simplify(-3*curvature_shift/Z**2 - 12*gamma/Z**2) == 0
    print("A quartic metric correction lifts the stabiliser.")


if __name__ == "__main__":
    check_cecotti()
