#!/usr/bin/env python3
"""Check the three-plane potential difference (A.6) before imposing either QC."""
from itertools import permutations, product

import numpy as np
import sympy as sp

from verify_nilpotent_warped import V_N1_aniso, V_parent_15, build_f_from_Ltilde, eta5


SIGNS = (-1, -1, 1, 1, 1)
TRIPLES = list(product(range(5), repeat=3))


def plane_frame():
    """Differentiate the chiral section and check the positive complement."""
    T, U, A, Tb, Ub, Ab = sp.symbols("T U A Tb Ub Ab")
    coords, bars = (T, U, A), (Tb, Ub, Ab)
    origin = dict(zip(coords + bars, (sp.I, sp.I, 0, -sp.I, -sp.I, 0)))
    eta = sp.eye(5)[[2, 3, 0, 1, 4], :]
    X = sp.Matrix([T*U - A**2/2, -T, 1, U, -A])
    Xb = X.xreplace(dict(zip(coords, bars)))
    Y = -(T-Tb)*(U-Ub) + (A-Ab)**2/2
    K = -sp.log(Y)
    assert sp.expand(X.dot(eta*X)) == sp.expand(X.dot(eta*Xb) + Y) == 0
    E = sp.Matrix.hstack(*(X.diff(i) + K.diff(i)*X for i in coords))
    Eb = sp.Matrix.hstack(*(Xb.diff(i) + K.diff(i)*Xb for i in bars))
    metric = sp.Matrix([[K.diff(i, j) for j in bars] for i in coords])
    for residual in (E.T*eta*X, E.T*eta*Xb, E.T*eta*Eb - Y*metric):
        assert all(sp.cancel(entry) == 0 for entry in residual)
    assert metric.subs(origin) == sp.eye(3)/4
    # Columns a, b and the three positive directions in light-cone coordinates.
    H = sp.Matrix([[-1, 0, 1, 0, 0], [0, -1, 0, 1, 0], [1, 0, 1, 0, 0],
                   [0, 1, 0, 1, 0], [0, 0, 0, 0, sp.sqrt(2)]])/sp.sqrt(2)
    assert H.T*eta*H == sp.diag(*SIGNS)
    return H.inv()*X.subs(origin), H.inv()*E.subs(origin)


def chiral_potential(flux):
    """Use X and its covariant derivatives at the origin in each plane."""
    X, E = plane_frame()

    def contract(coeff, vectors):
        return sum(coeff(*flux[p]) * sp.prod(v[i] for v, i in zip(vectors, p))
                   for p in TRIPLES)

    def effective(plus, minus):
        return -plus + sp.I*minus

    def square(w):
        return w*sp.conjugate(w)

    W = contract(effective, [X]*3)
    DS = contract(lambda plus, minus: minus, [X]*3) + sp.I*W/2
    # At the origin e^K=1/128 and all ten inverse metric entries are 4.
    total = 4*square(DS) - 3*square(W)
    for x in range(3):
        for i in range(E.cols):
            vectors = [X]*3
            vectors[x] = E[:, i]
            total += 4*square(contract(effective, vectors))
    return sp.expand(total/128)


def parent_potential(flux):
    """Contract (A.4) in orthonormal frames, with columns a1,b1,a2,b2,a3,b3."""
    metric_term = 0
    for p, (plus, minus) in flux.items():
        for i, j, k in permutations(p):  # six plane orders even for repeated labels
            factor = 1 + (2*SIGNS[i]-3)*SIGNS[j]*SIGNS[k]
            metric_term += (plus**2 + minus**2)*factor/(3*64)

    def project(legs, r):
        planes = [i//2 for i in legs]
        if len(set(planes)) != 3:
            return 0
        triple = tuple(legs[planes.index(x)] % 2 for x in range(3))
        return sp.LeviCivita(*planes)*flux[triple][r]

    # Exchanging the two triples gives the same contribution after epsilon^{+-}.
    volume = sum(sp.LeviCivita(*p)*project(p[:3], 0)*project(p[3:], 1)
                 for p in permutations(range(6)))
    return sp.expand(metric_term - 2*volume/144)


def constraint_combination(flux):
    """Form the QC1 and QC2 components with each possible contracted plane."""
    total = 0
    for x in range(3):
        for i, sign in enumerate(SIGNS):
            def leg(j, k):
                p = (i, j, k)
                return flux[p[-x:] + p[:-x]]

            def wedge(u, v):
                return u[0]*v[1] - u[1]*v[0]

            aa, ab, ba, bb = (leg(j, k) for j, k in product(range(2), repeat=2))
            q1 = wedge(aa, ab) + wedge(aa, ba) + wedge(ab, bb) + wedge(ba, bb)
            q2 = sum(aa[r]*bb[r] - ab[r]*ba[r] for r in range(2))
            total += sign*(q1 - q2)/4
    return sp.expand(total)


def symbolic_check():
    flux = {p: sp.symbols("p%d%d%d m%d%d%d" % (p+p), real=True) for p in TRIPLES}
    assert len({c for pair in flux.values() for c in pair}) == 250
    difference = chiral_potential(flux) - parent_potential(flux)
    expected = constraint_combination(flux)
    assert expected != 0 and sp.expand(difference - expected) == 0
    print("Plane metric and exact potential identity for 250 independent inputs verified.")


def general_points():
    """Compare with the two original potentials away from the origin and QC locus."""
    rng = np.random.default_rng(128)
    errors = []
    for _ in range(20):
        tensor = rng.normal(size=(2, 5, 5, 5))
        ph, sigma = rng.uniform(-0.3, 0.3, 2)
        u1, u2 = rng.uniform(0.7, 2.2, (2, 3))
        chi1, chi2, wilson, y = rng.uniform(-0.4, 0.4, (4, 3))
        point = (ph, sigma, u1, chi1, u2, chi2, wilson, y)
        actual = V_N1_aniso(tensor, *point) - V_parent_15(build_f_from_Ltilde(tensor), *point)

        s = np.exp(-ph)
        F = np.array([(tensor[0]-sigma*tensor[1])/np.sqrt(s), np.sqrt(s)*tensor[1]])
        U = chi2 + 1j*u2
        A = wilson + U*y
        T = chi1 + 1j*u1 + wilson*y/2 + U*y**2/2
        X = np.array([T*U-A**2/2, -T, np.ones(3), U, -A]).T
        z = X/np.sqrt(2*u1*u2)[:, None]
        basis = np.stack([z.real, z.imag], axis=1)

        def J(left, right):
            return left[0] @ eta5 @ right[1] - left[1] @ eta5 @ right[0]

        predicted = 0
        for x in range(3):
            j, k = (x+1) % 3, (x+2) % 3
            # Keep the contracted leg in light-cone coordinates.
            G = F.transpose(0, 1+x, 1+j, 1+k)
            L = np.einsum('rijk,aj,bk->abri', G, basis[j], basis[k])
            aa, ab, ba, bb = L.reshape(4, 2, 5)
            q1 = J(aa, ab+ba) + J(ab+ba, bb)
            q2 = np.sum((aa @ eta5)*bb - (ab @ eta5)*ba)
            predicted += (q1 - q2)/4
        assert abs(predicted) > 1e-8
        errors.append(abs(actual - predicted))
    assert max(errors) < 1e-11
    print(f"20 unconstrained tensors at general points, max absolute error {max(errors):.2e}")


if __name__ == "__main__":
    symbolic_check()
    general_points()
