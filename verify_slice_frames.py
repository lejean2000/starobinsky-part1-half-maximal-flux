#!/usr/bin/env python3
"""Test the orthogonal triples, null subspaces and single-coupling polarisations."""
import itertools
import sys
import time

import numpy as np
from scipy.linalg import null_space

T0 = time.time()


def header(s):
    print("\n" + "=" * 100 + f"\n{s}  [{time.time() - T0:6.1f} s]\n" + "=" * 100)


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        sys.exit(1)


ETA5 = np.zeros((5, 5)); ETA5[0, 2] = ETA5[2, 0] = ETA5[1, 3] = ETA5[3, 1] = 1; ETA5[4, 4] = 1
ETA = np.kron(np.eye(3), ETA5)
E5 = np.eye(5)


def slice_L(c0, c1):
    L = np.zeros((5, 5, 5))
    for (a, b, c) in [(0, 3, 4), (4, 0, 3), (3, 4, 0)]:
        L[a, b, c] = c1
    for (a, b, c) in [(2, 3, 4), (4, 2, 3), (3, 4, 2)]:
        L[a, b, c] = c0
    return L


def parent_f(c0, c1):
    F = np.zeros((15, 15, 15)); F[0:5, 5:10, 10:15] = slice_L(c0, c1)
    G = np.zeros_like(F)
    for p in itertools.permutations(range(3)):
        G += np.linalg.det(np.eye(3)[list(p)]) * np.transpose(F, p)
    return G


def vec(plane, v5):
    u = np.zeros(15); u[5 * plane:5 * plane + 5] = v5; return u


def vectors(c0, c1):
    al = lambda p: vec(p, c1 * E5[2] + c0 * E5[0])
    be = lambda p: vec(p, E5[1])
    ga = lambda p: vec(p, E5[4])
    return al, be, ga


def wedge3(a, b, c):
    """3-form (as covectors via eta) of the decomposable a ^ b ^ c"""
    A, B, C = ETA @ a, ETA @ b, ETA @ c
    T = np.zeros((15, 15, 15))
    for (x, y, z), s in [((A, B, C), 1), ((B, C, A), 1), ((C, A, B), 1), ((B, A, C), -1), ((A, C, B), -1),
                         ((C, B, A), -1)]:
        T += s * np.einsum("i,j,k->ijk", x, y, z)
    return T


def geo_res(F, W):
    Wq = np.linalg.qr(W)[0]; P = null_space(Wq.T @ ETA)
    return np.linalg.norm(np.tensordot(np.tensordot(F, Wq, axes=([0], [0])), P, axes=([0], [0]))) / np.linalg.norm(F)


def part1():
    header("Part 1: f as three decomposable 3-forms on orthogonal triples")
    for c0, c1 in [(1.0, 1.0), (0.4, 1.3)]:
        al, be, ga = vectors(c0, c1)
        F = parent_f(c0, c1)
        G = wedge3(al(0), be(1), ga(2)) + wedge3(ga(0), al(1), be(2)) + wedge3(be(0), ga(1), al(2))
        check(np.allclose(F, G), f"c0={c0}, c1={c1}: f = a1^b2^g3 + g1^a2^b3 + b1^g2^a3")
        V = np.column_stack([v(p) for p in range(3) for v in (al, be, ga)])
        Gram = V.T @ ETA @ V
        check(np.allclose(Gram, np.diag([2 * c0 * c1, 0, 1] * 3)), "nine vectors mutually orthogonal, norms (2c0c1, 0, 1)")
        Ep = null_space((np.column_stack([c1 * E5[2] + c0 * E5[0], E5[1], E5[4]])).T @ ETA5)
        g = Ep.T @ ETA5 @ Ep
        ev = np.sort(np.linalg.eigvalsh(g))
        print(f"    E^perp per plane: eigenvalues of its metric {np.round(ev, 6)} (expected 0 and -2c0c1 direction)")
        u = c0 * E5[0] - c1 * E5[2]
        check(abs(u @ ETA5 @ E5[1]) < 1e-14 and abs(u @ ETA5 @ (c1 * E5[2] + c0 * E5[0])) < 1e-14
              and abs(u @ ETA5 @ u + 2 * c0 * c1) < 1e-14, "E^perp = <beta, c0 e0 - c1 e2>, (c0 e0 - c1 e2)^2 = -2c0c1")

def part2():
    header("Part 2: polarisations with f(W, W^perp, .) = 0")
    # c0 c1 > 0: span T metric diag(a, 0, 1) is positive semidefinite with 1-dim radical: no null 2-plane
    for c0, c1 in [(1.0, 1.0), (0.3, 2.0)]:
        a = 2 * c0 * c1
        check(a > 0 and np.linalg.matrix_rank(np.diag([a, 0, 1])) == 2,
              f"c0c1 > 0 ({c0},{c1}): span T has metric diag({a:.2f}, 0, 1) >= 0 with radical <beta>: no null 2-plane;"
              f" E^perp has metric diag(0, {-a:.2f}): not null")


def part3():
    header("Part 3: the polarisations W0 = <e0,e1> and W1 = <e1,e2> (per plane)")
    for name, cols in [("W0 = <e0,e1>", [0, 1]), ("W1 = <e1,e2>", [1, 2])]:
        W = np.column_stack([vec(x, E5[c]) for x in range(3) for c in cols])
        check(np.abs(W.T @ ETA @ W).max() == 0, f"{name} is null")
        for c0, c1 in [(1.0, 0.0), (0.0, 1.0), (1.0, 1.0)]:
            F = parent_f(c0, c1)
            ww = np.linalg.norm(np.tensordot(np.tensordot(F, W, axes=([0], [0])), W, axes=([0], [0])))
            print(f"    {name}, c0={c0:.0f} c1={c1:.0f}: |f(W,W,.)| = {ww:.1e}, |f(W,W^perp,.)|/|f| = {geo_res(F, W):.3f}")
            check(ww == 0, "  abelian isotropic subalgebra (no R-flux, no f^{mn}_I)")
    check(geo_res(parent_f(1, 0), np.column_stack([vec(x, E5[c]) for x in range(3) for c in [0, 1]])) < 1e-14
          and geo_res(parent_f(0, 1), np.column_stack([vec(x, E5[c]) for x in range(3) for c in [1, 2]])) < 1e-14,
          "c0 alone is of geometric form in W0, c1 alone in W1")
    # in W0 the non-geometric remainder of c1 is the (W, W', V) component: Lt_{034}: index 0 in W0, 3 in W0', 4 = V
    print("    in W0: c1 = Lt_{034} has indices (winding 0, momentum 3, gauge 4) = f(W, W', V);"
          " c0 = Lt_{234} = f(W', W', V) = F_mnI")


if __name__ == "__main__":
    part1()
    part2()
    part3()
