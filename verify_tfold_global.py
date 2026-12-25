#!/usr/bin/env python3
"""Oscillator brackets, local twist, Ricci calibration, base scale and conditional order bound."""
import math
import sys
import time

import numpy as np
import sympy as sp

from verify_slice_frames import E5, ETA as ETA15, parent_f, vec as vec15

T0 = time.time()


def stamp():
    return f"[{time.time() - T0:5.1f} s]"


def header(s):
    print("\n" + "=" * 96 + f"\n{s}  {stamp()}\n" + "=" * 96)


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        sys.exit(1)


def part1():
    header("Part 1: Exact Lie algebra g = R^3 (+) h_4^3, O(6,9) twist, Z2xZ2 compatibility")
    c0, c1 = 1.3, 0.7
    F = parent_f(c0, c1)
    f_up = np.einsum("mnq,qp->mnp", F, ETA15)
    jac = np.einsum("mnr,rpq->mnpq", f_up, f_up)
    jac_tot = jac + np.transpose(jac, (1, 2, 0, 3)) + np.transpose(jac, (2, 0, 1, 3))
    f2 = float(np.einsum("mnp,mq,nr,ps,qrs->", F, ETA15, ETA15, ETA15, F))
    check(np.max(np.abs(jac_tot)) < 1e-14 and abs(f2) < 1e-14,
          f"Jacobi residual {np.max(np.abs(jac_tot)):.1e}, f_MNP f^MNP = {f2:.1e}")

    om = math.sqrt(2.0 * c0 * c1)
    basis = []
    for x in range(3):
        basis.append(vec15(x, (c0 * E5[0] - c1 * E5[2]) / om))
    for x in range(3):
        xm, xp = (x - 1) % 3, (x + 1) % 3
        basis += [vec15(x, E5[3] / om), vec15(x, E5[1] * om),
                  vec15(xm, (c0 * E5[0] + c1 * E5[2]) / om), vec15(xp, E5[4])]
    B = np.column_stack(basis)
    G_b = B.T @ ETA15 @ B
    G_exp = np.zeros((15, 15))
    G_exp[:3, :3] = -np.eye(3)
    h4_met = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], float)
    for x in range(3):
        G_exp[3 + 4 * x:7 + 4 * x, 3 + 4 * x:7 + 4 * x] = h4_met
    check(np.allclose(G_b, G_exp, atol=1e-13),
          "adapted metric = diag(-1,-1,-1) (+) 3 x [U_2 (+) I_2]")

    C = np.einsum("mi,nj,mnp,kp->ijk", B, B, f_up, np.linalg.inv(B))
    # Verify exact Nappi-Witten brackets on each 4-block and zero elsewhere
    C_exp = np.zeros_like(C)
    for x in range(3):
        b = 3 + 4 * x  # J, K, ah, ga
        C_exp[b, b + 2, b + 3] = -1.0; C_exp[b + 2, b, b + 3] = +1.0   # [J, ah] = -ga
        C_exp[b, b + 3, b + 2] = +1.0; C_exp[b + 3, b, b + 2] = -1.0   # [J, ga] = +ah
        C_exp[b + 2, b + 3, b + 1] = -1.0; C_exp[b + 3, b + 2, b + 1] = +1.0  # [ah, ga] = -K
    check(np.allclose(C, C_exp, atol=1e-13),
          "g = R^3_central (+) h_4^(1) (+) h_4^(2) (+) h_4^(3) (three commuting Nappi-Witten algebras)")

    # Exact 15x15 O(6,9) Scherk-Schwarz twist U(y1, y2, y3) = exp(sum y_x N_x)
    y1, y2, y3 = sp.symbols("y1 y2 y3", real=True)
    ys = [y1, y2, y3]
    c0s, c1s = sp.symbols("c0 c1", positive=True)
    oms = sp.sqrt(2 * c0s * c1s)
    ETA_sp = sp.Matrix(ETA15.astype(int))
    N_list = []
    for x in range(3):
        xm, xp = (x - 1) % 3, (x + 1) % 3
        al = sp.zeros(15, 1); al[5 * xm + 0] = c0s; al[5 * xm + 2] = c1s
        ga = sp.zeros(15, 1); ga[5 * xp + 4] = 1
        N_list.append(al * (ETA_sp * ga).T - ga * (ETA_sp * al).T)
    for x in range(3):
        assert sp.simplify(N_list[x].T * ETA_sp + ETA_sp * N_list[x]) == sp.zeros(15)
        assert sp.simplify(N_list[x] ** 3 + 2 * c0s * c1s * N_list[x]) == sp.zeros(15)
        for y in range(3):
            if x != y:
                assert sp.simplify(N_list[x] * N_list[y]) == sp.zeros(15)
    U = sp.eye(15)
    for x in range(3):
        U += (sp.sin(oms * ys[x]) / oms) * N_list[x] + ((1 - sp.cos(oms * ys[x])) / (2 * c0s * c1s)) * (N_list[x] ** 2)
    Uinv = ETA_sp * U.T * ETA_sp

    subs_num = {c0s: c0, c1s: c1, y1: 0.41, y2: -0.73, y3: 1.19}
    Un = np.array(U.subs(subs_num).tolist(), dtype=float)
    Uinvn = np.array(Uinv.subs(subs_num).tolist(), dtype=float)
    dU = np.zeros((15, 15, 15))
    dUinv = np.zeros((15, 15, 15))
    for x in range(3):
        dU[5 * x + 3] = np.array(sp.diff(U, ys[x]).subs(subs_num).tolist(), dtype=float)
        dUinv[5 * x + 3] = np.array(sp.diff(Uinv, ys[x]).subs(subs_num).tolist(), dtype=float)
    Tabc = np.einsum("da,nb,pc,ndp->abc", ETA15, Uinvn, Uinvn, dU)
    F_dft = 0.5 * (Tabc + np.transpose(Tabc, (1, 2, 0)) + np.transpose(Tabc, (2, 0, 1))
                   - np.transpose(Tabc, (1, 0, 2)) - np.transpose(Tabc, (0, 2, 1)) - np.transpose(Tabc, (2, 1, 0)))
    xi = np.einsum("mma->a", dUinv)
    check(np.max(np.abs(Un @ ETA15 @ Un.T - ETA15)) < 1e-14
          and np.max(np.abs(F_dft - F)) < 1e-14
          and np.max(np.abs(xi)) < 1e-14,
          f"15x15 O(6,9) twist exact: |F_dft - F_lab| = {np.max(np.abs(F_dft - F)):.1e}, |xi| = {np.max(np.abs(xi)):.1e}")

    # Z2 x Z2 compatibility: g_i N_x g_i^{-1} = (+1 if i==x else -1) N_x
    g_mats = [np.diag(np.concatenate([[1.0 if p == i else -1.0] * 5 for p in range(3)])) for i in range(3)]
    N_nums = [np.array(N.subs({c0s: c0, c1s: c1}).tolist(), dtype=float) for N in N_list]
    ok_z2 = all(np.allclose(g_mats[i] @ N_nums[x] @ g_mats[i], N_nums[x] if i == x else -N_nums[x])
                for i in range(3) for x in range(3))
    check(ok_z2, "Z2 x Z2 compatibility: g_i M_x g_i^{-1} = M_x^{chi_x(g_i)} identically for every theta")

def part2():
    header("Part 2: Exact 10D Ricci calibration and base KK scale")
    y = sp.Symbol("y", real=True)
    Rb, R1, R2, w = sp.symbols("Rb R1 R2 w", positive=True)
    Rot = sp.Matrix([[sp.cos(w * y), sp.sin(w * y)], [-sp.sin(w * y), sp.cos(w * y)]])
    g2 = Rot.T * sp.diag(R1**2, R2**2) * Rot
    g3 = sp.Matrix([[Rb**2, 0, 0], [0, g2[0, 0], g2[0, 1]], [0, g2[1, 0], g2[1, 1]]])
    g3i = sp.simplify(g3.inv())
    coords = [y, sp.Symbol("x1"), sp.Symbol("x2")]
    Gam = [[[sp.simplify(sp.Rational(1, 2) * sum(g3i[i, l] * (sp.diff(g3[l, j], coords[k]) + sp.diff(g3[l, k], coords[j]) - sp.diff(g3[j, k], coords[l])) for l in range(3)))
             for k in range(3)] for j in range(3)] for i in range(3)]
    Ric = [[sp.simplify(sum(sp.diff(Gam[i][j][k], coords[i]) - sp.diff(Gam[i][i][k], coords[j])
                            + sum(Gam[i][i][l] * Gam[l][j][k] - Gam[i][j][l] * Gam[l][i][k] for l in range(3))
                            for i in range(3)))
            for k in range(3)] for j in range(3)]
    R_sc = sp.simplify(sum(g3i[j, k] * Ric[j][k] for j in range(3) for k in range(3)))
    R_exp = -w**2 * (R1**2 - R2**2)**2 / (2 * R1**2 * R2**2 * Rb**2)
    check(sp.simplify(R_sc - R_exp) == 0, f"exact 3D Ricci scalar R_3 = {R_sc}")

    # Compare ABMN11 DFT potential V_DFT / e^{2 Phi_4} against -(1/2) R_3
    wv, R1v, R2v, Rbv = 0.7, 1.3, 0.8, 1.9
    eta6 = np.block([[np.zeros((3, 3)), np.eye(3)], [np.eye(3), np.zeros((3, 3))]])
    H6 = np.diag([1 / Rbv**2, 1 / R1v**2, 1 / R2v**2, Rbv**2, R1v**2, R2v**2])
    H6i = np.diag([Rbv**2, R1v**2, R2v**2, 1 / Rbv**2, 1 / R1v**2, 1 / R2v**2])
    J2 = np.array([[0.0, 1.0], [-1.0, 0.0]])
    N6 = np.zeros((6, 6)); N6[1:3, 1:3] = wv * J2; N6[4:6, 4:6] = wv * J2
    dU6 = np.zeros((6, 6, 6)); dU6[3] = N6
    T6 = np.einsum("da,nb,pc,ndp->abc", eta6, np.eye(6), np.eye(6), dU6)
    F6 = 0.5 * (T6 + np.transpose(T6, (1, 2, 0)) + np.transpose(T6, (2, 0, 1))
                - np.transpose(T6, (1, 0, 2)) - np.transpose(T6, (0, 2, 1)) - np.transpose(T6, (2, 1, 0)))
    F6u = np.einsum("ce,eda->cda", eta6, F6)
    V_dft = (1 / 8) * np.einsum("cda,dcb,ab->", F6u, F6u, H6i) + (1 / 24) * np.einsum("eac,fbd,ab,cd,ef->", F6u, F6u, H6i, H6i, H6)
    R3n = float(R_sc.subs({Rb: Rbv, R1: R1v, R2: R2v, w: wv}))
    check(abs(V_dft - (-0.5 * R3n)) < 1e-14,
          f"ABMN11 V_DFT / e^(2Phi_4) = -(1/2) R_3 exact (ratio {V_dft / (-0.5 * R3n):.12f})")

    # Verify exact identity H^2(t) / M_KK_base^2(t) = (1/8) (theta/(2pi))^2 (t - t0)^2 / (t t0)
    # In lab normalization: V_lab = (1/64 s) (f_lab)^2 [...] = (1/16 s) ((1/2) f_lab)^2 [...]
    # With e^{2Phi_4} = 1/(2s), F^DFT = (1/2) f_lab => w_phys = sqrt(c0 c1 / 2) = theta / L,
    # M_KK_base^2 = e^{2Phi_4} (2pi / (L R_base))^2 = (1/(2s)) (2pi / L)^2 (u/t).
    # V_lab = 3 H^2 = 3 * u (c0 - c1 t u)^2 / (32 s t^2 u) = 3 * (2 w_phys^2) (t - t0)^2 / (32 s t^2 t0 / u)
    # => H^2 / M_KK_base^2 = [ (w_phys^2 u (t-t0)^2) / (16 s t^2 t0) ] / [ (2pi/L)^2 u / (2 s t) ]
    #                      = (1/8) (w_phys L / (2pi))^2 (t - t0)^2 / (t t0)!
    s_s, t_s, t0_s, u_s, L_s, th_s = sp.symbols("s t t0 u L theta", positive=True)
    w_p = th_s / L_s
    c1_s = sp.sqrt(2 * w_p**2 / (t0_s * u_s))
    c0_s = c1_s * t0_s * u_s
    H2_s = u_s * (c0_s - c1_s * t_s * u_s)**2 / (32 * s_s * t_s**2 * u_s)
    MKK2_s = (1 / (2 * s_s)) * (2 * sp.pi / L_s)**2 * (u_s / t_s)
    ratio_s = sp.simplify(H2_s / MKK2_s)
    expected_s = sp.Rational(1, 8) * (th_s / (2 * sp.pi))**2 * (t_s - t0_s)**2 / (t_s * t0_s)
    check(sp.simplify(ratio_s - expected_s) == 0,
          f"exact identity: H^2(t)/M_KK_base^2(t) = {ratio_s} (at fixed t/t0 and angle)")

def phi_euler(n):
    res, p, m = n, 2, n
    while p * p <= m:
        if m % p == 0:
            while m % p == 0:
                m //= p
            res -= res // p
        p += 1
    if m > 1:
        res -= res // m
    return res

def part3():
    header("Part 3: Z2xZ2 packing bound")
    # Exhaustive packing of 8D (n123), 4D (n12,n23,n31), 2D (n1,n2,n3) irreps of <M1,M2,M3> rtimes (Z2xZ2) into R^13
    best_min_e = 0
    for n123 in range(2):
        for n12 in range(4):
            for n23 in range(4):
                for n31 in range(4):
                    rem = 13 - 8 * n123 - 4 * (n12 + n23 + n31)
                    if rem < 0:
                        continue
                    for n1 in range(rem // 2 + 1):
                        for n2 in range((rem - 2 * n1) // 2 + 1):
                            n3 = (rem - 2 * n1 - 2 * n2) // 2
                            e1 = n123 + n12 + n31 + n1
                            e2 = n123 + n12 + n23 + n2
                            e3 = n123 + n23 + n31 + n3
                            best_min_e = max(best_min_e, min(e1, e2, e3))
    # For every prime power p^a, phi(p^a)^2/p^a >= 1 except at 2,
    # where it is 1/2. Hence N <= 2 phi(N)^2 by multiplicativity.
    bound = 2 * (1 + best_min_e)
    allowed = [n for n in range(1, 2*bound**2 + 1) if phi_euler(n) <= bound]
    check(best_min_e == 2 and allowed == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 18],
          f"max extra distinct angle slots in R^13 = {best_min_e} => phi(N) <= 6, N in {allowed}")


if __name__ == "__main__":
    part1()
    part2()
    part3()
