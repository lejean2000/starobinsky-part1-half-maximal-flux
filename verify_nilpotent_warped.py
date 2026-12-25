#!/usr/bin/env python3
"""Cyclic and single-open tensors, parent constraints and the chiral dictionary."""
from itertools import permutations
import numpy as np

eta5 = np.array([[0,0,1,0,0],[0,0,0,1,0],[1,0,0,0,0],[0,1,0,0,0],[0,0,0,0,1]], dtype=float)
eta15 = np.kron(eta5, np.eye(3))
R5 = np.array([[-1,0,1,0,0],[0,-1,0,1,0],[1,0,1,0,0],[0,1,0,1,0],[0,0,0,0,np.sqrt(2)]]) / np.sqrt(2)
R15 = np.kron(R5, np.eye(3))
PERMS6 = [(p, -1.0 if sum(1 for i in range(6) for j in range(i+1, 6) if p[i] > p[j]) % 2 else 1.0)
          for p in permutations(range(6))]


def V_parent_15(f, ph=0.0, ch=0.0, u1=None, ch1=None, u2=None, ch2=None, calA=None, Y=None):
    u1 = [1.0]*3 if u1 is None else u1
    ch1 = [0.0]*3 if ch1 is None else ch1
    u2 = [1.0]*3 if u2 is None else u2
    ch2 = [0.0]*3 if ch2 is None else ch2
    calA = [0.0]*3 if calA is None else calA
    Y = [0.0]*3 if Y is None else Y
    M_ab_inv = np.linalg.inv(np.exp(ph) * np.array([[ch**2 + np.exp(-2*ph), ch], [ch, 1.0]]))
    V15 = np.zeros((15, 15))
    for x in range(3):
        B2 = np.array([[0.0, ch1[x]], [-ch1[x], 0.0]])
        Av = np.array([[calA[x], Y[x]]])
        C2 = B2 + 0.5 * Av.T @ Av
        E2 = np.array([[1.0, ch2[x]], [0.0, u2[x]]]) / np.sqrt(u1[x] * u2[x])
        V5 = np.block([[E2.T, np.zeros((2, 2)), np.zeros((2, 1))],
                       [-C2.T @ E2.T, np.linalg.inv(E2), Av.T],
                       [-Av @ E2.T, np.zeros((1, 2)), np.ones((1, 1))]])
        for A in range(5):
            for B in range(5):
                V15[A*3 + x, B*3 + x] = V5[A, B]
    M15_inv = eta15 @ (V15 @ V15.T) @ eta15
    Vu = eta15 @ ((V15 @ R15)[:, :6])
    Fp = np.einsum("aMNP,Mi,Nj,Pk->aijk", f, Vu, Vu, Vu, optimize=True)
    t1a = np.einsum("amnp,bqrs,ab,mq,nr,ps->", f, f, M_ab_inv, M15_inv, M15_inv, M15_inv, optimize=True) / 3.0
    t1b = np.einsum("amnp,bqrs,ab,mq,nr,ps->", f, f, M_ab_inv, (2.0/3.0)*eta15 - M15_inv, eta15, eta15, optimize=True)
    e6 = sum(sgn * (Fp[0,p[0],p[1],p[2]]*Fp[1,p[3],p[4],p[5]] - Fp[1,p[0],p[1],p[2]]*Fp[0,p[3],p[4],p[5]])
             for p, sgn in PERMS6)
    # The six negative directions in R15 use the opposite orientation
    # to the volume form of Appendix A.
    return (t1a + t1b) / 64.0 + e6 / 144.0


def V_N1_aniso(Lt, ph=0.0, ch=0.0, u1=None, ch1=None, u2=None, ch2=None, calA=None, Y=None):
    u1 = [1.0]*3 if u1 is None else u1
    ch1 = [0.0]*3 if ch1 is None else ch1
    u2 = [1.0]*3 if u2 is None else u2
    ch2 = [0.0]*3 if ch2 is None else ch2
    calA = [0.0]*3 if calA is None else calA
    Y = [0.0]*3 if Y is None else Y
    Sv = ch + 1j * np.exp(-ph)
    Uv = [ch2[x] + 1j * u2[x] for x in range(3)]
    Av = [calA[x] + Uv[x] * Y[x] for x in range(3)]
    Tv = [ch1[x] + 0.5 * calA[x] * Y[x] + 0.5 * Uv[x] * Y[x]**2 + 1j * u1[x] for x in range(3)]
    Xv = [np.array([Tv[x]*Uv[x] - 0.5*Av[x]**2, -Tv[x], 1.0, Uv[x], -Av[x]], dtype=complex) for x in range(3)]
    Leff = -Lt[0] + Sv * Lt[1]
    W = np.einsum("abc,a,b,c->", Leff, Xv[0], Xv[1], Xv[2])
    dWS = np.einsum("abc,a,b,c->", Lt[1], Xv[0], Xv[1], Xv[2])
    dS = Sv - np.conj(Sv)
    eK = 1.0 / (2.0 * np.exp(-ph))
    F_sum = abs(dWS - W / dS)**2 * (-dS**2).real
    for x in range(3):
        def dW_p(dv):
            v = [Xv[0], Xv[1], Xv[2]]
            v[x] = dv
            return np.einsum("abc,a,b,c->", Leff, v[0], v[1], v[2])
        dWT = dW_p(np.array([Uv[x], -1.0, 0.0, 0.0, 0.0], dtype=complex))
        dWU = dW_p(np.array([Tv[x], 0.0, 0.0, 1.0, 0.0], dtype=complex))
        dWA = dW_p(np.array([-Av[x], 0.0, 0.0, 0.0, -1.0], dtype=complex))
        dT, dU, dA = Tv[x] - np.conj(Tv[x]), Uv[x] - np.conj(Uv[x]), Av[x] - np.conj(Av[x])
        Dx = (-dT * dU + 0.5 * dA**2).real
        eK /= Dx
        DWx = np.array([dWT + (dU / Dx) * W, dWU + (dT / Dx) * W, dWA + (-dA / Dx) * W])
        Gx_inv = np.array([[-dT**2, -0.5*dA**2, -dA*dT],
                           [-0.5*dA**2, -dU**2, -dA*dU],
                           [-dA*dT, -dA*dU, -dT*dU - 0.5*dA**2]])
        F_sum += np.einsum("i,ij,j->", DWx, Gx_inv, DWx.conj()).real
    return eK * (F_sum - 3.0 * abs(W)**2)


def build_f_from_Ltilde(Lt):
    f = np.zeros((2, 15, 15, 15))
    perms3 = [((0,1,2), 1.0), ((1,2,0), 1.0), ((2,0,1), 1.0),
              ((0,2,1), -1.0), ((2,1,0), -1.0), ((1,0,2), -1.0)]
    for al in range(2):
        for A in range(5):
            for B in range(5):
                for C in range(5):
                    val = Lt[al, A, B, C]
                    if val != 0.0:
                        idx = [A*3, B*3 + 1, C*3 + 2]
                        for p, sgn in perms3:
                            f[al, idx[p[0]], idx[p[1]], idx[p[2]]] = sgn * val
    return f


def parent_qcs(f):
    qc1 = (np.einsum("MNR,SPQ,RS->MNPQ", f[0], f[1], eta15, optimize=True)
           - np.einsum("MNR,SPQ,RS->MNPQ", f[1], f[0], eta15, optimize=True))
    qc2_max = 0.0
    for x, y in [(0, 0), (0, 1), (1, 1)]:
        T_m = 0.5 * (np.einsum("RMN,SPQ,RS->MNPQ", f[x], f[y], eta15, optimize=True)
                     + np.einsum("RMN,SPQ,RS->MNPQ", f[y], f[x], eta15, optimize=True))
        A_m = sum((-1.0 if sum(1 for i in range(4) for j in range(i+1, 4) if p[i] > p[j]) % 2 else 1.0)
                  * np.transpose(T_m, p) for p in permutations((0, 1, 2, 3))) / 24.0
        qc2_max = max(qc2_max, float(np.max(np.abs(A_m))))
    return float(np.max(np.abs(qc1))), qc2_max


def check_dictionary():
    print("\n" + "=" * 74)
    print("250-PARAM Z2xZ2 DICTIONARY & CHIRAL-Z3 QC1=QC2=0 FAMILY")
    print("=" * 74)
    # Cyclic chiral-Z3 family on {1, 3, 4, 5} (0-based {0, 2, 3, 4}):
    Lt_cyc = np.zeros((2, 5, 5, 5))
    c0_v, c1_v = 2.4, 0.8
    for i1, i0 in [((0, 3, 4), (2, 3, 4)), ((4, 0, 3), (4, 2, 3)), ((3, 4, 0), (3, 4, 2))]:
        Lt_cyc[0, i1[0], i1[1], i1[2]] = c1_v
        Lt_cyc[0, i0[0], i0[1], i0[2]] = c0_v
    f_cyc = build_f_from_Ltilde(Lt_cyc)
    m_qc1, m_qc2 = parent_qcs(f_cyc)
    assert m_qc1 == 0.0 and m_qc2 == 0.0

    # Also check single-open witness (1,3,5) + (3,3,5):
    Lt_single = np.zeros((2, 5, 5, 5))
    Lt_single[0, 0, 2, 4] = c1_v
    Lt_single[0, 2, 2, 4] = c0_v
    s_qc1, s_qc2 = parent_qcs(build_f_from_Ltilde(Lt_single))
    assert s_qc1 == 0.0 and s_qc2 == 0.0

    # Match 250-param N=1 potential against 15-index N=4 potential across 8 random 20-scalar points!
    rng = np.random.default_rng(314)
    max_err = 0.0
    for _ in range(8):
        ph, ch = rng.uniform(-0.3, 0.3, 2)
        u1, ch1 = rng.uniform(0.7, 2.2, 3), rng.uniform(-0.4, 0.4, 3)
        u2, ch2 = rng.uniform(0.7, 2.2, 3), rng.uniform(-0.4, 0.4, 3)
        calA, Y = rng.uniform(-0.4, 0.4, 3), rng.uniform(-0.4, 0.4, 3)
        vp = V_parent_15(f_cyc, ph, ch, u1, ch1, u2, ch2, calA, Y)
        vn1 = V_N1_aniso(Lt_cyc, ph, ch, u1, ch1, u2, ch2, calA, Y)
        max_err = max(max_err, abs(vp - vn1))
    assert max_err < 1e-14
    print(f"  Chiral-Z3 & single-open witnesses: 15-index QC1 = QC2 = 0; max|V_N4 - V_N1| = {max_err:.2e} [OK]")

    # Test the relative sign of the constant and linear terms away from the zero.
    s, t1, t2, u1, u2 = 1.3, 2.7, 0.9, 1.4, 1.7
    predicted = (c0_v - c1_v*t1*u1)**2 / (32*s*t1*t2*u1*u2)
    for t3 in (1.0, 3.2):
        actual = V_N1_aniso(Lt_single, ph=-np.log(s), u1=[t1,t2,t3], u2=[u1,u2,1.0])
        assert abs(actual - predicted) < 1e-14
    print("Single-open potential and t3 independence checked.")


if __name__ == "__main__":
    check_dictionary()
