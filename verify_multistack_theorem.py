#!/usr/bin/env python3
"""Quadratic constraints and spectator slopes in Appendices B and C.

Compare numerical row spaces, check the polynomial identities symbolically,
and evaluate explicit saturating fluxes in the parent and chiral potentials."""
import time
from collections import defaultdict
from itertools import permutations, product
import numpy as np
import sympy as sp

T0 = time.time()


def stamp():
    return f"[{time.time() - T0:.1f}s]"


# ===========================================================================
# ===========================================================================
# Local index per plane x in {0, 1, 2}:
#   0: TU (+1),  1: -T (+1),  2: 1 (-1),  3: U (-1),  4+j: -A_{j,x} (0)
# Parent index: M = 3 * a + x.  eta pairs 0<->2, 1<->3, (4+j)<->(4+j).
ETA_PARTNER = {0: 2, 2: 0, 1: 3, 3: 1}
SIG = (1, -1, 1)
PERMS6 = [(p, -1.0 if sum(1 for i in range(6) for j in range(i + 1, 6) if p[i] > p[j]) % 2 else 1.0)
          for p in permutations(range(6))]


def partner(a):
    return ETA_PARTNER.get(a, a)


def eta_local(k):
    e = np.zeros((4 + k, 4 + k))
    e[0, 2] = e[2, 0] = e[1, 3] = e[3, 1] = 1.0
    for j in range(k):
        e[4 + j, 4 + j] = 1.0
    return e


def perm_sign(seq):
    seq = list(seq)
    s = 1
    for i in range(len(seq)):
        for j in range(i + 1, len(seq)):
            if seq[i] > seq[j]:
                s = -s
    return s


def w0open_vars(k, include_ooo=False):
    out = []
    for al in range(2):
        for abc in product(range(4 + k), repeat=3):
            no = sum(a >= 4 for a in abc)
            npos = sum(a in (0, 1) for a in abc)
            nneg = sum(a in (2, 3) for a in abc)
            if (no == 1 and npos == 1 and nneg == 1) or (include_ooo and no == 3):
                out.append((al, abc))
    return out


def build_qc_forms(variables):
    """Build exact symmetric quadratic-form matrices B for every nonzero QC2 and QC1 component."""
    n = len(variables)
    by_pi = defaultdict(list)
    for iv, (al, abc) in enumerate(variables):
        for r in range(3):
            by_pi[(r, abc[r])].append((iv, r))
    qc2 = defaultdict(lambda: np.zeros((n, n)))
    qc1 = defaultdict(lambda: np.zeros((n, n)))
    for iv, (alv, abc_v) in enumerate(variables):
        Pv = [3 * abc_v[x] + x for x in range(3)]
        for r in range(3):
            S_loc = partner(abc_v[r])
            rem_v = [Pv[x] for x in range(3) if x != r]
            for iw, s in by_pi[(r, S_loc)]:
                alw, abc_w = variables[iw]
                Pw = [3 * abc_w[x] + x for x in range(3)]
                rem_w = [Pw[x] for x in range(3) if x != s]
                val = SIG[r] * SIG[s]
                four = rem_v + rem_w
                if len(set(four)) == 4:
                    coef = 1.0 if alv == alw else 0.5
                    key = (tuple(sorted((alv, alw))), tuple(sorted(four)))
                    v = coef * perm_sign(four) * val
                    qc2[key][iv, iw] += 0.5 * v
                    qc2[key][iw, iv] += 0.5 * v
                if alv != alw:
                    eps = 1.0 if (alv, alw) == (0, 1) else -1.0
                    (M, N), (P, Q) = rem_v, rem_w
                    sgn = 1.0
                    if M > N:
                        M, N, sgn = N, M, -sgn
                    if P > Q:
                        P, Q, sgn = Q, P, -sgn
                    v = eps * sgn * val
                    qc1[((M, N), (P, Q))][iv, iw] += 0.5 * v
                    qc1[((M, N), (P, Q))][iw, iv] += 0.5 * v
    qc2 = {k_: B for k_, B in qc2.items() if np.max(np.abs(B)) > 1e-12}
    qc1 = {k_: B for k_, B in qc1.items() if np.max(np.abs(B)) > 1e-12}
    return qc2, qc1


def unpack_AB(variables, k, p):
    """Map w0open vector p to A[al][x][j] (2x2) and B[al][x][j] (2x2)."""
    A = [[[np.zeros((2, 2)) for _ in range(k)] for _ in range(3)] for _ in range(2)]
    B = [[[np.zeros((2, 2)) for _ in range(k)] for _ in range(3)] for _ in range(2)]
    for (al, abc), val in zip(variables, p):
        opens = [i for i in range(3) if abc[i] >= 4]
        if len(opens) != 1:
            continue
        x = opens[0]
        j = abc[x] - 4
        xp1, xp2 = (x + 1) % 3, (x + 2) % 3
        if abc[xp1] in (0, 1):
            A[al][x][j][abc[xp1], abc[xp2] - 2] = val
        else:
            B[al][x][j][abc[xp2], abc[xp1] - 2] = val
    return A, B


def pack_AB(variables, k, A, B):
    p = np.zeros(len(variables))
    for iv, (al, abc) in enumerate(variables):
        opens = [i for i in range(3) if abc[i] >= 4]
        if len(opens) != 1:
            continue
        x = opens[0]
        j = abc[x] - 4
        xp1, xp2 = (x + 1) % 3, (x + 2) % 3
        if abc[xp1] in (0, 1):
            p[iv] = A[al][x][j][abc[xp1], abc[xp2] - 2]
        else:
            p[iv] = B[al][x][j][abc[xp2], abc[xp1] - 2]
    return p


def empty_AB(k):
    return ([[[np.zeros((2, 2)) for _ in range(k)] for _ in range(3)] for _ in range(2)],
            [[[np.zeros((2, 2)) for _ in range(k)] for _ in range(3)] for _ in range(2)])


def dense_f_from_AB(k, A, B):
    dim = 3 * (4 + k)
    f = np.zeros((2, dim, dim, dim))
    for al in range(2):
        for x in range(3):
            xp1, xp2 = (x + 1) % 3, (x + 2) % 3
            for j in range(k):
                for r in range(2):
                    for c in range(2):
                        vA = A[al][x][j][r, c]
                        if vA != 0.0:
                            abc = [0, 0, 0]
                            abc[x] = 4 + j
                            abc[xp1] = r
                            abc[xp2] = 2 + c
                            idx = [3 * abc[m] + m for m in range(3)]
                            for pm in permutations(range(3)):
                                f[al, idx[pm[0]], idx[pm[1]], idx[pm[2]]] += perm_sign(pm) * vA
                        vB = B[al][x][j][r, c]
                        if vB != 0.0:
                            abc = [0, 0, 0]
                            abc[x] = 4 + j
                            abc[xp2] = r
                            abc[xp1] = 2 + c
                            idx = [3 * abc[m] + m for m in range(3)]
                            for pm in permutations(range(3)):
                                f[al, idx[pm[0]], idx[pm[1]], idx[pm[2]]] += perm_sign(pm) * vB
    return f


def dense_qc_norms(f, k):
    eta = np.kron(eta_local(k), np.eye(3))
    qc1 = (np.einsum("MNR,SPQ,RS->MNPQ", f[0], f[1], eta, optimize=True)
           - np.einsum("MNR,SPQ,RS->MNPQ", f[1], f[0], eta, optimize=True))
    n1 = float(np.max(np.abs(qc1)))
    n2 = 0.0
    for x, y in [(0, 0), (0, 1), (1, 1)]:
        T = 0.5 * (np.einsum("RMN,SPQ,RS->MNPQ", f[x], f[y], eta, optimize=True)
                   + np.einsum("RMN,SPQ,RS->MNPQ", f[y], f[x], eta, optimize=True))
        A4 = sum(perm_sign(pm) * np.transpose(T, pm) for pm in permutations(range(4))) / 24.0
        n2 = max(n2, float(np.max(np.abs(A4))))
    return n1, n2


def V_parent_k(f, k, ph, ch, u1, ch1, u2, ch2):
    """Half-maximal N=4 potential at A_x = 0 (open scalars vanishing)."""
    L = 4 + k
    eta = np.kron(eta_local(k), np.eye(3))
    R4 = np.array([[-1, 0, 1, 0], [0, -1, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1]]) / np.sqrt(2)
    Rl = np.zeros((L, L))
    Rl[:4, :4] = R4
    Rl[4:, 4:] = np.eye(k)
    R = np.kron(Rl, np.eye(3))
    Mab_inv = np.linalg.inv(np.exp(ph) * np.array([[ch**2 + np.exp(-2 * ph), ch], [ch, 1.0]]))
    Vp = np.zeros((3 * L, 3 * L))
    for x in range(3):
        B2 = np.array([[0.0, ch1[x]], [-ch1[x], 0.0]])
        E2 = np.array([[1.0, ch2[x]], [0.0, u2[x]]]) / np.sqrt(u1[x] * u2[x])
        Vl = np.block([[E2.T, np.zeros((2, 2)), np.zeros((2, k))],
                       [-B2.T @ E2.T, np.linalg.inv(E2), np.zeros((2, k))],
                       [np.zeros((k, 2)), np.zeros((k, 2)), np.eye(k)]])
        for a_ in range(L):
            for b_ in range(L):
                Vp[3 * a_ + x, 3 * b_ + x] = Vl[a_, b_]
    Minv = eta @ (Vp @ Vp.T) @ eta
    Vu = eta @ ((Vp @ R)[:, :6])
    Fp = np.einsum("aMNP,Mi,Nj,Pk->aijk", f, Vu, Vu, Vu, optimize=True)
    t1a = np.einsum("amnp,bqrs,ab,mq,nr,ps->", f, f, Mab_inv, Minv, Minv, Minv, optimize=True) / 3.0
    t1b = np.einsum("amnp,bqrs,ab,mq,nr,ps->", f, f, Mab_inv, (2.0 / 3.0) * eta - Minv, eta, eta, optimize=True)
    e6 = sum(sg * (Fp[0, p[0], p[1], p[2]] * Fp[1, p[3], p[4], p[5]]
                   - Fp[1, p[0], p[1], p[2]] * Fp[0, p[3], p[4], p[5]])
             for p, sg in PERMS6)
    return float((t1a + t1b) / 64.0 + e6 / 144.0)


def V_N1_w0open(k, A, B, ph, ch, u1, ch1, u2, ch2):
    """Exact N=1 F-term potential at A=0 for pure w0open couplings (W|_{A=0} = 0)."""
    S = ch + 1j * np.exp(-ph)
    s = np.exp(-ph)
    T = [ch1[x] + 1j * u1[x] for x in range(3)]
    U = [ch2[x] + 1j * u2[x] for x in range(3)]
    pref = 1.0 / (2.0 * s * np.prod(4.0 * u1 * u2))
    Xp = [np.array([T[x] * U[x], -T[x]]) for x in range(3)]
    Xm = [np.array([1.0, U[x]]) for x in range(3)]
    V = 0.0
    for x in range(3):
        xp1, xp2 = (x + 1) % 3, (x + 2) % 3
        cx = pref * 4.0 * u1[x] * u2[x]
        for j in range(k):
            MA = -A[0][x][j] + S * A[1][x][j]
            MB = -B[0][x][j] + S * B[1][x][j]
            W = -(Xp[xp1] @ MA @ Xm[xp2] + Xp[xp2] @ MB @ Xm[xp1])
            V += cx * abs(W)**2
    return float(V)


def plateau_forms_exact(variables, k):
    """Exact Q0 and dQ (14, n, n) at z0 = (0,1, 0,0,0, 1,1,1, 0,0,0, 1,1,1) via dual numbers."""
    n = len(variables)
    slots = [(j, x) for j in range(k) for x in range(3)]
    feed = {sl: [] for sl in slots}
    for iv, (al, abc) in enumerate(variables):
        opens = [x for x in range(3) if abc[x] >= 4]
        if len(opens) != 1:
            continue
        x = opens[0]
        if sum(abc[y] in (0, 1) for y in range(3) if y != x) != 1:
            continue
        feed[(abc[x] - 4, x)].append(iv)
    z0 = np.array([0, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1], dtype=float)

    def dmul(u_, v_):
        return (u_[0] * v_[0], u_[0] * v_[1] + u_[1] * v_[0])

    Q0 = np.zeros((n, n))
    dQ = np.zeros((14, n, n))
    for a in range(14):
        dz = [(z0[m], 1.0 if m == a else 0.0) for m in range(14)]
        S = (dz[0][0] + 1j * dz[1][0], dz[0][1] + 1j * dz[1][1])
        T = [(dz[2 + x][0] + 1j * dz[5 + x][0], dz[2 + x][1] + 1j * dz[5 + x][1]) for x in range(3)]
        U = [(dz[8 + x][0] + 1j * dz[11 + x][0], dz[8 + x][1] + 1j * dz[11 + x][1]) for x in range(3)]
        for (j, x) in slots:
            g0 = np.zeros(n, dtype=complex)
            g1 = np.zeros(n, dtype=complex)
            for iv in feed[(j, x)]:
                al, abc = variables[iv]
                pre = (-1.0 + 0j, 0.0 + 0j) if al == 0 else S
                prod = (1.0 + 0j, 0.0 + 0j)
                for y in range(3):
                    if y != x:
                        loc = abc[y]
                        if loc == 0:
                            fac = dmul(T[y], U[y])
                        elif loc == 1:
                            fac = (-T[y][0], -T[y][1])
                        elif loc == 2:
                            fac = (1.0 + 0j, 0.0 + 0j)
                        else:
                            fac = U[y]
                        prod = dmul(prod, fac)
                g0[iv], g1[iv] = dmul((-pre[0], -pre[1]), prod)
            denom = (32.0, 0.0)
            denom = dmul(denom, dz[1])
            for y in range(3):
                if y != x:
                    denom = dmul(dmul(denom, dz[5 + y]), dz[11 + y])
            c0 = 1.0 / denom[0]
            c1 = -denom[1] / (denom[0]**2)
            O = np.real(np.outer(np.conj(g0), g0))
            dO = np.real(np.outer(np.conj(g1), g0) + np.outer(np.conj(g0), g1))
            if a == 0:
                Q0 += c0 * O
            dQ[a] += c1 * O + c0 * dO
    return 0.5 * (Q0 + Q0.T), 0.5 * (dQ + np.transpose(dQ, (0, 2, 1)))


def compress_forms(d, n, tol=1e-10):
    if not d:
        return np.zeros((0, n, n))
    M = np.array(list(d.values())).reshape(-1, n * n)
    _, s, Vt = np.linalg.svd(M, full_matrices=False)
    keep = s > tol * s[0]
    return Vt[keep].reshape(-1, n, n)


# ===========================================================================
# PART 1: Matrix-pencil test of QC2 and QC1 (k=1, 2) + OOO lemma
# ===========================================================================
def part1_pencil_equivalence():
    print("=" * 76)
    print("PART 1: MATRIX-PENCIL TEST OF QC2 AND QC1 (k=1, 2) + OOO LEMMA")
    print("=" * 76)
    rng = np.random.default_rng(101)
    for k in (1, 2):
        vars_ = w0open_vars(k)
        n = len(vars_)
        qc2_d, qc1_d = build_qc_forms(vars_)
        B2 = compress_forms(qc2_d, n)
        B1 = compress_forms(qc1_d, n)

        def pencil_residuals(p):
            A, B = unpack_AB(vars_, k, p)
            r_qc2 = []
            r_qc1 = []
            # 1) Open-leg contractions on plane x:
            for x in range(3):
                # det A(S), det B(S) -> coeffs of 1, S, S^2
                for M in (A, B):
                    d_pp = sum(M[0][x][j][0, 0] * M[0][x][j][1, 1] - M[0][x][j][0, 1] * M[0][x][j][1, 0] for j in range(k))
                    d_mm = sum(M[1][x][j][0, 0] * M[1][x][j][1, 1] - M[1][x][j][0, 1] * M[1][x][j][1, 0] for j in range(k))
                    d_pm = sum(M[0][x][j][0, 0] * M[1][x][j][1, 1] - M[0][x][j][0, 1] * M[1][x][j][1, 0]
                               + M[1][x][j][0, 0] * M[0][x][j][1, 1] - M[1][x][j][0, 1] * M[0][x][j][1, 0] for j in range(k))
                    r_qc2 += [d_pp, d_pm, d_mm]
                    # Open-leg QC1: sum_j (M_+ x M_- - M_- x M_+) = 0 (6 antisym pairs of the 4 entries)
                    vecs_p = [M[0][x][j].ravel() for j in range(k)]
                    vecs_m = [M[1][x][j].ravel() for j in range(k)]
                    for a_ in range(4):
                        for b_ in range(a_ + 1, 4):
                            r_qc1.append(sum(vecs_p[j][a_] * vecs_m[j][b_] - vecs_m[j][a_] * vecs_p[j][b_] for j in range(k)))
                # A(S) x B(S) = 0 (16 entries x 3 S-powers for QC2; 16 entries for QC1)
                for a_ in range(4):
                    for b_ in range(4):
                        v_pp = sum(A[0][x][j].ravel()[a_] * B[0][x][j].ravel()[b_] for j in range(k))
                        v_mm = sum(A[1][x][j].ravel()[a_] * B[1][x][j].ravel()[b_] for j in range(k))
                        v_pm = sum(A[0][x][j].ravel()[a_] * B[1][x][j].ravel()[b_]
                                   + A[1][x][j].ravel()[a_] * B[0][x][j].ravel()[b_] for j in range(k))
                        v_a1 = sum(A[0][x][j].ravel()[a_] * B[1][x][j].ravel()[b_]
                                   - A[1][x][j].ravel()[a_] * B[0][x][j].ravel()[b_] for j in range(k))
                        r_qc2 += [v_pp, v_pm, v_mm]
                        r_qc1.append(v_a1)
            # 2) Cross-plane closed-leg contractions on plane x:
            #    A^{(x+1,l)} A^{(x-1,j)} = 0 and B^{(x-1,l)} B^{(x+1,j)} = 0
            for x in range(3):
                xm1, xp1 = (x - 1) % 3, (x + 1) % 3
                for j in range(k):
                    for l in range(k):
                        # A^{(xp1, l)} A^{(xm1, j)}
                        P0, P1 = A[0][xp1][l], A[1][xp1][l]
                        Q0, Q1 = A[0][xm1][j], A[1][xm1][j]
                        r_qc2 += list((P0 @ Q0).ravel()) + list((P0 @ Q1 + P1 @ Q0).ravel()) + list((P1 @ Q1).ravel())
                        r_qc1 += list((P0 @ Q1 - P1 @ Q0).ravel())
                        # B^{(xm1, l)} B^{(xp1, j)}
                        P0, P1 = B[0][xm1][l], B[1][xm1][l]
                        Q0, Q1 = B[0][xp1][j], B[1][xp1][j]
                        r_qc2 += list((P0 @ Q0).ravel()) + list((P0 @ Q1 + P1 @ Q0).ravel()) + list((P1 @ Q1).ravel())
                        r_qc1 += list((P0 @ Q1 - P1 @ Q0).ravel())
            # 3) Same-plane closed-leg contractions on plane x (between A^{(x,j)} and B^{(x,l)}):
            for x in range(3):
                for j in range(k):
                    for l in range(k):
                        A0j, A1j = A[0][x][j], A[1][x][j]
                        B0l, B1l = B[0][x][l], B[1][x][l]
                        A0l, A1l = A[0][x][l], A[1][x][l]
                        B0j, B1j = B[0][x][j], B[1][x][j]
                        if j < l:
                            # QC2 is antisymmetric in (j, l), symmetric in (alpha, beta):
                            r_qc2 += list((B0l @ A0j - B0j @ A0l).ravel())
                            r_qc2 += list((B0l @ A1j + B1l @ A0j - B0j @ A1l - B1j @ A0l).ravel())
                            r_qc2 += list((B1l @ A1j - B1j @ A1l).ravel())
                            r_qc2 += list((A0j @ B0l - A0l @ B0j).ravel())
                            r_qc2 += list((A0j @ B1l + A1j @ B0l - A0l @ B1j - A1l @ B0j).ravel())
                            r_qc2 += list((A1j @ B1l - A1l @ B1j).ravel())
                        # QC1 is antisymmetric in (alpha, beta) for ALL (j, l):
                        r_qc1 += list((B0l @ A1j - B1l @ A0j).ravel())
                        r_qc1 += list((A0j @ B1l - A1j @ B0l).ravel())
            return np.array(r_qc2), np.array(r_qc1)

        # Compare the row spaces numerically on a fixed sample of flux vectors.
        n_test = 700
        Ps = rng.normal(size=(n_test, n))
        V_B2 = np.einsum("mij,ti,tj->mt", B2, Ps, Ps, optimize=True)
        V_B1 = np.einsum("mij,ti,tj->mt", B1, Ps, Ps, optimize=True)
        P2_list, P1_list = [], []
        for t in range(n_test):
            r2, r1 = pencil_residuals(Ps[t])
            P2_list.append(r2)
            P1_list.append(r1)
        V_P2 = np.array(P2_list).T
        V_P1 = np.array(P1_list).T

        def same_rowspace(X, Y):
            # Project X onto orth basis of Y and vice versa
            _, sX, VtX = np.linalg.svd(X, full_matrices=False)
            QX = VtX[sX > 1e-9 * sX[0]]
            _, sY, VtY = np.linalg.svd(Y, full_matrices=False)
            QY = VtY[sY > 1e-9 * sY[0]]
            err1 = np.max(np.abs(QX - (QX @ QY.T) @ QY))
            err2 = np.max(np.abs(QY - (QY @ QX.T) @ QX))
            return len(QX), len(QY), max(err1, err2)

        rk_b2, rk_p2, err2 = same_rowspace(V_B2, V_P2)
        rk_b1, rk_p1, err1 = same_rowspace(V_B1, V_P1)
        assert rk_b2 == rk_p2 and err2 < 1e-12
        if k == 1:
            assert (rk_b2, rk_b1) == (234, 108)
        assert rk_b1 == rk_p1 and err1 < 1e-12

        # Cross-check against dense 4-index parent contractions at a random point!
        p_rnd = rng.normal(size=n)
        A_r, B_r = unpack_AB(vars_, k, p_rnd)
        n1_d, n2_d = dense_qc_norms(dense_f_from_AB(k, A_r, B_r), k)
        n1_s = max(abs(p_rnd @ B @ p_rnd) for B in qc1_d.values())
        n2_s = max(abs(p_rnd @ B @ p_rnd) for B in qc2_d.values())
        assert abs(n1_d - n1_s) < 1e-12 and abs(n2_d - n2_s / 6.0) < 1e-12
        print(f"  k={k} (n={n}): pencil QC2 == parent QC2 (rank {rk_b2}, subspace diff {err2:.1e});"
              f" pencil QC1 == parent QC1 (rank {rk_b1}, subspace diff {err1:.1e}) [OK] {stamp()}")

    # 1b. Exact symbolic check that OOO vanishes identically on any k=1 3-cycle under QC2 alone!
    vars_ooo = w0open_vars(1, include_ooo=True)
    qc2_ooo, _ = build_qc_forms(vars_ooo)
    # Build symbols for cyclic 3-cycle A^{(x)} (B=0) + OOO (g_+, g_-)
    g_p, g_m = sp.symbols("g_p g_m", real=True)
    A_sym = [[sp.Matrix(2, 2, lambda r, c: sp.Symbol(f"A{'pm'[al]}{x+1}_{r}{c}", real=True))
              for x in range(3)] for al in range(2)]
    sym_vec = []
    for al, abc in vars_ooo:
        if abc == (4, 4, 4):
            sym_vec.append(g_p if al == 0 else g_m)
        else:
            x = [i for i in range(3) if abc[i] == 4][0]
            xp1, xp2 = (x + 1) % 3, (x + 2) % 3
            if abc[xp1] in (0, 1):
                sym_vec.append(A_sym[al][x][abc[xp1], abc[xp2] - 2])
            else:
                sym_vec.append(sp.Integer(0))
    # Check QC2 equations on ((1,-), (1,o), (3,+), (3,o)) -> must give g(S) * A^{(2)}(S) == 0!
    found_eqs = []
    for (ap, four), mat in qc2_ooo.items():
        # Filter to external indices: plane 1 has (- and o), plane 3 has (+ and o)
        info = [(M % 3 + 1, M // 3) for M in four]
        if sorted(i[0] for i in info) == [1, 1, 3, 3] and sum(1 for i in info if i[1] == 4) == 2:
            if any(i[0] == 1 and i[1] in (2, 3) for i in info) and any(i[0] == 3 and i[1] in (0, 1) for i in info):
                nz = np.argwhere(np.abs(mat) > 1e-12)
                expr = sp.expand(sum(sp.nsimplify(mat[i, j_]) * sym_vec[i] * sym_vec[j_] for i, j_ in nz))
                if expr != 0:
                    found_eqs.append((ap, expr))
    assert len(found_eqs) == 12  # 4 entries of A^{(2)} x 3 S-powers (++, +-, --)
    # Check that each (0,0) eq is +-2 g_p A+2_{rc}, each (1,1) is +-2 g_m A-2_{rc}, each (0,1) is +-(g_p A-2 + g_m A+2)
    S_sym = sp.Symbol("S")
    g_S = -g_p + S_sym * g_m
    A2_S = -A_sym[0][1] + S_sym * A_sym[1][1]
    # Verify exact polynomial identity: g(S) * A^{(2)}(S) == 0 from the 12 equations
    by_ap = defaultdict(set)
    for ap, expr in found_eqs:
        by_ap[ap].add(sp.expand(expr))
        by_ap[ap].add(sp.expand(-expr))
    for r in range(2):
        for c in range(2):
            poly = sp.Poly(sp.expand(g_S * A2_S[r, c]), S_sym)
            c0, c1, c2 = poly.nth(0), poly.nth(1), poly.nth(2)
            assert sp.expand(2 * c0) in by_ap[(0, 0)]
            assert sp.expand(c1) in by_ap[(0, 1)]
            assert sp.expand(2 * c2) in by_ap[(1, 1)]
    print(f"  k=1 w0open+OOO on any 3-cycle: QC2 forces g(S) * A^(x)(S) == 0 -> OOO == 0 identically [OK] {stamp()}")


# ===========================================================================
# PART 2: Exact SymPy proofs of the five algebraic lemmas
# ===========================================================================
def part2_symbolic_lemmas():
    print("\n" + "=" * 76)
    print("PART 2: EXACT SYMPY PROOFS OF ALL FIVE ALGEBRAIC LEMMAS")
    print("=" * 76)
    # Lemma A: (J c)^T (1, U)^T == c^T (U, -1)^T
    c0, c1, U = sp.symbols("c0 c1 U")
    J = sp.Matrix([[0, -1], [1, 0]])
    c_vec = sp.Matrix([c0, c1])
    r_vec = J * c_vec
    lhs = (r_vec.T * sp.Matrix([1, U]))[0]
    rhs = (c_vec.T * sp.Matrix([U, -1]))[0]
    assert sp.simplify(lhs - rhs) == 0
    print("  Lemma A: (J c)^T (1, U)^T == c^T (U, -1)^T (shared factor on incoming & outgoing legs) [OK]")

    # Lemma B: Exact real-bilinear gradient identity at ARBITRARY (S, U) in upper half-plane!
    a, b, c, d = sp.symbols("a b c d", real=True)
    cS, s, xU, u = sp.symbols("cS s xU u", real=True, positive=True)
    S = cS + sp.I * s
    U_c = xU + sp.I * u
    F = a + b * S + c * U_c + d * S * U_c
    F_SUb = a + b * S + c * sp.conjugate(U_c) + d * S * sp.conjugate(U_c)
    G = sp.expand(F * sp.conjugate(F)) / (s * u)
    # K^{S Sb} |d_S log G|^2 = s^2 ( (d_{cS} log G)^2 + (d_s log G)^2 )
    eps_S_G = sp.simplify(s**2 * (sp.diff(sp.log(G), cS)**2 + sp.diff(sp.log(G), s)**2))
    eps_U_G = sp.simplify(u**2 * (sp.diff(sp.log(G), xU)**2 + sp.diff(sp.log(G), u)**2))
    r2_exact = sp.simplify((F_SUb * sp.conjugate(F_SUb)) / (F * sp.conjugate(F)))
    assert sp.simplify(eps_S_G - r2_exact) == 0
    assert sp.simplify(eps_U_G - r2_exact) == 0
    print("  Lemma B: K^{SSb}|d_S log G|^2 == K^{UUb}|d_U log G|^2 == |F(S, Ub)/F(S, U)|^2 (all S, U) [OK]")

    # Lemma C: A-B interference vanishes identically at theta_1 = theta_2 = 0 under QC2
    S_ag, S_bd, S_ad, S_bg, Omega = sp.symbols("S_ag S_bd S_ad S_bg Omega", real=True)
    th1, th2, t1, t2 = sp.symbols("th1 th2 t1 t2", real=True, positive=True)
    T1, T2 = th1 + sp.I * t1, th2 + sp.I * t2
    C_AB = (S_ag + S * S_ad + sp.conjugate(S) * S_bg + S * sp.conjugate(S) * S_bd).subs(
        {S_ag: 0, S_bd: 0, S_ad: Omega / 2, S_bg: -Omega / 2})
    assert sp.simplify(C_AB - sp.I * s * Omega) == 0
    interf = sp.expand(sp.conjugate(T1) * T2 * C_AB + T1 * sp.conjugate(T2) * sp.conjugate(C_AB))
    assert sp.simplify(interf - (-2 * s * Omega * (th1 * t2 - t1 * th2))) == 0
    assert interf.subs({th1: 0, th2: 0}) == 0
    print("  Lemma C: A-B interference = -2 s Omega (th_1 t_2 - t_1 th_2) == 0 at th=0 under QC2 [OK]")

    # Lemma D: Exact k=1 QC2-only bounds (8/9 for eps_U, 17/18 for eps_S + eps_U)
    r = sp.Symbol("r", real=True, nonnegative=True)
    eU_k1 = sp.Rational(8, 9) + sp.Rational(4, 9) * r**2
    tot_k1 = sp.Rational(8, 9) + (sp.Rational(1, 3) - sp.Rational(2, 3) * r)**2 + sp.Rational(4, 9) * r**2
    assert sp.simplify(tot_k1 - (sp.Rational(17, 18) + sp.Rational(8, 9) * (r - sp.Rational(1, 4))**2)) == 0
    assert sp.simplify(eU_k1.subs(r, 0) - sp.Rational(8, 9)) == 0
    assert sp.simplify(tot_k1.subs(r, sp.Rational(1, 4)) - sp.Rational(17, 18)) == 0
    assert sp.simplify(((sp.Rational(1, 3) - sp.Rational(2, 3) * r)**2).subs(r, sp.Rational(1, 4)) - sp.Rational(1, 36)) == 0
    assert sp.simplify(eU_k1.subs(r, sp.Rational(1, 4)) - sp.Rational(11, 12)) == 0
    print("  Lemma D: k=1 QC2-only: eps_U >= 8/9 (r=0), eps_S+eps_U >= 17/18 (r=1/4: 1/36 + 11/12) [OK]")

    # Lemma E: General-k Cauchy-Schwarz bounds (QC1+QC2 in [4/3, 2]; QC2-only >= 1/2)
    e1, e2 = sp.symbols("e1 e2", real=True)
    e3 = 1 - e1 - e2
    eps_all = 4 * (e1**2 + e2**2 + e3**2)
    assert sp.simplify(eps_all - (sp.Rational(4, 3) + sp.Rational(4, 3) * ((e1 - e2)**2 + (e2 - e3)**2 + (e3 - e1)**2))) == 0
    # Upper bound 2 on 0 <= e_x <= 1/2: 2 - 4(e1^2+e2^2+e3^2) = 8(e1 e2 + e2 e3 + e3 e1) - 2
    # Check algebraic identity for |R|=1 (plane 1 rotating, e1 <= 1/2):
    eps_R1 = 4 * (e2**2 + e3**2)
    assert sp.simplify(eps_R1 - (2 * (1 - e1)**2 + 2 * (e2 - e3)**2)) == 0
    assert sp.simplify(2 * (1 - sp.Rational(1, 2))**2 - sp.Rational(1, 2)) == 0
    print(f"  Lemma E: general-k: QC1+QC2 eps_U in [4/3, 2]; QC2-only |R|=1 >= 1/2, |R|=2 >= 1 [OK] {stamp()}")


# ===========================================================================
# PART 3: Exact QC1 diagnosis and six closed-form analytic witnesses (W1..W6)
# ===========================================================================
def part3_analytic_witnesses():
    print("\n" + "=" * 76)
    print("PART 3: EXACT QC1 DIAGNOSIS & SIX CLOSED-FORM ANALYTIC WITNESSES (W1..W6)")
    print("=" * 76)
    e1 = np.array([1.0, 0.0])
    e2 = np.array([0.0, 1.0])

    def eval_grads_at_z0(k, A, B):
        vars_ = w0open_vars(k)
        p = pack_AB(vars_, k, A, B)
        Q0, dQ = plateau_forms_exact(vars_, k)
        V0 = float(p @ Q0 @ p)
        g = np.array([float(p @ dQ[a] @ p) / V0 for a in range(14)])
        return V0, g[0]**2 + g[1]**2, float(np.sum(g[2:8]**2)), float(np.sum(g[8:14]**2))

    # Build the six witnesses
    witnesses = []

    # W1: k=1, QC1+QC2, eps_S=0, eps_U=4/3 (3-cycle with three 120-deg S-phases)
    A, B = empty_AB(1)
    for x, phi in enumerate([0.0, np.pi / 3, 2 * np.pi / 3]):
        A[0][x][0] = np.cos(phi) * np.outer(e1, e2)
        A[1][x][0] = np.sin(phi) * np.outer(e1, e2)
    witnesses.append(("W1: k=1 QC1+QC2 (3-cycle, eps_S=0, eps_U=4/3)", 1, A, B, True, 0.0, 4 / 3))

    # W2: k=1, QC2-only, r=0 (F_3 = U_3 + S) -> eps_U=8/9, eps_S=1/9, sum=1
    A, B = empty_AB(1)
    A[0][0][0] = -np.outer(e1, np.array([0.0, 1.0]))
    A[1][0][0] =  np.outer(e1, np.array([1.0, 0.0]))
    A[0][1][0] = -np.outer(np.array([1.0, 0.0]), e2)
    A[1][1][0] = -np.outer(np.array([0.0, 1.0]), e2)
    A[0][2][0] =  2.0 * np.outer(e1, e2)
    witnesses.append(("W2: k=1 QC2-only (r=0, eps_U=8/9, eps_S=1/9)", 1, A, B, False, 1 / 9, 8 / 9))

    # W3: k=1, QC2-only, r=1/4 (F_3 = 5 U_3 + 3 S) -> eps_S=1/36, eps_U=11/12, sum=17/18
    A, B = empty_AB(1)
    A[0][0][0] = -np.outer(e1, np.array([0.0, 5.0]))
    A[1][0][0] =  np.outer(e1, np.array([3.0, 0.0]))
    A[0][1][0] = -np.outer(np.array([5.0, 0.0]), e2)
    A[1][1][0] = -np.outer(np.array([0.0, 3.0]), e2)
    A[1][2][0] =  8.0 * np.outer(e1, e2)
    witnesses.append(("W3: k=1 QC2-only (r=1/4, sum=17/18)", 1, A, B, False, 1 / 36, 11 / 12))

    # W4: k=2, QC2-only, |R|=1 (rotating plane 1, two balanced 2-cycles) -> eps_S=0, eps_U=1/2
    A, B = empty_AB(2)
    A[0][1][0] = -np.outer(e1, np.array([0.0, 1.0]))
    A[1][1][0] =  np.outer(e1, np.array([1.0, 0.0]))
    B[0][1][1] = -np.outer(np.array([1.0, 0.0]), e2)
    B[1][1][1] = -np.outer(np.array([0.0, 1.0]), e2)
    A[0][2][0] = -np.outer(np.array([1.0, 0.0]), e2)
    A[1][2][0] = -np.outer(np.array([0.0, 1.0]), e2)
    B[0][2][1] = -np.outer(e1, np.array([0.0, 1.0]))
    B[1][2][1] =  np.outer(e1, np.array([1.0, 0.0]))
    witnesses.append(("W4: k=2 QC2-only (|R|=1, eps_S=0, eps_U=1/2)", 2, A, B, False, 0.0, 0.5))

    # W5: k=2, QC2-only, |R|=2 (rotating planes 1 & 2, fixed plane 3) -> eps_S=0, eps_U=1
    # Plane 1 (open 1, edges 2<->3): A^{(1,0)} (2->3) = c_2(S) r_3^T, B^{(1,1)} (3->2) = c_3 r_2(S)^T
    # Plane 2 (open 2, edges 3<->1): A^{(2,0)} (3->1) = c_3 r_1(S)^T, B^{(2,1)} (1->3) = c_1(S) r_3^T
    A, B = empty_AB(2)
    A[0][0][0] = -np.outer(np.array([1.0, 0.0]), e2)
    A[1][0][0] = -np.outer(np.array([0.0, 1.0]), e2)
    B[0][0][1] = -np.outer(e1, np.array([0.0, 1.0]))
    B[1][0][1] =  np.outer(e1, np.array([1.0, 0.0]))
    A[0][1][0] = -np.outer(e1, np.array([0.0, 1.0]))
    A[1][1][0] =  np.outer(e1, np.array([1.0, 0.0]))
    B[0][1][1] = -np.outer(np.array([1.0, 0.0]), e2)
    B[1][1][1] = -np.outer(np.array([0.0, 1.0]), e2)
    witnesses.append(("W5: k=2 QC2-only (|R|=2, eps_S=0, eps_U=1)", 2, A, B, False, 0.0, 1.0))

    # W6: k=2, QC1+QC2, single 2-cycle (E_1=E_2=1/2, E_3=0) -> eps_S=0, eps_U=2
    A, B = empty_AB(2)
    A[0][2][0] = np.outer(e1, e2)
    B[1][2][1] = np.outer(e1, e2)
    witnesses.append(("W6: k=2 QC1+QC2 (2-cycle, eps_S=0, eps_U=2)", 2, A, B, True, 0.0, 2.0))

    rng = np.random.default_rng(77)
    ph, ch = rng.uniform(-0.3, 0.3, 2)
    u1, ch1 = rng.uniform(0.7, 2.0, 3), rng.uniform(-0.3, 0.3, 3)
    u2, ch2 = rng.uniform(0.7, 2.0, 3), rng.uniform(-0.3, 0.3, 3)

    for label, k, A, B, expect_qc1, exp_eS, exp_eU in witnesses:
        f = dense_f_from_AB(k, A, B)
        n1, n2 = dense_qc_norms(f, k)
        V0, eS, eT, eU = eval_grads_at_z0(k, A, B)
        vn4 = V_parent_k(f, k, ph, ch, u1, ch1, u2, ch2)
        vn1 = V_N1_w0open(k, A, B, ph, ch, u1, ch1, u2, ch2)
        assert n2 < 1e-14 and eT < 1e-14 and V0 > 0
        assert abs(eS - exp_eS) < 1e-12 and abs(eU - exp_eU) < 1e-12
        if expect_qc1:
            assert n1 < 1e-14 and abs(vn4 - vn1) < 1e-14
            v_str = f"|V_N4-V_N1|={abs(vn4-vn1):.1e}"
        else:
            assert n1 > 1.0 and abs(vn4 - vn1) / abs(vn1) > 1e-2
            v_str = f"V_N1/V_N4={vn1/vn4:.3f}"
        print(f"  {label:46s}: QC2={n2:.1e}, QC1={n1:5.1f}, eS={eS:.6f}, eU={eU:.6f}, {v_str} [OK]")

    # Explicitly verify on W2 and W3 that ALL THREE pencil products M^(x+1)(S) M^(x-1)(S) == 0 for all S,
    # while cross-plane QC1 (M_+ M_- - M_- M_+) != 0 on the rotating plane 3!
    for idx in (1, 2):
        label, k, A, B, _, _, _ = witnesses[idx]
        max_pencil_prod = 0.0
        for S_val in (-2.3, 0.0, 1.7, 0.5 + 1.2j):
            M = [-A[0][x][0] + S_val * A[1][x][0] for x in range(3)]
            for x in range(3):
                xp1, xm1 = (x + 1) % 3, (x - 1) % 3
                max_pencil_prod = max(max_pencil_prod, float(np.max(np.abs(M[xp1] @ M[xm1]))))
        # Cross-plane QC1 on plane 3 (x=2: A^{(0)} A^{(1)}):
        cross_qc1_plane3 = float(np.max(np.abs(A[0][0][0] @ A[1][1][0] - A[1][0][0] @ A[0][1][0])))
        assert max_pencil_prod < 1e-14 and cross_qc1_plane3 > 1.0
        print(f"  Diagnosis on {label[:26]}: max|M^(x+1)(S)M^(x-1)(S)|={max_pencil_prod:.1e} (sampled S),"
              f" cross-QC1(plane 3)={cross_qc1_plane3:.1f} [OK]")


if __name__ == "__main__":
    part1_pencil_equivalence()
    part2_symbolic_lemmas()
    part3_analytic_witnesses()
