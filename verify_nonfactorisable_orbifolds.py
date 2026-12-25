#!/usr/bin/env python3
"""Lattice changes, the acyclic graph identity and a finite QC1+QC2 survey.

The Z4, Z6-II and Z7 samples use weight-zero single-open fluxes. The
smallest slopes found are numerical observations, not all-stack bounds."""
import numpy as np
import sympy as sp
from itertools import combinations, permutations

def is0(expr):
    expr = sp.expand(expr)
    return expr == 0 or sp.simplify(sp.together(expr)) == 0


# ===========================================================================
# Parent SO(6, 6 + N_open) machinery & group-invariant 3-form projection
# ===========================================================================
def rot2(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def block_rot(angles):
    m = len(angles)
    R = np.zeros((2 * m, 2 * m))
    for x, ang in enumerate(angles):
        c, s = np.cos(ang), np.sin(ang)
        R[x, x] = c; R[x, m + x] = -s
        R[m + x, x] = s; R[m + x, m + x] = c
    return R


def build_gamma_action(v_vec, open_blocks):
    """Build orthogonal generator G on R^{12 + N_open}.
    Closed weight +1: (0,1,2) = y^a, (3,4,5) = y^i; weight -1: (6..11).
    open_blocks: list of ('rot', angle_in_turns) or ('flip', +1/-1).
    """
    R6 = block_rot([2 * np.pi * v for v in v_vec])
    blocks = [R6, R6]
    for kind, val in open_blocks:
        blocks.append(rot2(2 * np.pi * val) if kind == "rot" else np.array([[float(val)]]))
    D = sum(b.shape[0] for b in blocks)
    G = np.zeros((D, D))
    pos = 0
    for b in blocks:
        n = b.shape[0]
        G[pos:pos + n, pos:pos + n] = b
        pos += n
    return G


def eta_matrix(N_open):
    D = 12 + N_open
    eta = np.zeros((D, D))
    eta[:6, 6:12] = np.eye(6)
    eta[6:12, :6] = np.eye(6)
    eta[12:, 12:] = np.eye(N_open)
    return eta


def weight_of_index(m):
    return 1 if m < 6 else (-1 if m < 12 else 0)


def invariant_3forms_group(gens_orders):
    D = gens_orders[0][0].shape[0]
    triples = list(combinations(range(D), 3))
    nt = len(triples)
    idx = np.array(triples)
    elems = [np.eye(D)]
    for G, order in gens_orders:
        new_elems = []
        Gk = np.eye(D)
        for _ in range(order):
            for E in elems:
                new_elems.append(E @ Gk)
            Gk = Gk @ G
        elems = new_elems
    P = np.zeros((nt, nt))
    for g in elems:
        A = g[idx[:, 0]][:, idx[:, 0]]; B = g[idx[:, 0]][:, idx[:, 1]]; C = g[idx[:, 0]][:, idx[:, 2]]
        D1 = g[idx[:, 1]][:, idx[:, 0]]; E = g[idx[:, 1]][:, idx[:, 1]]; F = g[idx[:, 1]][:, idx[:, 2]]
        G1 = g[idx[:, 2]][:, idx[:, 0]]; H = g[idx[:, 2]][:, idx[:, 1]]; I1 = g[idx[:, 2]][:, idx[:, 2]]
        P += A * (E * I1 - F * H) - B * (D1 * I1 - F * G1) + C * (D1 * H - E * G1)
    P = 0.5 * (P + P.T) / len(elems)
    ev, vec = np.linalg.eigh(P)
    return triples, vec[:, ev > 0.5].T


def triples_to_dense(D, triples, vecs):
    n = vecs.shape[0]
    out = np.zeros((n, D, D, D))
    perms3 = [((0, 1, 2), 1.0), ((1, 2, 0), 1.0), ((2, 0, 1), 1.0),
              ((0, 2, 1), -1.0), ((2, 1, 0), -1.0), ((1, 0, 2), -1.0)]
    for iv in range(n):
        for it, (a, b, c) in enumerate(triples):
            val = vecs[iv, it]
            if abs(val) > 1e-13:
                t = (a, b, c)
                for pm, sg in perms3:
                    out[iv, t[pm[0]], t[pm[1]], t[pm[2]]] = sg * val
    return out


def extract_kind_basis(gens_orders, kinds=("w0open",)):
    D = gens_orders[0][0].shape[0]
    triples, basis = invariant_3forms_group(gens_orders)
    wanted = {
        "w0open": (1, 1, 1), "c0open": (0, 2, 1), "T2open": (2, 0, 1),
        "OOO": (0, 0, 3), "OOclosed+": (1, 0, 2), "OOclosed-": (0, 1, 2),
        "closedw-1": (1, 2, 0), "closedw-3": (0, 3, 0),
    }
    wset = {wanted[k] for k in kinds}
    cols = [it for it, (a, b, c) in enumerate(triples)
            if tuple([weight_of_index(x) for x in (a, b, c)].count(w) for w in (1, -1, 0)) in wset]
    sub = basis[:, cols]
    _, s, Vt = np.linalg.svd(sub, full_matrices=False)
    keep = s > 1e-9
    arr = np.zeros((int(np.sum(keep)), len(triples)))
    arr[:, cols] = Vt[keep]
    return triples, arr, triples_to_dense(D, triples, arr)


def build_qc_forms(T_basis, N_open):
    """Numerical orthonormal basis of QC2 and QC1 symmetric quadratic forms on 2*n_b vars
    using memory-efficient chunked SVD (verified against dense_qcs)."""
    n_b, D, _, _ = T_basis.shape
    eta = eta_matrix(N_open)
    T_up = np.einsum("RS,aSMN->aRMN", eta, T_basis)
    n = 2 * n_b
    pair_mat, pair_up = {}, {}
    for M in range(D):
        for N in range(M + 1, D):
            A = T_basis[:, M, N, :]
            if np.max(np.abs(A)) > 1e-13:
                pair_mat[(M, N)] = A
                pair_up[(M, N)] = T_up[:, :, M, N]

    def get_C(M, N, P, Q):
        A = pair_mat.get((M, N)); B = pair_up.get((P, Q))
        return None if (A is None or B is None) else A @ B.T

    iu = np.triu_indices(n)
    nu = len(iu[0])

    def span_from_rows(rows_list):
        if not rows_list:
            return np.zeros((0, n, n))
        Q = np.zeros((0, nu))
        for start in range(0, len(rows_list), 250):
            B = np.array(rows_list[start:start + 250])
            if len(Q) > 0:
                B = B - (B @ Q.T) @ Q
                B = B - (B @ Q.T) @ Q
            norms = np.linalg.norm(B, axis=1)
            B = B[norms > 1e-10]
            if len(B) == 0:
                continue
            _, s, Vt = np.linalg.svd(B, full_matrices=False)
            keep = s > 1e-9 * max(s[0], 1.0)
            if np.any(keep):
                Q = np.vstack([Q, Vt[keep]])
        out = np.zeros((len(Q), n, n))
        out[:, iu[0], iu[1]] = Q
        out[:, iu[1], iu[0]] = Q
        return out

    qc1_u = []
    keys = list(pair_mat.keys())
    for (M, N) in keys:
        A = pair_mat[(M, N)]
        for (P, Q) in keys:
            C = A @ pair_up[(P, Q)].T
            K = C - C.T
            if np.max(np.abs(K)) > 1e-12:
                B = np.zeros((n, n))
                B[:n_b, n_b:] = 0.5 * K
                B[n_b:, :n_b] = 0.5 * K.T
                qc1_u.append(B[iu])

    qc2_u = []
    for M, N, P, Q in combinations(range(D), 4):
        C1, C2, C3 = get_C(M, N, P, Q), get_C(M, P, N, Q), get_C(M, Q, N, P)
        if C1 is None and C2 is None and C3 is None:
            continue
        A = np.zeros((n_b, n_b))
        if C1 is not None: A += C1
        if C2 is not None: A -= C2
        if C3 is not None: A += C3
        Asym = 0.5 * (A + A.T)
        if np.max(np.abs(Asym)) > 1e-12:
            B00 = np.zeros((n, n)); B00[:n_b, :n_b] = Asym; qc2_u.append(B00[iu])
            B11 = np.zeros((n, n)); B11[n_b:, n_b:] = Asym; qc2_u.append(B11[iu])
            B01 = np.zeros((n, n)); B01[:n_b, n_b:] = 0.5 * Asym; B01[n_b:, :n_b] = 0.5 * Asym; qc2_u.append(B01[iu])

    return span_from_rows(qc2_u), span_from_rows(qc1_u)


def dense_qcs(f, N_open):
    eta = eta_matrix(N_open)
    qc1 = (np.einsum("MNR,SPQ,RS->MNPQ", f[0], f[1], eta, optimize=True)
           - np.einsum("MNR,SPQ,RS->MNPQ", f[1], f[0], eta, optimize=True))
    qc2_max = 0.0
    for x, y in [(0, 0), (0, 1), (1, 1)]:
        T = 0.5 * (np.einsum("RMN,SPQ,RS->MNPQ", f[x], f[y], eta, optimize=True)
                   + np.einsum("RMN,SPQ,RS->MNPQ", f[y], f[x], eta, optimize=True))
        A = sum((-1.0 if sum(1 for i in range(4) for j in range(i + 1, 4) if p[i] > p[j]) % 2 else 1.0)
                * np.transpose(T, p) for p in permutations(range(4))) / 24.0
        qc2_max = max(qc2_max, float(np.max(np.abs(A))))
    return float(np.max(np.abs(qc1))), qc2_max


def lm_fast(M_mats, tgt, x0, max_iter=300, tol=1e-22):
    neq, n, _ = M_mats.shape
    M_2d = M_mats.reshape(neq, n * n)
    M_jac = M_mats.reshape(neq * n, n)
    x = x0.copy()
    lam = 1e-2
    I_n = np.eye(n)
    r = M_2d @ np.outer(x, x).ravel() - tgt
    c = 0.5 * np.dot(r, r)
    for _ in range(max_iter):
        if c < tol:
            break
        J = 2.0 * (M_jac @ x).reshape(neq, n)
        JtJ = J.T @ J; Jtr = J.T @ r
        diag = np.maximum(np.diag(JtJ), 1e-12)
        accepted = False
        for _try in range(8):
            try:
                dx = -np.linalg.solve(JtJ + lam * np.diag(diag) + 1e-15 * I_n, Jtr)
            except np.linalg.LinAlgError:
                lam *= 10.0; continue
            xn = x + dx
            rn = M_2d @ np.outer(xn, xn).ravel() - tgt
            cn = 0.5 * np.dot(rn, rn)
            if cn < c:
                x, r, c = xn, rn, cn
                lam = max(lam * 0.3, 1e-15)
                accepted = True
                break
            lam = min(lam * 5.0, 1e12)
        if not accepted:
            break
    return x, float(np.max(np.abs(r)))


# ===========================================================================
# Plateau quadratic forms for each coset geometry
# ===========================================================================
def Q_forms_SU3_diag(Tw, D, k_list):
    nb = Tw.shape[0]; n = 2 * nb
    def Q_at(z):
        S = z[0] + 1j * z[1]; T = [z[2 + x] + 1j * z[5 + x] for x in range(3)]
        eK = 1.0 / (2.0 * z[1] * 64.0 * z[5] * z[6] * z[7])
        Xs = []
        for x in range(3):
            X = np.zeros(D, dtype=complex)
            X[x] = 1j * T[x]; X[3 + x] = -T[x]; X[6 + x] = 1.0; X[9 + x] = 1j
            Xs.append(X)
        Q = np.zeros((n, n)); pos = 12
        for x in range(3):
            for _ in range(k_list[x]):
                dXA = np.zeros(D, dtype=complex); dXA[pos] = -1.0; dXA[pos + 1] = -1j; pos += 2
                args = [Xs[0], Xs[1], Xs[2]]; args[x] = dXA
                g = np.concatenate([-np.einsum("aMNP,M,N,P->a", Tw, *args),
                                    S * np.einsum("aMNP,M,N,P->a", Tw, *args)])
                Q += eK * (2.0 * z[5 + x]) * np.outer(np.conj(g), g).real
        return 0.5 * (Q + Q.T)
    z0 = np.array([0.0, 1.0, 0, 0, 0, 1, 1, 1], dtype=float)
    Q0 = Q_at(z0); h = 1e-6
    dQ = np.array([(Q_at(z0 + np.eye(8)[a] * h) - Q_at(z0 - np.eye(8)[a] * h)) / (2 * h) for a in range(8)])
    return Q0, dQ, Q_at, z0, list(range(2, 8)), [0, 1]


def Q_forms_Z6II(Tw, D, k_list):
    nb = Tw.shape[0]; n = 2 * nb
    def Q_at(z):
        S = z[0] + 1j * z[1]; T = [z[2 + x] + 1j * z[5 + x] for x in range(3)]
        U2 = z[8] + 1j * z[9]
        eK = 1.0 / (2.0 * z[1] * (4.0 * z[5]) * (4.0 * z[6]) * (4.0 * z[7] * z[9]))
        Xs = []
        for x in range(2):
            X = np.zeros(D, dtype=complex)
            X[x] = 1j * T[x]; X[3 + x] = -T[x]; X[6 + x] = 1.0; X[9 + x] = 1j
            Xs.append(X)
        X2 = np.zeros(D, dtype=complex)
        X2[2] = T[2] * U2; X2[5] = -T[2]; X2[8] = 1.0; X2[11] = U2
        Xs.append(X2)
        Q = np.zeros((n, n)); pos = 12
        for x in range(2):
            for _ in range(k_list[x]):
                dXA = np.zeros(D, dtype=complex); dXA[pos] = -1.0; dXA[pos + 1] = -1j; pos += 2
                args = [Xs[0], Xs[1], Xs[2]]; args[x] = dXA
                g = np.concatenate([-np.einsum("aMNP,M,N,P->a", Tw, *args),
                                    S * np.einsum("aMNP,M,N,P->a", Tw, *args)])
                Q += eK * (2.0 * z[5 + x]) * np.outer(np.conj(g), g).real
        for _ in range(k_list[2]):
            dXA = np.zeros(D, dtype=complex); dXA[pos] = -1.0; pos += 1
            args = [Xs[0], Xs[1], dXA]
            g = np.concatenate([-np.einsum("aMNP,M,N,P->a", Tw, *args),
                                S * np.einsum("aMNP,M,N,P->a", Tw, *args)])
            Q += eK * (4.0 * z[7] * z[9]) * np.outer(np.conj(g), g).real
        return 0.5 * (Q + Q.T)
    z0 = np.array([0, 1, 0, 0, 0, 1, 1, 1, 0, 1], dtype=float)
    Q0 = Q_at(z0); h = 1e-6
    dQ = np.array([(Q_at(z0 + np.eye(10)[a] * h) - Q_at(z0 - np.eye(10)[a] * h)) / (2 * h) for a in range(10)])
    return Q0, dQ, Q_at, z0, list(range(2, 8)), [0, 1, 8, 9]


def Q_forms_Z4(Tw, D, m12, k3):
    nb = Tw.shape[0]; n = 2 * nb
    def Q_at(z):
        S = z[0] + 1j * z[1]; T12 = z[2:6].reshape(2, 2) + 1j * z[6:10].reshape(2, 2)
        T2 = z[10] + 1j * z[11]; U2 = z[12] + 1j * z[13]
        H12 = -1j * (T12 - T12.conj().T)
        eK = 1.0 / (2.0 * z[1] * np.real(np.linalg.det(2.0 * H12)) * (4.0 * z[11] * z[13]))
        Xs = []
        for x in range(2):
            X = np.zeros(D, dtype=complex)
            for a in range(2):
                X[a] = 1j * T12[x, a]; X[3 + a] = -T12[x, a]
            X[6 + x] = 1.0; X[9 + x] = 1j
            Xs.append(X)
        X2 = np.zeros(D, dtype=complex)
        X2[2] = T2 * U2; X2[5] = -T2; X2[8] = 1.0; X2[11] = U2
        Xs.append(X2)
        Q = np.zeros((n, n)); pos = 12
        for _ in range(m12):
            dXA = np.zeros(D, dtype=complex); dXA[pos] = -1.0; dXA[pos + 1] = -1j; pos += 2
            Gv = np.zeros((2, n), dtype=complex)
            for x in range(2):
                args = [Xs[0], Xs[1], Xs[2]]; args[x] = dXA
                Gv[x] = np.concatenate([-np.einsum("aMNP,M,N,P->a", Tw, *args),
                                        S * np.einsum("aMNP,M,N,P->a", Tw, *args)])
            Q += eK * np.real(Gv.conj().T @ H12.T @ Gv)
        for _ in range(k3):
            dXA = np.zeros(D, dtype=complex); dXA[pos] = -1.0; pos += 1
            args = [Xs[0], Xs[1], dXA]
            g = np.concatenate([-np.einsum("aMNP,M,N,P->a", Tw, *args),
                                S * np.einsum("aMNP,M,N,P->a", Tw, *args)])
            Q += eK * (4.0 * z[11] * z[13]) * np.outer(np.conj(g), g).real
        return 0.5 * (Q + Q.T)
    z0 = np.array([0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1, 0, 1], dtype=float)
    Q0 = Q_at(z0); h = 1e-6
    dQ = np.array([(Q_at(z0 + np.eye(14)[a] * h) - Q_at(z0 - np.eye(14)[a] * h)) / (2 * h) for a in range(14)])
    return Q0, dQ, Q_at, z0, list(range(2, 12)), [0, 1, 12, 13]


def lattice_test():
    t1_A3 = np.array([[-1, 1, 0], [0, 1, 0], [0, 1, -1]], float)
    t2_A3 = np.array([[0, -1, 1], [0, -1, 0], [1, -1, 0]], float)
    P3 = np.column_stack([[1, 2, 1], [1, 0, 1], [1, 0, -1]]).astype(float)
    assert np.allclose(np.linalg.inv(P3) @ t1_A3 @ P3, np.diag([1, -1, -1]))
    assert np.allclose(np.linalg.inv(P3) @ t2_A3 @ P3, np.diag([-1, 1, -1]))
    P6 = np.block([[P3, np.zeros((3, 3))], [np.zeros((3, 3)), P3]])
    O12 = np.block([[P6, np.zeros((6, 6))], [np.zeros((6, 6)), np.linalg.inv(P6).T]])
    assert np.allclose(O12.T @ eta_matrix(0) @ O12, eta_matrix(0))
    print("  A3xA3 (Z2xZ2): diag(P, P^{-T}) in SO(6,6) diagonalises (Th1,Th2), preserves eta [OK]")


def graph_test():
    p, q, r = sp.symbols("p q r", nonnegative=True)
    # h21=1: A = p+r, B = q+r, p+q+r = 1 => A+B = 1+r, q-p = B-A:
    A, B = p + r, q + r
    eps_T_h1 = sp.expand(A**2 + B**2 + (q - p)**2)
    assert is0(eps_T_h1.subs(q, 1 - r - p) - (sp.Rational(1, 2) * (1 + r)**2 + sp.Rational(3, 2) * (A - B)**2).subs(q, 1 - r - p))
    print("Acyclic graph identity checked.")

    def check_case(name, go, qfn, qargs, n_feas=12, n_opt=6):
        D = go[0][0].shape[0]; No = D - 12
        _, _, Tw = extract_kind_basis(go, ("w0open",))
        nb = len(Tw); n = 2 * nb
        Q2, Q1 = build_qc_forms(Tw, No)
        Q0, dQ, _, _, t_idx, _ = qfn(Tw, D, *qargs)
        Q12 = np.concatenate([Q2, Q1], axis=0)
        hard = np.concatenate([Q12, Q0[None]])
        # Find feasible normalised fluxes, then penalise departures from the
        # constraints while minimising the relative Kahler gradient.
        M = np.concatenate([Q12, np.eye(n)[None]])
        target = np.zeros(len(M))
        target[-1] = 1
        slopes = []
        for seed in range(10, 10 + n_feas):
            start = np.random.default_rng(seed).normal(size=n) / np.sqrt(n)
            x, res = lm_fast(M, target, start)
            if res >= 1e-9 or x @ Q0 @ x <= 1e-10:
                continue
            p = x / np.sqrt(x @ Q0 @ x)
            for penalty in (10, 100, 1000, 10000):
                A = np.concatenate([penalty * hard, dQ[t_idx]])
                b = np.zeros(len(A))
                b[len(hard) - 1] = penalty
                p, _ = lm_fast(A, b, p, max_iter=300)
            if np.max(np.abs(hard.reshape(len(hard), -1) @ np.outer(p,p).ravel() - target)) > 1e-7:
                continue
            f = np.tensordot(p.reshape(2, nb), Tw, axes=(1, 0))
            assert max(dense_qcs(f, No)) < 1e-7
            slopes.append(sum((p @ dQ[a] @ p)**2 for a in t_idx))
            if len(slopes) == n_opt:
                break
        assert slopes and min(slopes) > 0
        print(f"  {name}: {len(slopes)} feasible examples, min epsilon_T={min(slopes):.5f}")

    check_case("Z7 (A6) k=(1,1,1)",
               [(build_gamma_action([1/7, 2/7, 4/7], [("rot", 1/7), ("rot", 2/7), ("rot", 4/7)]), 7)],
               Q_forms_SU3_diag, ([1, 1, 1],))
    check_case("Z7 (A6) k=(2,1,1)",
               [(build_gamma_action([1/7, 2/7, 4/7], [("rot", 1/7)]*2 + [("rot", 2/7), ("rot", 4/7)]), 7)],
               Q_forms_SU3_diag, ([2, 1, 1],), n_feas=10, n_opt=5)
    check_case("Z6-II (A5xA1/D4xA2/E6) k=(1,1,1)",
               [(build_gamma_action([1/6, 2/6, 3/6], [("rot", 1/6), ("rot", 2/6), ("flip", -1)]), 6)],
               Q_forms_Z6II, ([1, 1, 1],))
    check_case("Z6-II k=(2,1,2)",
               [(build_gamma_action([1/6, 2/6, 3/6], [("rot", 1/6)]*2 + [("rot", 2/6)] + [("flip", -1)]*2), 6)],
               Q_forms_Z6II, ([2, 1, 2],), n_feas=10, n_opt=5)
    check_case("Z4 (A3xA3) m12=1, k3=1",
               [(build_gamma_action([1/4, 1/4, 2/4], [("rot", 1/4), ("flip", -1)]), 4)],
               Q_forms_Z4, (1, 1))
    check_case("Z4 (A3xA3) m12=2, k3=1",
               [(build_gamma_action([1/4, 1/4, 2/4], [("rot", 1/4)]*2 + [("flip", -1)]), 4)],
               Q_forms_Z4, (2, 1), n_feas=10, n_opt=5)
    check_case("Z4 (A3xA3) m12=2, k3=2",
               [(build_gamma_action([1/4, 1/4, 2/4], [("rot", 1/4)]*2 + [("flip", -1)]*2), 4)],
               Q_forms_Z4, (2, 2), n_feas=10, n_opt=5)


if __name__ == "__main__":
    lattice_test()
    graph_test()
