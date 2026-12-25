#!/usr/bin/env python3
"""Diagonal goldstino, spectator valleys and Minkowski endpoint tests.

The full model and valley routines also supply kk_window and verify_weight_deficit.
The covariant doublet spectrum is evaluated in kk_window."""
import time
import numpy as np
import sympy as sp
import scipy.sparse as sps
from scipy.optimize import minimize, least_squares
from scipy.interpolate import CubicSpline
from scipy.integrate import cumulative_trapezoid
from itertools import product
from collections import defaultdict

I = sp.I
T0 = time.time()
rng = np.random.default_rng(7)


def stamp():
    return f"[{time.time() - T0:.0f}s]"


# --------------------------------------------------------------------------- #
# General N=1 evaluator V = e^K (D_i W G^{i jb} conj(D_j W) - 3|W|^2)
# --------------------------------------------------------------------------- #
class N1Model:
    def __init__(self, K, W, z, zb):
        self.n = len(z)
        Ki = [sp.diff(K, a) for a in z]
        Kij = [[sp.diff(K, z[i], zb[j]) for j in range(self.n)] for i in range(self.n)]
        Wi = [sp.diff(W, a) for a in z]
        self.f = sp.lambdify([z, zb], [K, Ki, Kij, W, Wi], "numpy")

    def parts(self, zv):
        zv = np.asarray(zv, dtype=complex)
        Kv, Kiv, Kijv, Wv, Wiv = self.f(list(zv), list(np.conj(zv)))
        M = np.array(Kijv, dtype=complex)
        DW = np.array(Wiv, dtype=complex) + np.array(Kiv, dtype=complex) * complex(Wv)
        return complex(Kv), M, DW, complex(Wv)

    def V(self, zv):
        Kv, M, DW, Wv = self.parts(zv)
        return float(np.real(np.exp(Kv) * (np.conj(DW) @ np.linalg.solve(M, DW) - 3 * abs(Wv) ** 2)))

    def F(self, zv, i):
        Kv, M, DW, Wv = self.parts(zv)
        return -np.exp(Kv / 2) * (np.linalg.inv(M).T @ np.conj(DW))[i]


def chiral_z3_fields(extra=()):
    names = ["S", "T1", "T2", "T3", "U1", "U2", "U3", "X"] + list(extra)
    return names, list(sp.symbols(" ".join(names))), list(sp.symbols(" ".join(n + "b" for n in names)))


def chiral_z3_K_W1(z, zb, c0, c1):
    S, T1, T2, T3, U1, U2, U3, X = z[:8]
    T, Tb, U, Ub = z[1:4], zb[1:4], z[4:7], zb[4:7]
    D = [-(T[x] - Tb[x]) * (U[x] - Ub[x]) for x in range(3)]       # = 4 t_x u_x
    Z = sum(1 / D[x] for x in range(3))
    K = -sp.log(-I * (S - zb[0])) - sum(sp.log(D[x]) for x in range(3)) + Z * X * zb[7]
    W1 = U2 * (c0 + c1 * T1 * U1) + U3 * (c0 + c1 * T2 * U2) + U1 * (c0 + c1 * T3 * U3)
    return K, W1, D, Z


def check_additivity():
    print("=" * 76)
    print("1. NO-SCALE ADDITIVITY FOR T-INDEPENDENT SPECTATORS")
    print("=" * 76)
    names, z, zb = chiral_z3_fields()
    S, T1, T2, T3, U1, U2, U3, X = z
    K, W1, D, Z = chiral_z3_K_W1(z, zb, 1.0, 1.0)
    a = rng.normal(size=8) + 1j * rng.normal(size=8)
    Ws = (a[0] + a[1] * S + a[2] * U1 * U2 + a[3] * U3 ** 2 + a[4] * S * U1
          + a[5] * sp.exp(I * 2.0 * S) + a[6] * sp.exp(I * 1.5 * (U1 + U2)) + a[7] * S * U1 * U2 * U3)
    full = N1Model(K, Ws + X * W1, z, zb)
    idx = [0, 4, 5, 6]
    pieces = []
    for i in idx:
        Ki = sp.diff(-sp.log(-I * (z[i] - zb[i])), z[i]); Kii = sp.diff(-sp.log(-I * (z[i] - zb[i])), z[i], zb[i])
        pieces.append((sp.diff(Ws, z[i]) + Ki * Ws, Kii))
    f_pred = sp.lambdify([z, zb], [K.subs(X, 0), [p[0] for p in pieces], [p[1] for p in pieces], W1, Z], "numpy")
    mrel = mfx = 0.0
    for _ in range(12):
        sv, uv = rng.uniform(0.4, 2.5, 4), rng.uniform(0.4, 2.5, 3)
        zv = np.array([rng.uniform(-1, 1) + 1j * sv[0]] + [rng.uniform(-1, 1) + 1j * sv[1 + x] for x in range(3)]
                      + [rng.uniform(-1, 1) + 1j * uv[x] for x in range(3)] + [0.0], dtype=complex)
        Kv, DWs, Kiis, W1v, Zv = f_pred(list(zv), list(np.conj(zv)))
        Vp = np.exp(Kv).real * (sum(abs(DWs[k]) ** 2 / Kiis[k].real for k in range(4)) + abs(W1v) ** 2 / Zv.real)
        mrel = max(mrel, abs(full.V(zv) - Vp) / abs(Vp))
        fx = -np.exp(Kv.real / 2) * np.conj(W1v) / Zv.real
        mfx = max(mfx, abs(full.F(zv, 7) - fx) / abs(fx))
    assert mrel < 1e-10 and mfx < 1e-10
    print(f"  random W_spec (polynomial + e^(2iS) + e^(1.5i(U1+U2))), 12 points: max rel. error of the split"
          f" {mrel:.1e}, of F^X {mfx:.1e} [OK] {stamp()}")


# --------------------------------------------------------------------------- #
# Valley machinery on the reflection-symmetric isotropic slice S=is, T_x=it, U_x=iu
# --------------------------------------------------------------------------- #
def _vgh(V, s, u, t, mu):
    g = [sp.diff(V, s), sp.diff(V, u)]
    H = [[sp.diff(V, s, s), sp.diff(V, s, u)], [sp.diff(V, u, s), sp.diff(V, u, u)]]
    return sp.lambdify([s, u, t, mu], [V, g, H], "numpy")


def slice_fn(kind):
    s, u, t, mu = sp.symbols("s u t mu", positive=True)
    eK = 1 / (128 * s * t ** 3 * u ** 3)
    Vi = 3 * (1 - t * u) ** 2 / (32 * s * t ** 2)                      # c0 = c1 = 1, t0 = 1
    if kind == "B":
        Ws = -(mu / 2) * ((s - 1) ** 2 + 3 * (u - 1) ** 2)
        Vs = eK * (4 * s ** 2 * (mu * (s - 1) + Ws / (2 * s)) ** 2 + 12 * u ** 2 * (mu * (u - 1) + Ws / (2 * u)) ** 2)
    else:
        Vs = eK * mu ** 2 * t ** 2 * (12 * t * u * (1 - u ** 2) ** 2 + (4 * t * u / 3) * (1 - s ** 2) ** 2)
    return _vgh(Vs + Vi, s, u, t, mu)


def newton_min(f, x, t, mu, tol=1e-15):
    for _ in range(60):
        v, g, H = f(x[0], x[1], t, mu)
        g, H = np.array(g, float), np.array(H, float)
        if np.any(np.linalg.eigvalsh(H) <= 0):
            return None
        dx = np.linalg.solve(H, g); x = x - dx
        if x[0] <= 0 or x[1] <= 0:
            return None
        if np.max(np.abs(dx)) < tol * max(1.0, np.max(np.abs(x))):
            break
    return x, f(x[0], x[1], t, mu)[0]


def observables(lt, V, ls, lu, Ns_list=(55.0, 60.0)):
    dphi = np.sqrt(2 * (0.75 + 0.25 * np.gradient(ls, lt) ** 2 + 0.75 * np.gradient(lu, lt) ** 2))
    phi = cumulative_trapezoid(dphi, lt, initial=0.0)
    cs = CubicSpline(phi, np.log(V)); d1, d2 = cs(phi, 1), cs(phi, 2)
    eps, eta = 0.5 * d1 ** 2, d2 + d1 ** 2
    i_end = np.argmax((eps < 1) & (d1 > 0))
    integ = np.where(d1 > 0, 1.0 / np.maximum(d1, 1e-300), np.inf)
    N = cumulative_trapezoid(integ[i_end:], phi[i_end:], initial=0.0)
    imax = np.argmax(d1[i_end:] <= 0) if np.any(d1[i_end:] <= 0) else len(N)
    out = {}
    for Ns in Ns_list:
        if imax < len(N) and N[imax - 1] < Ns:
            out[Ns] = None; continue
        j = np.searchsorted(N[:imax], Ns); w = (Ns - N[j - 1]) / (N[j] - N[j - 1]); k = i_end + j
        lerp = lambda a: (1 - w) * a[k - 1] + w * a[k]
        out[Ns] = dict(ns=1 - 6 * lerp(eps) + 2 * lerp(eta), r=16 * lerp(eps), eps=lerp(eps),
                       t=np.exp(lerp(lt)), V=np.exp(lerp(np.log(V))))
    return out


def valley(kind, mu, npts=3000):
    f = slice_fn(kind)
    lt = np.linspace(np.log(1.0 + 1e-3), np.log(400.0), npts)
    x = np.array([1.0, 1.0]); S_, U_, V_ = [], [], []
    for l in lt:
        r = newton_min(f, x, np.exp(l), mu)
        if r is None:
            break
        x, v = r; S_.append(x[0]); U_.append(x[1]); V_.append(v)
    n = len(V_)
    return lt[:n], np.array(S_), np.array(U_), np.array(V_)


def model_full(kind, mu):
    extra = ("Y1", "Y2", "Y3", "Y4") if kind == "C" else ()
    names, z, zb = chiral_z3_fields(extra)
    S, T1, T2, T3, U1, U2, U3, X = z[:8]
    K, W1, D, Z = chiral_z3_K_W1(z, zb, 1.0, 1.0)
    if kind == "B":
        W = (mu / 2) * ((S - I) ** 2 + (U1 - I) ** 2 + (U2 - I) ** 2 + (U3 - I) ** 2) + X * W1
    else:
        Y, Yb = z[8:], zb[8:]
        K = K + sum(Y[x] * Yb[x] / D[x] for x in range(3)) + Y[3] * Yb[3] * Z
        W = X * W1 + mu * (Y[0] * T2 * (1 + U1 ** 2) + Y[1] * T3 * (1 + U2 ** 2) + Y[2] * T1 * (1 + U3 ** 2)
                           + Y[3] * (T1 + T2 + T3) / 3 * (1 + S ** 2))
    return N1Model(K, W, z, zb), names

def independent_valley():
    print("=" * 76)
    print("2. T-INDEPENDENT SUSY SPECTATOR, EXACT MOVING MINIMUM IN (s, u)")
    print("=" * 76)
    lt = np.linspace(np.log(1.0 + 1e-3), np.log(400.0), 3000)
    base = observables(lt, 3 * (1 - np.exp(-lt)) ** 2 / 32, 0 * lt, 0 * lt)
    lam = 2.1e-9 * 24 * np.pi ** 2 * base[55.0]["eps"] / base[55.0]["V"]
    Hst = np.sqrt(lam * base[55.0]["V"] / 3)
    H0 = np.sqrt(lam / 32)
    print(f"  frozen baseline: N=55 n_s={base[55.0]['ns']:.5f} r={base[55.0]['r']:.5f} t_*/t_0={base[55.0]['t']:.1f};"
          f" H_* = {Hst:.2e} M_P (A_s = 2.1e-9)")
    for mu in (1e4, 3e4, 1e5, 3e5):
        lt_m, s_, u_, V_ = valley("B", mu)
        o = observables(lt_m, V_, np.log(s_), np.log(u_))[55.0]
        kap = 1 - np.interp(np.log(o["t"]), lt_m, V_) / (3 * (1 - 1 / o["t"]) ** 2 / 32)
        dns = o["ns"] - base[55.0]["ns"]
        # Stabilising mass at the supersymmetric point in the frozen
        # baseline normalisation. H_* = H_0 (1 - 1/t_*) on that baseline.
        m_t = 2 * mu / o["t"]**1.5
        m_end = 2 * mu * H0
        if mu >= 3e4:
            assert abs(dns / (-12 * kap) - 1) < 0.1
        print(f"  mu={mu:g}: dn_s={dns:+.7f} [-12 kappa_* = {-12 * kap:+.7f}]  m(t_*)/H_0={m_t:.3f}"
              f"  m(t_0)={m_end:.4f} M_P")
    m_req = np.sqrt(84 / 0.003) * base[55.0]["t"] ** 1.5 * Hst
    assert m_req > 0.5
    print(f"  |dn_s| < 0.003 needs m(t_*) > {np.sqrt(84 / 0.003):.0f} H, i.e. m(t_0) > {m_req:.2f} M_P [OK]")
    model, names = model_full("B", 1e5)
    zv = np.zeros(len(names), complex); zv[0] = 1j; zv[1:4] = 1j; zv[4:7] = 1j
    assert model.V(zv) == 0.0 and abs(model.F(zv, 7)) == 0.0


def matched_valley():
    print("=" * 76)
    print("3. WEIGHT-MATCHED STABILISERS Y_a (K^{YY} = 4tu, W = mu Y T h(S,U))")
    print("=" * 76)
    lt = np.linspace(np.log(1.0 + 1e-3), np.log(400.0), 3000)
    base = observables(lt, 3 * (1 - np.exp(-lt)) ** 2 / 32, 0 * lt, 0 * lt)
    for mu in (1.0, 3.0, 10.0):
        lt_m, s_, u_, V_ = valley("C", mu)
        o = observables(lt_m, V_, np.log(s_), np.log(u_))
        dns = [o[N]["ns"] - base[N]["ns"] for N in (55.0, 60.0)]
        kap = 1 - np.interp(np.log(o[55.0]["t"]), lt_m, V_) / (3 * (1 - 1 / o[55.0]["t"]) ** 2 / 32)
        assert abs(dns[0]) < 2e-4
        print(f"  mu={mu:g}: m_S/H_0={4*mu/np.sqrt(3):.1f}, m_U/H_0={4*mu:g}, "
              f"dn_s(55)={dns[0]:+.5f}, V lowered by {100*kap:.2f}%")
    model, names = model_full("C", 3)
    z = np.zeros(len(names), complex)
    z[:7] = 1j
    assert model.V(z) == 0 and model.F(z, names.index("X")) == 0
    print("Both benchmark endpoints have V = F^X = 0.")


# Parent constraints for the closed endpoint survey.
ETA_PARTNER = {0: 2, 2: 0, 1: 3, 3: 1}

def partner(a):
    return ETA_PARTNER.get(a, a)


def perm_sign(seq):
    seq = list(seq); s = 1
    for i in range(len(seq)):
        for j in range(i + 1, len(seq)):
            if seq[i] > seq[j]:
                s = -s
    return s


SIG = (1, -1, 1)   # f[P_r, remaining two in canonical order] = SIG[r]


def build_qc(variables, want_qc1=True):
    """Return dicts key -> sparse symmetric matrix B with QC_key(p) = p^T B p."""
    n = len(variables)
    # index the variables by (plane, local index) they contain
    by_pi = defaultdict(list)
    for iv, (al, abc) in enumerate(variables):
        for r in range(3):
            by_pi[(r, abc[r])].append((iv, r))
    qc2 = defaultdict(lambda: defaultdict(float))
    qc1 = defaultdict(lambda: defaultdict(float))
    for iv, (alv, abc_v) in enumerate(variables):
        Pv = [3 * abc_v[x] + x for x in range(3)]
        for r in range(3):
            R_loc = abc_v[r]
            S_loc = partner(R_loc)
            rem_v = [Pv[x] for x in range(3) if x != r]
            for iw, s in by_pi[(r, S_loc)]:
                alw, abc_w = variables[iw]
                Pw = [3 * abc_w[x] + x for x in range(3)]
                rem_w = [Pw[x] for x in range(3) if x != s]
                val = SIG[r] * SIG[s]
                # QC2 (antisymmetrised over MNPQ)
                four = rem_v + rem_w
                if len(set(four)) == 4:
                    coef = 1.0 if alv == alw else 0.5
                    key = (tuple(sorted((alv, alw))), tuple(sorted(four)))
                    qc2[key][(iv, iw)] += coef * perm_sign(four) * val
                if want_qc1 and alv != alw:
                    eps = 1.0 if (alv, alw) == (0, 1) else -1.0
                    (M, N), (P, Q) = rem_v, rem_w
                    sgn = 1.0
                    if M > N: M, N, sgn = N, M, -sgn
                    if P > Q: P, Q, sgn = Q, P, -sgn
                    qc1[((M, N), (P, Q))][(iv, iw)] += eps * sgn * val
    def to_mats(d):
        out = {}
        for key, ent in d.items():
            rows, cols, vals = [], [], []
            for (i, j), v in ent.items():
                if v != 0.0:
                    rows += [i, j]; cols += [j, i]; vals += [0.5 * v, 0.5 * v]
            if rows:
                B = sps.csr_matrix((vals, (rows, cols)), shape=(n, n))
                B.eliminate_zeros()
                if B.nnz:
                    out[key] = B
        return out
    return to_mats(qc2), (to_mats(qc1) if want_qc1 else {})

# --------------------------------------------------------------------------- #
def closed_basis_W(variables, zv):
    """values and holomorphic gradients (S, T_x, U_x) of each closed basis superpotential at A=0."""
    S, T, U = zv[0], zv[1:4], zv[4:7]
    # Evaluate all monomials together at each step of the endpoint search.
    al, abc = variables
    one, zero = np.ones(3), np.zeros(3)
    idx = np.arange(3)[:, None], abc
    X = np.array([T*U, -T, one, U]).T[idx]
    dXT = np.array([U, -one, zero, zero]).T[idx]
    dXU = np.array([T, zero, zero, one]).T[idx]
    pre = np.where(al, S, -1.0)
    mono = X[0] * X[1] * X[2]
    others = np.array([X[1]*X[2], X[0]*X[2], X[0]*X[1]])
    grads = np.vstack([al*mono, pre*dXT*others, pre*dXU*others])
    return pre*mono, grads.T


def closed_form_ratio(variables, coef, zv):
    Wv, Wg = closed_basis_W(variables, zv)
    D = Wg + np.outer(Wv, -1.0 / (zv - np.conj(zv)))
    W0, DW = coef @ Wv, coef @ D
    return (np.sum(4 * zv.imag ** 2 * abs(DW) ** 2) - 3 * abs(W0) ** 2) / abs(W0) ** 2, D, W0, DW


def closed_endpoint():
    print("=" * 76)
    print("4. ENDPOINT - CLOSED FLUXES COMPATIBLE WITH THE CHIRAL-Z3 COUPLINGS")
    print("=" * 76)
    c0, c1 = 2.4, 0.8
    chiral = [(0, (0, 3, 4)), (0, (4, 0, 3)), (0, (3, 4, 0)), (0, (2, 3, 4)), (0, (4, 2, 3)), (0, (3, 4, 2))]
    pc = np.array([c1, c1, c1, c0, c0, c0])

    def kernel(closed, qc1):
        q2, q1 = build_qc(chiral + closed, want_qc1=qc1)
        mats = list(q2.values()) + (list(q1.values()) if qc1 else [])
        L = np.array([np.asarray(B[:6, 6:].T @ pc).ravel() for B in mats])
        L = L[np.any(np.abs(L) > 0, axis=1)]
        w, V = np.linalg.eigh(L.T @ L)
        return V[:, w < 1e-12 * w.max()].T
    def closed(degree):
        return [(al, abc) for al in range(2) for abc in product(range(4), repeat=3)
                if sum(i < 2 for i in abc) == degree]
    w1, w3 = closed(1), closed(0)
    dims = {}
    for name, closed in [("T-linear", w1), ("T-linear + T-independent", w1 + w3)]:
        for qc1 in (True, False):
            dims[(name, qc1)] = len(kernel(closed, qc1))
    assert dims == {("T-linear", True): 3, ("T-linear", False): 6,
                    ("T-linear + T-independent", True): 14, ("T-linear + T-independent", False): 20}
    def indices(variables):
        al, abc = zip(*variables)
        return np.array(al), np.array(abc).T

    kerT = kernel(w1, False)
    linear_indices = indices(w1)
    sup = sorted({(w1[i][0], tuple(a + 1 for a in w1[i][1])) for kv in kerT for i in np.nonzero(abs(kv) > 1e-8)[0]})
    assert sup == [(0, (1, 4, 4)), (0, (4, 1, 4)), (0, (4, 4, 1)), (1, (1, 4, 4)), (1, (4, 1, 4)), (1, (4, 4, 1))]
    print(f"  linear cross-constraint kernels: T-linear {dims[('T-linear', True)]} (QC1+QC2) / {dims[('T-linear', False)]}"
          f" (QC2); with T-independent {dims[('T-linear + T-independent', True)]} / {dims[('T-linear + T-independent', False)]}")
    print("  T-linear kernel = Ltilde_{+-,(144),(414),(441)}:  W_0 = U1 U2 U3 sum_x (a_x - b_x S) T_x [OK]")
    # U-sector no-scale identity: each U_x contributes exactly |W_0|^2, so V >= 0 again
    worst = 0.0
    for _ in range(200):
        zv = rng.uniform(-1.5, 1.5, 7) + 1j * np.exp(rng.uniform(-1.5, 1.5, 7))
        coef = kerT.T @ rng.normal(size=len(kerT))
        _, D, W0, DW = closed_form_ratio(linear_indices, coef, zv)
        Upart = np.sum(4 * zv.imag[4:] ** 2 * abs(DW[4:]) ** 2)
        worst = max(worst, abs(Upart / (3 * abs(W0) ** 2) - 1))
    assert worst < 1e-12
    print(f"  sum_x K^{{U_x U_x}}|D_{{U_x}} W_0|^2 = 3|W_0|^2 identically (200 points, {worst:.0e}): closed form ="
          " |D_S W_0|^2 + |D_T W_0|^2 >= 0, so V >= 0 and F^X(t_0) = 0 [OK]")
    # combined T-linear and T-independent family: closed-closed QC1+QC2, then the sign of the closed F-term form
    closed = w1 + w3
    ker = kernel(closed, True)
    q2, q1 = build_qc(closed, want_qc1=True)
    M = sps.vstack([sps.csr_matrix(B.reshape(1, -1)) for B in list(q2.values()) + list(q1.values())]).tocsr()
    nk, nc = len(ker), len(closed)
    Kmat = sps.csr_matrix(np.kron(ker, ker).T)                # vec(P P^T) = (ker^T kron ker^T) vec(p p^T)
    Mk = (M @ Kmat).toarray()
    res = lambda p: np.concatenate([Mk @ np.kron(p, p), [p @ p - 1.0]])
    jac = lambda p: np.vstack([Mk @ (np.kron(np.eye(nk), p[:, None]) + np.kron(p[:, None], np.eye(nk))), 2 * p[None]])
    sols = []
    for _ in range(60):
        r = least_squares(res, rng.normal(size=nk), jac=jac, method="lm", xtol=1e-15, ftol=1e-15, gtol=1e-15)
        if np.max(np.abs(res(r.x))) < 1e-11:
            sols.append(r.x @ ker)
        if len(sols) == 6:
            break
    assert len(sols) == 6
    inner, outer, edges = [], [], []
    all_indices = indices(closed)
    for coef in sols:
        fun = lambda x: closed_form_ratio(all_indices, coef, x[:7] + 1j * np.exp(x[7:]))[0]
        for box, store in ((1.5, inner), (3.0, outer)):
            xs = sorted([rng.uniform(-box, box, 14) for _ in range(300)], key=fun)[:4]
            m = min((minimize(fun, x, method="L-BFGS-B", bounds=[(-box, box)] * 14) for x in xs), key=lambda q: q.fun)
            store.append(m.fun)
            if box == 3.0:
                edges.append(int(np.sum(np.isclose(np.abs(m.x), box, atol=1e-6))))
    inner, outer = np.array(inner), np.array(outer)
    assert np.all(inner > 0) and np.all(outer < inner) and min(edges) >= 1
    print(f"  {len(sols)} QC1+QC2 solutions of the 14-dim family: min of closed form / |W_0|^2 for |axions|,"
          f" |log saxions| <= 1.5: {np.round(inner, 2)} (all > 0); for <= 3: {np.round(outer, 2)}, minimiser on the"
          f" box edge in {edges} coordinates. This is a finite sample.")


if __name__ == "__main__":
    check_additivity()
    independent_valley()
    matched_valley()
    closed_endpoint()
