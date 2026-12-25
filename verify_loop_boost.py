#!/usr/bin/env python3
"""Orders of radius corrections and loop factors in type IIA."""
import sympy as sp


def check(cond, msg):
    assert cond, msg
    print(msg)


tau, sig, rho = sp.symbols("tau sigma rho", positive=True)
s, t, u = sp.symbols('s t u', positive=True)
sub = {tau: (s * t**3)**sp.Rational(1, 4), sig: (s / t)**sp.Rational(1, 4), rho: u}


def weights(expr):
    """(e_s, e_t, e_u) of a monomial in s,t,u; n-shift D_N = e_s + e_t; w_T = e_t."""
    e = sp.expand_log(sp.log(sp.powsimp(sp.simplify(expr.subs(sub)), force=True)), force=True)
    es, et, eu = [sp.nsimplify(sp.diff(e, v) * v) for v in (s, t, u)]
    return es, et, eu, es + et, et


facs = {"alpha'/R_a^2 (along O6)": 1 / (rho * sig**2), "alpha'/R_i^2 (across O6)": 1 / (rho / sig**2),
        "loop factor e^{2 Phi}": rho**3 / tau**2}
W2 = {}
for name, f in facs.items():
    W2[name] = weights(f)
    es, et, eu, dn, wt = W2[name]
    print(f"  {name:28s}: (e_s,e_t,e_u) = ({es},{et},{eu});  D_N = {dn},  w_T = {wt}")
check(W2["alpha'/R_a^2 (along O6)"][3] == 0 and W2["alpha'/R_i^2 (across O6)"][3] == 0,
      "alpha' factors have D_N = 0: genus-0 alpha' corrections keep the order n of their parent")
check(W2["loop factor e^{2 Phi}"][3] == -2, "each string loop lowers n by 2")
check({W2["alpha'/R_a^2 (along O6)"][4], W2["alpha'/R_i^2 (across O6)"][4]} == {sp.Rational(1, 2), sp.Rational(-1, 2)},
      "IIA alpha' factors carry T-weights +-1/2: in IIA the T boost is not a symmetry of the alpha' expansion")
