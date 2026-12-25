#!/usr/bin/env python3
"""Exact powers, frame rescaling, inverse metric and examples in Sections 1 and 2."""
import sympy as s

t, h, M = s.symbols("t theta M", real=True)
T = t/2 + s.I*h
Vstar = 3*M**2*(1-1/t)**2/4


def check(expr):
    assert s.factor(expr) == 0, expr


def norm(z):
    return s.expand(z*s.conjugate(z))

def polynomial():
    x, x0 = s.symbols('x x0', positive=True)
    for degree in range(1, 9):
        for power in range(1, degree+1):
            f = x**(degree-power)*(x**power-x0**power)
            check(f**2/x**(2*degree)-(1-(x0/x)**power)**2)
    # Rescale stabiliser in ordinary Cecotti. The same on-ray weights
    # can instead describe an exactly equivalent theory.
    check((norm(T)*3/t).subs(h, 0)-3*t/4)
    check(norm(3*M*T*(T-s.Rational(1, 2)))/(t**3*3*norm(T)/t)
          -Vstar-3*M**2*h**2/t**2)
    print("36 polynomial examples and the frame rescaling verified.")


def spectators():
    # Allow g_{X Cbar}=b on C=0, K_0=-3 log t, tune the Schur complement.
    b = s.Symbol("b", real=True)
    metric = s.Matrix([[3/t**2, b], [b, 3/t+b**2*t**2/3]])
    check(metric.inv()[1, 1]-t/3)
    check(metric.inv()[0, 1]+b*t**3/9)
    # Positive affine sum: slack in the exact-square condition for two
    # components is the complex Gram determinant plus the imaginary part.
    a, b, c, d = (u+s.I*v for u,v in zip(s.symbols('a:d', real=True),
                                           s.symbols('A:D', real=True)))
    inner = a*b.conjugate()+c*d.conjugate()
    check((norm(a)+norm(c))*(norm(b)+norm(d))-s.re(inner)**2
          -norm(a*d-b*c)-s.im(inner)**2)
    print("Inverse metric mixing and the two-component identity verified.")


def disk_and_matter():
    y, yb, p = s.symbols('y yb phi', real=True)
    K = -2*s.log(1-y*yb)
    check(K.diff(y, yb).subs(yb, y)-2/(1-y**2)**2)
    u = s.exp(p)
    check((y**2/(1+y)**2).subs(y, (u-1)/(u+1))-(1-1/u)**2/4)
    print("The disk example gives alpha = 2/3 at fixed dilaton.")
    mass = s.exp(-p/s.sqrt(6))
    check(s.diff(s.log(mass), p) + 1/s.sqrt(6))
    print("Constant Jordan mass gives y = -1/sqrt(6).")


if __name__ == "__main__":
    polynomial()
    spectators()
    disk_and_matter()
