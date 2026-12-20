"""Univariate functions known to the search, as maps of arb power series.

Each entry takes an ``arb_series`` ``s`` (a point or a ball plus higher-order
terms) and returns the series of ``f(s)``. The generator uses it three ways:
value enclosures over balls (length 1), Taylor coefficients at a point, and
Lagrange remainder bounds (coefficients over a ball). The verifier uses it for
exact values. Adding a function is one line here, as long as python-flint
offers the series operations it needs.
"""
from flint import arb, arb_series, ctx

def _ln2():  # recomputed each time so that it follows the working precision
    return arb(2).log()


def _ln10():
    return arb(10).log()


def _cbrt(s):
    return (s.log() / 3).exp()


FUNCS = {
    "exp": lambda s: s.exp(),
    "exp2": lambda s: (s * _ln2()).exp(),
    "exp10": lambda s: (s * _ln10()).exp(),
    "expm1": lambda s: s.exp() - 1,
    "log": lambda s: s.log(),
    "log2": lambda s: s.log() / _ln2(),
    "log10": lambda s: s.log() / _ln10(),
    "log1p": lambda s: (1 + s).log(),
    "sin": lambda s: s.sin(),
    "cos": lambda s: s.cos(),
    "tan": lambda s: s.tan(),
    "sinh": lambda s: (s.exp() - (-s).exp()) / 2,
    "cosh": lambda s: (s.exp() + (-s).exp()) / 2,
    "atan": lambda s: s.atan(),
    "asin": lambda s: s.asin(),
    "acos": lambda s: s.acos(),
    "cbrt": _cbrt,  # positive inputs only
}


def series(name, x0, h, length):
    """Coefficients c_j of f(x0 + h*u) = sum c_j u^j, j < length (arb balls)."""
    if ctx.cap < length:  # python-flint silently truncates series at ctx.cap (default 10)
        ctx.cap = length
    c = FUNCS[name](arb_series([x0, h], prec=length)).coeffs()[:length]
    return c + [arb(0)] * (length - len(c))  # only an exactly vanishing tail is dropped


def value(name, x):
    """f(x) as an arb ball (x may be a ball)."""
    c = FUNCS[name](arb_series([x], prec=1)).coeffs()
    return c[0] if c else arb(0)  # an exact zero series has no coefficients
