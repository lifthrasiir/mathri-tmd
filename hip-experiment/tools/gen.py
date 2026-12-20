"""Generate the chunk file for one input binade of one function.

Inputs are x = sgn * t * 2^(e-53) with integer t in [2^52, 2^53), optionally
clipped to [tmin, tmax]. The binade is cut into chunks of consecutive t on
which the output binade q = floor(log2 |f(x)|) is constant. On a chunk,

    Z(t) = 2^(53-q) * |f(x)|  in [2^53, 2^54)

so half an ulp of the result is 1 and the rounding boundaries (representable
values and midpoints) are exactly the integers. Each chunk carries a
polynomial P(u) = sum c_j u^j with u = (t - t0) / 2^lgc in [0, 1/2] and
|P(u) - Z(t)| <= 2^-tol, a bound proven with arb (Lagrange remainder over a
ball). Coefficients are written in 64.64 fixed point.

Chunks are split further when q changes inside, when the degree would exceed
maxdeg, or when the coefficients would not fit the GPU's 64.64 arithmetic.
Inputs whose result overflows, is subnormal, or is not finite are excluded and
listed on X lines.

Output lines:
  F name
  E e sgn
  C t0 len q lgc deg errbits c0hi c0lo ... (c_j = c_jhi * 2^64 + c_jlo, c_jhi signed)
  X ta tb reason
"""
import argparse
import sys
import time

from flint import arb, ctx

from funcs import FUNCS, series, value

QMAX, QMIN = 1023, -1022  # normal binary64 results


def floor_log2(v):
    """floor(log2 v) for an exact positive arb."""
    m, ex = v.man_exp()
    return int(ex) + int(m).bit_length() - 1


def to_fixed(c):
    """round(c * 2^64) of the midpoint of an arb ball, as a Python int."""
    m, ex = c.mid().man_exp()
    m, ex = int(m), int(ex) + 64
    if ex >= 0:
        return m << ex
    return (m + (1 << (-ex - 1))) >> -ex


class Gen:
    def __init__(self, a):
        self.f, self.e, self.sgn = a.func, a.e, -1 if a.neg else 1
        self.sx = arb(2) ** (a.e - 53)
        self.maxdeg, self.tol, self.lgcmax = a.maxdeg, a.tol, a.lgc
        self.chunks, self.excl = [], []
        self.nsplit = 0

    def x(self, t):
        return self.sgn * t * self.sx

    def enclose(self, ta, tb):
        """An enclosure of f(x) for t in [ta, tb).

        The plain ball evaluation widens by (radius * a derivative bound), which near an extremum (cos x
        near 2*pi) cannot separate f from a power of two and would shatter the range into tiny chunks. The
        second-order mean-value form f(m) + f'(m) d + f''(X)/2 d^2 is tight there; use the intersection.
        """
        if tb - ta == 1:
            return value(self.f, self.x(ta))
        xa, xb = self.x(ta), self.x(tb - 1)
        m, r = (xa + xb) / 2, abs(xb - xa) / 2
        X = m + arb(0, r)
        v0 = value(self.f, X)
        c = series(self.f, m, r, 2)
        cb = series(self.f, X, r, 3)
        v1 = c[0] + c[1] * arb(0, 1) + cb[2] * arb(0.5, 0.5)  # d = r u, u in [-1, 1]
        if v1.is_finite():
            return v0.intersection(v1) if v0.is_finite() else v1
        return v0

    def classify(self, ta, tb):
        """('ok', q, sign of f) | ('split',) | ('excl', reason) for t in [ta, tb)."""
        prec0 = ctx.prec
        try:
            for extra in ((0,) if tb - ta > 1 else (0, 512, 4096)):
                ctx.prec = prec0 + extra
                v = self.enclose(ta, tb)
                if not v.is_finite():
                    if tb - ta == 1:
                        continue
                    return ("split",)
                lo, hi = v.abs_lower(), v.abs_upper()
                if lo <= 0 or (v.lower() < 0 < v.upper()):
                    if tb - ta == 1:
                        if v.is_zero():
                            return ("excl", "zero")
                        continue
                    return ("split",)
                q = floor_log2(lo)
                if hi >= arb(2) ** (q + 1):
                    if tb - ta == 1:
                        continue
                    return ("split",)
                if q > QMAX:
                    return ("excl", "overflow")
                if q < QMIN:
                    return ("excl", "subnormal")
                return ("ok", q, 1 if v > 0 else -1)
            v = value(self.f, self.x(ta))  # a singleton whose binade arb cannot decide: |f(x)| is likely 2^k
            return ("excl", "undecided" if v.is_finite() else "not-finite")
        finally:
            ctx.prec = prec0

    def fit(self, ta, tb, q, sf):
        """Chunk record for [ta, tb), or None when it must be split."""
        n = tb - ta
        lgc = (n - 1).bit_length() + 1  # n <= 2^(lgc-1), so u <= 1/2
        h = self.sgn * arb(2) ** (lgc + self.e - 53)
        x0 = self.x(ta)
        scale = sf * arb(2) ** (53 - q)
        L = self.maxdeg + 2
        c = [v * scale for v in series(self.f, x0, h, L)]
        # P only has to match Z at the chunk's own inputs, u in [0, umax]; the GPU may evaluate P a little
        # beyond (up to u = 1/2) for chords, which needs no accuracy there. Coefficients over the ball
        # x0 + h*[0, umax] bound the Lagrange remainder.
        umax = arb(n - 1) / arb(2) ** lgc
        xb = x0 + h * umax / 2 + arb(0, abs(h) * umax / 2)
        cb = [v * scale for v in series(self.f, xb, h, L)]
        lim = arb(2) ** -self.tol
        for deg in range(0, self.maxdeg + 1):
            rem = abs(cb[deg + 1]) * umax ** (deg + 1)
            if rem.upper() <= lim:
                break
        else:
            return None
        if any(not v.is_finite() or v.rad() > arb(2) ** -100 for v in c[:deg + 1]):
            return None
        fx = [to_fixed(v) for v in c[:deg + 1]]
        if sum(abs(v) for v in fx) >= 1 << 126:  # Horner intermediates stay below 2^62
            return None
        # independent spot check of the written polynomial against direct evaluation
        for k in {0, n // 2, n - 1}:
            u = arb(k) / arb(2) ** lgc
            P = sum((arb(v) * arb(2) ** -64 * u ** j for j, v in enumerate(fx)), arb(0))
            err = abs(P - abs(value(self.f, self.x(ta + k))) * arb(2) ** (53 - q))
            if not err.upper() <= arb(2) ** (4 - self.tol):
                raise AssertionError(f"polynomial check failed at t={ta + k}: error {err}")
        errbits = -floor_log2(rem.upper()) if rem.upper() > 0 else 999
        return (ta, n, q, lgc, deg, errbits, fx)

    def run(self, tmin, tmax):
        step = 1 << (self.lgcmax - 1)  # largest chunk, aligned
        tiles = []
        t = tmin
        while t <= tmax:
            tb = min(tmax + 1, (t // step + 1) * step)
            tiles.append((t, tb))
            t = tb
        stack = tiles[::-1]  # popped in increasing t, so chunks come out sorted
        while stack:
            ta, tb = stack.pop()
            r = self.classify(ta, tb)
            if r[0] == "ok":
                ch = self.fit(ta, tb, r[1], r[2])
                if ch is not None:
                    self.chunks.append(ch)
                    continue
                if tb - ta == 1:
                    raise RuntimeError(f"cannot fit a polynomial at t={ta}")
            elif r[0] == "excl":
                if self.excl and self.excl[-1][1] == ta and self.excl[-1][2] == r[1]:
                    self.excl[-1][1] = tb
                else:
                    self.excl.append([ta, tb, r[1]])
                continue
            m = (ta + tb) // 2
            self.nsplit += 1
            stack.append((m, tb))
            stack.append((ta, m))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("func", choices=sorted(FUNCS))
    ap.add_argument("e", type=int, help="binade: |x| in [2^(e-1), 2^e)")
    ap.add_argument("--neg", action="store_true", help="negative inputs")
    ap.add_argument("--tmin", type=lambda s: int(s, 0), default=1 << 52)
    ap.add_argument("--tmax", type=lambda s: int(s, 0), default=(1 << 53) - 1)
    ap.add_argument("--lgc", type=int, default=44, help="largest chunk is 2^(lgc-1) inputs")
    ap.add_argument("--maxdeg", type=int, default=12)
    ap.add_argument("--tol", type=int, default=48, help="polynomial error <= 2^-tol (half-ulp units)")
    ap.add_argument("--prec", type=int, default=320)
    ap.add_argument("-o", "--out", default="-")
    a = ap.parse_args()
    if not (a.maxdeg <= 16 and 2 <= a.lgc <= 60):
        ap.error("maxdeg <= 16 and 2 <= lgc <= 60")
    ctx.prec = a.prec
    tmin, tmax = max(a.tmin, 1 << 52), min(a.tmax, (1 << 53) - 1)
    g = Gen(a)
    t0 = time.time()
    g.run(tmin, tmax)
    out = sys.stdout if a.out == "-" else open(a.out, "w", newline="\n")
    print(f"# {' '.join(sys.argv[1:])}", file=out)
    print(f"F {a.func}", file=out)
    print(f"E {a.e} {g.sgn}", file=out)
    for ta, n, q, lgc, deg, errbits, fx in g.chunks:
        cs = " ".join(f"{v >> 64} {v & ((1 << 64) - 1)}" for v in fx)
        print(f"C {ta} {n} {q} {lgc} {deg} {errbits} {cs}", file=out)
    for ta, tb, why in g.excl:
        print(f"X {ta} {tb} {why}", file=out)
    if out is not sys.stdout:
        out.close()
    degs = [c[4] for c in g.chunks]
    print(f"{a.func} e={a.e} sgn={g.sgn}: {len(g.chunks)} chunks (deg {min(degs, default=0)}..{max(degs, default=0)}), "
          f"{len(g.excl)} excluded spans, {g.nsplit} splits, {time.time() - t0:.1f}s", file=sys.stderr)
    for ta, tb, why in g.excl:
        print(f"  excluded [{ta:#x}, {tb:#x}) {why}", file=sys.stderr)


if __name__ == "__main__":
    main()
