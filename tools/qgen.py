"""Parameters for qscan: the q-decomposition of one binade of sin into arithmetic progressions.

The binade [2^(e-1), 2^e) has ulp u = 2^(e-53) and inputs t u, t in [2^52, 2^53). With q a denominator of a
convergent of u/(2 pi) and delta = q u - p 2 pi (p nearest), the inputs t = 2^52 + i + j q form q progressions
along which the argument advances by delta (mod 2 pi). qscan cuts each progression into pieces of at most
NMAX = 2^14 inputs and scans each with a cubic table of differences. q is the smallest candidate (1 or a
convergent denominator) for which the Taylor remainder bound T4 = 2^118 (NMAX |delta|)^4 / 24 is at most 2^40,
in units of 2^-64 half-ulps of the result.

Output (text): fixed-point values are signed integers I meaning I * 2^-254, written in hex.
  F sin / E e / Q q / NMAX n / T4 t (a double, an upper bound)
  BASE s c          sin and cos of 2^(e-1)
  DELTA d d2h d3s   delta, delta^2/2, delta^3/6
  RU k c s          cos and sin of 2^k u, k = 0..51
  RD k c s          cos and sin of 2^k delta, k = 0..14
"""
import argparse
import math

from flint import arb, ctx

FRAC = 254
LGNMAX = 14


def fix(x):
    """round(x * 2^254) as a Python int; x is an arb ball much narrower than 2^-254."""
    v = x * arb(2) ** FRAC
    return int((v + arb(1) / 2).mid().floor().unique_fmpz())


def h(n):
    return ("-0x%x" % -n) if n < 0 else ("0x%x" % n)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("e", type=int)
    ap.add_argument("--qmin", type=int, default=1, help="skip candidates below this q (for testing the q > 1 path)")
    ap.add_argument("-o", required=True)
    a = ap.parse_args()
    e = a.e
    ctx.prec = max(1200, e + 1200)
    twopi = 2 * arb.pi()
    u = arb(2) ** (e - 53)
    nmax = 1 << LGNMAX
    # candidates: 1 and the convergent denominators of u/(2 pi), up to 2^52
    cands = [1]
    x = u / twopi
    p0, q0, p1, q1 = 0, 1, 1, 0
    for _ in range(200):
        fl = int(x.floor().unique_fmpz())
        p0, q0, p1, q1 = p1, q1, fl * p1 + p0, fl * q1 + q0
        if q1 > 1 << 52:
            break
        if q1 > 1:
            cands.append(q1)
        frac = x - fl
        if frac.contains(0):
            break
        x = 1 / frac
    for q in cands:
        if q < a.qmin:
            continue
        p = int((q * u / twopi + arb(1) / 2).floor().unique_fmpz())
        delta = q * u - p * twopi
        dd = abs(float(delta.mid()))
        t4 = 2.0**118 * (nmax * dd) ** 4 / 24
        if t4 <= 2.0**40:
            break
    else:
        raise SystemExit(f"e={e}: no q with T4 <= 2^40")
    t4 *= 1 + 2.0**-20  # slack for the double evaluation
    x0 = arb(2) ** (e - 1)
    with open(a.o, "w") as f:
        f.write(f"F sin\nE {e}\nQ {q}\nNMAX {nmax}\nT4 {t4!r}\n")
        f.write(f"BASE {h(fix(x0.sin()))} {h(fix(x0.cos()))}\n")
        f.write(f"DELTA {h(fix(delta))} {h(fix(delta * delta / 2))} {h(fix(delta ** 3 / 6))}\n")
        for k in range(52):
            g = arb(2) ** k * u
            f.write(f"RU {k} {h(fix(g.cos()))} {h(fix(g.sin()))}\n")
        for k in range(LGNMAX + 1):
            g = arb(2) ** k * delta
            f.write(f"RD {k} {h(fix(g.cos()))} {h(fix(g.sin()))}\n")
    print(f"sin e={e}: q={q} (2^{math.log2(q):.1f}), delta=2^{math.log2(dd):.1f}, T4=2^{math.log2(t4) if t4 > 0 else -999:.1f}, "
          f"progression length 2^{52 - math.log2(q):.1f}")


if __name__ == "__main__":
    main()
