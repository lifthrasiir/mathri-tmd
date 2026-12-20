"""Enumerate the exact cases of compoundnf(x, n) = (1+x)^n.

Write 1+x = a*2^k with a odd. For n >= 2 the result a^n * 2^(k*n) lies on a rounding boundary (a binary32
value or a midpoint, subnormals included) only if a^n < 2^25. For n <= -1 it is dyadic only if a = 1.
n = 0 and n = 1 are left out: compoundnf handles them directly, and n = 1 alone has a huge number of exact cases.

Output lines:
    P x k          1+x = 2^k: (1+x)^n = 2^(k*n) for every n; on a boundary iff -150 <= k*n <= 127
    E x n kind     a > 1: (1+x)^n is exactly a binary32 value (kind = rep) or a midpoint (kind = mid)
"""
import argparse
import re
from fractions import Fraction


def is_f32(v: Fraction) -> bool:
    """v is a finite binary32 value (subnormals included)."""
    if v == 0:
        return True
    d = v.denominator
    if d & (d - 1):
        return False
    m, e = abs(v.numerator), -(d.bit_length() - 1)     # |v| = m * 2^e
    while m % 2 == 0:
        m //= 2
        e += 1
    top = e + m.bit_length() - 1                        # exponent of the leading bit
    return m.bit_length() <= 24 and e >= -149 and top <= 127


def boundary_kind(A: int, E: int):
    """r = A*2^E with A odd > 0. Return 'rep' or 'mid' if r is a binary32 value or a midpoint, else None."""
    top = E + A.bit_length() - 1        # floor(log2 r)
    if top >= 128:
        return None
    q = max(top, -126)
    s = E + 24 - q                      # Z = r * 2^(24-q) = A * 2^s
    if s < 0:
        return None
    Z = A << s
    return 'rep' if Z % 2 == 0 else 'mid'


def f32hex(v: Fraction) -> str:
    return re.sub(r'\.?0+p', 'p', float(v).hex())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('-o', '--out', required=True)
    args = ap.parse_args()
    lines = []
    # a = 1: 1+x = 2^k with x a binary32 value, k != 0.
    for k in range(-200, 200):
        if k == 0:
            continue
        x = Fraction(2) ** k - 1
        if x > -1 and is_f32(x):
            lines.append(f'P {f32hex(x)} {k}')
    # a >= 3 odd, n >= 2, a^n < 2^25.
    ne = 0
    for a in range(3, 1 << 13, 2):
        if a * a >= 1 << 25:
            break
        for k in range(-60, 60):
            x = Fraction(a) * Fraction(2) ** k - 1
            if x <= -1 or not is_f32(x):
                continue
            n = 2
            while a ** n < 1 << 25:
                kind = boundary_kind(a ** n, k * n)
                if kind:
                    lines.append(f'E {f32hex(x)} {n} {kind}')
                    ne += 1
                n += 1
    with open(args.out, 'w', newline='\n') as f:
        f.write('# exact cases of compoundnf, from tools/exact.py\n')
        f.write('\n'.join(lines) + '\n')
    print(f'{sum(l[0] == "P" for l in lines)} powers of two, {ne} other exact cases '
          f'({sum(l.endswith("mid") for l in lines)} midpoints)')


if __name__ == '__main__':
    main()
