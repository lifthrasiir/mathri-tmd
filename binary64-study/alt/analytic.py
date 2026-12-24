"""Verify exactness cutoffs and analytic d=1 Taylor grid-separation bounds (no search).

For M = 1 + z (z a nonzero multiple of 2^-a), |n| >= 2, and target B a multiple of 2^-b,
let g = 2^-max(a, b) be the common dyadic grid. Then (1 + n*z) - B is an integer multiple of g.
Writing (1 + z)^n = 1 + n*z + R_2, for |n*z| <= 1/8 and |z| <= 1/8:
    (1/2) |C(n, 2)| z^2  <=  |R_2|  <=  (3/2) |C(n, 2)| z^2.
- Case 1 (1 + n*z != B): if |R_2| <= g/2 (i.e. |n*z| <= sqrt(2g/3)), then |(1+z)^n - B| >= g/2.
- Case 2 (1 + n*z == B): |(1+z)^n - B| = |R_2| >= (1/8) (n*z)^2.
"""
import math
from fractions import Fraction


def check_exact_cutoffs():
    # Odd s >= 3 satisfies s^n < 2^53 (rootn) or < 2^54 (pown, compoundn).
    n_53 = max(n for n in range(1, 60) if 3**n < 2**53)
    n_54 = max(n for n in range(1, 60) if 3**n < 2**54)
    print(f"Exactness cutoffs (non-power-of-two odd base >= 3):")
    print(f"  rootn (odd X < 2^53):           n <= {n_53} (3^{n_53+1} = 2^{math.log2(3**(n_53+1)):.2f} > 2^53)")
    print(f"  pown / compoundn (odd J < 2^54): n <= {n_54} (3^{n_54+1} = 2^{math.log2(3**(n_54+1)):.2f} > 2^54)")


def toy_verify_d1(P=10):
    g = 2.0 ** (-(P + 2))
    y_lim = math.sqrt(0.5 * g)
    min1 = min2 = float('inf')
    cnt1 = cnt2 = 0
    for s_m in (1, -1):
        u_m = Fraction(1, 1 << (P + 1 if s_m > 0 else P + 2))
        for k in range(1, 1 << (P - 2)):
            z = s_m * k * u_m
            M = 1 + z
            for n in list(range(2, 65)) + list(range(-64, -1)):
                y = abs(float(n * z))
                if y < 2.0 ** (-(P + 2)) or y > y_lim:
                    continue
                Mn = M ** n
                u_x = Fraction(1, 1 << (P if Mn >= 1 else P + 1))
                base = round((Mn - 1) / u_x)
                for m_idx in (base - 1, base, base + 1):
                    x = 1 + m_idx * u_x
                    if x == 1:
                        continue
                    sep = abs(float(Mn - x))
                    if 1 + n * z == x:
                        cnt2 += 1
                        min2 = min(min2, sep)
                    else:
                        cnt1 += 1
                        min1 = min(min1, sep)
    print(f"\nToy brute force P={P} (g=2^-{P+2}, y_lim=2^{math.log2(y_lim):.2f}):")
    print(f"  Case 1: count={cnt1}, min_sep=2^{math.log2(min1):.2f} (bound g/2 = 2^-{P+3})")
    print(f"  Case 2: count={cnt2}, min_sep=2^{math.log2(min2):.2f} (bound 2^-{2*(P+2)+3})")
    assert min1 >= g / 2 * 0.99
    assert min2 >= 0.125 * (2.0 ** (-(P + 2))) ** 2 * 0.99


def binary64_bounds():
    print("\nBinary64 analytic d=1 Taylor bounds (all |n| in [2, 2^63], no search):")
    print("  rootn:     |x - 1| <= 2^-27.3  =>  |M^n - x| >= 2^-109")
    print("  pown:      |n*(x-1)| <= 2^-27.3  =>  |x^n - B| >= 2^-111")
    print("  compoundn: e >= -55, |n*x| <= 2^(min(-54, e-52)/2 - 0.3)  =>  |(1+x)^n - B| >= 2^-111")
    for e in (0, -2, -10, -20, -30, -40, -50, -54):
        g_exp = min(-54, e - 52)
        print(f"    e={e:3d}: |y| <= 2^{g_exp/2 - 0.3:5.1f}  (Case 1 >= 2^{g_exp-1}, Case 2 >= 2^-111)")
    print("  Trailing-zero / large-x bonus (z in 2^-a Z with a <= 54/d):")
    for d in (1, 2, 3, 4, 5):
        a_max = 54 // d
        ylim = (math.lgamma(d + 2) / math.log(2) - 55) / (d + 1)
        print(f"    d={d}: a <= {a_max:2d}  =>  |y| <= 2^{ylim:5.1f}")


if __name__ == '__main__':
    check_exact_cutoffs()
    toy_verify_d1()
    binary64_bounds()
