"""Population and cost model for the compoundnf(x, n) search.

For every binary32 x (sampled within each binade) it counts:
  - pairs: the n with |n| <= 2^B whose result is neither saturated nor trivial (|n*log1p(x)| >= 2^-26).
    These pairs number about 2^(1-m)*pairs cases with m >= T, so the heuristic worst case is m_max ~ log2(pairs)+1.
  - walk cost: one step per pair.
  - sweep cost: one J-step per boundary significand J in [2^24, 2^25) that a reachable boundary uses.
    All output binades q share the J loop.
Each x goes to the cheaper kernel, with a sweep J-step counted as C walk steps.
"""
import argparse
import math

LN2 = math.log(2)
Y_HI = 128 * LN2        # r < 2^128
Y_LO = 150 * LN2        # r >= 2^-150 (the midpoint below the smallest subnormal)
TRIV = 2.0 ** -26


def nbound(y):
    """Boundaries strictly between 1 and e^y (|y| up to saturation), half-ulp grid."""
    a = abs(y) / LN2
    k = math.floor(a)
    if y > 0:
        return 2 ** 24 * (k + 2 ** (a - k) - 1)
    return 2 ** 24 * k + 2 ** 25 * (1 - 2 ** -(a - k))


def model(B, C, S=16):
    N = 2.0 ** B
    pairs = walk = sweep = 0.0
    for sx in (1, -1):
        for e in range(-149, 128):
            for s in range(S):
                x = sx * (1 + (s + 0.5) / S) * 2.0 ** e
                if x <= -1:
                    continue
                al = abs(math.log1p(x))
                w = 2.0 ** 23 / S
                np_ = js = 0.0
                for ylim in (Y_HI, -Y_LO):          # the r > 1 side and the r < 1 side
                    ymax = min(N * al, abs(ylim))
                    if ymax <= TRIV:
                        continue
                    np_ += (ymax - TRIV) / al
                    js = max(js, min(2.0 ** 24, nbound(math.copysign(ymax, ylim))))
                if np_ == 0:
                    continue
                pairs += w * np_
                if np_ <= C * js:
                    walk += w * np_
                else:
                    sweep += w * js
    return pairs, walk, sweep


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--B', type=int, nargs='*', default=[16, 24, 32, 40, 48, 63], help='bounds |n| <= 2^B')
    ap.add_argument('--C', type=float, default=4.0, help='cost of a sweep J-step in walk steps')
    ap.add_argument('--T', type=int, default=68, help='threshold for the case count')
    args = ap.parse_args()
    lg = lambda v: f'2^{math.log2(v):5.1f}' if v > 0 else '      0'
    print(f'  B   pairs     m_max  cases(m>={args.T})  walk steps  sweep J-steps')
    for B in args.B:
        p, w, s = model(B, args.C)
        print(f'{B:3d}  {lg(p)}  {math.log2(p) + 1:5.1f}  {lg(p * 2.0 ** (1 - args.T)):>15}  '
              f'{lg(w)}     {lg(s)}')


if __name__ == '__main__':
    main()
