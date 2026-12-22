"""Pair counts and cost model for a binary64 pown TMD search, adapted from rootn/count.py.

Inputs x = t*2^(q-52), t in [2^52, 2^53), x != 1 (x > 0; the sign of x only flips the result).
Pairs (x, n): n != 0, 1, |n| <= 2^63, x^n in [2^-1075, 2^1024).
Boundaries are 54-bit (floats and midpoints): Z = 2^53 * x^n / 2^q' in [2^53, 2^54), metric |Z - round Z|.
"""
import math, sys

LO, HI = 1075.0, 1024.0
NMAXI = 2.0**63
J_AVG = 2**53.5
C2 = 2**50.4          # rootn's 2^49.4 for 53-bit targets, doubled for 54-bit boundaries
NLIM = float(sys.argv[1]) if len(sys.argv) > 1 else None   # optional: only |n| > NLIM


def nranges(L):
    if L > 0:
        return min(HI / L, NMAXI - 1), min(LO / L, NMAXI)
    return min(LO / -L, NMAXI - 1), min(HI / -L, NMAXI)


buckets = []
for side, ulp in ((+1, 2.0**-52), (-1, 2.0**-53)):
    for i in range(1, 2**12 + 1):
        buckets.append((math.log1p(side * i * ulp) / math.log(2), 1.0))
    lo, imax, r = 2.0**12 + 1, (2.0**52 - 1 if side > 0 else 2.0**52), 1.002
    while lo < imax:
        hi = min(lo * r, imax + 1)
        buckets.append((math.log1p(side * math.sqrt(lo * hi) * ulp) / math.log(2), hi - lo))
        lo = hi
for k in list(range(1, 1024)) + list(range(-1074, -1)):
    for s in range(64):
        buckets.append((k + (s + 0.5) / 64, 2.0**52 / 64))

tot, oct_pairs = 0.0, {}
for L, w in buckets:
    for cnt in nranges(L):
        k = 0
        while 2.0**k <= cnt:
            c = min(cnt, 2.0**(k + 1) - 1) - 2.0**k + 1
            if k == 0:
                c -= 1          # n = 1 is exact
            oct_pairs[k] = oct_pairs.get(k, 0) + w * c
            tot += w * c
            k += 1
print(f"total pairs (x, n), x > 0, x != 1, n != 0, 1: 2^{math.log2(tot):.2f}")
for m in (40, 47, 50, 60):
    print(f"  list at m = {m}: 2^{math.log2(tot * 2 * 2.0**-m):.2f}")
print(f"  heuristic worst m: {math.log2(tot * 2):.2f}")

rows, tb = [], 0.0
print("\nper |n|-octave k: pairs, per-n Lefevre, per-x merged, best (log2 lattice ops)")
for k in sorted(oct_pairs):
    n, pairs = 2.0**(k + 0.5), oct_pairs[k]
    nvals = 2 * 2.0**k
    s_n = pairs / nvals
    if k <= 11:
        s_n = min(s_n, 2.0**52)          # x -> 2x multiplies x^n by 2^n: one binade per n
    xh2 = J_AVG * (n / 2**52.5)**2
    pn = nvals * s_n / max(1.0, xh2**(-1 / 3))
    pm = pairs / 2.0**k * min(2.0**k, (2.0**k * C2)**(1 / 3))
    best = min(pn, pm, pairs * 2**-7)    # a walk step = 2^-7 lattice op
    if pairs <= 0: continue
    rows.append((k, pairs, best))
    tb += best
    if k % 4 == 0 or k >= 52:
        print(f"  k={k:2d}: 2^{math.log2(pairs):6.2f}  {math.log2(pn):6.2f} {math.log2(pm):6.2f}  2^{math.log2(best):.2f}")
print(f"total best: 2^{math.log2(tb):.2f} lattice ops (x 2^7 = 2^{math.log2(tb)+7:.2f} walk-step units)")
for lo_k, hi_k in ((0, 10), (11, 43), (44, 52), (53, 63), (11, 52)):
    p = sum(r[1] for r in rows if lo_k <= r[0] <= hi_k)
    c = sum(r[2] for r in rows if lo_k <= r[0] <= hi_k)
    print(f"  |n| in [2^{lo_k}, 2^{hi_k + 1}): pairs 2^{math.log2(p):.2f}, best 2^{math.log2(c):.2f} ops")
