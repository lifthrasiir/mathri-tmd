"""Reduced-scale check of the pair count and the x-side hit-count heuristic.
Floats: P-bit significands, exponents in [-E, E); boundaries: (P+1)-bit J (floats and midpoints).
For every boundary M != 1 and every n != 0 with M^n in range, the x-side relative distance of M^n
to the nearest float is computed exactly with integers (Fraction-free: compare J^n*2^s with X)."""
import math, sys
P = int(sys.argv[1]) if len(sys.argv) > 1 else 10
E = int(sys.argv[2]) if len(sys.argv) > 2 else 24
NMAX = 1 << 40
pairs = 0
hist = {}
# boundaries M = J*2^(q-P), J in [2^P, 2^(P+1)), M in [2^-E, 2^E)
for q in range(-E, E):
    for J in range(1 << P, 1 << (P + 1)):
        if q == 0 and J == 1 << P:
            continue  # M = 1
        L = math.log2(J) + q - P
        for sgn in (1, -1):
            n = sgn if sgn < 0 else 2
            while abs(n) <= NMAX:
                y = n * L
                if not (-E <= y < E):
                    break
                # exact: M^n = J^n * 2^(n(q-P)) (n>0) or 2^(-|n|(q-P)) / J^|n|
                e = math.floor(y)  # x-binade (approx; fix below)
                if n > 0:
                    num, den = J ** n, 1
                    sh = n * (q - P)
                else:
                    num, den = 1, J ** (-n)
                    sh = n * (q - P)
                # value = num/den * 2^sh ; scale to X-units: X = value * 2^(P-1-e)
                s = sh + P - 1 - e
                if s >= 0:
                    num <<= s
                else:
                    den <<= -s
                # make sure num/den in [2^(P-1), 2^P)
                while num < den << (P - 1):
                    num <<= 1
                while num >= den << P:
                    den <<= 1
                X = (2 * num + den) // (2 * den)  # nearest integer
                d = abs(num - X * den)  # distance * den
                if d == 0:
                    k = 999
                else:
                    # x-side relative distance ~ d/(den*X)
                    k = math.floor(-math.log2(d / (den * X)))
                hist[k] = hist.get(k, 0) + 1
                if k != 999 and k >= 2*P+4: print('   deep', J, q, n, k)
                pairs += 1
                n += sgn
print(f"P={P} E={E}: pairs 2^{math.log2(pairs):.2f}")
EX = 2 ** (P - 1) / math.log(2)
cum = 0
for k in sorted(hist, reverse=True):
    cum += hist[k] if k != 999 else 0
    pred = pairs * 2 * EX * 2.0 ** -k
    if k >= P + 2:
        print(f"  dist < 2^-{k}: {cum} (pred {pred:.1f})" if k != 999 else f"  exact: {hist[k]}")
