# Toy-scale check of the "N-collapse + t-interval candidates + divisor check" scheme.
# Z = 2^P (1+x)^n, x = t*u, u = 2^(e-pt+1), t in [2^(pt-1), 2^pt), 1 <= n < 2^b.
# Boundaries: multiples of 1/2 (floats + midpoints). Hit: dist(Z, Z/2) < tau.
import math, sys
P, pt, b, Tt = 10, 8, 12, 11
tau = 2.0 ** -Tt
T0, T1 = 1 << (pt - 1), 1 << pt
NMAX = 1 << b

def dist(z):  # distance to nearest multiple of 1/2, within binade [2^P, 2^(P+1))
    w = 2 * z
    return abs(w - round(w)) / 2

def scaled(yv):  # bring 2^P e^y into [2^P, 2^(P+1))
    q = math.floor(yv / math.log(2))
    return math.ldexp(math.exp(yv - q * math.log(2)), P)

for e in range(-22, -12):
    u = 2.0 ** (e - pt + 1)
    # brute force
    hits = set()
    for t in range(T0, T1):
        l = math.log1p(t * u)
        for n in range(1, NMAX):
            y = n * l
            if y < 2.0 ** -(P + 1):
                continue
            if dist(scaled(y)) < tau:
                hits.add((n, t))
    # N-collapse: for each N, value range over real t in allowed range
    cand = 0
    found = set()
    for N in range(T0, (NMAX - 1) * (T1 - 1) + 1):
        tlo = max(T0, N / (NMAX - 1)); thi = T1 - 1
        if tlo > thi:
            continue
        ys = [(N / tt) * math.log1p(tt * u) for tt in (tlo, thi)]  # y monotone in t
        if max(ys) < 2.0 ** -(P + 1):
            continue
        z0, z1 = scaled(ys[0]), scaled(ys[1])
        lo, hi = min(z0, z1) - tau, max(z0, z1) + tau
        # does [lo,hi] contain a multiple of 1/2 ?
        if math.floor(2 * hi) < math.ceil(2 * lo):
            continue
        cand += 1
        for t in range(math.ceil(tlo), thi + 1):  # divisor check (toy: trial division)
            if N % t == 0:
                n = N // t
                y = n * math.log1p(t * u)
                if y >= 2.0 ** -(P + 1) and dist(scaled(y)) < tau:
                    found.add((n, t))
    pred = 2.0 ** (P + 2 * e + 2 * b + pt) + 2.0 ** (b + pt) * 2 * tau * 2 ** 0  # rough
    print(f"e={e:4d} hits={len(hits):5d} found={len(found):5d} missing={len(hits - found)} "
          f"extra={len(found - hits)} cand={cand:8d} log2cand={math.log2(max(cand,1)):6.2f} "
          f"pred_corr=2^{P+2*e+2*b+pt}", flush=True)
