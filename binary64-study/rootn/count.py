"""Pair counts and cost model for the binary64 rootn TMD on the output side.

Boundaries M = J*2^(q-53), J in [2^53, 2^54) (floats = even J, midpoints = odd J), M != 1.
Pairs (M, n): n != 0, |n| <= 2^63, M^n in [2^-1074, 2^1024).
All logs base 2 unless noted.
"""
import math

LO, HI = 1074.0, 1024.0      # x in [2^-1074, 2^1024)
NMAXI = 2.0**63
X_AVG = 2**52.5              # typical X (x significand as integer)


def nranges(L):
    """(count of n>0, count of n<0) for M with log2 M = L != 0."""
    if L > 0:
        return min(HI / L, NMAXI - 1), min(LO / L, NMAXI)
    else:
        return min(LO / -L, NMAXI - 1), min(HI / -L, NMAXI)


# --- M buckets: list of (L, weight = number of M with that L) ---------------------------
buckets = []
# near 1 above: M = 1 + i 2^-53 ; below: M = 1 - i 2^-54
for side, ulp in ((+1, 2.0**-53), (-1, 2.0**-54)):
    i = 1
    while i <= 2**12:
        buckets.append((math.log1p(side * i * ulp) / math.log(2), 1.0))
        i += 1
    lo = 2.0**12 + 1
    imax = 2.0**53 if side < 0 else 2.0**53 - 1
    r = 1.002
    while lo < imax:
        hi = min(lo * r, imax + 1)
        mid = math.sqrt(lo * hi)
        buckets.append((math.log1p(side * mid * ulp) / math.log(2), hi - lo))
        lo = hi
# far binades: M in [2^k, 2^(k+1)), k != 0, -1 ; 2^53 boundaries each, sample 64 sub-buckets
for k in list(range(1, 1025)) + list(range(-1076, -1)):
    for s in range(64):
        L = k + (s + 0.5) / 64
        buckets.append((L, 2.0**53 / 64))

tot = 0.0
oct_pairs = {}
for L, w in buckets:
    a, b = nranges(L)
    tot += w * (a + b)
    for cnt in (a, b):
        # tally n in [1, cnt] by octave
        k = 0
        while 2.0**k <= cnt:
            c = min(cnt, 2.0**(k + 1) - 1) - 2.0**k + 1
            oct_pairs[k] = oct_pairs.get(k, 0) + w * c
            k += 1
print(f"total pairs (M,n), M != 1: 2^{math.log2(tot):.2f}")
near = sum(w * sum(nranges(L)) for L, w in buckets if abs(L) < 1)
print(f"  of which |log2 M| < 1 (M in (1/2,2)): 2^{math.log2(near):.2f}; far: 2^{math.log2(tot-near):.2f}")

# distinct (J, n) instances for |n| <= 2098: M-binades collapse (theta depends on J only)
coll = 0.0
for k in range(0, 12):
    pass

print("\nper |n|-octave k: pairs (both signs of n)")
for k in sorted(oct_pairs):
    if k % 4 == 0 or k > 60:
        print(f"  k={k:2d}: 2^{math.log2(oct_pairs[k]):.2f}")

# --- heuristic hit counts ----------------------------------------------------------------
# x-side: P(nearest binary64 within relative tau of M^n) ~ 2*tau*X, X log-uniform in [2^52,2^53)
EX = 2**52 / math.log(2)     # E[X] for log-uniform X
print("\nx-side threshold: list size ~ pairs * 2*tau*E[X]")
for T in (100, 104, 108, 112, 116, 120, 124):
    print(f"  tau = 2^-{T}: 2^{math.log2(tot * 2 * EX * 2.0**-T):.2f}")
print(f"  heuristic worst x-side distance: 2^-{math.log2(tot*2*EX):.2f}")

# v-side metric m: |Z - J| < 2^-m <=> x-side tau = |n| 2^-m / J  -> sum over pairs |n|/J
sv = 0.0
for L, w in buckets:
    a, b = nranges(L)
    J = 2.0**53 * 2**((L % 1.0))  # J for this M
    sv += w * (a * a / 2 + b * b / 2) / J
print("v-side metric m (Z-units): list size ~ 2*E[X]*sum|n|/J * 2^-m")
for m in (64, 80, 100, 120):
    print(f"  m = {m}: 2^{math.log2(2*EX*sv) - m:.2f} (capped by saturation for m<~63)")
print(f"  heuristic worst m: {math.log2(2*EX*sv):.2f}")

# --- cost model ---------------------------------------------------------------------------
# per-n Lefevre (linear): amortization A = (X h^2)^(-1/3), h = |n|/J ; SLZ ideal: (X h^2)^(-1/2)
# per-M theta-merged: samples N in an n-subrange, windows = (N * C2)^(1/3), C2 = 2^49.4
# (Lefevre) or N * c2^(-1/2) samples/window (ideal SLZ).
C2 = 2**49.4
print("\ncost per |n|-octave (log2 lattice ops): per-n Lin, per-n SLZ*, per-M Lin, per-M SLZ*, best")
totbest = {"lin": 0.0, "slz": 0.0}
rows = []
for k in sorted(oct_pairs):
    n = 2.0**(k + 0.5)
    # per-n: samples per n ~ pairs_in_octave / (#n values = 2*2^k); for k <= 11 collapse to 2^53 J's
    pairs = oct_pairs[k]
    nvals = 2 * 2.0**k
    s_n = pairs / nvals
    if k <= 11:
        s_n = min(s_n, 2.0**53)
    xh2 = X_AVG * (n / 2**53.5)**2
    An_lin = max(1.0, xh2**(-1 / 3))
    An_slz = max(1.0, xh2**(-1 / 2))
    pn_lin = nvals * s_n / An_lin
    pn_slz = nvals * s_n / An_slz
    # per-M: Ms that have n in this octave: count = pairs / 2^k (each such M contributes ~2^k n per sign)
    # windows per (M, sign) for 2^k samples
    nM = pairs / (2.0**k)
    w_lin = min(2.0**k, (2.0**k * C2)**(1 / 3))
    w_slz = min(2.0**k, max(1.0, 2.0**k / max(1.0, 2.0**k * 2**-25.2)))
    pm_lin = nM * w_lin
    pm_slz = nM * w_slz
    best_lin = min(pn_lin, pm_lin)
    best_slz = min(pn_slz, pm_slz)
    totbest["lin"] += best_lin
    totbest["slz"] += best_slz
    rows.append((k, pairs, pn_lin, pn_slz, pm_lin, pm_slz, best_lin))
    print(f"  k={k:2d} pairs 2^{math.log2(pairs):5.2f}: {math.log2(pn_lin):6.2f} {math.log2(pn_slz):6.2f} "
          f"{math.log2(pm_lin):6.2f} {math.log2(pm_slz):6.2f}  best-lin 2^{math.log2(best_lin):.2f}")
print(f"total best (linear): 2^{math.log2(totbest['lin']):.2f} ops; (ideal SLZ): 2^{math.log2(totbest['slz']):.2f}")
for lim in (52, 54, 56):
    print(f"octaves with best-lin <= 2^{lim}... cumulative feasible split:")
    cum = 0.0
    lowk = [r for r in rows]
    # greedy from both ends
    lo_i, hi_i = 0, len(rows) - 1
    while lo_i <= hi_i:
        a, b = rows[lo_i][6], rows[hi_i][6]
        if a <= b:
            if cum + a > 2**lim: break
            cum += a; lo_i += 1
        else:
            if cum + b > 2**lim: break
            cum += b; hi_i -= 1
    if lo_i <= hi_i:
        mid = sum(r[1] for r in rows[lo_i:hi_i + 1])
        print(f"   budget 2^{lim}: covered |n| < 2^{rows[lo_i][0]} and |n| >= 2^{rows[hi_i][0]+1}; "
              f"left: 2^{math.log2(mid):.2f} pairs")
