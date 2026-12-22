"""Population and cost model for binary64 compoundn(x, n) and rootn(x, n), n int64.

Everything is a heuristic integral over log-spaced cells.  Costs are in "elementary steps":
  walk step (one 192-bit multiply + boundary check)             W_WALK
  sweep J-step (one table lookup + 5 wide additions)             W_SWEEP
  1D Lefevre segment (Lagrange-Gauss / Euclid + ~1 candidate)    W_L1
  2D/3D lattice box (3x3 reduction + enumeration + ~1 candidate) W_L2
A 1D Lefevre segment of a function with |Z''| = K (per input step, in boundary units) holds
N = (4/K)^(1/3) inputs (centred chord, window = curvature, ~1 candidate per segment); this
reproduces lgN = 19 for exp on [1/4, 1/2) in hip-experiment.  Per pair: W_L1 / N.
"""
import math, sys

LN2 = math.log(2)
W_WALK, W_SWEEP, W_L1, W_L2 = 1.0, 1.0, 2.0 ** 7, 2.0 ** 9
BUDGET = 10 * 365.25 * 86400 * 1e9          # 10 CPU-years at 1e9 steps/s
YHI = 1024 * LN2 - 2.0 ** -54               # r < 2^1024 (overflow threshold ~ 709.78)
YLO = 1075 * LN2                            # r >= 2^-1075
ZAV = 2.0 ** 53.5                           # boundary integer J in [2^53, 2^54)
TRIV = 2.0 ** -54                           # |y| below this: decided by sign
NMAX = 2.0 ** 63
DA = 0.25                                   # log2|n| bin width
lg = lambda v: math.log2(v) if v > 0 else float('-inf')


def seg1(K):
    """Per-input cost factor of a 1D Lefevre segment for |Z''| = K (inf if degenerate)."""
    N = (4.0 / K) ** (1 / 3) if K > 0 else 2.0 ** 52
    return 1.0 / min(N, 2.0 ** 52) if N >= 2 else math.inf


def box2(Z, l, lp, n):
    """Points of a skewed 2D Lefevre box in (x-step, n-step) for exp(n*l(x)), l' = lp per x-step.
    Hessian of Z: Z*(grad y grad y^T + hess y); box along v1 ~ null direction of grad y, v2 = n-axis."""
    al = abs(l)
    k = abs(n * lp / l)
    if k >= 1:                               # skew direction available
        A = Z * (al * al / 4 + abs(n) * lp * lp * (1 + 2 / al))
        C = Z * (al * al / 2 + lp)
    else:                                    # axis-aligned
        A = Z * ((n * lp) ** 2 + abs(n) * lp * lp)
        C = Z * lp * (1 + abs(n * l))
    B = Z * al * al
    P = 1.0 / math.sqrt(2 * math.sqrt(A * B) + C)
    return P if P >= 4 else 0.0


# ----------------------------------------------------------------------------------------------
def x_samples():
    """(weight = number of binary64 x, x, ulp, e-label, sign) samples over all non-trivial x."""
    S = 4
    for sx in (1, -1):
        for e in range(-1022, 1024):
            if sx < 0 and e >= -1:
                continue
            u = 2.0 ** (e - 52)
            for s in range(S):
                x = sx * (1 + (s + 0.5) / S) * 2.0 ** e
                yield 2.0 ** 52 / S, x, u, e, sx
    # x in (-1, -1/2]: w = 1 + x in [2^k, 2^(k+1)), k = -53..-2, multiples of 2^-53
    for k in range(-53, -1):
        for s in range(S):
            w = (1 + (s + 0.5) / S) * 2.0 ** k
            yield 2.0 ** (k + 53) / S, w - 1, 2.0 ** -53, -1, -1


def compoundn():
    cells = {}          # key (e, a_bin, ybin) -> [pairs, cost_by_method..., best]
    meths = ['walk', 'sweep', 'nLef_x', 'xLef_n', 'xLef_J', '2D']
    tot = {m: 0.0 for m in meths}
    tot['best'] = 0.0
    tot['pairs'] = 0.0
    for wx, x, u, e, sx in x_samples():
        l = math.log1p(x)
        al = abs(l)
        lp = u / (1 + x)
        # binades reachable by this x over all n (both sides), for the sweep's all-q-at-once
        ymaxp = min(NMAX * al, YHI)
        ymaxn = min(NMAX * al, YLO)
        if max(ymaxp, ymaxn) <= TRIV:
            continue
        Qx = (ymaxp + ymaxn) / LN2
        Jx = min(2.0 ** 53, ZAV * (ymaxp + ymaxn))   # J-steps of the per-x sweep
        pairs_x = (max(0, ymaxp - TRIV) + max(0, ymaxn - TRIV)) / al
        for ysgn, ymax in ((1, ymaxp), (-1, ymaxn)):
            if ymax <= TRIV:
                continue
            a0 = math.log2(TRIV / al)
            a1 = math.log2(ymax / al)
            a = a0
            while a < a1:
                b = min(a + DA, a1)
                n = 2.0 ** ((a + b) / 2)
                npairs = wx * (2.0 ** b - 2.0 ** a)     # n in [2^a, 2^b), one sign of y
                y = n * al
                c = {}
                c['walk'] = W_WALK
                c['sweep'] = W_SWEEP * Jx / pairs_x
                c['nLef_x'] = W_L1 * seg1(ZAV * (n * lp) ** 2 * (1 + 1 / n))
                c['xLef_n'] = W_L1 * seg1(ZAV * al * al)
                # per-x Lefevre over J, all q in one 3D lattice: box N_J x Q, n* curvature 1/(J^2 l)
                Q = max(1.0, Qx)
                NJ = (4 * ZAV ** 2 * al / Q) ** (1 / 3)
                c['xLef_J'] = W_L2 * (Jx / pairs_x) / NJ if NJ >= 4 else math.inf
                P = box2(ZAV, l, lp, n)
                c['2D'] = W_L2 / P if P else math.inf
                best = min(c.values())
                bm = min(c, key=c.get)
                eb = 'top' if e >= -20 else ('mid' if e >= -100 else 'low')
                tot.setdefault('arg', {})
                tot['arg'][(eb, bm)] = tot['arg'].get((eb, bm), 0.0) + npairs * best
                # binomial degree needed at T = 100: 2^53 |y|^(d+1)/(d+1)! < 2^-100
                d = 1
                while d < 7 and 2.0 ** 53 * y ** (d + 1) / math.factorial(d + 1) >= 2.0 ** -100:
                    d += 1
                dk = d if y < 1 else 99
                tot.setdefault('deg', {}).setdefault(dk, [0.0, 0.0])
                tot['deg'][dk][0] += npairs
                tot['deg'][dk][1] += npairs * best
                ecost = tot.setdefault('ecost', {})
                ecost[e] = ecost.get(e, 0.0) + npairs * best
                for m in meths:
                    tot[m] += npairs * c[m]
                tot['best'] += npairs * best
                tot['pairs'] += npairs
                ybin = max(-60, min(10, math.floor(math.log2(y))))
                key = (e, math.floor((a + b) / 2), ybin)
                cell = cells.setdefault(key, [0.0, 0.0] + [0.0] * len(meths))
                cell[0] += npairs
                cell[1] += npairs * best
                for i, m in enumerate(meths):
                    cell[2 + i] += npairs * c[m]
                a = b
    return cells, tot, meths


# ----------------------------------------------------------------------------------------------
def rootn():
    """Output side: boundaries M = J*2^(q-53), J in [2^53, 2^54) (representable + midpoints), and n
    with x = M^n in [2^-1074, 2^1024).  Input pairs per (M, n): |n| * (x-grid / J-grid density)."""
    meths = ['walk', 'nLef_M', 'MLef_n', 'Msweep', 'MLef_K', '2D']
    reg = {}
    S = 4
    XAV = 2.0 ** 52.5
    LXHI, LXLO = 1024 * LN2, 1074 * LN2
    def add(key, vals):
        r = reg.setdefault(key, [0.0] * (3 + len(meths)))
        for i, v in enumerate(vals):
            r[i] += v
    for q in range(-540, 515):
        # M samples within binade q; near 1, sample delta = ln M on a log grid
        samples = []
        if q in (0, -1):
            # q = 0: M = 1 + k 2^-53, k in [1, 2^53); q = -1: M = 1 - k 2^-54, k in [1, 2^53]
            step = 2.0 ** -53 if q == 0 else 2.0 ** -54
            for kb in range(0, 53):
                for s in range(S):
                    k = (1 + (s + 0.5) / S) * 2.0 ** kb
                    M = 1 + k * step if q == 0 else 1 - k * step
                    if not (0.5 <= M < 2):
                        continue
                    samples.append((2.0 ** kb / S, M, step / M))
        else:
            for s in range(S):
                M = (1 + (s + 0.5) / S) * 2.0 ** q
                samples.append((2.0 ** 53 / S, M, 2.0 ** (q - 53) / M))
        for wm, M, rel in samples:          # rel = relative M step = 1/J
            d = math.log(M)
            ad = abs(d)
            # x-binades swept by M^n over all n (for the all-p-at-once sweep)
            nposmax = min(NMAX, (LXHI if d > 0 else LXLO) / ad)
            nnegmax = min(NMAX, (LXLO if d > 0 else LXHI) / ad)
            ncnt = nposmax + nnegmax
            Pm = ncnt * ad / LN2
            Kx = min(2.0 ** 52, XAV * ncnt * ad)          # x-grid steps of the per-M sweep
            for nmax in (nposmax, nnegmax):
                if nmax < 2:
                    continue
                a, a1 = 1.0, math.log2(nmax)
                while a < a1:
                    b = min(a + DA, a1)
                    n = 2.0 ** ((a + b) / 2)
                    pairs = wm * (2.0 ** b - 2.0 ** a)
                    inp = pairs * n * rel * 2.0 ** 52.5
                    c = {}
                    c['walk'] = W_WALK
                    c['nLef_M'] = W_L1 * seg1(XAV * (n * rel) ** 2)
                    c['MLef_n'] = W_L1 * seg1(XAV * ad * ad)
                    c['Msweep'] = W_SWEEP * Kx / ncnt
                    NK = (4 * XAV ** 2 * ad / max(1.0, Pm)) ** (1 / 3)
                    c['MLef_K'] = W_L2 * (Kx / ncnt) / NK if NK >= 4 else math.inf
                    P = box2(XAV, d, rel, n)
                    c['2D'] = W_L2 / P if P else math.inf
                    best = min(c.values())
                    near = q in (0, -1)
                    dbin = max(-54, min(10, math.floor(math.log2(ad))))
                    key = (near, dbin, math.floor((a + b) / 2))
                    add(key, [pairs, inp, pairs * best] + [pairs * c[m] for m in meths])
                    a = b
    return reg, meths


def L(v):
    return f'{lg(v):6.1f}' if v > 0 else '     -'


def main():
    out = []
    p = lambda s='': out.append(s)
    p(f'budget: 10 CPU-years = 2^{lg(BUDGET):.1f} steps; weights walk {W_WALK}, sweep {W_SWEEP}, '
      f'L1 2^{lg(W_L1):.0f}, L2 2^{lg(W_L2):.0f}')
    cells, tot, meths = compoundn()
    p('\n== compoundn ==')
    p(f"pairs 2^{lg(tot['pairs']):.2f}; heuristic m_max ~ {lg(tot['pairs']) + 1:.1f}")
    for m in meths:
        p(f'  all by {m:7s}: 2^{lg(tot[m]):.1f}')
    p(f"  best per cell : 2^{lg(tot['best']):.1f}")
    # per e-band table
    bands = [(-1022, -118), (-117, -101), (-100, -91), (-90, -81), (-80, -71), (-70, -61), (-60, -54),
             (-53, -41), (-40, -31), (-30, -21), (-20, -11), (-10, -1), (0, 0), (1, 1023)]
    p('\n e-band        pairs   ' + ' '.join(f'{m:>7s}' for m in meths) + '    best  argmin')
    for lo, hi in bands:
        agg = [0.0] * (2 + len(meths))
        for (e, ab, yb), v in cells.items():
            if lo <= e <= hi:
                for i in range(len(agg)):
                    agg[i] += v[i]
        if agg[0] == 0:
            continue
        am = meths[min(range(len(meths)), key=lambda i: agg[2 + i])]
        p(f' [{lo:5d},{hi:5d}] {L(agg[0])}  ' + ' '.join(f'{L(agg[2 + i]):>7s}' for i in range(len(meths)))
          + f'  {L(agg[1])}  {am}')
    # e x log2|y| table of best cost
    p('\n best cost (log2 steps) by e-band x log2|y| band')
    ybands = [(-60, -41), (-40, -21), (-20, -11), (-10, -5), (-4, -1), (0, 4), (5, 10)]
    p(' e-band       ' + ' '.join(f'y[{a},{b}]'.rjust(10) for a, b in ybands))
    for lo, hi in bands:
        row = []
        for ya, yb in ybands:
            s = sum(v[1] for (e, ab, ybn), v in cells.items() if lo <= e <= hi and ya <= ybn <= yb)
            row.append(L(s).rjust(10))
        p(f' [{lo:5d},{hi:5d}] ' + ' '.join(row))
    p('\n pairs (log2) by e-band x log2|y| band')
    for lo, hi in bands:
        row = []
        for ya, yb in ybands:
            s = sum(v[0] for (e, ab, ybn), v in cells.items() if lo <= e <= hi and ya <= ybn <= yb)
            row.append(L(s).rjust(10))
        p(f' [{lo:5d},{hi:5d}] ' + ' '.join(row))
    # hard core: cells sorted by cost per pair, greedily fill the budget
    items = sorted(cells.items(), key=lambda kv: kv[1][1] / kv[1][0])
    acc = 0.0
    hard = []
    for k, v in items:
        if acc + v[1] <= BUDGET:
            acc += v[1]
        else:
            hard.append((k, v))
    hp = sum(v[0] for k, v in hard)
    hc = sum(v[1] for k, v in hard)
    p(f'\n greedy: cheapest cells fill the budget with 2^{lg(acc):.1f} steps; '
      f'remaining hard core: 2^{lg(hp):.1f} pairs, best-known cost 2^{lg(hc):.1f}')
    es = [k[0] for k, v in hard]
    ys = [k[2] for k, v in hard]
    p(f'   hard-core e range [{min(es)}, {max(es)}], log2|y| range [{min(ys)}, {max(ys)}]')
    # cost-per-pair threshold
    if hard:
        cpp = hard[0][1][1] / hard[0][1][0]
        p(f'   per-pair cost at the cut: 2^{lg(cpp):.1f} steps')
    p('\n share of best cost by (e-region, argmin method), top: e>=-20, mid: [-100,-21], low: <=-101')
    for k, v in sorted(tot['arg'].items(), key=lambda kv: -kv[1]):
        p(f'   {k[0]:4s} {k[1]:7s} 2^{lg(v):.1f}')
    p(' pairs / best cost by binomial degree d of (1+x)^n needed for 2^-100 (99: |y| >= 1):')
    for dk in sorted(tot['deg']):
        v = tot['deg'][dk]
        p(f'   d={dk:2d}: pairs 2^{lg(v[0]):.1f}, best cost 2^{lg(v[1]):.1f}')
    ec = tot['ecost']
    es_ = sorted(ec)
    acc = 0.0
    p(' cumulative best cost from the top (x large) down to e:')
    for e in reversed(es_):
        acc += ec[e]
        if e in (1023, 10, 0, -1, -3, -5, -10, -15, -20, -25, -30, -40):
            p(f'   e >= {e:5d}: 2^{lg(acc):.1f}')
    acc = 0.0
    p(' cumulative best cost from the bottom (x tiny) up to e:')
    for e in es_:
        acc += ec[e]
        if e in (-117, -116, -115, -114, -112, -110, -105, -100, -95, -90):
            p(f'   e <= {e:5d}: 2^{lg(acc):.1f}')
    # n-sweep for threshold choice
    p('\n output list size vs T (expected count = pairs * 2^(1-T)):')
    for T in (90, 95, 97, 98, 100, 105, 110):
        p(f'   T={T}: 2^{lg(tot["pairs"]) + 1 - T:.1f}')

    reg, rm = rootn()
    p('\n== rootn (output side (M, n); input pairs counted as |n| x-points per boundary) ==')
    for near in (True, False):
        agg = [0.0] * (3 + len(rm))
        for (nr, db, ab), v in reg.items():
            if nr == near:
                for i in range(len(agg)):
                    agg[i] += v[i]
        p(f" {'near 1 (q in {-1,0})' if near else 'away from 1'}: out-pairs 2^{lg(agg[0]):.1f}, "
          f'in-pairs 2^{lg(agg[1]):.1f}, best 2^{lg(agg[2]):.1f}; ' +
          ', '.join(f'{m} 2^{lg(agg[3 + i]):.1f}' for i, m in enumerate(rm)))
    allin = sum(v[1] for v in reg.values())
    allout = sum(v[0] for v in reg.values())
    p(f' total out-pairs 2^{lg(allout):.2f}, in-pairs 2^{lg(allin):.2f}; list(T) = in-pairs*2^(1-T): '
      + ', '.join(f'T={T}: 2^{lg(allin) + 1 - T:.1f}' for T in (95, 100, 101, 105)))
    p('\n near 1: best cost (log2) by log2|delta| band (rows) x log2|n| band (cols)')
    nb = [(1, 9), (10, 19), (20, 26), (27, 31), (32, 36), (37, 44), (45, 52), (53, 63)]
    db_ = [(-54, -50), (-49, -45), (-44, -40), (-39, -35), (-34, -30), (-29, -25), (-24, -20),
           (-19, -15), (-14, -10), (-9, -5), (-4, 0)]
    for what, idx in (('best cost', 2), ('out-pairs', 0), ('argmin', None)):
        p(f'  [{what}]  ' + ' '.join(f'n2^[{a},{b}]'.rjust(12) for a, b in nb))
        for d0, d1 in db_:
            row = []
            for n0, n1 in nb:
                vs = [v for (nr, d, a), v in reg.items() if nr and d0 <= d <= d1 and n0 <= a <= n1]
                if idx is None:
                    if not vs:
                        row.append('-'.rjust(12)); continue
                    sums = [sum(v[3 + i] for v in vs) for i in range(len(rm))]
                    row.append(rm[min(range(len(rm)), key=lambda i: sums[i])].rjust(12))
                else:
                    row.append(L(sum(v[idx] for v in vs)).rjust(12))
            p(f'  d2^[{d0},{d1}]'.ljust(16) + ' '.join(row))
    # periodicity: rootn(x*2^n, n) = 2*rootn(x, n), so per n only one M binade (J in [2^53, 2^54)) is
    # distinct; it is valid if some shift M*2^j puts M^n*2^(jn) in [2^-1074, 2^1024).
    eff = effc = 0.0
    a = 1.0
    while a < 63:
        b = a + DA
        n = 2.0 ** ((a + b) / 2)
        cnt = 2 * (2.0 ** b - 2.0 ** a)                 # both signs of n
        frac = min(1.0, 2098.0 / n)
        pairs = cnt * 2.0 ** 53 * frac
        eff += pairs
        # cost: per-n Lefevre over M, or walk, whichever is cheaper (near-1 tail as in the table)
        cpp = min(W_WALK, W_L1 * seg1(2.0 ** 52.5 * n * n * 2.0 ** -107))
        effc += pairs * cpp if n < 2098 else 0.0
        a = b
    p(f'\n rootn with the 2^n periodicity: distinct (J, n) pairs 2^{lg(eff):.1f}; '
      f'|n| < 2098 part (all J of one binade per n) costs 2^{lg(effc):.1f} by per-n Lefevre over M')
    items = sorted(reg.items(), key=lambda kv: kv[1][2] / kv[1][0])
    acc = 0.0
    hard = []
    for k, v in items:
        if acc + v[2] <= BUDGET:
            acc += v[2]
        else:
            hard.append((k, v))
    if hard:
        hp = sum(v[0] for k, v in hard); hc = sum(v[2] for k, v in hard)
        p(f'\n rootn greedy: hard core 2^{lg(hp):.1f} out-pairs, cost 2^{lg(hc):.1f}; '
          f'delta bins [{min(k[1] for k, v in hard)}, {max(k[1] for k, v in hard)}], '
          f'log2 n bins [{min(k[2] for k, v in hard)}, {max(k[2] for k, v in hard)}], '
          f'near-1 only: {all(k[0] for k, v in hard)}')
    else:
        p(f'\n rootn greedy: everything fits, 2^{lg(acc):.1f}')
    print('\n'.join(out))


if __name__ == '__main__':
    main()
