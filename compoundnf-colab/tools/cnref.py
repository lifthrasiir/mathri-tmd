"""CPU reference for the compoundnf(x, n) = (1+x)^n search: brute force, walk and sweep (M1).

Conventions (see README):
  r = (1+x)^n, q = max(floor(log2 r), -126), Z = r * 2^(24-q). The rounding boundaries are the integers J, with
  J in [2^24, 2^25) for normal binades. A subnormal boundary J*2^-150 (J < 2^24) is written as the normal-form
  pair (J * 2^s, q = -126 - s) with q in [-150, -127]. r = 1 is (2^24, 0).
  A pair (x, n) is a case at level m when |Z - J| < 2^-m for its nearest boundary J.
  Pairs with |n*log1p(x)| < 2^-26 (decided by sign), n in {0, 1}, r >= 2^128 and Z < 1/2 in the subnormal grid
  are excluded everywhere.

The walk and sweep functions mirror the planned GPU kernels: fixed-point state, explicit error bounds, and a
candidate list that stage 2 (`exact`) then filters. Run `cnref.py test` for the cross-checks.
"""
import argparse
import bisect
import math
import random
import sys
import time
from fractions import Fraction

from flint import arb, ctx

ctx.prec = 400
LN2 = arb.const_log2()
DB = 200                                  # fixed-point bits of the distances returned by exact()
NMIN, NMAX = -(1 << 63), (1 << 63) - 1
TRIV = arb(2) ** -26
J_LO, J_HI = 1 << 24, 1 << 25


def fixed(a, F):
    """round(a * 2^F) as an int. The ball must decide it to within 1/4."""
    b = a * arb(2) ** F
    assert b.rad() < 0.25, 'precision too low'
    m, e = b.mid().man_exp()
    m, e = int(m), int(e)
    return m << e if e >= 0 else (m + (1 << (-e - 1))) >> -e


def floor_arb(a):
    """floor of the midpoint of an arb, as an int."""
    m, e = a.mid().man_exp()
    m, e = int(m), int(e)
    return m << e if e >= 0 else m >> -e


class X:
    """One input x, with log1p(x) cached."""

    def __init__(self, x):
        self.x = float(x)
        self.fx = Fraction(self.x)
        assert self.fx > -1 and self.fx != 0
        self.l = arb(self.x).log1p()
        one = 1 + self.fx                    # 1+x = M / 2^c
        self.M, self.c = one.numerator, one.denominator.bit_length() - 1
        assert one.denominator == 1 << self.c

    def nrange(self):
        """The n whose result is neither saturated nor trivial: (lo, hi) pairs, one per sign of n."""
        lf = float(self.l.mid())
        out = []
        for sgn in (1, -1):
            y_far = 128 * math.log(2) if sgn * lf > 0 else 151 * math.log(2)
            a = math.ceil(2.0 ** -26 / abs(lf))
            b = math.floor(y_far / abs(lf)) + 1
            a, b = max(a, 2 if sgn > 0 else 1), min(b, NMAX if sgn > 0 else -NMIN)
            if a <= b:
                out.append((a, b) if sgn > 0 else (-b, -a))
        return out


def exact(X_, n):
    """Return (q, J, d) with d = round((Z - J) * 2^DB), or None if the pair is excluded."""
    if n in (0, 1):
        return None
    y = X_.l * n
    if abs(y) < TRIV:
        return None
    r = y.exp()
    q = floor_arb(y / LN2)
    for _ in range(3):
        qe = max(q, -126)
        Z = r * arb(2) ** (24 - qe)
        if q > -126 and Z < J_LO:
            q -= 1
        elif Z >= J_HI:
            q += 1
        else:
            break
    if q >= 128:
        return None
    qe = max(q, -126)
    Zf = fixed(Z, DB)
    J = (Zf + (1 << (DB - 1))) >> DB
    if qe == 127 and J == J_HI:
        J = J_HI - 1
    if J == 0:
        return None
    d = Zf - (J << DB)
    # normal form of the boundary
    if J == J_HI:
        J, qe = J_LO, qe + 1
    while J < J_LO:
        J, qe = J * 2, qe - 1
    return qe, J, d


def is_case(e, mout):
    return e is not None and abs(e[2]) < 1 << (DB - mout)


def brute(X_, n0, n1, mout):
    """All cases at level mout with n in [n0, n1)."""
    return {n for n in range(n0, n1) if is_case(exact(X_, n), mout)}


def anchor(X_, n, F):
    """Walk state at n: (q, Zf) with Zf = round(Z * 2^F) in the binade q (clamped at -126), or None if r >= 2^128."""
    y = X_.l * n
    r = y.exp()
    q = floor_arb(y / LN2)
    if q >= 128:
        return None
    qe = max(q, -126)
    Zf = fixed(r * arb(2) ** (24 - qe), F)
    while Zf >= J_HI << F:
        Zf, qe = Zf >> 1, qe + 1
    while qe > -126 and Zf < J_LO << F:
        Zf, qe = Zf << 1, qe - 1
    return qe, Zf


def walk(X_, n0, n1, mout, F=96, block=4096):
    """Stage-1 candidates for n in [n0, n1), by the recurrence Z_{n+1} = Z_n * (1+x) in F-bit fixed point.

    Returns (candidates, max ratio of the error bound to the window 2^-mout)."""
    M, c = X_.M, X_.c
    grow = M / 2.0 ** c * (1 + 2.0 ** -40)
    win = 1 << (F - mout)
    cands, emax = [], 0.0
    n = n0
    while n < n1:
        st = anchor(X_, n, F)
        E = 1.0
        nb = min(n + block, n1)
        while n < nb:
            if st is None:                    # saturated (r >= 2^128): re-anchor until r comes back
                st, E = anchor(X_, n, F), 1.0
            if st is not None:
                q, Zf = st
                if q >= 128:
                    st = None
                    continue
                if n not in (0, 1):
                    J = (Zf + (1 << (F - 1))) >> F
                    if q == 127 and J == J_HI:
                        J = J_HI - 1
                    if J > 0 and abs(Zf - (J << F)) <= win + E:
                        cands.append(n)
                emax = max(emax, E / win)
                Zf = (Zf * M) >> c
                E = E * grow + 1
                while Zf >= J_HI << F:
                    Zf, q, E = Zf >> 1, q + 1, E / 2 + 1
                while q > -126 and Zf < J_LO << F:
                    Zf, q, E = Zf << 1, q - 1, E * 2
                st = (q, Zf)
            n += 1
    return cands, emax


def stage2(X_, ns, mout):
    return {n for n in ns if is_case(exact(X_, n), mout)}


def qtable(X_, qa, qb, K):
    """Sorted (frac(q*kappa) * 2^K, q) for q in [qa, qb], kappa = ln2/l, and kappa*2^K rounded."""
    kf = fixed(LN2 / X_.l, K)
    mod = 1 << K
    return sorted(((q * kf) % mod, q) for q in range(qa, qb + 1)), kf


def sweep(X_, Ja, Jb, qa, qb, mout, nlim=(NMIN, NMAX), K=160, D=5, P=256):
    """Stage-1 candidates (n, J, q) for the boundaries J in [Ja, Jb) of the binades q in [qa, qb].

    n*(J, q) = g(J) + q*kappa with g(J) = ln(J/2^24)/l. A boundary is a candidate when some n is within
    w = 2^-mout/(J*|l|) of n*. g(J) runs on a degree-D difference table in K-bit fixed point, anchored every
    P boundaries; the q are found by binary search in the sorted table of q*kappa mod 1.
    A subnormal boundary (q = -126 - s) has the grid spacing of J >> s, so its window is 2^s times wider; the
    search uses the widest window that J's trailing zeros allow, then checks each q with its own window.
    Returns (candidates, max ratio of the error bound to the window w)."""
    tab, kf = qtable(X_, qa, qb, K)
    vals = [v for v, _ in tab]
    mod, one = 1 << K, 1 << K
    labs = abs(X_.l)
    la = float(labs.mid())
    e_tab = (max(abs(qa), abs(qb)) + 1) / 2
    cands, emax = [], 0.0
    for J0 in range(Ja, Jb, P):
        J1 = min(J0 + P, Jb)
        # anchor: forward differences of g at J0
        g = [(arb(J0 + k).log() - 24 * LN2) / X_.l for k in range(D + 1)]
        diff = []
        for k in range(D + 1):
            diff.append(fixed(g[0], K))
            g = [g[i + 1] - g[i] for i in range(len(g) - 1)]
        # error over the piece: rounding of each difference, and the interpolation remainder
        L = J1 - J0
        e_round = sum(math.comb(L, k) for k in range(D + 1)) * 0.75
        e_rem = math.prod(abs(L - k) for k in range(D + 1)) / ((D + 1) * J0 ** (D + 1) * la) * 2.0 ** K
        E = e_round + e_rem + e_tab + 2
        emax = max(emax, E / (2.0 ** (K - mout) / (J1 * la)))
        for J in range(J0, J1):
            G = diff[0]
            # |Z - Zb| = Zb*|exp(d*l) - 1| >= Zb*|d*l|*(1 - 2^-mout), since |d*l| <= 2^-mout / Zb <= 2^-mout
            W0 = 2.0 ** (K - mout) / (J * la) * (1 + 2.0 ** (1 - mout) + 2.0 ** -20)
            tz = min((J & -J).bit_length() - 1, 24)
            W = int(W0 * 2 ** tz) + int(E) + 1
            t = (-G) % mod
            lo, hi = t - W, t + W
            spans = [(lo, hi)]
            if lo < 0:
                spans = [(0, hi), (lo + mod, mod - 1)]
            elif hi >= mod:
                spans = [(lo, mod - 1), (0, hi - mod)]
            for a, b in spans:
                for i in range(bisect.bisect_left(vals, a), bisect.bisect_right(vals, b)):
                    q = tab[i][1]
                    sh = max(0, -126 - q)
                    if sh > tz or (J == J_LO and q == 0):
                        continue
                    Wq = int(W0 * 2 ** sh) + int(E) + 1
                    ns = G + q * kf
                    if min((ns % mod), mod - ns % mod) > Wq:
                        continue
                    for n in range(-((Wq - ns) // one), (ns + Wq) // one + 1):
                        if nlim[0] <= n <= nlim[1] and n not in (0, 1):
                            cands.append((n, J, q))
            for k in range(D):
                diff[k] += diff[k + 1]
    return cands, emax


def direct(X_, Ja, Jb, qa, qb, mout, nlim=(NMIN, NMAX)):
    """Cases near the boundaries J in [Ja, Jb), q in [qa, qb], by computing each n*(J, q) with arb."""
    out = set()
    la = float(abs(X_.l).mid())
    for J in range(Ja, Jb):
        lj = arb(J).log() - 24 * LN2
        for q in range(qa, qb + 1):
            sh = max(0, -126 - q)
            if J % (1 << sh) or (J == J_LO and q == 0):
                continue
            w = 2.0 ** -mout / ((J >> sh) * la) * 1.01 + 2.0 ** -40
            ns = (lj + q * LN2) / X_.l
            m = float((ns - floor_arb(ns)).mid())
            base = floor_arb(ns)
            for n in range(base + math.floor(m - w), base + math.ceil(m + w) + 1):
                if nlim[0] <= n <= nlim[1] and is_case(exact(X_, n), mout):
                    out.add(n)
    return out


def qrange_of(X_, nlim):
    """Binades q whose boundaries some n in nlim can reach."""
    ys = [float((X_.l * n).mid()) for n in nlim]
    lo, hi = min(ys) / math.log(2), max(ys) / math.log(2)
    return max(-150, math.floor(lo) - 1), min(127, math.floor(hi) + 1)


# ---------------------------------------------------------------- tests

def rand_x(rng, lmin, lmax, sign=None):
    """A random binary32 x with log2|log1p(x)| roughly uniform in [lmin, lmax]."""
    while True:
        s = sign or rng.choice((1, -1))
        e = rng.uniform(lmin, lmax)
        t = rng.randrange(1 << 23, 1 << 24)
        ex = math.floor(e)
        if s < 0 and ex >= 0:
            # |log1p(x)| >= 1 for x <= 1/e - 1: use x in (-1, -1/2]
            x = -Fraction(t, 1 << 24)
        else:
            x = s * Fraction(t, 1 << 23) * Fraction(2) ** ex
        x = float(x)
        if x > -1 and x != 0 and float(Fraction(x)) == x:
            return x


def test_walk(rng, trials, mout=10, width=2048):
    bad = tot = fp = 0
    emax = 0.0
    for i in range(trials):
        x = rand_x(rng, -16, 6.5)
        X_ = X(x)
        for lo, hi in X_.nrange():
            n0 = rng.randint(lo, max(lo, hi - width))
            n1 = min(n0 + width, hi + 1)
            ref = brute(X_, n0, n1, mout)
            c, e = walk(X_, n0, n1, mout, block=rng.choice((64, 512, 4096)))
            got = stage2(X_, c, mout)
            emax = max(emax, e)
            tot += len(ref)
            fp += len(c) - len(got)
            if got != ref:
                bad += 1
                print(f'  walk MISMATCH x={x.hex()} n=[{n0},{n1}) missing={sorted(ref - got)[:5]} extra={sorted(got - ref)[:5]}')
    print(f'walk vs brute: {trials} x, {tot} cases, {fp} false candidates, error/window <= 2^{math.log2(emax):.1f}, '
          f'{bad} mismatches', flush=True)
    return bad


def boundary_of(X_, n):
    """(q, J) of the boundary just below Z(n), in normal form, or None."""
    st = anchor(X_, n, 0)
    if st is None:
        return None
    q, J = st
    return q, J


def test_sweep_brute(rng, trials, mout=10, width=2048):
    """Moderate l: compare the sweep over the boundaries an n window reaches with brute force over the window."""
    bad = tot = 0
    emax = 0.0
    for i in range(trials):
        x = rand_x(rng, -27, -20)
        X_ = X(x)
        lo, hi = rng.choice(X_.nrange())
        n0 = rng.randint(lo, max(lo, hi - width))
        n1 = min(n0 + width, hi + 1)
        ref = brute(X_, n0, n1, mout)
        a, b = boundary_of(X_, n0), boundary_of(X_, n1 - 1)
        if a is None or b is None or a[1] < J_LO or b[1] < J_LO:
            continue                          # subnormal results are covered by test_sweep_direct
        (qa, Ja), (qb, Jb) = sorted([a, b])
        segs = [(qa, Ja - 1, Jb + 2)] if qa == qb else [(qa, Ja - 1, J_HI), (qb, J_LO, Jb + 2)]
        got = set()
        for q, j0, j1 in segs:
            c, e = sweep(X_, max(j0, J_LO), min(j1, J_HI), q, q, mout, nlim=(n0, n1 - 1))
            emax = max(emax, e)
            got |= stage2(X_, {n for n, _, _ in c}, mout)
        tot += len(ref)
        if got != ref:
            bad += 1
            print(f'  sweep/brute MISMATCH x={x.hex()} n=[{n0},{n1}) missing={sorted(ref - got)[:5]} extra={sorted(got - ref)[:5]}')
    print(f'sweep vs brute: {trials} x, {tot} cases, error/window <= 2^{math.log2(emax):.1f}, {bad} mismatches', flush=True)
    return bad


def test_sweep_direct(rng, trials, width=192):
    """Tiny l: compare the sweep with direct evaluation of every n*(J, q), over all reachable binades."""
    bad = tot = 0
    emax = 0.0
    for i in range(trials):
        x = rand_x(rng, -88, -28)
        X_ = X(x)
        la = float(abs(X_.l).mid())
        mout = max(4, round(-math.log2(1.5 * J_LO * la)) + 3)
        qa, qb = qrange_of(X_, (NMIN, NMAX))
        where = rng.random()
        if where < 0.15:
            Ja = J_LO                         # J divisible by 2^24: all subnormal binades
        elif where < 0.3:
            Ja = J_HI - width                 # the overflow threshold at q = 127
        else:
            Ja = rng.randrange(J_LO, J_HI - width)
        Jb = Ja + width
        ref = direct(X_, Ja, Jb, qa, qb, mout)
        c, e = sweep(X_, Ja, Jb, qa, qb, mout)
        got = stage2(X_, {n for n, _, _ in c}, mout)
        emax = max(emax, e)
        tot += len(ref)
        if got != ref:
            bad += 1
            print(f'  sweep/direct MISMATCH x={x.hex()} J=[{Ja},{Jb}) q=[{qa},{qb}) mout={mout} '
                  f'missing={sorted(ref - got)[:3]} extra={sorted(got - ref)[:3]}')
    print(f'sweep vs direct: {trials} x, {tot} cases, error/window <= 2^{math.log2(emax):.1f}, {bad} mismatches', flush=True)
    return bad


def test_exact(path, rng, count):
    """Listed exact cases must come out of the walk with distance 0."""
    lines = [l.split() for l in open(path) if l.startswith('E ')]
    bad = 0
    for p in rng.sample(lines, count):
        X_, n = X(float.fromhex(p[1])), int(p[2])
        c, _ = walk(X_, n - 3, n + 4, 60)
        e = exact(X_, n)
        if n not in c or e is None or e[2] != 0:
            bad += 1
            print(f'  exact case not found: {p}')
    print(f'exact cases: {count} checked, {bad} missing', flush=True)
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('test', help='cross-check brute force, walk and sweep')
    t.add_argument('--seed', type=int, default=1)
    t.add_argument('--n', type=int, default=20, help='trials per test')
    t.add_argument('--exact', default='data/exact.txt')
    args = ap.parse_args()
    rng = random.Random(args.seed)
    t0 = time.time()
    bad = test_exact(args.exact, rng, 50)
    bad += test_walk(rng, args.n)
    bad += test_sweep_brute(rng, args.n)
    bad += test_sweep_direct(rng, args.n)
    print(f'{"FAIL" if bad else "OK"} ({time.time() - t0:.0f} s)')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
