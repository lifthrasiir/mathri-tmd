"""Driver and checks for the GPU walk kernel (build/cnwalk).

    cnwalk.py check [--n 200] [--seed S]   random windows: GPU candidates after stage 2 == brute force, and every
                                           GPU distance within its error bound of the exact distance
"""
import argparse
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from fractions import Fraction

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cnref  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.path.join(HERE, 'build', 'cnwalk.exe' if os.name == 'nt' else 'cnwalk')


def run_list(items, mout, B):
    """items: [(x, n0, n1)]. Returns ({(x, n): (d, e)}, stderr line): the distance d and its error bound e as integers,
    in units of 2^-103 of the walk's Z."""
    with tempfile.TemporaryDirectory() as d:
        ip, op = os.path.join(d, 'items.txt'), os.path.join(d, 'out.txt')
        with open(ip, 'w') as f:
            for x, a, b in items:
                f.write(f'{x.hex()} {a} {b}\n')
        p = subprocess.run([EXE, 'list', ip, str(mout), str(B), op], capture_output=True, text=True)
        if p.returncode:
            raise RuntimeError(p.stderr)
        out = {}
        for l in open(op):
            xs, n, dd, e = l.split()
            d = int(dd, 16)
            out[(float.fromhex(xs), int(n))] = (d - (1 << 128) if d >> 127 else d, int(e))
        return out, p.stderr.strip()


def exact_d(X_, n):
    """Exact distance in the walk's units, which are those of r's own binade: the subnormal grid at q = -126 - s
    is scaled by 2^s, and a boundary at the bottom of its binade (J = 2^24) approached from below is seen from the
    binade under it, with twice the scale."""
    q, J, d = cnref.exact(X_, n)
    sc = max(0, -126 - q) + (1 if J == cnref.J_LO and d < 0 else 0) + 103 - cnref.DB   # to units of 2^-103
    return Fraction(d) * Fraction(2) ** sc


def check_bounds(items, B, mout):
    """|d_gpu - d_exact| <= e for every candidate: the error bound holds. Returns (violations, max ratio, max error)."""
    cands, _ = run_list(items, mout, B)
    bad, rmax, emax = 0, 0.0, 0.0
    xs = {}
    for (x, n), (d, e) in cands.items():
        X_ = xs.setdefault(x, cnref.X(x))
        if cnref.exact(X_, n) is None:
            continue
        err = abs(d - exact_d(X_, n))
        emax = max(emax, float(err))
        rmax = max(rmax, float(err / e))
        if err > e:
            bad += 1
            print(f'  BOUND x={x.hex()} n={n} d_gpu={d!r} err={err:.3g} bound={e:.3g}')
    return bad, rmax, emax, len(cands)


def check(args):
    rng = random.Random(args.seed)
    mout = args.mout
    items = []
    for _ in range(args.n):
        x = cnref.rand_x(rng, -16, 6.5)
        X_ = cnref.X(x)
        if X_.M & (X_.M - 1) == 0:
            continue
        for lo, hi in X_.nrange():
            w = rng.choice((1, 7, 300, 2048))
            n0 = rng.choice((lo, hi - w + 1, rng.randint(lo, max(lo, hi - w))))
            items.append((x, max(lo, n0), min(n0 + w, hi + 1)))
        # windows reaching past both ends of the range, into saturation and across n = 0, 1
        (lo, _), (_, hi) = X_.nrange()[-1], X_.nrange()[0]
        items.append((x, lo - 40, lo + 60))
        items.append((x, hi - 60, hi + 40))
    # exact cases: windows around them, with a large mout
    lines = [l.split() for l in open(args.exact) if l.startswith('E ')]
    ex_items = []
    for p in rng.sample(lines, 100):
        x, n = float.fromhex(p[1]), int(p[2])
        ex_items.append((x, n - 2, n + 3))
    t0 = time.time()
    cands, info = run_list(items, mout, args.B)
    print('gpu:', info)
    bad = tot = 0
    for x, a, b in items:
        X_ = cnref.X(x)
        ref = cnref.brute(X_, a, b, mout)
        got = cnref.stage2(X_, {n for (xx, n) in cands if xx == x and a <= n < b}, mout)
        tot += len(ref)
        if got != ref:
            bad += 1
            print(f'  MISMATCH x={x.hex()} n=[{a},{b}) missing={sorted(ref - got)[:5]} extra={sorted(got - ref)[:5]}')
    print(f'walk vs brute: {len(items)} windows, {tot} cases, {len(cands)} candidates, {bad} mismatches '
          f'({time.time() - t0:.0f} s)')
    ecands, _ = run_list(ex_items, 60, args.B)
    miss = sum((x, n + 2) not in ecands for x, n, _ in ex_items)
    print(f'exact cases: {len(ex_items)} checked, {miss} missing')
    vb, rmax, emax, nc = check_bounds(items, args.B, 3)
    print(f'error bound: {nc} candidates at mout 3, {vb} violations, error <= 2^{math.log2(emax or 1e-300) - 103:.1f} '
          f'(Z units), error/bound <= 2^{math.log2(rmax or 1e-300):.1f}')
    return bad + miss + vb


def check_binade(args):
    """The binade kernel over whole n ranges of a few x, against brute force over the same x."""
    rng = random.Random(args.seed)
    bad = 0
    for sign, expo, nx in ((0, 0, 16), (0, 3, 16), (1, -1, 16), (1, -3, 16), (0, -4, 16), (0, 20, 16), (0, 100, 16),
                           (1, -9, 2), (0, -9, 2)):
        t0 = rng.randrange(1 << 23, (1 << 24) - nx)
        with tempfile.TemporaryDirectory() as d:
            op = os.path.join(d, 'out.txt')
            p = subprocess.run([EXE, 'binade', str(sign), str(expo), str(t0), str(t0 + nx), str(args.mout), '64', op],
                               capture_output=True, text=True)
            if p.returncode:
                raise RuntimeError(p.stderr)
            got = set()
            for l in open(op):
                xs, n = l.split()[:2]
                got.add((float.fromhex(xs), int(n)))
        ref, cand = set(), set()
        for t in range(t0, t0 + nx):
            x = (-1) ** sign * t * 2.0 ** (expo - 23)
            X_ = cnref.X(x)
            if X_.M & (X_.M - 1) == 0:
                continue
            N = max(abs(a) for r in X_.nrange() for a in r) + 10
            ref |= {(x, n) for n in cnref.brute(X_, -N, N + 1, args.mout)}
            cand |= {(x, n) for n in cnref.stage2(X_, {n for (xx, n) in got if xx == x}, args.mout)}
        if len(got) > 2 * len(ref) + 4:      # false candidates should be rare
            bad += 1
            print(f'  binade: {len(got)} candidates for {len(ref)} cases')
        if cand != ref:
            bad += 1
            print(f'  binade MISMATCH sign={sign} expo={expo} t0={t0} missing={sorted(ref - cand)[:4]} extra={sorted(cand - ref)[:4]}')
        print(f'binade sign={sign} expo={expo}: {len(ref)} cases, {len(got)} candidates', flush=True)
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('check')
    c.add_argument('--n', type=int, default=200)
    c.add_argument('--seed', type=int, default=1)
    c.add_argument('--mout', type=int, default=10)
    c.add_argument('--B', type=int, default=512)
    c.add_argument('--exact', default=os.path.join(HERE, 'data', 'exact.txt'))
    args = ap.parse_args()
    bad = check(args) + check_binade(args)
    print('FAIL' if bad else 'OK')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
