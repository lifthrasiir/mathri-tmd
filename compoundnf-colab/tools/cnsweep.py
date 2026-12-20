"""Driver, stage 2 and checks for the GPU sweep kernel (build/cnsweep).

    cnsweep.py check [--n 30] [--seed S]   GPU candidates after stage 2 == the CPU reference, and every GPU value of
                                           n* mod 1 within its error bound of the exact one
"""
import argparse
import math
import os
import random
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cnref  # noqa: E402
from flint import arb  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.environ.get('CN_SWEEP_EXE') or os.path.join(HERE, 'build', 'cnsweep.exe' if os.name == 'nt' else 'cnsweep')
LTAB = os.path.join(HERE, 'data', 'ltab.bin')
J_LO, J_HI = cnref.J_LO, cnref.J_HI


def parse(path):
    out = []
    for l in open(path):
        xs, J, q, dd, e = l.split()
        d = int(dd, 16)
        out.append((float.fromhex(xs), int(J), int(q), d - (1 << 128) if d >> 127 else d, float(e)))
    return out


def run(args, mout):
    with tempfile.TemporaryDirectory() as d:
        op = os.path.join(d, 'out.txt')
        p = subprocess.run([EXE, *args[:1], *args[1:], str(mout), LTAB, op] if args[0] == 'list' else
                           [EXE, *args, str(mout), LTAB, op], capture_output=True, text=True)
        if p.returncode:
            raise RuntimeError(p.stderr)
        return parse(op), p.stderr.strip()


def run_list(items, mout):
    """items: [(x, Ja, Jb, qa, qb)]."""
    with tempfile.TemporaryDirectory() as d:
        ip, op = os.path.join(d, 'items.txt'), os.path.join(d, 'out.txt')
        with open(ip, 'w') as f:
            for x, a, b, qa, qb in items:
                f.write(f'{x.hex()} {a} {b} {qa} {qb}\n')
        p = subprocess.run([EXE, 'list', ip, str(mout), LTAB, op], capture_output=True, text=True)
        if p.returncode:
            raise RuntimeError(p.stderr)
        return parse(op), p.stderr.strip()


def run_binade(sign, expo, t0, t1, mout):
    with tempfile.TemporaryDirectory() as d:
        op = os.path.join(d, 'out.txt')
        p = subprocess.run([EXE, 'binade', str(sign), str(expo), str(t0), str(t1), str(mout), LTAB, op],
                           capture_output=True, text=True)
        if p.returncode:
            raise RuntimeError(p.stderr)
        return parse(op), p.stderr.strip()


def nstar(X_, J, q):
    return (arb(J).log() + (q - 24) * cnref.LN2) / X_.l


def stage2_cases(X_, J, q, mout, nlim=(cnref.NMIN, cnref.NMAX)):
    """[(n, exact(X_, n))] for the n near the boundary (J, q) that are cases at level mout."""
    sh = max(0, -126 - q)
    la = float(abs(X_.l).mid())
    w = 2.0 ** -mout / ((J >> sh) * la) * 1.01 + 2.0 ** -40
    ns = nstar(X_, J, q)
    base = cnref.floor_arb(ns)
    m = float((ns - base).mid())
    out = []
    for n in range(base + math.floor(m - w), base + math.ceil(m + w) + 1):
        if nlim[0] <= n <= nlim[1]:
            e = cnref.exact(X_, n)
            if cnref.is_case(e, mout):
                out.append((n, e))
    return out


def stage2(X_, J, q, mout, nlim=(cnref.NMIN, cnref.NMAX)):
    """The n near the boundary (J, q) that are cases at level mout."""
    return {n for n, _ in stage2_cases(X_, J, q, mout, nlim)}


def stage2_all(cands, mout, nlim=(cnref.NMIN, cnref.NMAX)):
    xs, out = {}, {}
    for x, J, q, _, _ in cands:
        X_ = xs.setdefault(x, cnref.X(x))
        out.setdefault(x, set()).update(stage2(X_, J, q, mout, nlim))
    return out


def check_bounds(cands):
    """|d_gpu - (n* mod 1)| <= e for every candidate."""
    bad, rmax, emax = 0, 0.0, 0.0
    xs = {}
    for x, J, q, d, e in cands:
        X_ = xs.setdefault(x, cnref.X(x))
        ns = nstar(X_, J, q) * arb(2) ** 128
        exact = cnref.fixed(ns, 0)
        exact = (exact + (1 << 127)) % (1 << 128) - (1 << 127)    # signed mod 2^128
        err = abs(d - exact)
        emax = max(emax, err)
        rmax = max(rmax, err / e)
        if err > e:
            bad += 1
            print(f'  BOUND x={x.hex()} J={J} q={q} err={err} bound={e}')
    return bad, rmax, emax


def check(args):
    rng = random.Random(args.seed)
    bad = 0
    # A: tiny l, against direct evaluation of every n*(J, q), all reachable binades
    items, mouts, refs = [], [], []
    t0 = time.time()
    for _ in range(args.n):
        x = cnref.rand_x(rng, -88, -28)
        X_ = cnref.X(x)
        la = float(abs(X_.l).mid())
        mout = max(4, round(-math.log2(1.5 * J_LO * la)) + 3)
        qa, qb = cnref.qrange_of(X_, (cnref.NMIN, cnref.NMAX))
        where = rng.random()
        width = 192
        Ja = J_LO if where < 0.15 else J_HI - width if where < 0.3 else rng.randrange(J_LO, J_HI - width)
        items.append((x, Ja, Ja + width, qa, qb, mout))
    tot = 0
    for x, Ja, Jb, qa, qb, mout in items:
        X_ = cnref.X(x)
        ref = cnref.direct(X_, Ja, Jb, qa, qb, mout)
        cands, _ = run_list([(x, Ja, Jb, qa, qb)], mout)
        got = stage2_all(cands, mout).get(x, set())
        tot += len(ref)
        if got != ref:
            bad += 1
            print(f'  A MISMATCH x={x.hex()} J=[{Ja},{Jb}) q=[{qa},{qb}] mout={mout} missing={sorted(ref - got)[:3]} '
                  f'extra={sorted(got - ref)[:3]}')
        vb, rmax, emax = check_bounds(cands[:200])
        bad += vb
    print(f'A (tiny l, vs direct): {len(items)} windows, {tot} cases, {bad} problems ({time.time() - t0:.0f} s)',
          flush=True)
    # B: moderate l, against brute force over n windows
    t0 = time.time()
    badb = tot = 0
    rmax_all = emax_all = 0.0
    mout = 10
    for _ in range(args.n):
        x = cnref.rand_x(rng, -27, -17)
        if abs(x) >= 2.0 ** -16:
            continue
        X_ = cnref.X(x)
        lo, hi = rng.choice(X_.nrange())
        width = 1024
        n0 = rng.randint(lo, max(lo, hi - width))
        n1 = min(n0 + width, hi + 1)
        a, b = cnref.boundary_of(X_, n0), cnref.boundary_of(X_, n1 - 1)
        if a is None or b is None or a[1] < J_LO or b[1] < J_LO:
            continue
        ref = cnref.brute(X_, n0, n1, mout)
        (qa, Ja), (qb, Jb) = sorted([a, b])
        segs = [(qa, Ja - 1, Jb + 2)] if qa == qb else [(qa, Ja - 1, J_HI), (qb, J_LO, Jb + 2)]
        its = [(x, max(j0, J_LO), min(j1, J_HI), q, q) for q, j0, j1 in segs]
        cands, _ = run_list(its, mout)
        got = stage2_all(cands, mout, (n0, n1 - 1)).get(x, set())
        tot += len(ref)
        if got != ref:
            badb += 1
            print(f'  B MISMATCH x={x.hex()} n=[{n0},{n1}) missing={sorted(ref - got)[:5]} extra={sorted(got - ref)[:5]}')
        vb, rmax, emax = check_bounds(cands)
        badb += vb
        rmax_all, emax_all = max(rmax_all, rmax), max(emax_all, emax)
    print(f'B (moderate l, vs brute): {tot} cases, {badb} problems, n* error <= 2^{math.log2(emax_all or 1) - 128:.1f}, '
          f'error/bound <= 2^{math.log2(rmax_all or 2 ** -999):.1f} ({time.time() - t0:.0f} s)', flush=True)
    bad += badb
    # C: binade mode for tiny l (few reachable boundaries), against direct over generous ranges
    t0 = time.time()
    badc = tot = 0
    for sign, expo in ((0, -80), (1, -78), (0, -86), (1, -88)):
        ts = rng.randrange(1 << 23, (1 << 24) - 4)
        mout = 66
        cands, info = run_binade(sign, expo, ts, ts + 4, mout)
        got = stage2_all(cands, mout)
        for t in range(ts, ts + 4):
            x = (-1) ** sign * t * 2.0 ** (expo - 23)
            X_ = cnref.X(x)
            ref = set()
            for q, j0, j1 in ((0, J_LO, J_LO + 4096), (-1, J_HI - 8192, J_HI), (1, J_LO, J_LO + 16), (-2, J_HI - 16, J_HI)):
                ref |= cnref.direct(X_, j0, j1, q, q, mout)
            tot += len(ref)
            if got.get(x, set()) != ref:
                badc += 1
                print(f'  C MISMATCH x={x.hex()} missing={sorted(ref - got.get(x, set()))[:3]} '
                      f'extra={sorted(got.get(x, set()) - ref)[:3]}')
    print(f'C (binade mode, tiny l): {tot} cases, {badc} problems ({time.time() - t0:.0f} s)', flush=True)
    return bad + badc


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('check')
    c.add_argument('--n', type=int, default=30)
    c.add_argument('--seed', type=int, default=1)
    args = ap.parse_args()
    bad = check(args)
    print('FAIL' if bad else 'OK')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
