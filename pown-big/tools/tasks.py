"""Tasks of the pown search for |n| > 2^53, one per (x, sign of n), with the per-task setup of the lattice kernel.

    tasks.py all [-o data/tasks.txt] [--hmax H]          every task of the search
    tasks.py sample N LOG2LEN [--seed S] [-o FILE]       N random tasks cut to a window of 2^LOG2LEN values of m,
                                                         for the brute-force check
    tasks.py cost [--hmax H]                             windows per task and in total
    tasks.py custom K SIDE SG M0 LEN [-o FILE]           one task with any k (also beyond the search's), for checks
    tasks.py short LOG2LEN [-o FILE]                     the real tasks with at most 2^LOG2LEN values of m, whole

A task is x = 1 + k*2^-52 (side +1) or x = 1 - k*2^-53 (side -1), and n = sg*m with m in [M0, M1], M0 = 2^53 + 1.
With lam = sg*log2(x), t = m*lam = n*log2(x) must lie in [-1077, 1025] (results from 2^-1077 to 2^1025, which
holds every boundary of binary64: the floats, the midpoints, 2^-1075 and the overflow threshold).

The kernel cuts theta = frac(m*lam) into Nw windows of half-width w = 1/(2 Nw), and in each window solves a 3D
lattice problem in (a, c, J): (m, v) = r + a*b1 + c*b2 with b1, b2 a basis of {(m, m*lam - e)} reduced for the box
[M0, M1] x [-w, w] (Gauss), and J the integer near Z = 2^(53+theta).

Line format (fields separated by spaces):
    id k side sg Nw M0 M1 m1 e1 m2 e2 lam0 lam1 lam2 lam3 v1hi v1lo v2hi v2lo v1 v2 w0 nwin thhi thlo
lam = lam mod 1 as a 256-bit fraction, limbs from the least significant (hex); v_i = m_i*lam - e_i as signed
128-bit two's complement with 126 fraction bits (hex), and as hex doubles; the windows w0, ..., w0 + nwin - 1
(modulo Nw) that the range reaches, all of them for a full task; thq = floor(2^128/(2 Nw)) (hex), the step of
theta0 in Q0.128.
"""
import argparse
import math
import random
import sys

import flint

P = 512                      # bits of lam used on the host
flint.ctx.prec = P + 64
M0 = 2 ** 53 + 1
C2MAX = 2.0 ** 54 * math.log(2) ** 2 / 2   # Z*ln(2)^2/2 at Z = 2^54


def lamq(k, side, sg):
    """floor(lam * 2^P) for lam = sg*log2(x)."""
    x = flint.arb(1) + side * flint.arb(k) * flint.arb(2) ** (-52 if side > 0 else -53)
    l = x.log() / flint.arb(2).log() * sg * flint.arb(2) ** P
    lo, hi = l.lower().floor().unique_fmpz(), l.upper().floor().unique_fmpz()
    assert hi - lo <= 1
    return int(lo)


def m_range(k, side, sg):
    """[M0, M1] for the task, or None."""
    lq = lamq(k, side, sg)
    lim = 1025 if lq > 0 else 1077
    m1 = (lim << P) // abs(lq)
    m1 = min(m1, 2 ** 63 - 1 if sg > 0 else 2 ** 63)
    return (M0, m1) if m1 >= M0 else None


def pick_nw(Mh, span, hmax):
    """The number of windows Nw (w = 1/(2 Nw)) with H = hmax, H = (points per unit of theta) * 2w * 2eps and
    eps ~ C2MAX*w^2/2, so H = 2*dens*C2MAX*w^3.

    The points per unit of theta are 2*Mh/min(span, 1): a range that covers theta less than once crowds its
    points into the windows it reaches."""
    dens = 2 * Mh / min(span, 1.0)
    w = (hmax / (2 * dens * C2MAX)) ** (1 / 3)
    return max(128, math.ceil(1 / (2 * w)))


def win_range(lq, m0, m1, nw):
    """The windows that theta = frac(m*lam), m in [m0, m1], reaches: (first, count), modulo Nw. Window i covers
    theta in [i/Nw, (i+1)/Nw]."""
    a, b = m0 * lq, m1 * lq                 # theta * 2^P at the two ends
    lo, hi = min(a, b), max(a, b)
    if hi - lo >= 2 ** P:
        return 0, nw
    i0, i1 = (lo * nw) >> P, (hi * nw) >> P
    return i0 % nw, min(nw, i1 - i0 + 1)


def gauss(lq, Mh, w):
    """A basis (m, e) pairs of {(m, m*lam - e)} reduced for the norm (m/Mh)^2 + (v/w)^2."""
    def vec(b):
        m, e = b
        v = (m * lq - (e << P)) / 2.0 ** P
        return (m / Mh, v / w)

    def dot(x, y):
        return x[0] * y[0] + x[1] * y[1]

    b1, b2 = (1, 0), (0, -1)
    for _ in range(10000):
        y1, y2 = vec(b1), vec(b2)
        if dot(y2, y2) < dot(y1, y1):
            b1, b2 = b2, b1
            y1, y2 = y2, y1
        q = round(dot(y1, y2) / dot(y1, y1))
        if q == 0:
            return b1, b2
        b2 = (b2[0] - q * b1[0], b2[1] - q * b1[1])
    raise RuntimeError('gauss did not converge')


def hexd(x):
    return float(x).hex()


def task_line(tid, k, side, sg, m0, m1, hmax):
    lq = lamq(k, side, sg)
    Mh = (m1 - m0) / 2 + 0.5
    span = (m1 - m0) * abs(lq) / 2.0 ** P
    nw = pick_nw(Mh, span, hmax)
    w0, nwin = win_range(lq, m0, m1, nw)
    w = 1 / (2 * nw)
    (ma, ea), (mb, eb) = gauss(lq, Mh, w)
    assert abs(-ma * eb + mb * ea) == 1
    lam256 = (lq >> (P - 256)) % 2 ** 256    # lam mod 1, truncated: the error is below 2^-256
    out = [tid, k, side, sg, nw, m0, m1, ma, ea, mb, eb]
    out += [f'{(lam256 >> (64 * i)) % 2 ** 64:x}' for i in range(4)]
    for m, e in ((ma, ea), (mb, eb)):
        vq = m * lq - (e << P)               # v * 2^P
        v126 = vq >> (P - 126)
        assert abs(v126) < 2 ** 126, (k, side, sg, m, e)
        assert -2 ** 63 <= m < 2 ** 63
        u = v126 % 2 ** 128
        out += [f'{u >> 64:x}', f'{u % 2 ** 64:x}']
    out += [hexd(((ma * lq - (ea << P)) / 2.0 ** P)), hexd(((mb * lq - (eb << P)) / 2.0 ** P))]
    thq = 2 ** 128 // (2 * nw)               # theta0 of window i is (2i+1)*thq / 2^128
    out += [w0, nwin, f'{thq >> 64:x}', f'{thq % 2 ** 64:x}']
    return ' '.join(str(x) for x in out), nwin


def all_tasks():
    for side in (1, -1):
        for sg in (1, -1):
            k = 1
            while True:
                r = m_range(k, side, sg)
                if r is None:
                    break
                yield k, side, sg, r
                k += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['all', 'sample', 'cost', 'custom', 'short'])
    ap.add_argument('args', nargs='*')
    ap.add_argument('-o', default=None)
    ap.add_argument('--hmax', type=float, default=8.0)
    ap.add_argument('--seed', type=int, default=1)
    a = ap.parse_args()
    tasks = list(all_tasks())
    lines, tot = [], 0.0
    if a.mode == 'sample':
        n, lg = int(a.args[0]), int(a.args[1])
        rng = random.Random(a.seed)
        for tid in range(n):
            k, side, sg, (m0, m1) = rng.choice(tasks)
            lo = rng.randrange(m0, max(m0 + 1, m1 - 2 ** lg))
            hi = min(m1, lo + 2 ** lg - 1)
            line, s = task_line(tid, k, side, sg, lo, hi, a.hmax)
            lines.append(line)
    elif a.mode == 'custom':
        k, side, sg, m0, ln = (int(x) for x in a.args)
        line, _ = task_line(0, k, side, sg, m0, m0 + ln - 1, a.hmax)
        lines.append(line)
    elif a.mode == 'short':
        lg = int(a.args[0])
        for k, side, sg, (m0, m1) in tasks:
            if m1 - m0 < 2 ** lg:
                line, _ = task_line(len(lines), k, side, sg, m0, m1, a.hmax)
                lines.append(line)
    else:
        for tid, (k, side, sg, (m0, m1)) in enumerate(tasks):
            line, nwin = task_line(tid, k, side, sg, m0, m1, a.hmax)
            lines.append(line)
            tot += nwin
        if a.mode == 'cost':
            print(f'{len(tasks)} tasks, 2^{math.log2(tot):.2f} windows (hmax {a.hmax})')
            return
    f = open(a.o, 'w') if a.o else sys.stdout
    f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
