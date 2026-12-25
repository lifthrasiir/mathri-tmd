"""Compare the lattice kernel's candidates with the brute force's on the same tasks.

    compare.py BRUTE LATTICE MOUT [--tasks FILE] [--exact N]

Every brute-force case with |d| < 2^-MOUT must be among the lattice's candidates (no miss), and every lattice
candidate with |d| < 2^-MOUT * (1 - 2^-20) among the brute force's. Distances must agree within 2^-44 (the kernel rounds alpha, beta to 2^-64, times |a|, |c|).
With --exact N, the distances of N random cases are recomputed with arb from the task file.
"""
import argparse
import math
import random

import flint


def load(path):
    d = {}
    for line in open(path):
        t, m, x = line.split()
        d[(int(t), int(m))] = float.fromhex(x)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('brute')
    ap.add_argument('lattice')
    ap.add_argument('mout', type=int)
    ap.add_argument('--tasks')
    ap.add_argument('--exact', type=int, default=0)
    a = ap.parse_args()
    B, L = load(a.brute), load(a.lattice)
    lim = 2.0 ** -a.mout
    miss = [k for k, d in B.items() if abs(d) < lim and k not in L]
    extra = [k for k, d in L.items() if abs(d) < lim * (1 - 2 ** -20) and k not in B]
    diff = max((abs(B[k] - L[k]) for k in B.keys() & L.keys()), default=0.0)
    print(f'brute {len(B)}, lattice {len(L)} (distinct), common {len(B.keys() & L.keys())}')
    print(f'missed by the lattice: {len(miss)}; lattice-only below the limit: {len(extra)}; '
          f'max |d difference|: 2^{math.log2(diff) if diff else -math.inf:.1f}')
    for k in miss[:10]:
        print('  miss', k, B[k].hex())
    for k in extra[:10]:
        print('  extra', k, L[k].hex())
    if a.exact and a.tasks:
        flint.ctx.prec = 600
        tasks = {}
        for line in open(a.tasks):
            f = line.split()
            tasks[int(f[0])] = (int(f[1]), int(f[2]), int(f[3]))
        worst = 0.0
        for key in random.Random(1).sample(sorted(B), min(a.exact, len(B))):
            k, side, sg = tasks[key[0]]
            x = flint.arb(1) + side * flint.arb(k) * flint.arb(2) ** (-52 if side > 0 else -53)
            t = x.log() / flint.arb(2).log() * sg * key[1]
            th = t - t.floor()
            Z = flint.arb(2) ** (53 + th)
            dist = float((Z - (Z + flint.arb('0.5')).floor()).mid())
            worst = max(worst, abs(dist - B[key]))
        print(f'exact check of {min(a.exact, len(B))} brute-force cases: max error 2^{math.log2(worst) if worst else -math.inf:.1f}')
    raise SystemExit(1 if miss or extra or diff > 2 ** -44 else 0)


if __name__ == '__main__':
    main()
