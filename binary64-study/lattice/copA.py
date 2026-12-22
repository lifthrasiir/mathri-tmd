# case A: J fixed, unknowns k = n - N/2, i in [0, I) (t = t0 + i); x tiny so the n*l2*i^2 term is negligible.
import sys, math, random
from flint import arb
import cop
LN2 = cop.LN2

def run_A(logN, T, logI, m, base_name, e=-169, seed=1):
    rnd = random.Random(seed)
    N, I = 2**logN, 2**logI
    eps_log = -(53 + T)
    t0 = rnd.randrange(2**52, 2**53 - I)
    x = arb(t0) * arb(2)**e
    l0 = x.log1p(); u = arb(2)**e
    l1 = u / (1 + x)
    Nc = N // 2; K = N // 2
    logC = int(-eps_log + logN + logI + 8); C = 2**logC
    rd = lambda a: int((a.mid() + arb(0.5)).floor().unique_fmpz()) % C
    J = rnd.randrange(2**53, 2**54)
    F = {(1, 0, 0): rd(arb(C)*l0/LN2), (0, 1, 0): rd(arb(C)*arb(Nc)*l1/LN2),
         (1, 1, 0): rd(arb(C)*l1/LN2), (0, 0, 1): -1}
    c0 = rd(arb(C)*(arb(Nc)*l0 - (arb(J)/arb(2)**53).log())/LN2)
    tol = 2.0**eps_log / math.log(2)
    k0, i0 = rnd.randrange(-K, K), rnd.randrange(I)
    val = (F[(1, 0, 0)]*k0 + F[(0, 1, 0)]*i0 + F[(1, 1, 0)]*k0*i0 + c0) % C
    F[(0, 0, 0)] = (c0 - val + rnd.randrange(-int(C*tol/4), int(C*tol/4))) % C
    R = int(C*tol) + K*I + K + I
    bases = {'square': lambda a, b, s: a <= s and b <= s,
             'thin': lambda a, b, s: b <= a <= s,
             'trap': lambda a, b, s: a <= s and b <= 0.6*(s - a) + a + 1e-9}
    out, dim, tl, idx = cop.build_and_reduce(F, (K, I, R), bases[base_name], m, C)
    r0 = cop.center(sum(c*k0**ee[0]*i0**ee[1] for ee, c in F.items() if ee[2] == 0), C)
    hg = m*logC - 0.5*math.log2(dim)
    good = [q for q, (p, l1n) in enumerate(out) if l1n < hg]
    vanish = [q for q in range(min(dim, 6)) if cop.ev(out[q][0], (k0, i0, r0)) == 0]
    return dict(base=base_name, m=m, dim=dim, logI=logI, n_good=len(good), vanish=vanish, lll=round(tl, 2))

if __name__ == '__main__':
    T = int(sys.argv[1])
    for base in ('square', 'trap'):
        for m in (2, 3, 4):
            last = None
            for logI in range(2, 60, 2):
                r = run_A(63, T, logI, m, base)
                ok = r['n_good'] >= 3 and all(q in r['vanish'] for q in range(3))
                print(r, 'ok' if ok else 'FAIL', flush=True)
                if not ok and last is False: break
                last = ok

