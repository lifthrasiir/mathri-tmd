# honest success test: do the short polynomials determine a finite root set (via resultants) containing the plant?
import sys, time
import cop, copA
from flint import fmpz_mpoly_ctx, fmpz_poly
ctx = fmpz_mpoly_ctx.get(('a', 'b', 'r'), 'lex')
orig = cop.build_and_reduce
cap = {}
def wrap(*a, **kw):
    res = orig(*a, **kw); cap['out'] = res[0]; return res
cop.build_and_reduce = wrap

def solve(out, ngood, maxp=5, tlim=60):
    P = [ctx.from_dict(out[q][0]) for q in range(min(ngood, maxp))]
    if len(P) < 2: return 'too few', None
    g = P[0]
    for p in P[1:]: g = g.gcd(p)
    if not g.is_constant(): return f'common factor of total degree {g.total_degree()}', None
    t0 = time.time()
    for a in range(len(P)):
        for b in range(a + 1, len(P)):
            R1 = P[a].resultant(P[b], 'r')
            if R1.is_zero(): continue
            for c in range(len(P)):
                if c in (a, b): continue
                R2 = P[a].resultant(P[c], 'r')
                if R2.is_zero(): continue
                q = R1.resultant(R2, 'a')
                if time.time() - t0 > tlim: return 'timeout', None
                if q.is_zero(): continue
                co = {}
                for e, cc in q.to_dict().items(): co[e[1]] = co.get(e[1], 0) + int(cc)
                up = fmpz_poly([co.get(k, 0) for k in range(max(co) + 1)])
                roots = [-int(f[0]) * int(f[1]) for f, mult in up.factor()[1] if f.degree() == 1 and abs(int(f[1])) == 1]
                return f'deg {up.degree()}', roots
    return 'all resultants zero', None

case = sys.argv[1]; m = int(sys.argv[2]); logs = [int(v) for v in sys.argv[3:]]
for lg in logs:
    if case == 'B':
        r, out, good, C = cop.run_B(63, 100, 4, lg, m, seed=lg, brute=False)
        plant = r['planted'][1]
    else:
        r = copA.run_A(63, 100, lg, m, 'square'); out = cap['out']; plant = None
    st, roots = solve(out, r['n_good'])
    print(case, 'm', m, 'log box', lg, 'n_good', r['n_good'], '->', st, 'roots', roots, 'plant(2nd var)', plant, flush=True)
