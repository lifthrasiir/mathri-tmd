# root extraction from the Coppersmith polynomials via resultants (case B, small m)
import sys, time, cop
from flint import fmpz_mpoly_ctx, fmpz_poly
ctx = fmpz_mpoly_ctx.get(('n', 'j', 'r'), 'lex')
logL, m = int(sys.argv[1]), int(sys.argv[2])
r, out, good, C = cop.run_B(63, 100, 4, logL, m, seed=7, brute=True)
print({k: v for k, v in r.items()})
P = [ctx.from_dict({e: c for e, c in out[k][0].items()}) for k in good[:6]]
t0 = time.time()
# eliminate r using P0 with each other, then n
R1 = [P[0].resultant(P[k], 'r') for k in range(1, len(P))]
R1 = [q for q in R1 if not q.is_zero()]
print('res_r nonzero:', len(R1), 'time', round(time.time() - t0, 2))
found = None
for a in range(len(R1)):
    for b in range(a + 1, len(R1)):
        q = R1[a].resultant(R1[b], 'n')
        if q.is_zero():
            continue
        # q is univariate in j
        coeffs = {}
        for e, c in q.to_dict().items():
            coeffs[e[1]] = coeffs.get(e[1], 0) + int(c)
        up = fmpz_poly([coeffs.get(k, 0) for k in range(max(coeffs) + 1)])
        roots = [(-int(f[0]) * int(f[1])) for f, mult in up.factor()[1] if f.degree() == 1 and abs(int(f[1])) == 1]
        print('pair', a, b, 'deg_j', up.degree(), 'integer roots', roots, 'time', round(time.time() - t0, 2))
        found = roots
        break
    if found is not None:
        break
print('planted', r['planted'], 'brute', r['brute'])
