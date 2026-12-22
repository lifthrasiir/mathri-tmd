import sys, math, random
import cop, copA
from flint import fmpz_mpoly_ctx, fmpz_poly
ctx = fmpz_mpoly_ctx.get(('k', 'i', 'r'), 'lex')
logI, m = int(sys.argv[1]), int(sys.argv[2])
# re-run with access to polys
orig = cop.build_and_reduce
cap = {}
def wrap(*a, **kw):
    res = orig(*a, **kw); cap['out'] = res[0]; cap['F'] = a[0]; cap['C'] = a[4]; return res
cop.build_and_reduce = wrap
r = copA.run_A(63, 100, logI, m, 'square')
print(r)
out = cap['out']
P = [ctx.from_dict(out[q][0]) for q in range(r['n_good'])]
for q in range(min(4, len(P))):
    print('poly', q, 'nterms', len(P[q]), 'degrees', P[q].degrees(), 'factor:', [ (str(f)[:80], e) for f, e in P[q].factor()[1]])
