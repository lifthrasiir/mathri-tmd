# Real-scale Coppersmith/SLZ test for the compoundn log-space formulation.
#   case B: t fixed, unknowns n in [0,N), j in [0,L)   (J = J0 + j), poly linear in n, degree d in j
#   case A: J fixed, unknowns n in [0,N), i in [0,I)   (t = t0 + i), poly n*(l0 + l1 i), x tiny
# F(v1, v2) - r == 0 (mod C),  |r| <= R.  Lattice rows: v1^a v2^b F^c C^(m-c), (a,b) in (m-c)*Base.
import sys, math, random, time, itertools
import flint
from flint import arb, fmpz, fmpz_mat, fmpz_mpoly_ctx

flint.ctx.prec = 800
LN2 = arb(2).log()

def mpoly_mul(p, q, C=None):
    out = {}
    for e1, c1 in p.items():
        for e2, c2 in q.items():
            e = tuple(x + y for x, y in zip(e1, e2))
            out[e] = out.get(e, 0) + c1*c2
    return {e: c for e, c in out.items() if c != 0}

def build_and_reduce(F, bounds, base, m, C):
    """F: dict exps(3)->int.  base(a,b,s)->bool.  Returns list of (poly dict, l1norm_log2) sorted, plus dim."""
    rows_idx = []
    for c in range(m + 1):
        s = m - c
        for a in range(0, 200):
            if not base(a, 0, s): break
            for b in range(0, 400):
                if not base(a, b, s): break
                rows_idx.append((a, b, c))
    cols = {e: k for k, e in enumerate(rows_idx)}
    Fp = [{(0, 0, 0): 1}]
    for c in range(m): Fp.append(mpoly_mul(Fp[-1], F))
    dim = len(rows_idx)
    Bn, Bj, Br = bounds
    rows = []
    for (a, b, c) in rows_idx:
        g = {(e[0] + a, e[1] + b, e[2]): co*C**(m - c) for e, co in Fp[c].items()}
        row = [0]*dim
        for e, co in g.items():
            if e not in cols:
                raise ValueError(f"monomial {e} outside lattice set")
            row[cols[e]] = co * Bn**e[0] * Bj**e[1] * Br**e[2]
        rows.append(row)
    M = fmpz_mat(rows)
    t0 = time.time()
    Lr = M.lll()
    tl = time.time() - t0
    out = []
    for k in range(dim):
        vec = [int(Lr[k, q]) for q in range(dim)]
        poly = {}
        for q, e in enumerate(rows_idx):
            if vec[q]:
                sc = Bn**e[0] * Bj**e[1] * Br**e[2]
                assert vec[q] % sc == 0
                poly[e] = vec[q] // sc
        l1 = sum(abs(v) for v in vec)
        out.append((poly, math.log2(l1) if l1 else -1))
    return out, dim, tl, rows_idx

def ev(p, x):
    return sum(c * x[0]**e[0] * x[1]**e[1] * x[2]**e[2] for e, c in p.items())

def center(v, C):
    v %= C
    return v - C if v > C//2 else v

def run_B(logN, T, d, logL, m, seed=1, nplant=3, brute=True):
    rnd = random.Random(seed)
    N, L = 2**logN, 2**logL
    eps_log = -(53 + T)               # tolerance on n*l - q ln2 - ln J (natural log units)
    t = rnd.randrange(2**52, 2**53); e = -112           # x = t*2^e ~ 2^-60
    J0 = rnd.randrange(2**53, 2**54 - L)
    x = arb(t) * arb(2)**e
    ell = x.log1p()
    # g(n,j) = (n*ell - ln((J0+j)/2^53))/ln2, want g mod 1 in (-eps', eps'), eps' = 2^eps_log/ln2
    # Taylor in j: ln(J0+j) = ln J0 + sum_k (-1)^(k+1) (j/J0)^k / k
    logC = int(-eps_log + max(logN, d*logL) + 8)
    C = 2**logC
    def rnd_(a):  # round arb to fmpz
        return int((a.mid() + arb(0.5)).floor().unique_fmpz())
    Fn = rnd_(arb(C) * ell / LN2) % C
    coefs = {0: rnd_(-arb(C) * (arb(J0) / arb(2)**53).log() / LN2)}
    for k in range(1, d + 1):
        coefs[k] = rnd_(-arb(C) * arb((-1)**(k + 1)) / (arb(k) * arb(J0)**k) / LN2)
    trunc_err = (L / J0)**(d + 1) / (d + 1) / math.log(2)
    tol = 2.0**eps_log / math.log(2)
    # plant roots by shifting the constant so that (n0, j0) has g mod 1 = small
    plants = [(rnd.randrange(N), rnd.randrange(L)) for _ in range(nplant)]
    n0, j0 = plants[0]
    val = (Fn*n0 + sum(coefs[k]*j0**k for k in coefs)) % C
    want = rnd.randrange(-int(C*tol/4), int(C*tol/4))
    coefs[0] = (coefs[0] - val + want) % C
    # extra plants: they are only roots if consistent; we can't plant more than one with one shift,
    # so the rest are just used as negative controls.
    R = int(C * tol) + (N + sum(L**k for k in range(d + 1)))   # true residual + rounding slack
    F = {(1, 0, 0): Fn, (0, 0, 1): -1}
    for k, ck in coefs.items():
        if ck: F[(0, k, 0)] = ck
    base = lambda a, b, s: a + b / d <= s + 1e-9
    out, dim, tl, idx = build_and_reduce(F, (N, L, R), base, m, C)
    r0 = center(Fn*n0 + sum(coefs[k]*j0**k for k in coefs), C)
    assert abs(r0) <= R
    root = (n0, j0, r0)
    hg = m*logC - 0.5*math.log2(dim)
    good = [k for k, (p, l1) in enumerate(out) if l1 < hg]
    vanish = [k for k in range(min(dim, 8)) if ev(out[k][0], root) == 0]
    res = dict(case='B', logN=logN, T=T, d=d, logL=logL, m=m, dim=dim, lll_s=round(tl, 2),
               trunc_ok=trunc_err < tol, n_good=len(good), first_l1=[round(out[k][1] - m*logC, 1) for k in range(4)],
               vanish_first8=vanish, planted=(n0, j0))
    if brute:
        # brute force over j: CVP in the (n, residual) lattice; reduced basis computed once
        B = fmpz_mat([[R, Fn*R // R * 0 + Fn], [0, C]])  # placeholder (not used)
        # 2D: vectors (n*R, Fn*n + C*q) scaled so that box is |n|<=N, |res|<=R : use (n*K, Fn*n+Cq)
        K = max(1, R // N)
        Bm = fmpz_mat([[K, Fn], [0, C]]).lll()
        b1 = (int(Bm[0, 0]), int(Bm[0, 1])); b2 = (int(Bm[1, 0]), int(Bm[1, 1]))
        det = b1[0]*b2[1] - b1[1]*b2[0]
        sols = []
        for j in range(L):
            s = sum(coefs[k]*j**k for k in coefs)
            # want n in [0,N): Fn*n + s + C*q in [-R,R]  -> lattice point near (N/2*K, -s)
            tx, ty = (N // 2)*K, -s
            # coordinates in basis
            un = tx*b2[1] - ty*b2[0]; vn = ty*b1[0] - tx*b1[1]
            if det < 0: un, vn, dd = -un, -vn, -det
            else: dd = det
            u = (2*un + dd) // (2*dd); v = (2*vn + dd) // (2*dd)
            for du in (-1, 0, 1):
                for dv in (-1, 0, 1):
                    cu, cv = u + du, v + dv
                    px, py = cu*b1[0] + cv*b2[0], cu*b1[1] + cv*b2[1]
                    n = px // K
                    if 0 <= n < N:
                        rr = center(Fn*n + s, C)
                        if abs(rr) <= R and (n, j) not in sols:
                            sols.append((n, j))
        res['brute'] = sols
        res['planted'] = (n0, j0)
        # check each brute solution is a root of the first n_good polys
        res['all_sols_vanish'] = all(all(ev(out[k][0], (n, j, center(Fn*n + sum(coefs[q]*j**q for q in coefs), C))) == 0
                                         for k in good[:3]) for n, j in sols) if good else None
    return res, out, good, C

if __name__ == '__main__':
    for args in [(63, 100, 4, 10, 2), (63, 100, 4, 12, 3), (63, 100, 4, 14, 3), (63, 100, 4, 15, 4), (63, 100, 4, 16, 4)]:
        r, *_ = run_B(*args, brute=args[3] <= 14)
        print(r, flush=True)




