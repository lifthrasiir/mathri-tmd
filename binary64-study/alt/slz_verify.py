"""Real-scale python-flint LLL verification of per-n univariate Coppersmith/SLZ for rootn.

Tests f(j) = X0*(1 + j/J0)^n around J0 near 2^53 at n ~ 2^20, 2^26, 2^32 with a planted root j0
in [-N, N], checking both Howgrave-Graham norms and algebraic independence of the first two short
polynomials via an exact Bareiss resultant over Z[j].
"""
import math, random, time
import flint
from flint import arb, fmpz_mat, fmpz_poly

flint.ctx.prec = 1000


def poly_mul_2d(p, q):
    out = {}
    for (a1, c1), v1 in p.items():
        for (a2, c2), v2 in q.items():
            k = (a1 + a2, c1 + c2)
            out[k] = out.get(k, 0) + v1 * v2
    return {k: v for k, v in out.items() if v != 0}


def to_r_poly(poly):
    max_r = max(c_ for (_, c_) in poly)
    res = []
    for rdeg in range(max_r + 1):
        coeffs = {a: co for (a, c_), co in poly.items() if c_ == rdeg}
        if not coeffs:
            res.append(fmpz_poly([]))
        else:
            md = max(coeffs)
            res.append(fmpz_poly([coeffs.get(i, 0) for i in range(md + 1)]))
    return res


def resultant_r(p0, p1):
    rp0, rp1 = to_r_poly(p0), to_r_poly(p1)
    d0, d1 = len(rp0) - 1, len(rp1) - 1
    if d0 == 0:
        return rp0[0]
    if d1 == 0:
        return rp1[0]
    sz = d0 + d1
    mat = [[fmpz_poly([]) for _ in range(sz)] for _ in range(sz)]
    for i in range(d1):
        for k in range(d0 + 1):
            mat[i][i + k] = rp0[d0 - k]
    for i in range(d0):
        for k in range(d1 + 1):
            mat[d1 + i][i + k] = rp1[d1 - k]
    prev = fmpz_poly([1])
    sign = 1
    for k in range(sz):
        if mat[k][k] == 0:
            for sw in range(k + 1, sz):
                if mat[sw][k] != 0:
                    mat[k], mat[sw] = mat[sw], mat[k]
                    sign = -sign
                    break
            else:
                return fmpz_poly([])
        for i in range(k + 1, sz):
            for j_ in range(k + 1, sz):
                mat[i][j_] = (mat[k][k] * mat[i][j_] - mat[i][k] * mat[k][j_]) // prev
        prev = mat[k][k]
    return mat[sz - 1][sz - 1] if sign > 0 else -mat[sz - 1][sz - 1]


def test_univariate_slz(n_exp, logN, d, m, T_x=103, seed=42):
    rnd = random.Random(seed)
    n = rnd.randrange(2 ** n_exp, 2 ** (n_exp + 1))
    k_max = int(50 * 2 ** 53 / n)
    J0 = 2 ** 53 + rnd.randrange(max(1, k_max // 2), max(2, k_max))
    N = 2 ** logN
    Mn = (arb(J0) / arb(2) ** 53) ** n
    exp_x = int(float(Mn.log() / arb(2).log()))
    X0 = Mn * arb(2) ** (52 - exp_x)
    while float(X0) >= 2 ** 53:
        X0 /= 2
    while float(X0) < 2 ** 52:
        X0 *= 2

    eps_X = 2.0 ** (53 - T_x)
    h = n / J0
    trunc_err = float(X0) * (h * N) ** (d + 1) / math.factorial(d + 1)
    delta = max(eps_X, trunc_err * 1.1)

    logC = int(-math.log2(delta) + d * logN + 32)
    C = 1 << logC
    rnd_ = lambda a: int((a.mid() + arb(0.5)).floor().unique_fmpz())

    coefs = []
    binom_val = arb(1)
    invJ = arb(1) / arb(J0)
    pow_invJ = arb(1)
    for k in range(d + 1):
        if k > 0:
            binom_val = binom_val * arb(n - k + 1) / arb(k)
            pow_invJ = pow_invJ * invJ
        coefs.append(rnd_(X0 * binom_val * pow_invJ * arb(C)))

    j0 = rnd.randrange(-N, N + 1)
    val0 = sum(coefs[k] * (j0 ** k) for k in range(d + 1)) % C
    want = rnd.randrange(-int(C * eps_X / 4) - 1, int(C * eps_X / 4) + 2)
    coefs[0] = (coefs[0] - val0 + want) % C
    r0 = sum(coefs[k] * (j0 ** k) for k in range(d + 1)) % C
    if r0 > C // 2:
        r0 -= C

    R_bound = int(C * delta) + sum(N ** k for k in range(d + 1)) + 10
    assert abs(r0) <= R_bound

    F = {(k, 0): coefs[k] for k in range(d + 1) if coefs[k]}
    F[(0, 1)] = -1

    rows_idx = [(a, c) for c in range(m + 1) for a in range((m - c) * d + 1)]
    cols = {e: idx for idx, e in enumerate(rows_idx)}
    dim = len(rows_idx)
    Fp = [{(0, 0): 1}]
    for _ in range(m):
        Fp.append(poly_mul_2d(Fp[-1], F))

    rows = []
    for (a, c) in rows_idx:
        g = {(e[0] + a, e[1]): co * (C ** (m - c)) for e, co in Fp[c].items()}
        row = [0] * dim
        for e, co in g.items():
            row[cols[e]] = co * (N ** e[0]) * (R_bound ** e[1])
        rows.append(row)

    t0 = time.time()
    Lr = fmpz_mat(rows).lll()
    tl = time.time() - t0

    hg = m * logC - 0.5 * math.log2(dim)
    good = []
    for i in range(dim):
        vec = [int(Lr[i, q]) for q in range(dim)]
        l1 = sum(abs(v) for v in vec)
        if l1 and math.log2(l1) < hg:
            poly = {e: vec[q] // ((N ** e[0]) * (R_bound ** e[1]))
                    for q, e in enumerate(rows_idx) if vec[q]}
            good.append(poly)

    vanish = [i for i, p in enumerate(good[:5])
              if sum(co * (j0 ** a) * (r0 ** c_) for (a, c_), co in p.items()) == 0]
    indep = j0_root = False
    res_deg = None
    if len(good) >= 2:
        det = resultant_r(good[0], good[1])
        if det != 0:
            indep = True
            res_deg = det.degree()
            j0_root = (sum(int(det[k]) * (j0 ** k) for k in range(res_deg + 1)) == 0)

    print(f"n~2^{n_exp} T_x={T_x} d={d} m={m} logN={logN:2d} (box=2^{logN+1}) dim={dim:2d} "
          f"lll={tl*1000:6.1f}ms good={len(good):2d} vanish={vanish} "
          f"indep={indep} res_deg={res_deg} j0_root={j0_root}", flush=True)


if __name__ == '__main__':
    print("=== Real-scale rootn per-n univariate SLZ at n ~ 2^26 ===")
    for d, m, logN, Tx in [
        (2, 1, 4, 103),
        (3, 1, 5, 103),
        (3, 2, 6, 103),
        (4, 2, 7, 103),
        (4, 3, 8, 103),
        (5, 2, 8, 248),
        (5, 3, 9, 248),
        (6, 3, 10, 248),
    ]:
        test_univariate_slz(26, logN, d, m, T_x=Tx)
    print("\n=== At n ~ 2^20 and n ~ 2^32 ===")
    for n_exp, d, m, logN, Tx in [
        (20, 4, 2, 10, 248),
        (20, 5, 3, 12, 248),
        (20, 6, 3, 13, 248),
        (32, 4, 2, 5, 248),
        (32, 6, 3, 7, 248),
    ]:
        test_univariate_slz(n_exp, logN, d, m, T_x=Tx)
