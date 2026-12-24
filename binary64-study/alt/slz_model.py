"""Corrected univariate SLZ model, finite-m Case B check, and uint32 cubic FD GPU filter for rootn/pown.

1. Corrects rootn/count.py's per-n SLZ formula: f(j) = X0*(1 + j/J0)^n has f^(d+1) ~ X0*h^(d+1)
   with h = |n|/J0, so degree-d Coppersmith/SLZ gives half-width N ~ ((d+1)!/X0)^(1/(2d+1)) * h^(-(d+1)/(2d+1))
   -> h^(-1/2), not (X0*h^2)^(-1/2).
2. Checks finite-m Howgrave-Graham bounds for per-M Case B against the 3D linear lattice.
3. Models a branchless 5-op uint32 cubic finite-difference GPU filter (generalizing LLZ ARITH 2026)
   for the middle band of rootn and pown.
"""
import math


def slz_params(d, m):
    dim = sa = sc = 0
    for c in range(m + 1):
        cnt = (m - c) * d + 1
        dim += cnt
        sa += (cnt - 1) * cnt // 2
        sc += c * cnt
    return dim, sa, sc


def max_logN_univariate(h_log2, X_log2, eps_log2, d, m, gamma=1.02, check_slack=True):
    dim, sa, sc = slz_params(d, m)
    slack = dim * (dim * math.log2(gamma) + 0.5 * math.log2(dim)) if check_slack else 0.0
    logN_eps = (-sc * eps_log2 - slack) / sa
    log_fact = math.lgamma(d + 2) / math.log(2)
    logN_curv = (-sc * (X_log2 - log_fact + (d + 1) * h_log2) - slack) / (sa + sc * (d + 1))
    return min(logN_eps, logN_curv), logN_eps, logN_curv, dim


def caseB_stats(d, m):
    dim = sa = sb = sc = 0
    for c in range(m + 1):
        s = m - c
        for a in range(s + 1):
            for b in range((s - a) * d + 1):
                dim += 1
                sa += a
                sb += b
                sc += c
    return dim, sa, sb, sc


def max_logL_caseB(a_exp, T_x, d, m, X_bits=52, gamma=1.02):
    dim, sa, sb, sc = caseB_stats(d, m)
    slack = dim * (dim * math.log2(gamma) + 0.5 * math.log2(dim))
    l_eps = (-sa * a_exp + sc * T_x - slack) / sb
    c_t = math.log2((d + 1) * math.log(2))
    l_curv = (-sa * a_exp + sc * ((d + 1) * X_bits + c_t) - slack) / (sb + sc * (d + 1))
    return min(l_eps, l_curv), dim


def main():
    print("=== 1. Per-n univariate SLZ at n ~ 2^26 (h = 2^-27.5, X = 2^52.5; box width = 2*N) ===")
    for eps_log2 in (-50, -195):
        print(f"  delta_X = 2^{eps_log2} (T_x = {53 - eps_log2}):")
        for d, m in ((1, 1), (2, 1), (3, 1), (3, 2), (4, 2), (4, 3), (5, 3), (6, 3), (8, 3)):
            ln, lne, lnc, dim = max_logN_univariate(-27.5, 52.5, eps_log2, d, m, check_slack=True)
            ln0, _, _, _ = max_logN_univariate(-27.5, 52.5, eps_log2, d, m, check_slack=False)
            print(f"    d={d} m={m} dim={dim:2d}: log2 N = {ln:5.2f} (ideal {ln0:5.2f}, eps {lne:5.2f}, curv {lnc:5.2f})")

    print("\n=== 2. Octave-by-octave amortization (log2 half-width N, dim <= 80) for rootn ===")
    print("  k | d=1 lin | SLZ(T=103) | SLZ(T=248) best(d,m,dim) | per-M 3D-lin A")
    for k in (10, 14, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 40, 44):
        h_log2 = (k + 0.5) - 53.5
        ln1 = max(0.0, max_logN_univariate(h_log2, 52.5, -50, 1, 1, check_slack=False)[0])
        b103 = b248 = 0.0
        cfg = None
        for d in range(1, 11):
            for m in range(1, 6):
                a_, _, _, dim = max_logN_univariate(h_log2, 52.5, -50, d, m, check_slack=True)
                if dim <= 80 and a_ > b103:
                    b103 = a_
                b_, _, _, dim = max_logN_univariate(h_log2, 52.5, -195, d, m, check_slack=True)
                if dim <= 80 and b_ > b248:
                    b248 = b_
                    cfg = (d, m, dim)
        a_3d = max(0.0, (2 * k - 49.4) / 3)
        print(f" {k:2d} |  {ln1:5.2f}  |   {b103:5.2f}    |   {b248:5.2f}  {str(cfg):12s} |    {a_3d:5.2f}")

    print("\n=== 3. Finite-m HG check: per-M Case B (T_x = 248) vs 3D linear lattice ===")
    for k in (36, 40, 44, 47, 50, 53):
        a_3d = (2 * k - 49.4) / 3
        l22, d22 = max_logL_caseB(k, 248, 2, 2, 52)
        l42, d42 = max_logL_caseB(k, 248, 4, 2, 52)
        print(f"  k={k:2d}: 3D-lin A=2^{a_3d:5.2f} | Case B (2,2,dim={d22}): A=2^{k+l22-52:5.2f} "
              f"| (4,2,dim={d42}): A=2^{k+l42-52:5.2f}")

    print("\n=== 4. GPU uint32 cubic finite-difference filter (RX 7900 XTX, 6144 ALUs @ 2.5 GHz) ===")
    # 1.5e13 INT32 ops/s -> 5 ops/pair = 3e12/s = 2^66.36 pairs/XTX-yr (conservative 10 ops/pair = 2^65.36)
    for name, pairs_lg in (('rootn [2^10, 2^44)', 69.6), ('pown  [2^11, 2^44)', 68.6),
                           ('rootn [2^16, 2^38)', 69.0), ('pown  [2^16, 2^38)', 68.0)):
        opt = 2.0 ** (pairs_lg - 66.36)
        cons = 2.0 ** (pairs_lg - 65.36)
        print(f"  {name} (2^{pairs_lg:.1f} pairs): {opt:4.1f} XTX-yr (5 ops/pair) .. {cons:4.1f} XTX-yr (10 ops/pair)")


if __name__ == '__main__':
    main()
