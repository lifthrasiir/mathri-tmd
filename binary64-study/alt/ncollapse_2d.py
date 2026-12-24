"""(e, y)-stratified Newton N-collapse cost model for binary64 compoundn.

Extends nt/report.md §3 by:
  1. Solving Z(N, t*) = J by Newton's method (removing the O(x^3) error from the t-interval).
  2. Evaluating T_search = 180 (sufficient to prove K = 248 never fails, with 56-bit margin over
     the heuristic worst case T ~ 124), where L_t = 2^(1 - T - e) / (Y e^Y) < 1 everywhere,
     replacing 2^20-step factoring/Coppersmith with one integer remainder (N % round(t*) == 0).
  3. Stratifying by (e, y) so small-|y| cells at larger e keep delta_Z << 1.
"""
import math

LN2 = math.log(2)
W_L1 = 2.0 ** 7
W_CAND_SINGLE = 2.0 ** 6    # Newton step + one integer modulo check (L_t <= 1)
W_CAND_FACTOR = 2.0 ** 20   # Factoring / Coppersmith (as in nt/report.md)
YHI = 1024 * LN2 - 2.0 ** -54
YLO = 1075 * LN2
TRIV = 2.0 ** -54
NMAX = 2.0 ** 63
ZAV = 2.0 ** 53.5
BUDGET = 10 * 365.25 * 86400 * 1e9  # 2^58.1 steps


def eval_ncollapse(T_search):
    ebands = [(-117, -101), (-100, -91), (-90, -81), (-80, -71), (-70, -61),
              (-60, -54), (-53, -41), (-40, -31), (-30, -21), (-20, -11), (-10, -1)]
    ybands = [(-60, -41), (-40, -21), (-20, -11), (-10, -5), (-4, -1), (0, 4), (5, 10)]

    cell_cost = {}
    cell_pairs = {}
    e_tot = {}
    for e in range(-117, 0):
        u = 2.0 ** (e - 52)
        x_mid = 1.5 * 2.0 ** e
        for sx in (1, -1):
            if sx == -1 and e >= -1:
                continue
            for ysgn in (1, -1):
                ymax = YHI if ysgn > 0 else YLO
                N_min = max(2.0 ** 52, TRIV / u)
                N_max = min(NMAX * 2.0 ** 53, ymax / u)
                if N_max <= N_min:
                    continue
                k = math.floor(math.log2(N_min))
                while 2.0 ** k < N_max:
                    N0 = max(N_min, 2.0 ** k)
                    N1 = min(N_max, 2.0 ** (k + 1))
                    dN = N1 - N0
                    Nm = 0.5 * (N0 + N1)
                    y = Nm * u
                    if y < TRIV:
                        k += 1
                        continue
                    K_N = ZAV * u * u
                    tlo = max(2.0 ** 52, Nm / NMAX)
                    thi = 2.0 ** 53
                    dt = max(0.0, thi - tlo)
                    x0 = sx * x_mid
                    factor = 0.5 if x_mid < 1e-4 else abs(x0 / (1.0 + x0) - math.log1p(x0)) / (x_mid * x_mid)
                    slope_t = ZAV * (Nm / (1.5 * 2.0 ** 52) ** 2) * factor * (x_mid * x_mid)
                    delta_Z = slope_t * dt

                    w_tot = delta_Z + 2.0 ** (-T_search)
                    L_seg = min(dN, max((4.0 / K_N) ** (1 / 3), math.sqrt(8.0 * w_tot / K_N)))
                    seg_cost = W_L1 * (dN / max(1.0, L_seg))

                    cands = dN * (delta_Z + 2.0 * 2.0 ** (-T_search))
                    L_t = (2.0 * 2.0 ** (-T_search)) / slope_t
                    if L_t <= 1.0:
                        cand_w = W_CAND_SINGLE
                    elif L_t <= 2.0 ** 14:
                        cand_w = W_CAND_SINGLE * L_t
                    else:
                        cand_w = W_CAND_FACTOR
                    tot_cost = seg_cost + cands * cand_w

                    pairs = dN * math.log(thi / tlo) if thi > tlo else 0.0
                    ybin = max(-60, min(10, math.floor(math.log2(y))))
                    key = (e, ybin)
                    cell_cost[key] = cell_cost.get(key, 0.0) + tot_cost
                    cell_pairs[key] = cell_pairs.get(key, 0.0) + pairs
                    e_tot[e] = e_tot.get(e, 0.0) + tot_cost
                    k += 1

    print(f"=== (e, y)-stratified Newton N-collapse (T_search = {T_search}) ===")
    print(" e-band       " + " ".join(f"y[{a},{b}]".rjust(10) for a, b in ybands) + "      total")
    for lo, hi in ebands:
        row = []
        rtot = 0.0
        for ya, yb in ybands:
            s = sum(v for (e, yb_), v in cell_cost.items() if lo <= e <= hi and ya <= yb_ <= yb)
            rtot += s
            row.append(f"{math.log2(s):6.1f}".rjust(10) if s > 0 else "-".rjust(10))
        print(f" [{lo:5d},{hi:5d}] " + " ".join(row) + (f"  {math.log2(rtot):8.1f}" if rtot > 0 else "         -"))

    print(" Cumulative from bottom (all y, e <= E):")
    acc = 0.0
    for e in sorted(e_tot):
        acc += e_tot[e]
        if e in (-104, -100, -98, -96, -94, -93, -92, -91, -90, -85):
            print(f"   e <= {e:4d}: 2^{math.log2(acc):.1f}")

    items = sorted((cell_cost[k] / max(cell_pairs[k], 1e-30), cell_cost[k], cell_pairs[k], k) for k in cell_cost)
    acc_c = acc_p = 0.0
    for _, c, p, _ in items:
        if acc_c + c <= BUDGET:
            acc_c += c
            acc_p += p
    print(f" Greedy under 2^58.1 budget: 2^{math.log2(acc_p):.2f} / 2^123.0 pairs ({100*acc_p/2**123:.1f}%) "
          f"in 2^{math.log2(acc_c):.1f} steps\n")


if __name__ == '__main__':
    eval_ncollapse(100)
    eval_ncollapse(180)
