import sys, time, cop
from jm import condition, maxlog
T = int(sys.argv[1]); d = int(sys.argv[2])
for m in (2, 3, 4):
    pred = maxlog(lambda lj: condition([(0, 0), (1, 0), (0, d)], (63, lj), -(53 + T), m)[0])
    last = None
    for logL in range(int(pred) - 1, int(pred) + 30):
        r, out, good, C = cop.run_B(63, T, d, logL, m, seed=logL, brute=(logL <= 13))
        ok = r['n_good'] >= 3 and all(k in r['vanish_first8'] for k in range(3))
        print(f"T={T} d={d} m={m} dim={r['dim']} logL={logL} pred={pred:.1f} n_good={r['n_good']} "
              f"first_l1-mlogC={r['first_l1']} vanish={r['vanish_first8']} lll={r['lll_s']}s "
              f"brute={r.get('brute')} planted={r['planted']} ok={ok}", flush=True)
        if not ok and last is False: break
        last = ok

