"""Production run of the |n| > 2^53 pown search on the local GPU: plan, pieces, status, stage 2.

    run.py plan [--hmax 64] [--piece 4194304]   data/tasks.txt and data/plan.txt (pieces of chunks of 4096 windows)
    run.py local [--max-hours H]               run the pieces not done, in order, here
    run.py status                              done / left, with the time per piece so far
    run.py stage2                              check every candidate exactly (arb): release/pown.wc, .wc.xz, top.txt,
                                               SHA256SUMS

The GPU's share of the time is read from data/duty.txt before each piece (PBIG_DUTY, default 1): edit it to
change the load while the run goes on.

A piece writes out/ID.cand (the kernel's candidates at MOUT) and out/ID.done (its stats line and time). The kernel
exits with 3 when a window could not be searched (LLL failure, enumeration over its cap, coefficients past 2^25);
the run then stops, and the piece is not done.

Stage 2 recomputes x^n with arb for every candidate and gives the relative distance d to the nearest boundary of
binary64 (floats and midpoints of the normal binades, multiples of 2^-1075 below 2^-1022, 2^-1075 itself, and the
overflow threshold (2^54 - 1)*2^970), as m = -log2(d). The search finds every (x, n) with |Z - round Z| < 2^-MOUT,
Z = x^n * 2^(53 - e) in [2^53, 2^54): every case with m > MOUT + 54 at least. pown.wc lists every candidate
(but subnormal results near no boundary), sorted by x then n; below m = MOUT + 54 it is what the search happened
to find.
"""
import argparse
import hashlib
import math
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.environ.get('PBIG_OUT') or os.path.join(HERE, 'out')
TASKS = os.path.join(HERE, 'data', 'tasks.txt')
PLAN = os.path.join(HERE, 'data', 'plan.txt')
EXE = os.path.join(HERE, 'build', 'pbig.exe' if os.name == 'nt' else 'pbig')
PY = sys.executable
DUTY = os.path.join(HERE, 'data', 'duty.txt')
MOUT = 47
WINS_PER_CHUNK = 4096


def plan(a):
    subprocess.run([PY, os.path.join(HERE, 'tools', 'tasks.py'), 'all', '--hmax', str(a.hmax), '-o', TASKS],
                   check=True)
    total = 0
    for line in open(TASKS):
        total += -(-int(line.split()[22]) // WINS_PER_CHUNK)
    with open(PLAN, 'w') as f:
        for i, c0 in enumerate(range(0, total, a.piece)):
            f.write(f'{i:05d} {c0} {min(total, c0 + a.piece)}\n')
    print(f'{total} chunks in {-(-total // a.piece)} pieces')


def pieces():
    return [(p, int(c0), int(c1)) for p, c0, c1 in (l.split() for l in open(PLAN))]


def done_ids():
    return {f[:-5] for f in os.listdir(OUT) if f.endswith('.done')} if os.path.isdir(OUT) else set()


def local(a):
    os.makedirs(OUT, exist_ok=True)
    ps = pieces()
    done = done_ids()
    todo = [p for p in ps if p[0] not in done]
    t_start, n = time.time(), 0
    for pid, c0, c1 in todo:
        t0 = time.time()
        env = dict(os.environ)
        if os.path.exists(DUTY):
            env['PBIG_DUTY'] = open(DUTY).read().strip()
        r = subprocess.run([EXE, 'lattice', TASKS, str(MOUT), os.path.join(OUT, pid + '.cand'), str(c0), str(c1)],
                           capture_output=True, text=True, env=env)
        dt = time.time() - t0
        st = [l for l in r.stderr.splitlines() if l.startswith('lattice:') or 'candidates' in l]
        if r.returncode != 0:
            print(f'piece {pid}: exit {r.returncode}\n{r.stderr[-2000:]}', flush=True)
            sys.exit(1)
        with open(os.path.join(OUT, pid + '.done'), 'w') as f:
            f.write(f'{dt:.1f}\n' + '\n'.join(st) + '\n')
        n += 1
        left = len(todo) - n
        rate = (time.time() - t_start) / n
        print(f'{time.strftime("%H:%M:%S")} piece {pid}: {dt:.0f} s (duty {env.get("PBIG_DUTY", "1")}), {st[-1]}; {left} left, '
              f'about {left * rate / 3600:.1f} h', flush=True)
        if a.max_hours and time.time() - t_start > a.max_hours * 3600:
            break


def status(a):
    ps = pieces()
    done = done_ids()
    ts = []
    for p, _, _ in ps:
        if p in done:
            ts.append(float(open(os.path.join(OUT, p + '.done')).readline()))
    left = len(ps) - len(ts)
    mean = sum(ts) / len(ts) if ts else float('nan')
    print(f'{len(ts)}/{len(ps)} pieces done, {mean:.0f} s each so far; {left} left, about {left * mean / 3600:.1f} h')


def stage2(a):
    import flint
    flint.ctx.prec = 512
    tasks = {}
    for line in open(TASKS):
        f = line.split()
        tasks[int(f[0])] = (int(f[1]), int(f[2]), int(f[3]))
    two = flint.arb(2)
    seen, rows = set(), []
    files = sorted(f for f in os.listdir(OUT) if f.endswith('.cand'))
    for fn in files:
        for line in open(os.path.join(OUT, fn)):
            t, m, _ = line.split()
            key = (int(t), int(m))
            if key in seen:
                continue
            seen.add(key)
            k, side, sg = tasks[key[0]]
            x = flint.arb(1) + side * flint.arb(k) * two ** (-52 if side > 0 else -53)
            n = sg * key[1]
            lt = x.log() / two.log() * n          # log2(x^n)
            e = int(lt.floor().unique_fmpz())
            if e < -1077 or e >= 1024:
                continue
            r = two ** lt
            q = max(e, -1022) - 53                # half the spacing of the binary64 numbers at r
            Z = r / two ** q
            j = (Z + flint.arb('0.5')).floor().unique_fmpz()
            B = flint.arb(int(j)) * two ** q
            if e == 1023 and int(j) == 2 ** 54:   # 2^1024 is no boundary; the overflow threshold is 2^54 - 1
                B = flint.arb(2 ** 54 - 1) * two ** q
            d = abs(r - B) / r
            mb = float((-d.log() / two.log()).mid()) if d > 0 else math.inf
            kind = 'float' if int(j) % 2 == 0 else 'midpoint'
            rows.append((mb, k, side, sg, n, kind, 1 + side * k * 2.0 ** (-52 if side > 0 else -53), e))
    # the kernel emits up to its error bound past 2^-MOUT, so the cases go down to m = 99 or so; below m = 90 are
    # only results under 2^-1022 near a point of the normal grid that is no boundary there
    low = [r for r in rows if r[0] < 90]
    if any(r[7] >= -1022 for r in low):
        raise SystemExit(f'normal results below m = 90: {[r for r in low if r[7] >= -1022][:5]}')
    rows = [r for r in rows if r[0] >= 90]
    rows.sort(key=lambda r: (r[6], r[4]))
    rel = os.path.join(HERE, 'release')
    os.makedirs(rel, exist_ok=True)
    wc = os.path.join(rel, 'pown.wc')
    with open(wc, 'w', newline='\n') as f:
        f.write(HEADER.format(lo=MOUT + 54, n=len(rows)))
        for mb, k, side, sg, n, kind, x, e in rows:
            f.write(f'{float.hex(x)} {n} # {mb:.2f}\n')
    top = sorted(rows, reverse=True)[:100]
    with open(os.path.join(rel, 'top.txt'), 'w', newline='\n') as f:
        for mb, k, side, sg, n, kind, x, e in top:
            f.write(f'{float.hex(x)} {n} # {mb:.2f} ({kind})\n')
    subprocess.run(['xz', '-9e', '-T0', '-k', '-f', wc], check=True)
    with open(os.path.join(rel, 'SHA256SUMS'), 'w', newline='\n') as f:
        for fn in ('pown.wc', 'pown.wc.xz'):
            h = hashlib.sha256()
            with open(os.path.join(rel, fn), 'rb') as g:
                for b in iter(lambda: g.read(1 << 20), b''):
                    h.update(b)
            f.write(f'{h.hexdigest()} *{fn}\n')
    print(f'{len(seen)} candidates, {len(rows)} cases ({len(low)} subnormal results near no boundary dropped); written to {rel}')
    for mb, k, side, sg, n, kind, x, e in top[:15]:
        print(f'  m = {mb:.2f}: x {float.hex(x)} n {n} ({kind})')


HEADER = """# pown(x, n) = x^n for binary64 x and 64-bit n with |n| > 2^53: every (x, n) the search of pown-big/ found,
# with m = -log2 of the relative distance from x^n to the nearest boundary of binary64, for all rounding modes
# (representable numbers and midpoints, 2^-1075 and the overflow threshold (2^54 - 1)*2^970). Complete for
# m > {lo}: below that, lines are what the search happened to find. {n} cases.
# Only x = 1 + k*2^-52 (k <= 373) and 1 - k*2^-53 (k <= 746) are listed: other x have |log2(x^n)| > 1077 for
# every such n. Format: x n  # m
"""

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['plan', 'local', 'status', 'stage2'])
    ap.add_argument('--hmax', type=float, default=64.0)
    ap.add_argument('--piece', type=int, default=1 << 22)
    ap.add_argument('--max-hours', type=float, default=0)
    a = ap.parse_args()
    {'plan': plan, 'local': local, 'status': status, 'stage2': stage2}[a.mode](a)


if __name__ == '__main__':
    main()
