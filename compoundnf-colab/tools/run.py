"""Production runs: plan, chunks with claims (resumable, shared by several workers), stage 2 and the .wc list.

    run.py plan                          write data/plan.txt: every chunk with its estimated time on an RX 7900 XTX
    run.py status                        done / claimed / left, in chunks and estimated XTX hours
    run.py local [--owner O] [--max-hours H]   run unclaimed chunks here, from the end of the plan
    run.py batch OWNER SECONDS OUT       claim chunks from the front of the plan worth SECONDS (XTX) for a remote
                                         worker; their ids go to OUT
    run.py run-list LIST [--owner O]     run the chunks listed (on a remote worker; no claims there)
    run.py release LIST                  drop the claims of the listed chunks that are not done
    run.py wc [--T 68] [-o FILE]         merge the stage-2 results into a worst-case list

A chunk is one kernel (w: walk, s: sweep) over x = (-1)^sign * t * 2^(e-23), t in [t0, t1). Its candidates at level
MOUT are checked exactly right away (stage 2, on the CPU while the GPU runs the next chunk) and dropped.
Its files in $CN_OUT (default out/):
    ID.claim   owner and time
    ID.s2.gz   lines "xbits n m": every case with m >= STORE (exact cases excluded)
    ID.done    stats: owner, times, candidates, cases with m in [MOUT, STORE) and >= STORE, exact cases
"""
import argparse
import gzip
import math
import concurrent.futures
import os
import shutil
import socket
import struct
import tarfile
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.environ.get('CN_OUT') or os.path.join(HERE, 'out')
PLAN = os.path.join(HERE, 'data', 'plan.txt')
LTAB = os.path.join(HERE, 'data', 'ltab.bin')
EXE = {k: os.path.join(HERE, 'build', f'cn{k}' + ('.exe' if os.name == 'nt' else '')) for k in ('walk', 'sweep')}
MOUT = 66
STORE = 68
WALK_B = 16384
WALK_RATE, SWEEP_RATE = 1.2e11, 5.5e10   # RX 7900 XTX, steps/s
CHUNK_SECONDS = 300                       # XTX target per chunk
LN2 = math.log(2)


def chunk_id(k, sign, e, t0):
    return f'{k}{sign}{e:+04d}_{t0:06x}'


def est_walk(sign, e, t0, t1):
    nx = t1 - t0
    x = (-1) ** sign * ((t0 + t1) / 2) * 2.0 ** (e - 23)
    l = abs(math.log1p(x))
    return nx * min(279 * LN2 / l, 2 ** 64) / WALK_RATE + 0.05


def est_sweep(sign, e, t0, t1):
    nx = t1 - t0
    x = (-1) ** sign * ((t0 + t1) / 2) * 2.0 ** (e - 23)
    Y = abs(math.log1p(x)) * 2.0 ** 63
    if Y < 2.0 ** -26:
        js = 0
    elif Y < LN2 / 2:
        js = 2 ** 24 * (math.expm1(Y) + 2 * -math.expm1(-Y)) + 8
    else:
        js = 2 ** 24
    return nx * js / SWEEP_RATE + 0.05


def make_plan():
    chunks = []
    ranges = [('walk', 0, e) for e in range(-16, 128)] + [('walk', 1, e) for e in range(-16, 0)]
    ranges += [('sweep', s, e) for e in range(-17, -93, -1) for s in (0, 1)]
    for k, sign, e in ranges:
        est = est_walk if k == 'walk' else est_sweep
        nx = 1 << 23
        while nx > 1 << 12 and est(sign, e, 1 << 23, (1 << 23) + nx) > CHUNK_SECONDS:
            nx >>= 1
        for t0 in range(1 << 23, 1 << 24, nx):
            chunks.append((chunk_id(k[0], sign, e, t0), k, sign, e, t0, t0 + nx, est(sign, e, t0, t0 + nx)))
    return chunks


def load_plan():
    out = []
    for l in open(PLAN):
        if l.startswith('#'):
            continue
        i, k, s, e, t0, t1, est = l.split()
        out.append((i, k, int(s), int(e), int(t0, 16), int(t1, 16), float(est)))
    return out


def path(i, ext):
    return os.path.join(OUT, f'{i}.{ext}')


def is_done(i):
    return os.path.exists(path(i, 'done'))


def claim(i, owner):
    try:
        fd = os.open(path(i, 'claim'), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, f'{owner} {time.strftime("%Y-%m-%d %H:%M:%S")}\n'.encode())
    os.close(fd)
    return True


def run_kernel(c):
    """Stage 1: the candidates of chunk c in ID.cand.tmp. A run that overflows the kernel's candidate buffer is
    split in halves (tiny |l| makes almost every reachable boundary a candidate)."""
    i, k, sign, e, t0, t1, est = c
    tmp = path(i, 'cand.tmp')
    infos = []

    def go(a, b, out):
        args = [EXE[k], 'binade', str(sign), str(e), str(a), str(b), str(MOUT)]
        args += [str(WALK_B), out] if k == 'walk' else [LTAB, out]
        p = subprocess.run(args, capture_output=True, text=True, env=dict(os.environ, CN_BRIEF='1'))
        if p.returncode == 3 and b - a > 1:
            m = (a + b) // 2
            with open(out, 'wb') as f:
                for lo, hi in ((a, m), (m, b)):
                    go(lo, hi, out + '.part')
                    with open(out + '.part', 'rb') as g:
                        shutil.copyfileobj(g, f)
            os.remove(out + '.part')
        elif p.returncode:
            raise RuntimeError(f'{i}: exit {p.returncode}: {p.stderr.strip()}')
        else:
            infos.append(p.stderr.strip())

    go(t0, t1, tmp)
    return infos[0] if len(infos) == 1 else f'{len(infos)} runs; first: {infos[0]}'


def stage2_chunk(c, owner, gpu_s, info):
    """Stage 2 of chunk c: check its candidates exactly, write ID.s2.gz and ID.done, drop the candidates."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import cnref
    import cnsweep
    t = time.time()
    i, k = c[0], c[1]
    xs, hits, ncand = {}, {}, 0
    with open(path(i, 'cand.tmp')) as f:
        for l in f:
            p = l.split()
            ncand += 1
            x = float.fromhex(p[0])
            X_ = xs.get(x)
            if X_ is None:
                if len(xs) > 4096:
                    xs.clear()
                X_ = xs[x] = cnref.X(x)
            if k == 'walk':
                n = int(p[1])
                e = cnref.exact(X_, n)
                found = [(n, e)] if cnref.is_case(e, MOUT) else []
            else:
                found = cnsweep.stage2_cases(X_, int(p[1]), int(p[2]), MOUT)
            for n, e in found:
                hits[(x, n)] = cnref.DB - math.log2(abs(e[2])) if e[2] else math.inf
    low = sum(1 for m in hits.values() if m < STORE)
    exact = sum(1 for m in hits.values() if m == math.inf)
    keep = sorted((struct.unpack('<I', struct.pack('<f', x))[0], n, m) for (x, n), m in hits.items()
                  if STORE <= m < math.inf)
    with gzip.open(path(i, 's2.gz.tmp'), 'wt', newline='\n') as f:
        f.writelines(f'{xb:08x} {n} {m:.2f}\n' for xb, n, m in keep)
    os.replace(path(i, 's2.gz.tmp'), path(i, 's2.gz'))
    os.remove(path(i, 'cand.tmp'))
    with open(path(i, 'done'), 'w', newline='\n') as f:
        f.write(f'{owner} gpu {gpu_s:.1f}s stage2 {time.time() - t:.1f}s est {c[6]:.1f}s | cand {ncand} '
                f'low {low} high {len(keep)} exact {exact} | {info}\n')
    return i, len(keep)


def run_chunks(chunks, owner, take=lambda c: True, deadline=math.inf, on_done=lambda: None):
    """Run the chunks in order (those take() accepts): the GPU kernel here, stage 2 in a process pool."""
    n = 0
    with concurrent.futures.ProcessPoolExecutor(max(1, min(4, (os.cpu_count() or 2) - 1))) as pool:
        pend = []
        for c in chunks:
            if time.time() > deadline:
                break
            if is_done(c[0]) or not take(c):
                continue
            t = time.time()
            info = run_kernel(c)
            dt = time.time() - t
            pend.append(pool.submit(stage2_chunk, c, owner, dt, info))
            n += 1
            print(f'{time.strftime("%H:%M:%S")} {c[0]} gpu {dt:.0f}s (est {c[6]:.0f}s)', flush=True)
            while len(pend) > 8:  # keep stage 2 from falling far behind
                pend.pop(0).result()
                on_done()
            for f in [f for f in pend if f.done()]:
                pend.remove(f)
                f.result()
                on_done()
        for f in pend:
            f.result()
            on_done()
    return n


def cmd_plan(args):
    chunks = make_plan()
    os.makedirs(os.path.dirname(PLAN), exist_ok=True)
    with open(PLAN, 'w', newline='\n') as f:
        f.write('# id kernel sign e t0 t1 est_xtx_seconds\n')
        for i, k, s, e, t0, t1, est in chunks:
            f.write(f'{i} {k} {s} {e} {t0:06x} {t1:06x} {est:.1f}\n')
    w = sum(c[6] for c in chunks if c[1] == 'walk')
    s = sum(c[6] for c in chunks if c[1] == 'sweep')
    print(f'{len(chunks)} chunks; walk {w / 3600:.1f} h, sweep {s / 3600:.1f} h (XTX estimates)')


def cmd_status(args):
    plan = load_plan()
    st = {'done': [0, 0.0], 'claimed': [0, 0.0], 'left': [0, 0.0]}
    for c in plan:
        k = 'done' if is_done(c[0]) else 'claimed' if os.path.exists(path(c[0], 'claim')) else 'left'
        st[k][0] += 1
        st[k][1] += c[6]
    tot = sum(v[1] for v in st.values())
    print(' | '.join(f'{k} {n} chunks, {h / 3600:.1f} h' for k, (n, h) in st.items()) +
          f' | {100 * st["done"][1] / tot:.1f}% done')


def cmd_local(args):
    owner = args.owner or f'local-{socket.gethostname()}'
    n = run_chunks(load_plan()[::-1], owner, lambda c: claim(c[0], owner), time.time() + args.max_hours * 3600)
    print(f'local: {n} chunks')


def cmd_batch(args):
    plan = load_plan()
    got, tot = [], 0.0
    for c in plan:
        if tot >= args.seconds:
            break
        if is_done(c[0]) or not claim(c[0], args.owner):
            continue
        got.append(c[0])
        tot += c[6]
    with open(args.out, 'w', newline='\n') as f:
        f.write(''.join(i + '\n' for i in got))
    print(f'{len(got)} chunks, {tot:.0f} s (XTX)')


def cmd_run_list(args):
    plan = {c[0]: c for c in load_plan()}
    ids = open(args.list).read().split()

    def pack():  # the results so far, for a remote worker's runner to fetch at any time
        if args.pack:
            with tarfile.open(args.pack + '.tmp', 'w:gz') as t:
                for i in ids:
                    if is_done(i):
                        t.add(path(i, 's2.gz'), f'{i}.s2.gz')
                        t.add(path(i, 'done'), f'{i}.done')
            os.replace(args.pack + '.tmp', args.pack)

    n = run_chunks([plan[i] for i in ids], args.owner, on_done=pack)
    pack()
    print(f'run-list: {n} chunks')


def cmd_release(args):
    for i in open(args.list).read().split():
        if not is_done(i) and os.path.exists(path(i, 'claim')):
            os.remove(path(i, 'claim'))


def hexf(xb):
    """binary32 bits as a short hex float, e.g. -0x1.555556p-75 (subnormals as 0x0.xxxxxxp-126)."""
    sg = '-' if xb >> 31 else ''
    e, m = (xb >> 23) & 255, xb & 0x7fffff
    if e == 0:
        return f'{sg}0x0.{m << 1:06x}p-126'.replace('.000000', '')
    frac = f'{m << 1:06x}'.rstrip('0')
    return f'{sg}0x1{"." + frac if frac else ""}p{e - 127:+d}'


def cmd_wc(args):
    missing = [c[0] for c in load_plan() if not is_done(c[0])]
    if missing:
        sys.exit(f'{len(missing)} chunks not done, e.g. {missing[:3]}')
    fx = lambda xb: struct.unpack('<f', struct.pack('<I', xb))[0]
    # chunks cover disjoint x ranges: in the order of their x values, each sorted by (x, n) on its own
    chunks = sorted(load_plan(), key=lambda c: fx((c[2] << 31) | ((c[3] + 127) << 23) | (c[4] & 0x7fffff)))
    total = 0
    with open(args.out, 'w', newline='\n') as f:
        f.write(f'# compoundnf(x, n) = (1+x)^n for binary32 x and 64-bit n: every (x, n) whose result has at least\n'
                f'# {args.T:g} identical bits after the round bit (m >= {args.T:g}), for all rounding modes (distances to\n'
                f'# both representable numbers and midpoints). Exact cases are excluded; tools/exact.py lists them.\n'
                f'# Format: x n  # m\n')
        for c in chunks:
            rows = []
            with gzip.open(path(c[0], 's2.gz'), 'rt') as g:
                for l in g:
                    xb, n, m = l.split()
                    if float(m) >= args.T:
                        rows.append((fx(int(xb, 16)), int(n), int(xb, 16), m))
            rows.sort()
            f.writelines(f'{hexf(xb)} {n} # {m}\n' for _, n, xb, m in rows)
            total += len(rows)
    print(f'{total} cases with m >= {args.T}')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('plan')
    sub.add_parser('status')
    p = sub.add_parser('local')
    p.add_argument('--owner')
    p.add_argument('--max-hours', type=float, default=1e9)
    p = sub.add_parser('batch')
    p.add_argument('owner')
    p.add_argument('seconds', type=float)
    p.add_argument('out')
    p = sub.add_parser('run-list')
    p.add_argument('list')
    p.add_argument('--owner', default='remote')
    p.add_argument('--pack', help='keep a tar.gz of the finished chunks of LIST here')
    p = sub.add_parser('release')
    p.add_argument('list')
    p = sub.add_parser('wc')
    p.add_argument('--T', type=float, default=68)
    p.add_argument('-o', '--out', default=os.path.join(HERE, 'data', 'compoundnf.wc'))
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    {'plan': cmd_plan, 'status': cmd_status, 'local': cmd_local, 'batch': cmd_batch, 'run-list': cmd_run_list,
     'release': cmd_release, 'wc': cmd_wc}[args.cmd](args)


if __name__ == '__main__':
    main()
