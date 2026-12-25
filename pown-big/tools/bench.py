"""Estimate the whole run's time from samples: S ranges of C chunks evenly spread over the plan.

    bench.py TASKS [--samples S] [--chunks C] [--mout 47]
"""
import argparse
import os
import re
import subprocess

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.path.join(HERE, 'build', 'pbig.exe' if os.name == 'nt' else 'pbig')
WINS_PER_CHUNK = 4096

ap = argparse.ArgumentParser()
ap.add_argument('tasks')
ap.add_argument('--samples', type=int, default=8)
ap.add_argument('--chunks', type=int, default=4096)
ap.add_argument('--mout', type=int, default=47)
a = ap.parse_args()
total = 0
for line in open(a.tasks):
    f = line.split()
    total += -(-int(f[22]) // WINS_PER_CHUNK)
tw, tt = 0.0, 0.0
for i in range(a.samples):
    c0 = (2 * i + 1) * total // (2 * a.samples)
    r = subprocess.run([EXE, 'lattice', a.tasks, str(a.mout), os.devnull, str(c0), str(c0 + a.chunks)],
                       capture_output=True, text=True)
    m = re.findall(r'([\d.e+]+) windows, ([\d.]+) s', r.stderr)
    w, t = float(m[-1][0]), float(m[-1][1])
    st = [l for l in r.stderr.splitlines() if l.startswith('lattice:')][0]
    print(f'chunk {c0}: {w / t:.3g} windows/s; {st[9:]}', flush=True)
    tw, tt = tw + w, tt + t
rate = tw / tt
print(f'{total} chunks, mean {rate:.3g} windows/s: about {total * WINS_PER_CHUNK / rate / 3600:.1f} h in all')
