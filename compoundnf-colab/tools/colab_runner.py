"""Run plan chunks on Colab GPU VMs (tools/run.py batch / run-list), fetching results every few minutes.

    colab_runner.py [--slots 3] [--floor 10] [--probe-every 30] [--attempts 60] [--adopt NAME:GPU]...

Each slot holds one VM and feeds it batches of about an hour, claimed from the front of the plan (the local XTX
takes them from the end). The VM keeps a tarball of its finished chunks, fetched at every check, so stopping a VM
loses at most the chunk in flight; unfinished claims are released.
T4 is used at first. Every PROBE minutes, while some slot is not an L4, an L4 is requested: as an extra session if
the account allows it (a T4 then retires after its batch), or else in place of a T4 (retired after its batch,
re-created as a T4 if the L4 fails). Retiring at a batch end loses no work.
No new VM or batch starts while the Colab balance is below FLOOR units.
Logs to stdout; stop with Ctrl-C (every VM is stopped and its claims released).
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, 'tools'))
import run  # noqa: E402

CJ = os.path.expanduser('~/.claude/skills/colab-jobs/colabjob.py')
STAGE = os.path.join(os.environ.get('CN_STAGE') or os.path.join(HERE, 'build', 'colab'))
BATCH = {'T4': 1100, 'L4': 2200}  # XTX seconds per batch, about an hour on each
CHECK_H = 0.17                    # fetch results every ~10 minutes
lock = threading.Lock()
stopping = threading.Event()

JOB = r'''set -e
cd /content/w/cn
python3 -c 'import flint' 2>/dev/null || python3 -m pip -q install python-flint
h=$(cat src/* build.sh | md5sum)
if [ ! -x build/cnsweep ] || [ "$(cat build/.src 2>/dev/null)" != "$h" ]; then
  cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)
  ARCH=sm_$cc bash build.sh
  echo "$h" > build/.src
fi
nvidia-smi --query-gpu=name --format=csv,noheader
rm -f /content/w/res.tgz
python3 tools/run.py run-list /content/w/list.txt --owner OWNER --pack /content/w/res.tgz
'''


def log(*a):
    with lock:
        print(time.strftime('%m-%d %H:%M:%S'), *a, flush=True)


def cj(*args, timeout=1800):
    try:
        p = subprocess.run([sys.executable, CJ, *args], capture_output=True, text=True, encoding='utf-8',
                           errors='replace', timeout=timeout)
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -1, 'timeout'


def balance():
    try:
        out = subprocess.run(['colab', 'usage'], capture_output=True, text=True, timeout=120).stdout
        return float(re.search(r'balance:\s*([\d.]+)', out).group(1))
    except Exception:
        return None


def stage_bundle():
    cn = os.path.join(STAGE, 'cn')
    shutil.rmtree(cn, ignore_errors=True)
    os.makedirs(os.path.join(cn, 'data'))
    for d in ('src', 'tools'):
        shutil.copytree(os.path.join(HERE, d), os.path.join(cn, d), ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy(os.path.join(HERE, 'build.sh'), cn)
    for f in ('plan.txt', 'ltab.bin'):
        shutil.copy(os.path.join(HERE, 'data', f), os.path.join(cn, 'data'))
    return cn


class Slot:
    def __init__(self, runner, name, gpu):
        self.r, self.name, self.gpu = runner, name, gpu
        self.retire = False
        self.dir = os.path.join(STAGE, name)
        os.makedirs(self.dir, exist_ok=True)

    def fetch(self):
        tgz = os.path.join(self.dir, 'res.tgz')
        if os.path.exists(tgz):
            os.remove(tgz)
        rc, _ = cj('get', self.name, 'res.tgz', tgz, timeout=900)
        if rc == 0 and os.path.exists(tgz):
            try:
                with tarfile.open(tgz) as t:
                    for m in t.getmembers():  # s2.gz before done: a chunk is done only with its results
                        if m.name.endswith('.s2.gz') and re.fullmatch(r'[\w+-]+\.s2\.gz', m.name):
                            t.extract(m, run.OUT)
                    for m in t.getmembers():
                        if m.name.endswith('.done') and re.fullmatch(r'[\w+-]+\.done', m.name):
                            t.extract(m, run.OUT)
            except (tarfile.TarError, OSError) as e:
                log(self.name, 'bad res.tgz:', e)

    def release(self, lst):
        if os.path.exists(lst):
            run.cmd_release(argparse.Namespace(list=lst))

    def work(self):
        """Run batches until the plan is exhausted, the balance is low, or the slot is retired. True if the VM is
        still fine (for a retired slot)."""
        cn = self.r.bundle
        rc, out = cj('push', self.name, cn, timeout=1800)
        if rc:
            log(self.name, 'push failed:', out[-300:])
            return False
        owner = f'colab-{self.gpu}-{self.name}'
        job = os.path.join(self.dir, 'job.sh')
        with open(job, 'w', newline='\n') as f:
            f.write(JOB.replace('OWNER', owner))
        lst = os.path.join(self.dir, 'list.txt')
        while not stopping.is_set() and not self.retire:
            b = balance()
            if b is not None and b < self.r.args.floor:
                log(self.name, f'balance {b} below the floor; stopping')
                return True
            with lock:
                run.cmd_batch(argparse.Namespace(owner=owner, seconds=BATCH[self.gpu], out=lst))
            ids = open(lst).read().split()
            if not ids:
                log(self.name, 'no chunks left')
                self.r.exhausted = True
                return True
            try:
                rc, out = cj('push', self.name, lst, timeout=900)
                if rc:
                    log(self.name, 'list push failed:', out[-300:])
                    return False
                rc, out = cj('run', self.name, job, timeout=900)
                if rc:
                    log(self.name, 'run failed:', out[-300:])
                    return False
                log(self.name, f'{self.gpu} batch: {len(ids)} chunks {ids[0]}..{ids[-1]}')
                t = time.time()
                while True:
                    rc, out = cj('wait', self.name, str(CHECK_H), timeout=7200)
                    self.fetch()
                    nd = sum(run.is_done(i) for i in ids)
                    if rc == 0:
                        log(self.name, f'batch done: {nd}/{len(ids)} chunks in {(time.time() - t) / 60:.0f} min')
                        break
                    if rc != 3:
                        log(self.name, f'wait {rc}:', out[-500:])
                        return False
                    if stopping.is_set():
                        log(self.name, f'stopping mid-batch ({nd}/{len(ids)} chunks done)')
                        return True
            finally:
                self.release(lst)
        return True

    def stop(self):
        rc, out = cj('stop', self.name, timeout=600)
        log(self.name, 'stopped' if rc == 0 else f'stop failed: {out[-200:]}')


class Runner:
    def __init__(self, args):
        self.args = args
        self.bundle = stage_bundle()
        self.slots = {}   # index -> Slot
        self.exhausted = False
        self.gen = 0

    def name(self, gpu):
        self.gen += 1
        return f'cn-{gpu.lower()}-{os.getpid() % 1000}-{self.gen}'

    def new_vm(self, gpu):
        name = self.name(gpu)
        rc, out = cj('new', name, '--gpu', gpu, timeout=1200)
        if rc:
            return None, out
        return Slot(self, name, gpu), out

    def slot_thread(self, idx, slot):
        try:
            slot.work()
        except Exception as e:
            log(slot.name, 'error:', repr(e))
        finally:
            slot.stop()
            with lock:
                if self.slots.get(idx) is slot:
                    del self.slots[idx]

    def start(self, idx, slot):
        with lock:
            self.slots[idx] = slot
        threading.Thread(target=self.slot_thread, args=(idx, slot), daemon=True).start()
        log(slot.name, f'started in slot {idx}')

    def low_balance(self):
        b = balance()
        return b is not None and b < self.args.floor

    def index(self):
        return next(i for i in range(1000) if i not in self.slots)

    def retire_t4(self):
        t4 = [s for s in self.slots.values() if s.gpu == 'T4' and not s.retire]
        if t4:
            t4[0].retire = True
            log(t4[0].name, 'retires after its batch, for an L4')
        return bool(t4)

    def try_l4(self, idx):
        slot, out = self.new_vm('L4')
        if slot:
            self.start(idx, slot)
        else:
            log('L4 not available:', out.splitlines()[-1][:160] if out else '')
        return slot, out

    def main(self):
        n = self.args.slots
        for a in self.args.adopt:
            name, gpu = a.split(':')
            self.start(self.index(), Slot(self, name, gpu))
        last_probe = 0
        extra_refused = False
        awaiting = False  # a T4 retires to free a session for an L4 attempt
        fails = 0
        while not stopping.is_set() and not self.exhausted:
            if self.low_balance():
                log('balance below the floor; waiting for the slots to finish')
                break
            if not self.slots:  # no VM at all: an L4, else a T4, every minute, up to --attempts times in a row
                slot, out = self.new_vm('L4')
                if not slot:
                    slot, out = self.new_vm('T4')
                if slot:
                    fails = 0
                    last_probe = time.time()
                    self.start(self.index(), slot)
                else:
                    fails += 1
                    log(f'allocation attempt {fails}/{self.args.attempts} failed:',
                        out.splitlines()[-1][:120] if out else '')
                    if fails >= self.args.attempts:
                        log('giving up')
                        break
                time.sleep(60)
                continue
            free = n - len(self.slots) > 0
            nl4 = sum(s.gpu == 'L4' for s in self.slots.values())
            if awaiting:
                if free:
                    awaiting = False
                    last_probe = time.time()
                    self.try_l4(self.index())
            elif nl4 < n and time.time() - last_probe > self.args.probe_every * 60:
                last_probe = time.time()
                if free:
                    self.try_l4(self.index())
                elif not extra_refused:
                    slot, out = self.new_vm('L4')
                    if slot:
                        self.start(self.index(), slot)  # an extra session; a T4 makes room
                        self.retire_t4()
                    elif 'precondition' in out.lower():
                        log('no extra session allowed: L4 attempts will replace a T4')
                        extra_refused = True
                        awaiting = self.retire_t4()
                    else:
                        log('L4 not available:', out.splitlines()[-1][:160] if out else '')
                else:
                    awaiting = self.retire_t4()
            if not awaiting:
                while len(self.slots) < n and not self.exhausted and not stopping.is_set():
                    idx = self.index()
                    slot, out = self.new_vm('T4')
                    if not slot:
                        log('T4 not available:', out.splitlines()[-1][:160] if out else '')
                        break
                    self.start(idx, slot)
            time.sleep(60)
        while self.slots:
            time.sleep(30)
        log('runner done')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--slots', type=int, default=3)
    ap.add_argument('--floor', type=float, default=10)
    ap.add_argument('--probe-every', type=float, default=30)
    ap.add_argument('--attempts', type=int, default=60, help='allocation attempts in a row while no VM runs')
    ap.add_argument('--adopt', action='append', default=[], help='use a running VM of colabjob.py, e.g. cn-l4-1:L4')
    args = ap.parse_args()
    r = Runner(args)
    try:
        r.main()
    except KeyboardInterrupt:
        log('interrupted: stopping every VM')
        stopping.set()
        while r.slots:
            time.sleep(10)


if __name__ == '__main__':
    main()
