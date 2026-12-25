#!/bin/sh
# Brute force against the lattice kernel (hmax 64) on whole edge tasks and on a range that wraps theta.
#   tools/val.sh OUTDIR
set -e
cd "$(dirname "$0")/.."
PY=../.venv/Scripts/python
O=${1:-build/val}
mkdir -p "$O"
[ -f data/duty.txt ] && export PBIG_DUTY=$(cat data/duty.txt)
run() {  # name mout tasks-args...
    name=$1; mout=$2; shift 2
    $PY tools/tasks.py custom "$@" --hmax 64 -o "$O/$name.txt"
    ./build/pbig.exe brute "$O/$name.txt" "$mout" "$O/$name.brute" 2>&1 | tail -1
    ./build/pbig.exe lattice "$O/$name.txt" "$mout" "$O/$name.lat" 2>&1 | tail -2
    $PY tools/compare.py "$O/$name.brute" "$O/$name.lat" "$mout" --tasks "$O/$name.txt" --exact 300
}
M0=9007199254740993
[ -n "$SKIP_WRAP" ] || run wrap8192 20 8192 -1 1 $M0 2199023255552
run edge710 24 710 -1 -1 $M0 6036854229769
run edge746 24 746 -1 1 $M0 6272602248035
