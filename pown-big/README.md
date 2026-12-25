# pown-big

Search for hard-to-round cases of binary64 `pown(x, n) = x^n` with `|n| > 2^53`, the region where mathri's `mathri_pown_cr` may fail for want of a search (mathri `docs/pow.md`, section `pown`). It runs on the local RX 7900 XTX.

Status: the search is done. Every `(x, n)` with `m > 101` is in `pown.wc.xz` (1,861,134 cases found, 1,156,819 of them above `m = 101`), published as the GitHub release [`pown-big-wc`](https://github.com/lifthrasiir/mathri-tmd/releases/tag/pown-big-wc). The worst is `m = 121.23`. See [Results](#results).

## Results

The run (2026-12-24 to 25, 812 pieces, about 30 h: 70% of the GPU's time for the edge checks, 90% for production) had no window it could not search: no LLL failure, no enumeration past its cap, no coefficient past 2^25. It gave 1,918,785 candidates. Stage 2 (arb, 512 bits, 3 minutes) kept 1,861,134 cases; the other 56,602 are results below `2^-1022` near a point of the normal grid that is no boundary there.

| x | n | m | boundary |
|---|---|---|---|
| 0x1.0000000000007p+0 | −40381421968974318 | 121.23 | midpoint |
| 0x1.ffffffffffff9p-1 | −49714065694410889 | 121.02 | float |
| 0x1.fffffffffffffp-1 | 3229682876756092705 | 119.86 | float |
| 0x1.0000000000010p+0 | −53696484180796639 | 119.69 | float |
| 0x1.fffffffffffb2p-1 | −69956781385261830 | 119.17 | midpoint |

The counts follow a random model: 1,156,819 cases with `m > 101` predict about 2,260 with `m > 110` (2,292 found) and a maximum near 121.1.

## Usage

```sh
../.venv/Scripts/python tools/consts.py              # src/consts.h: 2^(h/4096), ln 2, 1/i in Q1.127 (arb)
./build.ps1                                          # build\pbig.exe with hipcc
../.venv/Scripts/python tools/tasks.py all -o data/tasks.txt [--hmax 64]   # the tasks, with the setup of each
build/pbig brute TASKS mout OUT                      # every m of every task (short ranges only)
build/pbig lattice TASKS mout OUT [C0 C1]            # every window of every task (chunks C0..C1)
../.venv/Scripts/python tools/compare.py BRUTE LATTICE mout [--tasks T --exact N]   # the two agree
../.venv/Scripts/python tools/bench.py TASKS [--samples S --chunks C]    # time of the whole run, from samples
tools/val.sh [OUTDIR]                                # the long checks (about 40 min at full duty)
echo 0.7 > data/duty.txt                             # the GPU's share of the time, reread for each piece
../.venv/Scripts/python tools/run.py plan|local|status|stage2           # production; stage2 writes release/
```

## Domain

`x^n` reaches the range of binary64 with `|n| > 2^53` only for `|log2 x| < 1077/2^53`: `x = 1 + k·2^-52` with `k ≤ 373` and `x = 1 − k·2^-53` with `k ≤ 746` (the sign of `x` only flips the result). A task is one such `x` with one sign of `n`: `n = sg·m`, `m ∈ [2^53 + 1, M1]`, `M1 ≤ 2^63` (`2^63 − 1` for `n > 0`), with `t = n·log2 x ∈ [−1077, 1025]`. There are 2,184 tasks.

With `θ = frac(t)`, `Z = 2^(53+θ) ∈ [2^53, 2^54)`, every boundary of binary64 is an integer `Z`: floats are even, midpoints odd; below `2^-1022` the boundaries are a subset (multiples of `2^s`); `2^-1075` and the overflow threshold `(2^54 − 1)·2^970` are integers too. A case is `|Z − round Z| < 2^-mout`; production uses `mout = 47`, about 2^20.7 cases expected. `x^n` is never a boundary here: the odd part of `(2^52 ± k)^n` is far past `2^54`.

## Method

For one task, `m ↦ (m, v = m·λ − e)` (`λ = sg·log2 x`) is a 2D lattice of determinant 1. The kernel cuts `θ ∈ [0, 1)` into `Nw` windows of half-width `w = 1/(2 Nw)`; in a window around `θ0`, `Z = Z0 + c1·u + c2·u² + c3·u³ + …` with `u = v − θ0`, `c1 = Z0 ln 2`, `c2 = Z0 ln²2/2`. With `b1, b2` a basis of the 2D lattice reduced for the box `[M0, M1] × [−w, w]` (Gauss, on the host) and `r` the lattice point nearest the window's center, the points are `r + a·b1 + c·b2`, and a case satisfies `|y| ≤ 1` componentwise for

    y1 = (m − mmid)/Mh,   y2 = u/w,   y3 = (Z0 + c1·u + c2·w²/2 − J)/ε,   ε = 2^-mout + c2·w²/2 + c3·w³ + slack,

linear in the integers `(a, c, J)`. That 3D lattice is reduced by LLL (in double, warm-started from the previous window's basis: about 4 iterations a window) and enumerated: the dual basis bounds two coefficients, and the third is solved exactly for each pair, in float from a corner computed in double (in double for the rare resonance windows, where `2k·2^θ` is near an integer and consecutive `m` move `Z` by almost exactly an integer). Each point is checked in fixed point: `Z0 + c1·u mod 1` from the 64-bit fractions `F`, `α = c1·v1`, `β = c1·v2`, then the `c2`, `c3` terms.

- **Fixed point.** `λ mod 1` has 256 bits; `θ`, `u` come from `m·λ` exactly to `2^-192`. `Z0 = 2^(53+θ0)` is the Q1.127 `2^θ0` (a table of `2^(h/4096)` and a degree-9 series), stepped from window to window by `2^(2w)` and recomputed at the start of each chunk of 4096 windows.
- **Window size.** `Nw` makes the expected number of lattice points in a window's box `hmax`: more points cost enumeration, fewer cost more windows. `hmax = 64` is near the optimum (below).
- **Short ranges.** A task whose `m` range covers `θ` less than once (only in the checks) gets windows over the part it covers, sized for its density.

## Checks

`tools/compare.py` requires every brute-force case with `|d| < 2^-mout` among the lattice's candidates, nothing else below the limit, and the two distances within `2^-44`. The brute force agrees with arb within `2^-64` on samples.

| check | pairs | mout | cases | result |
|---|---|---|---|---|
| 8 random tasks cut to 2^33, seeds 1–3 | 3·2^36 | 20 | about 131,000 each | equal |
| `k = 8192` (beyond the search, so that `θ` wraps about 2.6 times in 2^41 values of `m`) | 2^41 | 20 | 4,198,380 | equal; arb agrees with the brute force within 2^-64 |
| whole edge task `k = 710`, `x < 1`, `n < 0` (overflow) | 2^42.5 | 24 | 720,676 | equal; arb within 2^-64 |
| whole edge task `k = 746`, `x < 1`, `n > 0` (down to `2^-1075`) | 2^42.5 | 24 | 747,408 | equal; arb within 2^-64 |

## Cost

`tools/bench.py` times spread samples of the plan (65,536 chunks each, enough to fill the GPU):

| hmax | windows | mean rate | whole run |
|---|---|---|---|
| 8 | 2^44.66 | 2.0·10^8/s | 38 h |
| 16 | 2^44.33 | 2.0·10^8/s | 31 h |
| 32 | 2^44.0 | 1.8·10^8/s | 27 h |
| 64 | 2^43.66 | 1.55·10^8/s | 25 h |
| 128 | 2^43.33 | 1.25·10^8/s | 25 h |

What made it fast enough:
- LLL written out for dimension 3, so nothing is indexed at run time: the first version spilled 320 bytes a lane to scratch memory (1.6× faster).
- The enumeration in float around a double corner, reciprocals hoisted out of the loop, the widest range innermost and a float pre-filter before the fixed-point check. FP64 runs at 1/32 of FP32 on RDNA3 (2×).
- The window count any integer rather than a power of two, so that each task gets the `hmax` it is planned for.
- Launches of 256 windows a thread (`PBIG_SLICE`), about 0.1 s each, cold at the start of each slice: 1.77·10^8 windows/s, 22 h at full duty. Short launches keep the desktop responsive; `PBIG_DUTY` (from `data/duty.txt` in production) sleeps between them.
