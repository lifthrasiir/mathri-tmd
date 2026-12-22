# compoundnf-colab

Search for hard-to-round cases of `compoundnf(x, n) = (1+x)^n`, with `x` binary32 and `n` any 64-bit integer. It is meant to produce a CORE-MATH-style worst-case (`.wc`) list. It runs on Colab GPUs.

Status: the search is done. Every `(x, n)` with `m >= 68` is in `compoundnf.wc.xz` (66,764,862 cases), published as a GitHub release. See [Results](#results).

## Usage

```sh
python tools/exact.py -o data/exact.txt     # exact cases, n >= 2 and n <= -1
python tools/model.py [--B 32 63] [--T 68]   # population, heuristic m_max and cost per bound |n| <= 2^B
../.venv/Scripts/python tools/cnref.py test [--n 40] [--seed S]   # CPU reference cross-checks (python-flint)
./build.ps1                                  # build\cnwalk.exe with hipcc (local); build.sh: nvcc (Colab, ARCH=sm_75)
build/cnwalk binade SIGN EXPO T0 T1 mout B OUT   # walk every n of x = ±t*2^(EXPO-23), t in [T0, T1)
../.venv/Scripts/python tools/cnwalk.py check [--n 200] [--seed S] [--B 512]   # GPU walk against the reference
../.venv/Scripts/python tools/ltab.py -o data/ltab.bin   # ln(J0/2^24) table for the sweep (2 MB)
build/cnsweep binade SIGN EXPO T0 T1 mout data/ltab.bin OUT   # sweep every boundary of x = ±t*2^(EXPO-23), EXPO <= -17
../.venv/Scripts/python tools/cnsweep.py check [--n 30] [--seed S]   # GPU sweep against the reference
../.venv/Scripts/python tools/run.py plan|status|local|wc ...          # production: chunks, workers, the .wc
../.venv/Scripts/python tools/colab_runner.py [--slots 1] [--attempts 60] [--adopt NAME:GPU]   # Colab GPU worker
```

The walk (`src/walk.cu`) keeps `r = Z·2^(q−127)`, with `Z` a normalized 128-bit integer.
- **Steps.** `Z ← Z ± ⌊Z·t / 2^(23−e)⌋`, from 32×32-bit products. For `x ≥ 1` it is a 128-bit multiply.
- **Anchors.** Each thread starts its block at `(1+x)^n0`, computed exactly by square-and-multiply in 128-bit floating point, with a long-division reciprocal for `n0 < 0`.
- **Error bound.** It is `9|n0| + 8` plus 3 units per step (`2/(1+x) + 2` for `x < 0`), in units of `Z` (2^-128 relative).
- **Hits.** Each `n` is checked against the boundaries of its binade, with the subnormal grid and the midpoint `2^-150` from below as rare cases.
- **Output.** Each candidate is a line `x n d e`: the 128-bit distance and its error bound.

`cnwalk.py check` compares the kernel with the CPU reference in four ways.
- Brute force over random windows, including windows that reach past both ends of the range into saturation.
- The binade mode over the whole `n` range of a few `x`.
- The exact-case list.
- Every reported distance against its exact value. The error stays within the bound with a factor 2^-1.8 to spare, and below 2^-81 in `Z` units.

Throughput near `|x| = 2^-16`, for all 2^50.6 walk steps:
- RX 7900 XTX: about 1.2·10^11 steps/s, so about 4.5 h.
- Colab T4: 3.6·10^10 steps/s, so about 12.5 h, or about 16 units. The same checks pass there with the nvcc build.

The sweep (`src/sweep.cu`) runs one workgroup per `x` (per item: a `J` range and a `q` range).
- **Setup per `x`.** `|1/ℓ|` in 96.160 fixed point, from the series of `log1p(x)/x` and a Newton reciprocal in 256 bits. The sorted table of `q·κ mod 1` in shared memory, with a 256-bucket index.
- **Setup per piece of 256 boundaries.** The forward differences of the degree-5 Taylor polynomial of `g` at `J0`, from `ln(J0/2^24)` (`data/ltab.bin`). They are computed with 160 fractional bits and rounded once to 128.
- **Per boundary.** One table lookup of `−g(J) mod 1`, widened by `2^tz` for the subnormal binades that `J`'s trailing zeros allow, then five 128-bit additions.
- **Error bound, in units of 2^-128 of `n`.**
  - The Taylor remainder `i^6 / (6·J0^6·|ℓ|)`.
  - `Σ_k C(256, k) / 2` for the rounded differences.
  - 256 for the `q` table.
- **Items.** `x` with `2^63·|ℓ| < ln2/2` reach less than a binade on each side of 1, so they get two small items (`q = 0` above 1, `q = −1` below).
- **Stage 2.** A candidate is `(x, J, q)`; `tools/cnsweep.py` computes `n* = ln(J·2^(q−24))/ℓ` with arb and checks every `n` within the window exactly.

`cnsweep.py check` compares the kernel with the CPU reference in four ways.
- Direct evaluation of every `n*(J, q)` for `2^-88 ≲ |x| ≲ 2^-28`, over all reachable binades, `J = 2^24` and the top of `q = 127` included.
- Brute force over `n` windows for `2^-27 ≲ |x| < 2^-16`.
- The binade mode for tiny `|x|`, against direct evaluation over generous ranges.
- Every reported `n* mod 1` against its exact value. The remainder bound is nearly attained, so the observed error/bound ratio is 2^-0.03.

Seeds 1–4 pass, about 58M cases in all.

A first version took the Taylor remainder as `Π(P−k)`, which is the interpolation form; the bound check caught it. It also bounded the rounding of 128-bit differences by 4096 units, where the true bound is about 2^42.8. No check could catch that, since actual errors are far from the worst case.

Throughput on an RX 7900 XTX is about 5.5–6.3·10^10 boundaries/s, so all 2^53.5 sweep steps would take about 2.7 days. A T4 should manage about 0.3 of that: about 9 days, or about 290 units.

`tools/cnref.py` is the reference for the GPU kernels. It runs four checks.
- Every sampled exact case comes out of the walk with distance 0.
- The walk agrees with brute force (`|ℓ| ≳ 2^-16`, random windows of 2048 `n`).
- The sweep agrees with brute force over the same windows (`2^-27 ≲ |x| ≲ 2^-20`, normal results).
- The sweep agrees with a direct evaluation of every `n*(J, q)` (`2^-88 ≲ |x| ≲ 2^-28`, all reachable binades). The windows include `J = 2^24`, for every subnormal binade, and the top of `q = 127`.

Seeds 1–3 with 40 trials pass. That covers about 10.6M cases, with no stage-1 miss.

Findings for the GPU kernels:
- **Walk precision.** Its error grows fastest while the result is subnormal: `Z` is small, and every step's truncation counts in full. With `F = 96` the bound reached 2^-68.7, so `mout = 66` needs `F = 128` or a re-anchor where the result leaves the subnormal range.
- **Subnormal windows.** A subnormal boundary `(J, q = −126 − s)` has the spacing of `J >> s`, so its window is 2^s times wider. The sweep therefore widens the lookup by the trailing zeros of `J`.
- **Second-order term.** The window needs a factor `1 + 2^(1−mout)` for the second-order term of `exp`. This matters only at small `mout`.
- **Sweep error.** With the degree-5 table, pieces of 256 and `K = 160`, the error is at most 2^-17.9 of the window at `mout ≤ 65`. The ratio grows like 2^mout, so at `mout = 66` the margin is about 2^-8.

## Results

The production run (2026-12-20 to 2026-12-22) covered the whole domain in 1,782 chunks at `mout = 66`.
- **Who did it.** An RX 7900 XTX ran 1,329 chunks, taking the plan from its end (small `|x|`). Colab GPUs ran 451 chunks from its front: 444 on an L4 and 7 on a T4.
- **Elapsed time.** About 43 hours.
- **Colab cost.** About 114 compute units.
- **Stage 1.** 395M candidates in all.
- **Stage 2.** Each chunk's candidates were checked exactly with python-flint right away. Only the cases with `m >= 68` were kept.
- **Exact cases.** The search found 118,067, which is exactly the count in `tools/exact.py`'s list. This is an independent check of both.
- **Distribution.** The counts halve with each bit, as expected: 33.3M cases at `m` in [68, 69), 16.7M at [69, 70), ..., 23 at [88, 89).

The worst cases:

| x | n | m |
|---|---|---|
| 0x1p+127 | −1 | 104.00 |
| 0x1p+126 | −1 | 102.00 |
| 0x1p+k, k = 93..125 | −1 | k − 25 |
| −0x1.555556p−75 | 1688849860263938 | 98.10 |
| 0x1.c2b1bp−85 | −7203616706384205001 | 95.28 |
| 0x1.c263a6p−80 | −6450810755475242423 | 94.90 |
| 0x1.555554p−72 | 422212465065986 | 94.10 |
| −0x1.90fabap−84 | −5888538600105656943 | 93.52 |
| −0x1.268f38p−70 | 2967132996983177673 | 93.30 |
| 0x1.e19638p−68 | −1998947390084585598 | 93.18 |
| 0x1.556eecp−84 | 1728875873935242705 | 93.00 |
| −0x1.23cc32p−57 | 8088800427999897578 | 92.48 |
| 0x1.d01b6p−69 | 4057965670300890174 | 92.26 |

The `x = 2^k, n = −1` family comes from `1/(1+2^k)` lying just below `2^−k`. Outside it, the worst case is `m = 98.10`, so a correctly rounded `compoundnf` needs about 24 + 1 + 99 ≈ 124 bits of relative accuracy in its last path.

Notes on the run.
- **Where the cases are.** The cases with `m >= 68` are almost all at `|x| < 2^-36`, where much of the `n` range does not saturate. Above that, the expected count per binade falls below one.
- **L4 vs T4.** The L4 was much slower than estimated on the sweep: 0.28 of the XTX. A T4 turned out to be as fast, at half the cost per hour.
- **Colab lifetime.** A Colab GPU VM lasts about 24 hours. The runner then allocates a new one, an L4 if it can.
- **Rounding modes.** The file covers all rounding modes, but it does not say which boundary (representable number or midpoint) each case is near.

## Domain and exclusions

`r = (1+x)^n = exp(y)`, with `ℓ = log1p(x)` and `y = n·ℓ`. `x` is any binary32 value, subnormals included, and `n ∈ [−2^63, 2^63)`.

- **Special values.** `n = 0`, a NaN `x`, `x < −1`, `x = −1` and `x = ±∞` follow C23 Annex F. None of them reaches the search.
- **`n = 1`** is the rounding of `1 + x`, and is done directly. It is left out of everything here.
- **Saturation.** For `r ≥ 2^128` and `r < 2^-150` no rounding boundary is left, so the result is decided by the threshold alone. The overflow threshold `(2^25 − 1)·2^103` and the underflow midpoint `2^-150` are ordinary boundaries of the search (`Z = 2^25 − 1` at `q = 127`, and `Z = 1` in the subnormal grid).
- **Near 1.** If `|y| < 2^-26`, then `r ∈ (1 − 2^-26, 1 + 2^-26)`. This lies strictly between the midpoints `1 − 2^-25` and `1 + 2^-24`, and `r ≠ 1` because `x ≠ 0` and `n ≠ 0`.
  - Every rounding mode is then decided by the sign of `y`, `sign(n)·sign(x)`.
  - Since `|n| < 2^63`, this region contains every `|x| < 2^-89`, all subnormal `x` included.
- **Exact cases.** Write `1+x = a·2^k` with `a` odd.
  - For `n ≤ −1`, `r` is dyadic only if `a = 1`.
  - For `n ≥ 2`, a boundary has an odd part below `2^25`, so `a^n < 2^25` is needed (thus `a < 2^12.5`).
  - `tools/exact.py` lists all of them:
    - the 48 `x = 2^k − 1` with `0 < |k| ≤ 24`, exact for every `n` with `−150 ≤ k·n ≤ 127`;
    - 118,067 cases with `a > 1`, of which 32,269 are midpoints (ties in round-to-nearest).
  - The list was checked by brute force over whole binades of `x` for `n ∈ [−3, 6]`. Nothing was missing, and every listed case is exact with the stated kind.

## Plan

- **Metric.** `Z = r·2^(24−q) ∈ [2^24, 2^25)`, so the rounding boundaries are the integers. Subnormal results use `Z = r·2^150`. A case is reported when `|Z − round Z| < 2^-m` with `m ≥ T`.
- **Threshold.** The search threshold is `T = 68`, and stage 1 uses a window of `mout ≈ 66`.
  - The official threshold follows from the proven error of mathri's double-double accurate path. It can only be raised from 68 by filtering the list.
  - A separate list with a lower threshold covers the large-`|x|` region, as test inputs.
- **Excluded analytically.**
  - Special values, and saturated results.
  - `|n·log1p(x)| < 2^-26`, where the sign alone decides the result.
  - `n = 1`.
  - Exact cases: `1+x = 2^k`, and `a^n < 2^25` when `1+x = a·2^k` with `a` odd.
- **Two kernels.** The method is chosen per `x` by cost.
  - **walk** (`|ℓ| ≳ 2^-16`, `ℓ = log1p(x)`): an exact 128-bit geometric recurrence over `n`.
  - **sweep** (`|ℓ| ≲ 2^-16`): over boundaries `J`, with a difference table of `ln(J)/ℓ mod 1`. All output binades `q` are handled at once by a sorted table of `{q·ln2/ℓ}`.
- **Model estimates.**
  - There are about 2^93 non-trivial `(x, n)` pairs, and the heuristic worst case is `m ≈ 94`.
  - The work is about 2^50.6 walk steps and 2^53.5 sweep steps.
  - On an L4 this would take an estimated 40–160 h, or 70–290 compute units.
  - On a T4, the only GPU that could be allocated in December 2026, it would take an estimated 75–300 h. At the measured rate of 1.32 units/h, that is 100–400 units.
- **Milestones.**
  - M0: exact-case enumeration and the cost model.
  - M1: CPU reference (walk, sweep and brute force agree).
  - M2: the GPU walk kernel.
  - M3: the GPU sweep kernel.
  - M4: verification with arb, and the `.wc` output.
