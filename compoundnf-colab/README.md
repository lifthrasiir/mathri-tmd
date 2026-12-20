# compoundnf-colab

Search for hard-to-round cases of `compoundnf(x, n) = (1+x)^n`, with `x` binary32 and `n` any 64-bit integer. It is meant to produce a CORE-MATH-style worst-case (`.wc`) list. It runs on Colab GPUs.

Status: M1 done (CPU reference of both kernels, cross-checked). The GPU search does not exist yet.

## Usage

```sh
python tools/exact.py -o data/exact.txt     # exact cases, n >= 2 and n <= -1
python tools/model.py [--B 32 63] [--T 68]   # population, heuristic m_max and cost per bound |n| <= 2^B
../.venv/Scripts/python tools/cnref.py test [--n 40] [--seed S]   # CPU reference cross-checks (python-flint)
```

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
