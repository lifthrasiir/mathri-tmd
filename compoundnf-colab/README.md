# compoundnf-colab

Search for hard-to-round cases of `compoundnf(x, n) = (1+x)^n`, with `x` binary32 and `n` any 64-bit integer. It is meant to produce a CORE-MATH-style worst-case (`.wc`) list. It runs on Colab GPUs.

Status: planning. Nothing here runs yet.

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
- **Milestones.**
  - M0: exact-case enumeration and the cost model.
  - M1: CPU reference (walk, sweep and brute force agree).
  - M2: the GPU walk kernel.
  - M3: the GPU sweep kernel.
  - M4: verification with arb, and the `.wc` output.
