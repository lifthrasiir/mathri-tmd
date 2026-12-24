# binary64-study

A feasibility study of hard-to-round searches for the binary64 C23 functions `compoundn(x, n) = (1+x)^n` and `rootn(x, n) = x^(1/n)`, with `n` any 64-bit integer. It was done on 2026-12-23 by six agents, one per angle, and this file summarizes their reports. Sections on `pown` (`x^n`, same `n`), which mirrors `rootn`, and on follow-up alternative search methods and analytic exclusions ([alt](alt/report.md)) were added later. Nothing here is a production search.

Status: with the best methods known, a complete search still costs about 2^103 elementary steps for `compoundn` (though 40% of its pairs fit the 2^58 budget via high-`T` Newton `N`-collapse, with no factoring). For `rootn` and `pown`, the middle band remains linear in pairs, but a 5-op `uint32_t` cubic finite-difference GPU filter cuts the GPU time by 12–25×, to about 6–12 XTX-years for `rootn` and 3–6 XTX-years for `pown`. Small regions have new analytic (search-free) bounds; the rest needs either a `mayFail` design or a dynamic-precision Ziv cold path. See [Recommendation](#recommendation).

## Units and scale

- **Costs are log2 of elementary steps.** A step is one 128/192-bit fixed-point update (a walk step, a sweep step, one boundary of a table). A Lefèvre segment or a lattice reduction is counted as 2^7–2^9 steps, as in the [cost model](model/report.md). All costs are heuristic: uniform fractional parts, and constants of order 1 in the box sizes.
- **Conversions.** A CPU core-year is about 2^54.8 steps at 10^9 steps/s. One RX 7900 XTX-year is about 2^61.7 walk steps or 2^54.5 Lefèvre segments, at the rates measured in [`../compoundnf-colab`](../compoundnf-colab) and [`../hip-experiment`](../hip-experiment).
- **The univariate reference.** BaCSeL (SLZ) checks one binary64 binade at `m ≥ 43` in about 2.2 h on 64 cores, about 140 core-hours, on CPUs only (Brisebarre, Hanrot, Muller, Zimmermann, ACM CSUR, sect. 5.1.2). A whole univariate function takes about 0.1–2 core-years, about 2^51.5–2^55.8 steps. sin and cos over all large binades are the exception, at about 6000 core-years with BaCSeL.
- **The threshold.** Listing all hard cases needs `T ≈ 98–101` (under ~10^8 entries, against `m ≥ 43` for univariate lists). For Lefèvre-type methods the cost barely depends on `T`. **However**, if the goal is only to prove that a 256-bit accurate path (`K = 248`) never fails, raising the search threshold to `T = 180–248` gives major speedups in two methods: `compoundn` Newton `N`-collapse (eliminating factoring; up to 40,000× faster) and high-degree univariate SLZ for `rootn`/`pown` ([alt](alt/report.md)).

## Size and cost

| | non-trivial pairs | best-known cost | cost per pair | in core-years | in XTX-years |
|---|---|---|---|---|---|
| `compoundn` | 2^123 | 2^103.4 | 2^-19.6 | 2^48.6 | 2^41.7 |
| `rootn` (output side) | 2^70.5 | 2^69 | 2^-1.5 | 2^14.2 (about 19,000) | ~6–12 (cubic FD filter; was 160–240) |
| `pown` | 2^69.5 | 2^68.2 | 2^-1.3 | 2^13.4 | ~3–6 (cubic FD filter; was ~90–180) |

For scale, a BaCSeL binade is about 2^48.9 steps for 2^52 inputs, or 2^-3 per input. Both functions have far more pairs than a univariate function has inputs, and the methods recover only part of that: `compoundn` gains 2^19.6 per pair by sweeping and lattices, `rootn` almost nothing.

- **`compoundn`.** The pairs are dominated by `x`-binades `e ∈ [−116, −54]`, at 2^117 pairs each.
- **`rootn`.** Every `|n|`-octave from 2^4 to 2^60 holds about 2^64.5 `(M, n)` pairs.
- **Where the numbers come from.** The [cost model](model/report.md) gives the best known method per region.

## What does not work

Each of these was tried and gives a negative result.

- **2D linear boxes** in `(x, n)`, `(t, J)` or `(n, J)`, in any basis.
  - The leading-order invariant is `det Hess_(n,t) Z = −Z²u²(1+2y)`.
  - So a region on which `Z` is linear holds at most about `2^(−101−e)` lattice points: none with two points for `e ≥ −101` ([nt](nt/report.md) §2).
- **Lattices along `x`.**
  - A Coppersmith lattice absorbs the boundary direction `J`. It covers about 2^19–2^23 boundaries per reduction at `T = 100`, checked against brute force at full scale.
  - It does not absorb the `t` direction: every short vector is a multiple of the one bilinear relation. That leaves about 2^90 reductions ([lattice](lattice/report.md)).
- **High-degree patches along the level curves of `y`.**
  - Unimodular maps preserve area, so a patch holds at most 2^(T/d) points.
  - At `d = 10` that is 2^10, against the 2^94 needed ([lattice](lattice/report.md), last section).
- **Per-`x` methods** (continued fractions, three-distance, Ostrowski). There are 2^58 relevant `x`, so they cost at least 2^58 even at one step per `x`. They also cannot merge the 2^54 targets of one `x`: that is the sweep again ([nt](nt/report.md) §1).
- **Global provable exclusions.**
  - Baker/Matveev/Laurent (~10^8–10^9 bits), Liouville (beyond tiny `n`), and even the unproven ABC conjecture (`J^(−εn)` decay) cannot prove a global `K = 248` bound ([nt](nt/report.md) §7, [lit](lit/report.md) B, [alt](alt/report.md) §1).
  - 2-adic structure, the dualities `x' = −x/(1+x)` and `rootn ↔ compoundn`, and grouping by `P = n·i` reduce nothing either.
  - Note: a **partial** analytic exclusion *does* exist near 1 via exact `d = 1` Taylor grid separation (`|x − 1| ≤ 2^−27.3` for `rootn`, `|n(x − 1)| ≤ 2^−27.3` for `pown`, and `|nx| ≤ 2^(min(−54, e−52)/2 − 0.3)` for `compoundn`, all `|n| ≤ 2^63`; [alt](alt/report.md) §1.2).
- **Literature.** No bivariate binary64 search has been published. The binary64 `pow` of CORE-MATH uses a 3-phase Ziv scheme whose last phase (2^-240) reports a failure, with no search behind it. Bivariate SLZ costs about pairs^0.89, which extrapolates to about 10^16 core-years here ([lit](lit/report.md)).

## Cost by region

The tables give the best known method for each region and its cost. Which regions to search is then a choice of budget.

**compoundn**, by `x`-binade `e` (`x = t·2^(e−52)`). Each cost covers its whole band. They come from the [cost model](model/report.md), except the rows for the `N = n·t` collapse:

| `e` band | best cost | method |
|---|---|---|
| ≤ −101 | 2^41.7 (2^52.5 at `T=100`) | Newton `N = n·t` collapse (`T = 180`, no factoring) |
| [−100, −91] | 2^57.2 (2^71.2 at `T=100`) | Newton `N = n·t` collapse (`T = 180`, no factoring) |
| [−90, −81] | 2^77.2 (was 2^88.0) | Newton `N = n·t` collapse (`T = 180`) |
| [−80, −71] | 2^93.0 (smaller for low `\|y\|`) | 2D skew box (Newton `N`-collapse wins up to `e ≈ −74` and for small `\|y\|`) |
| [−70, −61] | 2^98.9 | 2D skew box |
| [−60, −54] | 2^102.6 | per-`x` Lefèvre over `J`, all `q` in one 3D lattice |
| [−53, −41] | 2^102.0 | same |
| [−40, −31] | 2^97.2 | same |
| [−30, −21] | 2^88.7 | per-`n` Lefèvre over `x` |
| [−20, −11] | 2^78.7 | per-`n` Lefèvre over `x` |
| [−10, −1] | 2^68.7 | mostly per-`n` Lefèvre / high-`d` SLZ over `x` |
| `x ≥ 1` (`\|n\| ≤ 2^10.5`) | 2^58.8 (less with high-`d` SLZ) | per-`n` Lefèvre / high-`d` SLZ over `x` |

- **The `N = n·t` collapse** ([nt](nt/report.md) §3, improved in [alt](alt/report.md) §2).
  - For tiny `x`, `Z = F(N) − F(N)·N·u²·t/2 + …`. A 1D Lefèvre search over `N` uses a target band as wide as the `t`-spread.
  - Solving `Z(N, t*) = J` by two Newton steps removes the `O(x³)` error, leaving `L_t = 2^(1−T−e)/(Y·e^Y)`. At `T = 180` (sufficient for `K = 248`), `L_t < 1` everywhere, replacing `2^20`-step factoring with one remainder check `N % round(t*) == 0`.
  - That drops `e ≤ −100` from `2^54.5` to `2^42.4` (~3 CPU-hours), extends the `2^58.1`-budget cutoff to `e ≤ −91` (`2^57.2`), and with `(e, y)` stratification covers **40.1%** of all `compoundn` pairs under `2^58.1` with zero factoring.
  - `nt/toy_ncollapse.py` checks the base collapse against brute force at reduced scale: no hit is missed and none is extra.
- **The peak** is `e ∈ [−70, −31]`, at 2^97–2^103 per band. There, every method found costs at least about 2^-20 steps per pair.
- **Small `|n|`** (up to about 64–128) needs no search. The implementation compares `s^n` with `J·2^E` exactly in bignums, and this also covers every exact case ([avoid](avoid/report.md) §2).

**rootn** ([rootn](rootn/report.md))
- **The metric.** Measure on the `x` side: the relative distance `τ` from `M^n` to the nearest binary64. The implementation's decision (`log2 x` against `n·log2 M`) then needs an accuracy independent of `n`.
  - The list has about 2^(124.07 − T_x) entries: 2^24.1 at `T_x = 100`, 2^20.1 at 104.
  - `rootn/toy.py` checks this counting heuristic by brute force at reduced scale.

| `\|n\|` | best cost | method |
|---|---|---|
| ≤ 2^10 (up to ~2^16 with high-`d` SLZ) | 2^53.8 segments for ≤ 2^10 (about 0.5 XTX-years) | per-`n` search over `J` (`J ↦ J^n` is a polynomial, all `M` binades collapse; high-`d` SLZ at `T_x = 248` extends sub-linear range to `~2^16`), or the exact path for small `\|n\|` |
| (2^10, 2^44) (trimmed: `[2^16, 2^38)`) | 2^69.6 pairs; **~6–12 XTX-years** (was 160–240) | 5-op `uint32_t` cubic finite-difference GPU filter (fixed-`n` `J`-step for `\|n\| ≤ 2^31`, convergent-strided fixed-`M` `n`-step for `\|n\| ≥ 2^30`; [alt](alt/report.md) §4) |
| ≥ 2^44 | 2^53.1 3D lattice operations (about 0.5–1.5 XTX-years); 2^51.1 from `\|n\| ≥ 2^47` | one 3D lattice per `M` |

- **One lattice per `M`.**
  - For fixed `M`, `n·log2 M mod 1` is an exact 2D lattice slice. Every `x`-binade wraps onto the same [0, 1).
  - On windows of [0, 1) where `2^(52+θ)` is nearly linear, each window is a 3D lattice problem.
  - Each `M` needs about (number of `n` · 2^49.4)^(1/3) windows. Lowering the bound from 2^47 to 2^44 therefore costs 2^2 more.
  - The cost of a 3D lattice operation is an estimate, not a measurement.
  - For `|n| ≥ 2^55` only 558 boundaries `M` exist ([avoid](avoid/report.md) §4).
- **The middle band** is the same core as `pown` and `compoundn` near 1.
  - In linear (`d = 1`) methods, per-`n` and per-`M` cross at `|n| ≈ 2^26` with amortization ~2. High-degree univariate SLZ at `T_x = 248` achieves much larger boxes than `rootn/count.py` predicted (up to `2^11` at `n ~ 2^26`, verified in `alt/slz_verify.py`), extending the sub-linear small-`|n|` side to `~2^16`, though LLL overhead still leaves the `uint32_t` cubic FD GPU filter faster across `[2^16, 2^38)`.
  - For `|x − 1| ≤ 2^−27.3` (all `|n| ≤ 2^63`), no search is needed: exact `d = 1` Taylor grid separation proves `|M^n − x| ≥ 2^−109` ([alt](alt/report.md) §1.2).

## pown

`pown(x, n) = x^n` is the mirror of `rootn`'s output side: 53-bit inputs raised to `n`, against 54-bit boundaries ([pown](pown/report.md)).
- **Size.** It has 2^69.5 pairs. The heuristic worst case is `m ≈ 70.5`, or a relative distance of about 2^-124.
- **Cost by `|n|`**, in lattice operations (and GPU time with the `uint32_t` cubic FD filter of [alt](alt/report.md) §4):
  - `|n|` < 2^11 (up to ~2^16 with high-`d` SLZ): 2^53.4 for `< 2^11`, by a per-`n` search over `x`;
  - `[2^11, 2^44)` (trimmed: `[2^16, 2^38)`): 2^68.6 pairs, **~3–6 XTX-years** with the 5-op `uint32_t` cubic FD GPU filter (12–25× faster than a 192-bit multiply walk);
  - `[2^44, 2^53)`: 2^52.4, by a per-`x` 3D lattice;
  - `|n|` ≥ 2^53: 2^46.4, by the same lattice, a few XTX-days (implemented in `../pown-big/`).
- **What this means for `mathri_pown_cr`.**
  - It fails for `|n| > 2^53` only because no search covers those pairs. That region is the cheapest to search.
  - Its "never fails" for `|n| ≤ 2^53` rests on `pow_tmd`, which holds there only heuristically. The middle band of that region is the same core as `rootn`'s.

## Recommendation

Use the shape mathri already uses for `pown_cr` (`PownSpec64CR`, `Mathri/Pow/Spec.lean`): a run that does not fail is correctly rounded, with no axiom, and "never fails" is proved only where something backs it.

1. **The program.**
   - The p0 core with a Ziv test.
   - A 256-bit accurate path to about 2^-248, as `pow`'s.
   - The exact bignum path for small `|n|`.
   - `mathri_fail` otherwise.
2. **"Never fails" is proved on:**
   - the trivial regions (`|y| < 2^-54`, `1+x = 2^k`, `x ≥ 2^52`);
   - the exact path's range (which absorbs all exact cases once `|n| ≤ 33` for `rootn` and `|n| ≤ 34` for `pown`/`compoundn`);
   - the `d = 1` analytic grid-separation regions near 1 (`|x − 1| ≤ 2^−27.3` for `rootn`, `|n(x − 1)| ≤ 2^−27.3` for `pown`, `e ≥ −55` with `|nx| ≤ 2^(min(−54, e−52)/2 − 0.3)` for `compoundn`; no axiom);
   - the searched regions, each by its own TMD axiom (`compoundn` `e ≤ −91` and small-`|y|` cells via `T = 180` Newton `N`-collapse; `rootn`/`pown` `|n| ≥ 2^44` and optionally a full GPU cluster run on `[2^16, 2^38)`).
3. **Elsewhere** either:
   - the program calls `mathri_fail` (under the uniform heuristic, expected failures at 2^-248 are ~2^-71 for `compoundn` and ~2^-68 for `rootn`), **or**
   - if `mathri`'s IR allows a dynamic-precision cold path (precision-doubling Ziv with AGM `ln`), "never fails" is provable **globally with zero TMD search and zero axioms**, because `Λ ≠ 0` outside the `|n| ≤ 34` exact cases is a short unique-factorization proof ([alt](alt/report.md) §1.1).

Correctness never needs a search bound. `Λ = n·ln J − ln X − e·ln 2` (or its `compoundn` analogue) is zero only for exact cases, which are decided exactly. Only the "never fails" statement depends on the searches.

## Open questions

- A sub-linear method for the `compoundn` peak (`e ∈ [−70, −41]`, `|y| ≥ 1`, `2^103`) and for the `rootn`/`pown` middle band (`2^16 < |n| < 2^38`) that beats 5 INT32 ops/pair.
- Benchmarking the 5-op `uint32_t` cubic FD GPU kernel in HIP on the RX 7900 XTX to pin down actual throughput between the 5 and 10 ops/pair bounds.
- Prototyping the `T = 180` Newton `N`-collapse (`e ≤ −91` at `2^57.2`, no factoring needed).
- Measuring Brisebarre–Hanrot (2026) Chebyshev + prereduction on `f(j) = X_0(1 + j/J_0)^n` to pin down the exact small-`|n|` crossover for `rootn`/`pown`.

## Files

Each subdirectory holds an agent's report and its scripts. Run the scripts with `../../.venv/Scripts/python` from their own directory. python-flint is needed only by `lattice/`.

- [`lit/`](lit/report.md): literature and prior art.
- [`model/`](model/report.md): pair counts and cost per region.
  - `cost.py` takes about 10 s; its output is `out.txt`.
- [`lattice/`](lattice/report.md): Coppersmith lattices.
  - `jm.py`: the determinant calculator.
  - `cop.py`: case B, with brute force.
  - `copA.py`: case A, which fails.
  - `sweepB.py`: the box-size sweeps.
  - The `.txt` files are logs.
- [`nt/`](nt/report.md): number-theoretic reformulations, with the Hessian invariant and the `N`-collapse.
  - `toy_ncollapse.py`: the `N`-collapse against brute force.
- [`rootn/`](rootn/report.md): the `rootn` design.
  - `count.py`: counts per `|n|`-octave.
  - `toy.py`: the exact brute force at reduced scale.
- [`avoid/`](avoid/report.md): what the correctly rounded implementation needs, with the exact paths and the collapse near 1.
- [`pown/`](pown/report.md): the same cost model for `pown`, added after the study.
  - `pown_count.py` is `rootn/count.py` adapted to `pown`; its output is in `out.txt`.
- [`alt/`](alt/report.md): follow-up on alternative search methods and analytic exclusions.
  - `analytic.py`: exactness cutoffs (`|n| ≤ 33`/`34`) and `d = 1` Taylor grid-separation check.
  - `ncollapse_2d.py`: `(e, y)`-stratified Newton `N`-collapse at `T = 100` and `T = 180`.
  - `slz_model.py`: corrected per-`n` SLZ, finite-`m` Case B check, and `uint32_t` cubic FD GPU filter model.
  - `slz_verify.py`: real-scale `python-flint` LLL + Bareiss resultant check at `n ~ 2^20, 2^26, 2^32`.
  - `out.txt`: recorded outputs of all four scripts.

The reports differ in places, because they were written in parallel.
- **The budget.** The reports were written against an assumed budget of 10 CPU-years. The first brief gave it as 2^70 cycles, which was then corrected to 2^58 steps. Where a report says "over budget", "feasible" or "infeasible", it is comparing with 2^58. This summary gives the costs instead.
- **The large-`|n|` method for `rootn`.** The [avoid](avoid/report.md) report searches `|n| ≥ 2^55` segment by segment over `n`. The [rootn](rootn/report.md) per-`M` lattice is cheaper, and reaches down to `2^44`.
