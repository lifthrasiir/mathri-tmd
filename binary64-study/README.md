# binary64-study

A feasibility study of hard-to-round searches for the binary64 C23 functions `compoundn(x, n) = (1+x)^n` and `rootn(x, n) = x^(1/n)`, with `n` any 64-bit integer. It was done on 2026-12-23 by six agents, one per angle, and this file summarizes their reports. A section on `pown` (`x^n`, same `n`), which mirrors `rootn`, was added later. Nothing here is a production search.

Status: with the best method known, a complete search costs about 2^103 elementary steps for `compoundn` and 2^69 for `rootn`. The study found no way below that. Some regions cost far less and can be searched. The rest needs a correctly rounded implementation that may report failure. See [Recommendation](#recommendation).

## Units and scale

- **Costs are log2 of elementary steps.** A step is one 128/192-bit fixed-point update (a walk step, a sweep step, one boundary of a table). A Lefèvre segment or a lattice reduction is counted as 2^7–2^9 steps, as in the [cost model](model/report.md). All costs are heuristic: uniform fractional parts, and constants of order 1 in the box sizes.
- **Conversions.** A CPU core-year is about 2^54.8 steps at 10^9 steps/s. One RX 7900 XTX-year is about 2^61.7 walk steps or 2^54.5 Lefèvre segments, at the rates measured in [`../compoundnf-colab`](../compoundnf-colab) and [`../hip-experiment`](../hip-experiment).
- **The univariate reference.** BaCSeL (SLZ) checks one binary64 binade at `m ≥ 43` in about 2.2 h on 64 cores, about 140 core-hours, on CPUs only (Brisebarre, Hanrot, Muller, Zimmermann, ACM CSUR, sect. 5.1.2). A whole univariate function takes about 0.1–2 core-years, about 2^51.5–2^55.8 steps. sin and cos over all large binades are the exception, at about 6000 core-years with BaCSeL.
- **The threshold.** These functions need `T ≈ 98–101` to keep the list under about 10^8 entries, against `m ≥ 43` for the univariate lists. The cost of the Lefèvre-type methods is set by curvature, so it barely depends on `T`.

## Size and cost

| | non-trivial pairs | best-known cost | cost per pair | in core-years | in XTX-years |
|---|---|---|---|---|---|
| `compoundn` | 2^123 | 2^103.4 | 2^-19.6 | 2^48.6 | 2^41.7 |
| `rootn` (output side) | 2^70.5 | 2^69 | 2^-1.5 | 2^14.2 (about 19,000) | about 160–240 |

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
- **Provable exclusions.**
  - Baker/Matveev and Liouville bounds are far too weak beyond tiny `n` ([nt](nt/report.md) §7, [lit](lit/report.md) B).
  - 2-adic structure, the dualities `x' = −x/(1+x)` and `rootn ↔ compoundn`, and grouping by `P = n·i` reduce nothing either.
- **Literature.** No bivariate binary64 search has been published. The binary64 `pow` of CORE-MATH uses a 3-phase Ziv scheme whose last phase (2^-240) reports a failure, with no search behind it. Bivariate SLZ costs about pairs^0.89, which extrapolates to about 10^16 core-years here ([lit](lit/report.md)).

## Cost by region

The tables give the best known method for each region and its cost. Which regions to search is then a choice of budget.

**compoundn**, by `x`-binade `e` (`x = t·2^(e−52)`). Each cost covers its whole band. They come from the [cost model](model/report.md), except the rows for the `N = n·t` collapse:

| `e` band | best cost | method |
|---|---|---|
| ≤ −101 | 2^52.5 | `N = n·t` collapse |
| [−100, −91] | about 2^72.5 (extrapolated) | `N = n·t` collapse |
| [−90, −81] | 2^88.0 | 2D skew box in `(x, n)` |
| [−80, −71] | 2^93.0 | 2D skew box |
| [−70, −61] | 2^98.9 | 2D skew box |
| [−60, −54] | 2^102.6 | per-`x` Lefèvre over `J`, all `q` in one 3D lattice |
| [−53, −41] | 2^102.0 | same |
| [−40, −31] | 2^97.2 | same |
| [−30, −21] | 2^88.7 | per-`n` Lefèvre over `x` |
| [−20, −11] | 2^78.7 | per-`n` Lefèvre over `x` |
| [−10, −1] | 2^68.7 | mostly per-`n` Lefèvre over `x` |
| `x ≥ 1` (`\|n\| ≤ 2^10.5`) | 2^58.8 (about 50–100 XTX-days) | per-`n` Lefèvre over `x` |

- **The `N = n·t` collapse** ([nt](nt/report.md) §3).
  - For tiny `x`, `Z = F(N) − F(N)·N·u²·t/2 + …`.
  - A 1D Lefèvre search over `N` uses a target band as wide as the correction.
  - Each candidate `N` gives an exact interval for `t`, in which a divisor of `N` is searched.
  - Covering every `e ≤ E` costs about 2^(54.5 + 2(E + 100)) steps, so each binade added costs 4× more. `e ≤ −100` costs 2^54.5 and holds about 28–30 % of the pairs.
  - `nt/toy_ncollapse.py` checks it against brute force at reduced scale: no hit is missed and none is extra.
- **The peak** is `e ∈ [−70, −31]`, at 2^97–2^103 per band. There, every method found costs at least about 2^-20 steps per pair.
- **Small `|n|`** (up to about 64–128) needs no search. The implementation compares `s^n` with `J·2^E` exactly in bignums, and this also covers every exact case ([avoid](avoid/report.md) §2).

**rootn** ([rootn](rootn/report.md))
- **The metric.** Measure on the `x` side: the relative distance `τ` from `M^n` to the nearest binary64. The implementation's decision (`log2 x` against `n·log2 M`) then needs an accuracy independent of `n`.
  - The list has about 2^(124.07 − T_x) entries: 2^24.1 at `T_x = 100`, 2^20.1 at 104.
  - `rootn/toy.py` checks this counting heuristic by brute force at reduced scale.

| `\|n\|` | best cost | method |
|---|---|---|
| ≤ 2^10 | 2^53.8 segments (about 0.5 XTX-years) | per-`n` search over `J` (`J ↦ J^n` is a polynomial, and every `M` binade gives the same problem), or the exact path |
| (2^10, 2^44) | 2^69.6 walk steps | walk |
| ≥ 2^44 | 2^53.1 3D lattice operations (about 0.5–1.5 XTX-years); 2^51.1 from `\|n\| ≥ 2^47` | one lattice per `M` |

- **One lattice per `M`.**
  - For fixed `M`, `n·log2 M mod 1` is an exact 2D lattice slice. Every `x`-binade wraps onto the same [0, 1).
  - On windows of [0, 1) where `2^(52+θ)` is nearly linear, each window is a 3D lattice problem.
  - Each `M` needs about (number of `n` · 2^49.4)^(1/3) windows. Lowering the bound from 2^47 to 2^44 therefore costs 2^2 more.
  - The cost of a 3D lattice operation is an estimate, not a measurement.
  - For `|n| ≥ 2^55` only 558 boundaries `M` exist ([avoid](avoid/report.md) §4).
- **The middle band** is the same core as `pown` and `compoundn` near 1.
  - Per octave of `|n|`, the cost rises from 2^52.8 to 2^63.4 at `|n| ≈ 2^25`, then falls to 2^54.4.
  - The per-`n` and per-`M` lattices cross at `|n| ≈ 2^26`, with only about 2 pairs per operation, so nothing found beats about one walk step per pair.

## pown

`pown(x, n) = x^n` is the mirror of `rootn`'s output side: 53-bit inputs raised to `n`, against 54-bit boundaries ([pown](pown/report.md)).
- **Size.** It has 2^69.5 pairs. The heuristic worst case is `m ≈ 70.5`, or a relative distance of about 2^-124.
- **Cost by `|n|`**, in lattice operations:
  - `|n|` < 2^11: 2^53.4, by a per-`n` search over `x`;
  - [2^11, 2^44): 2^61.2, about one walk step per pair;
  - [2^44, 2^53): 2^52.4, by a per-`x` 3D lattice;
  - `|n|` ≥ 2^53: 2^46.4, by the same lattice, a few XTX-days.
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
   - the exact path's range;
   - the searched regions, each by its own TMD axiom.
3. **Elsewhere** the program may fail. Under the uniform heuristic, the expected number of failures at 2^-248 is about 2^-71 for `compoundn` and 2^-68 for `rootn`, so none is expected, but this is not proved.

Correctness never needs a search bound. `Λ = n·ln J − ln X − e·ln 2` (or its `compoundn` analogue) is zero only for exact cases, which are decided exactly. Only the "never fails" statement depends on the searches.

## Open questions

- A sub-linear method for the cores: `compoundn` with `|y| ≳ 2^-30` and large `|n|`, and `rootn` with `2^10 < |n| < 2^44`.
- Measuring the 3D lattice step of the per-`M` `rootn` search, and prototyping it.
- The `N`-collapse at full scale: the divisor-in-interval step (Coppersmith or factoring of ≤ 116-bit integers) has not been prototyped.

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

The reports differ in places, because they were written in parallel.
- **The budget.** The reports were written against an assumed budget of 10 CPU-years. The first brief gave it as 2^70 cycles, which was then corrected to 2^58 steps. Where a report says "over budget", "feasible" or "infeasible", it is comparing with 2^58. This summary gives the costs instead.
- **The large-`|n|` method for `rootn`.** The [avoid](avoid/report.md) report searches `|n| ≥ 2^55` segment by segment over `n`. The [rootn](rootn/report.md) per-`M` lattice is cheaper, and reaches down to `2^44`.
