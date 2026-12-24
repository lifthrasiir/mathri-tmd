# Alternative search methods and analytic exclusions (follow-up)

Follow-up study on two questions left open by the initial reports:
1. whether any search-free analytic solution exists for `rootn`, `pown` or `compoundn`;
2. whether alternative search methods reduce the cost of the `compoundn` (`2^103.4`) and `rootn`/`pown` (`2^69`/`2^68`) regions.

Scripts in this directory: `analytic.py`, `ncollapse_2d.py`, `slz_model.py`, `slz_verify.py`. All recorded outputs are in `out.txt`.

## 0. Bottom line

- **Global fixed-precision analytic bound (`K = 248`): still out of reach.** Laurent's two-log bound gives ~10^8–10^9 bits; `p`-adic bounds control only trailing bits; even the unproven ABC conjecture leaves a `J^(−εn)` decay that is weaker than Laurent at `n ~ 2^60`.
- **Two search-free results exist anyway:**
  1. **Tighter exactness cutoffs and axiom-free dynamic Ziv.** Outside powers of two, exact cases exist only for `|n| ≤ 33` (`rootn`) and `|n| ≤ 34` (`pown`/`compoundn`), because `3^34 > 2^53` and `3^35 > 2^54`. Thus `Λ ≠ 0` is a few-line unique-factorization proof, giving axiom-free termination (`Nat.find`) of a precision-doubling Ziv loop without formalizing Laurent, and `polylog(n)` worst-case time via AGM `ln` (~12 MB RAM at Laurent's bound, never reached in practice). Whether this is usable depends on whether `mathri`'s IR permits a dynamic-precision cold path.
  2. **New analytic `d = 1` Taylor grid-separation theorem (no search).** Proves `|f − B| ≥ 2^−109` (`rootn`, `|x − 1| ≤ 2^−27.3`), `≥ 2^−111` (`pown`, `|n(x − 1)| ≤ 2^−27.3`; `compoundn`, `e ≥ −55` and `|nx| ≤ 2^(min(−54, e−52)/2 − 0.3)`), for all `|n| ≤ 2^63`.
- **The earlier claim that search cost is independent of `T` ([avoid](../avoid/report.md) §1) is false for two methods** when the goal is proving `K = 248` never fails (`T = 180–248`) rather than enumerating all `T = 100` hard cases:
  1. **`compoundn` `(e, y)`-stratified Newton `N`-collapse at `T = 180`:** eliminates factoring/Coppersmith completely (`L_t < 1` everywhere; one integer remainder `N % round(t*) == 0` per candidate). Drops `e ≤ −100` from `2^54.5` to **`2^42.4`** (~4,400× faster, ~3 CPU-hours), `e ≤ −91` from `2^72.5` to **`2^57.2`** (~40,000× faster, inside the `2^58.1` budget), and `[−90, −81]` from `2^88.0` to **`2^77.2`** (~1,800× faster). Greedy coverage under `2^58.1` rises from ~29% to **40.1%** with no factoring code. The `2^103` peak (`e ∈ [−70, −41]`, `|y| ≥ 1`) remains unbroken.
  2. **`rootn`/`pown` corrected per-`n` high-degree univariate SLZ (`T_x = 248`):** [rootn/count.py](../rootn/count.py) modeled per-`n` SLZ as `(X h²)^(−1/2)` (giving `2^1.25` at `n ~ 2^26`), whereas `f^(d+1) ~ X h^(d+1)` gives `h^(−1/2) = 2^13.75` asymptotically. Real-scale `python-flint` LLL tests at `n ~ 2^26` confirm non-degenerate boxes up to `2^11` (`d = 6, m = 3, dim = 40`). Accounting for LLL cost, this extends the sub-linear small-`|n|` regime from `2^10` to `~2^16` (and trims `compoundn` `e ≥ 0`).
- **`rootn`/`pown` middle band on GPU: branchless 5-op `uint32_t` cubic finite-difference filter.** Replacing the 192-bit multiply walk (~120 INT32 ops/step, `2^61.7`/XTX-yr) with a mod-1 `uint32_t` cubic finite-difference filter (5–10 INT32 ops/pair, `2^65.4–2^66.4`/XTX-yr) cuts GPU wall-clock time by **12–25×**: **`pown` `[2^16, 2^38)` drops to ~3.1–6.2 XTX-years**, and **`rootn` `[2^16, 2^38)` drops to ~6.2–12.5 XTX-years**.

## 1. Analytic and search-free solutions (`analytic.py`)

### 1.1 Exactness cutoffs and dynamic-precision Ziv
Write `1 + x = s·2^(−a)` (or `M = J·2^f`, `x = X·2^e`) with odd integers `s, J, X`:
- `rootn`: `J^n = X` with `X < 2^53` odd implies either `J = 1` (`x = 2^e` with `n | e`) or `n > 0` and `3^n < 2^53`, so **`n ≤ 33`** (`3^34 = 2^53.89`). Midpoints (`J` odd, 54-bit) are never exact for `|n| ≥ 2`.
- `pown` / `compoundn`: odd `s^n = J < 2^54` implies either `s = 1` or `n > 0` and `3^n < 2^54`, so **`n ≤ 34`** (`3^35 = 2^55.47`).

Hence for `|n| ≥ 35` (and non-power-of-two inputs), `Λ ≠ 0` follows immediately from unique factorization. A precision-doubling Ziv cold path (`256 → 512 → ...` bits) therefore terminates unconditionally with **no TMD search and no axiom** (provable in Lean via `Nat.find` from `Λ ≠ 0` alone, without formalizing Laurent). With AGM/binary-splitting `ln`, even Laurent's `~10^8`-bit theoretical worst case is `polylog(n)` time (a few seconds, ~12 MB RAM), unlike exact integer powering `s^n` (`O(n)` bits). In practice, the 256-bit path already fails with heuristic probability `< 2^−68`. The sole obstacle is whether `mathri`'s IR allows dynamic-precision buffers in a cold path; if not, `mayFail` remains the right spec.

### 1.2 Exact `d = 1` Taylor grid-separation theorem
Let `z ∈ 2^(−a)·Z \ {0}`, `|n| ≥ 2`, target `B ∈ 2^(−b)·Z`, and common dyadic grid `g = 2^(−max(a, b))`. Write `(1 + z)^n = (1 + nz) + R_2`. For `|nz|, |z| ≤ 1/8`:
`0.5·|C(n, 2)|·z² ≤ |R_2| ≤ 1.5·|C(n, 2)|·z²`.
Since `(1 + nz) − B` is an integer multiple of `g`:
1. If `1 + nz ≠ B` and `|R_2| ≤ g/2` (which holds for `|nz| ≤ sqrt(2g/3)`), then `|(1 + z)^n − B| ≥ g/2`.
2. If `1 + nz = B`, then `|(1 + z)^n − B| = |R_2| ≥ (1/8)·(nz)²`.

In binary64 (for all `|n| ∈ [2, 2^63]`, verified by exact brute force at `P = 10` in `analytic.py`):
- **`rootn`:** `g = 2^−54`, `|x − 1| ≤ 2^−27.3` implies `|M^n − x| ≥ 2^−109` (since `|x − 1| ≥ 2^−53` gives Case 2 `≥ 2^−109`).
- **`pown`:** `g = 2^−54`, `|n(x − 1)| ≤ 2^−27.3` implies `|x^n − B| ≥ 2^−111`.
- **`compoundn`:** for every `e ≥ −55`, `g = 2^min(−54, e−52)` and `|nx| ≤ 2^(min(−54, e−52)/2 − 0.3)` implies `|(1 + x)^n − B| ≥ 2^−111`.

Higher Taylor degrees (`d ≥ 2`) and `[r/r]` Padé do not extend this for generic inputs (`a ≥ 53`), because the Taylor grid shrinks to `2^(−da)` (`|y|_max ~ 2^(−da/(d+1)) < 2^(−a/2)`), and Padé has the same `2^(−a/2)` ceiling until `r ~ 2^27`. Only sparse inputs with trailing zeros (`a ≤ 54/d`) gain (`|y| ≤ 2^−17.5` at `d = 2`, `2^−12.6` at `d = 3`).

## 2. `compoundn`: `(e, y)`-stratified Newton `N`-collapse (`ncollapse_2d.py`)

In [nt/report.md](../nt/report.md) §3, each candidate `N = n·t` was filtered by a linear-in-`t` interval of width `L_t ~ 2^(−48−2e)/N` at `T = 100`, requiring `2^20`-step factoring or Coppersmith per candidate. Two changes remove that bottleneck:
1. **Newton solve for `t*`:** For any candidate `(N, J)`, `Z(N, t) = J` is strictly monotone in `t`; two Newton steps solve for `t*` accurately, eliminating the `O(x³)` error term. The valid integer `t`-interval shrinks to `L_t = 2^(1 − T − e) / (Y·e^Y)`.
2. **Search at `T = 180` (for `K = 248`):** For all `e ≥ −117` and `Y ≥ 2^−54`, `L_t < 1` everywhere. Each candidate needs at most one integer remainder `N % round(t*) == 0` (~`2^6` steps instead of `2^20`).
3. **Stratify by `(e, y)`:** The `t`-spread is `ΔZ = 2^(52+e)·Y·e^Y`, so small-`|y|` cells at larger `e` keep `ΔZ ≪ 1` even when large-`|y|` cells in the same binade do not.

Results from `ncollapse_2d.py` (cost in `log2` steps, same step weights as [model/cost.py](../model/cost.py)):

| `compoundn` region | prior best | Newton `N`-collapse (`T = 180`) | speedup |
|---|---:|---:|---:|
| `e ≤ −100` | `2^54.5` | **`2^42.4`** (~3 CPU-hours) | ~4,400× |
| `e ≤ −91` | `2^72.5` (extrap.) | **`2^57.2`** (under `2^58.1` budget) | ~40,000× |
| `[−90, −81]` | `2^88.0` (2D skew) | **`2^77.2`** | ~1,800× |
| `[−90, −61] × y[−60, −41]` | `2^46.2–2^66.2` | **`2^34.8–2^36.0`** | `2^11–2^30`× |
| greedy coverage under `2^58.1` | 28–30% (needs factoring) | **40.1%** (no factoring) | +10 pp |

The crossover against the 2D skew box moves from `e ≈ −96` to `e ≈ −74`. Above `e = −73` with large `|y|`, the raw candidate count `2^(231+2e)` still exceeds the 2D skew box and `xLef_J`, so the `2^103` peak (`e ∈ [−70, −41], |y| ≥ 1`) is unchanged.

## 3. `rootn` / `pown`: corrected per-`n` SLZ (`slz_model.py`, `slz_verify.py`)

[rootn/count.py](../rootn/count.py) used `An_slz = (X h²)^(−1/2)` for per-`n` SLZ (`h = |n|/J`), predicting `2^1.25` at `n ~ 2^26`. That formula assumes `X·h ~ 1`. For `f(j) = X_0·(1 + j/J_0)^n`, the `(d+1)`-st derivative is `X_0·h^(d+1)`, so degree-`d` univariate Coppersmith/SLZ with multiplicity `m` achieves half-width:
- `m = 1` (`dim = d + 2`): `N < ((d+1)!/X_0)^(2/((d+1)(d+2))) · h^(−2/(d+2))`,
- `m → ∞`: `N < min(ε^(−1/d), ((d+1)!/X_0)^(1/(2d+1)) · h^(−(d+1)/(2d+1))) → h^(−1/2)` (`2^13.75` at `n ~ 2^26`, plus `+1.5` bits for `2N` and Chebyshev `2^d`).

Full-scale `python-flint` LLL tests (`slz_verify.py`, planted root `j_0 ∈ [−N, N]`, exact Bareiss resultant over `r`) confirm zero degeneracy (unlike Case A):

| `n` | `T_x` | `(d, m)` | `dim` | box `2N` | LLL time (FLINT) | resultant deg | `j_0` root |
|---|---:|---|---:|---:|---:|---:|---|
| `~2^26` | 103 | `(3, 1)` | 5 | `2^6` | 0.1 ms | 3 | yes |
| `~2^26` | 103 | `(4, 2)` | 15 | `2^8` | 0.5 ms | 11 | yes |
| `~2^26` | 248 | `(5, 2)` | 18 | `2^9` | 0.7 ms | 11 | yes |
| `~2^26` | 248 | `(6, 3)` | 40 | `2^11` | 42 ms | 28 | yes |
| `~2^20` | 248 | `(6, 3)` | 40 | `2^14` | 57 ms | 27 | yes |
| `~2^32` | 248 | `(6, 3)` | 40 | `2^8` | 25 ms | 33 | yes |

With realistic LLL costs, high-degree SLZ (especially with Brisebarre–Hanrot 2026 Chebyshev + prereduction) extends the sub-linear small-`|n|` regime from `|n| ≤ 2^10` to **`|n| ≤ 2^15–2^16`** (and similarly cuts `compoundn` `e ≥ 0` down so `e ≥ −3` to `−5` fits the budget). At `n ~ 2^26–2^34`, LLL overhead still makes per-`n` SLZ slower than a fast filter per pair.

We also checked finite-`m` Howgrave-Graham bounds for per-`M` Case B (`slz_model.py` §3): even at `T_x = 248`, finite-`m` HG does not beat the 3D linear lattice below `k = 53`; even allowing for the ~7-bit empirical bonus observed in [lattice/report.md](../lattice/report.md) §2, the higher LLL dimension (`dim = 14–22` vs `3`) leaves the 3D linear lattice (`pown-big`) as the practical winner for large `|n|`.

## 4. `rootn` / `pown` middle band: 5-op `uint32_t` cubic finite-difference GPU filter

The initial study priced the middle-band walk at one 192-bit multiply per pair (~120 INT32 ops/step, `2^61.7` steps/XTX-yr), giving ~160–240 XTX-years for `rootn` and ~90–180 XTX-years for `pown`.

A stage-1 filter needs only the top 32 fractional bits of `X = 2^(52 + θ)` (mod 1). Over a 64-step chunk (`L = 64`), a branchless cubic finite-difference loop in registers uses **5 INT32 ops/pair** and zero memory traffic:
```c
x += dx; dx += ddx; ddx += dddx;
m = min_u32(m, x + TOL);   // catches x in [-TOL, +TOL) mod 2^32
```
- **Error budget (`L = 64`):** `uint32_t` rounding accumulation is `(64³/6)·2^−33 = 2^−17.6`; quartic truncation error `(1/24)·2^52.5·(64·|δ|)^4 < 2^−16` whenever **`|δ| < 2^−22.1`**. With `TOL = 2^−14`, no true hit is missed, false positives occur at rate `2^−13` (1 per 128 chunks), and 128-bit re-verification plus 96-bit chunk-boundary updates add `< 0.5` ops/pair amortized.
- **Two overlapping regimes cover the entire middle band:**
  1. **`|n| ≤ 2^31` (fixed `n`, step `J → J + 1`):** `|δ| = h = |n|/J < 2^−22.1` holds automatically with no continued-fraction setup (for `|n| ≤ 2^25`, a 4-op quadratic loop suffices). Binade crossings occur once per `2^53/|n| ≥ 2^22` steps.
  2. **`|n| ≥ 2^30` (fixed `M`, convergent-strided `n = n_0 + j·q`):** by Dirichlet's theorem, a continued-fraction convergent `q ≤ 2^23` of `α_M = log2 M` achieves `|δ| = |q·α_M − p| ≤ 2^−22.1`, yielding progressions of length `N/q ≥ 128` (≥ 2 chunks, up to `2^21` chunks at `|n| = 2^44`). This is the bivariate analogue of Lefèvre–Ly–Zimmermann (ARITH 2026).
- **RX 7900 XTX throughput** (6,144 INT32 ALUs @ 2.5 GHz = `1.5e13` single-issue ops/s):
  - `2^66.4` pairs/XTX-yr at 5 ops/pair (`2^65.4` conservatively at 10 ops/pair): **12–25× faster** than the 192-bit multiply walk.
  - On the trimmed middle band `[2^16, 2^38)`: **`pown` (`2^68.0` pairs) takes ~3.1–6.2 XTX-years**, and **`rootn` (`2^69.0` pairs) takes ~6.2–12.5 XTX-years** (months to ~1 year on an 8–16 GPU cluster).

## 5. Proven, heuristic, open

- **Proven:** exactness cutoffs (`|n| ≤ 33` / `34`); `Λ ≠ 0` termination of dynamic Ziv; the `d = 1` Taylor grid-separation theorem (also toy-checked in `analytic.py`); the `uint32_t` cubic finite-difference error bound.
- **Measured at full scale:** per-`n` univariate Coppersmith/SLZ box sizes and resultant independence at `n ~ 2^20, 2^26, 2^32` (`slz_verify.py`).
- **Heuristic / unprototyped:** `ncollapse_2d.py` step weights, GPU occupancy and actual IPC of the `uint32_t` cubic FD kernel (not yet benchmarked in HIP), and BH2026 prereduction speedups on `f(j) = X_0(1 + j/J_0)^n`.
