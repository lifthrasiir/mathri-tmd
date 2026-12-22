# binary64 rootn: output-side TMD design (angle: rootn)

Budget used: the coordinator's correction, 10 CPU-years ≈ 2^58 elementary steps. One XTX-year ≈ 2^61.7 walk steps ≈ 2^54.5 1D Lefèvre segments.
Scripts: `count.py` (counts and cost per |n|-octave) and `toy.py` (reduced-scale exact brute force).

## 0. Reformulation and the metric (the most useful result)

- Boundaries: M = J·2^(q-53), J ∈ [2^53, 2^54). Even J are floats, odd J midpoints; M ≠ 1.
- v = x^(1/n) within relative d of M ⇔ x within relative |n|·d of M^n, to first order.
- So the search finds, for each pair (M, n), the relative distance τ(M, n) from M^n to the nearest binary64. This is exactly the **pown TMD for 54-bit inputs**: rootn64 is as hard as a complete pown64 search with one extra input bit. Kornerup–Lauter–Lefèvre–Louvet–Muller (TOMS 2010) only covered pown for |n| ≤ 733.
- Proposed definition of T (x-side): **|log2 x − n·log2 M| ≥ 2^-T_x/ln2 for every x, n and M ≠ 1 that is not exact.**
  - This is the comparison rootnf_cr already makes (log2|x| against n·log2 M); the binary32 axiom is the same thing up to a factor n.
  - A CR implementation needs n-independent x-side accuracy: the error of log2 x is absolute, and exp2 near 1 must be expm1-relative, so |n|·ε_exp ≤ |y|·ε_rel with y = ln x.
  - The x-side metric does not saturate. The v-side metric m does: a pair has m ≈ T_x − log2|n| + …, so huge n inflate m and the list.

**Counts** (count.py; heuristic hit model checked exactly by toy.py):

| | value |
|---|---|
| pairs (M, n), n ≠ 0, M^n ∈ [2^-1074, 2^1024), \|n\| ≤ 2^63 | **2^70.54** |
| of which M ∈ (1/2, 2) / far | 2^70.30 / 2^67.83 |
| pairs per \|n\|-octave, k = 4…60 (flat) | 2^64.5–2^64.56 |
| far part after the binade collapse below | 2^65 distinct (n, J) |

- **Collapse.** θ = frac(n·log2 M) = frac(n·log2 J) does not depend on q. So for |n| ≤ 2098, all M binades give the same instance: one search over J ∈ [2^53, 2^54) per n. This is the model agent's rootn(2^n·x, n) = 2·rootn(x, n).

**x-side list size:** about 2^70.54 · 2τ · E[X] = 2^(124.07 − T_x).

| T_x | 100 | 101 | 104 | 108 | 112 | 120 |
|---|---|---|---|---|---|---|
| list | 2^24.1 | 2^23.1 | 2^20.1 | 2^16.1 | 2^12.1 | 2^4.1 |

- The heuristic worst case is τ ≈ 2^-124.1, that is |Δlog2| ≈ 2^-124.6.

**v-side metric (Z-units), for comparison:** the list is 2^(127.5 − m).

| m | 64 | 80 | 100 | 120 |
|---|---|---|---|---|
| list | 2^63.5 | 2^47.5 | 2^27.5 | 2^7.5 |

- The worst case is m ≈ 127.5, dominated by M = 1 ± 2^-53…2^-54 with |n| ≈ 2^62.
- Saturation (|n| ≥ 2^(T+2)) never happens for T ≥ 64, because |n| < 2^63. But at T = 64 the v-side list is unusable.

**Toy check** (P = 8-bit floats, 9-bit boundaries, exponents ±12, n = 1 excluded, all 2^16.6 pairs exact in integers):
- The cumulative counts with τ < 2^-k match pairs·2τ·E[X] within noise from k = 10 to 23 (for example 135 against 136.9 predicted at 2^-18, and 6 against 4.3 at 2^-23).
- 214 exact cases.
- The heuristic is sound once n = 1 and exact cases are removed.

## 1. Regions, exact boundaries and special n

- **Near 1, int64 range.**
  - Above 1, M = 1 + i·2^-53. Its n-range is |n| ≤ 745/ln M, so 2^62.54/i, inside int64 for every i ≥ 1.
  - Below 1, M = 1 − i·2^-54, the range is 2^63.54/i. int64 truncates it only for i ∈ {1, 2}.
  - So there is **no global cutoff** like the binary32 "|n| ≥ 2^32 → 1".
  - v lies strictly inside (1 − 2^-54, 1 + 2^-53) iff 0 < ln x/n < ln(1 + 2^-53) or ln(1 − 2^-54) < ln x/n < 0. Then RN gives 1 and the directed modes go by sign(n·ln x).
  - For v > 1 this holds for all x once |n| > 2^62.54. For v < 1 the first midpoint is reachable for every |n| ≤ 2^63 when |ln x| > 2^9.
  - The boundary M = 1 itself is never a TMD entry: it is decided by sign, and v = 1 only if x = 1.
- **n = 1:** trivial, v = x.
- **n = −1, Liouville:** xM − 1 = X·J·2^s − 1 with XJ < 2^107. So xM − 1 is either 0 (powers of two) or ≥ 2^-107 relatively. **Settled for T_x ≥ 108.**
- **n = 2:** |x − M²| ≥ ulp(J²) gives τ ≥ 2^-108 unless exact. **Settled.**
- **n = −2:** Liouville gives only xM² − 1 ≥ 2^-161, which is not enough. Search it with the small-n search, or use the exact path (n = −2 is rsqrt).
- **Exact cases:**
  - Midpoints are never exact: J is odd with 54 bits, so J^n is too long for n ≥ 2 and not dyadic for n ≤ −1.
  - For floats (the directed `in` variant), an exact case is M = odd·2^k with odd^n ≤ 2^53. About 2^35.5 such pairs for n = 2, 2^26 for n = 3, and so on.
  - They are enumerable in closed form, and the implementation must detect them (equality in the final comparison, as rootnf_in does).
- **Structured near-hits:** J = 2^53 + small with n = −1, and similar families (toy: n = −6, −15). They are found by the small-n search anyway.

## 2. Methods per region

Cost per |n|-octave, as log2 of lattice operations (count.py):

| method | amortization (pairs per op) |
|---|---|
| per-n, Lefèvre over J (J ↦ J^n is an exact polynomial) | A = (X·h²)^(-1/3), h = \|n\|/J: 2^18.2·\|n\|^(-2/3) |
| per-n, ideal SLZ | (X·h²)^(-1/2) = 2^27.25/\|n\| |
| per-M, θ-merged (new; see below) | A = N^(2/3)·2^-16.5 over the N n-values of an octave |

**Per-M θ-merged.** Fix M, so α = log2 M is fixed.
- The samples θ_n = nα − k (k integer) form an **exact 2D lattice slice** for all n, and all ~2^10 x-binades wrap onto the same θ ∈ [0, 1).
- The targets X ∈ [2^52, 2^53) are the same set in every binade.
- Cut θ into windows of width Δθ, where X(θ) = 2^(52+θ) is linear up to Lefèvre widening. Each window is then one inhomogeneous **3D lattice problem** in (n, k, X):
  - |nα − k − θ_c| ≤ Δθ/2,
  - |X'·(nα − k − θ_c) + X_c − X| ≤ w′.
- The number of windows per M is (N·2^49.4)^(1/3).
- This is the compoundnf sweep idea (all output binades at once) applied to n.
- It beats a per-M segment search over n by about 2^7–2^8, because it merges the binades.
- The avoid agent's 2^49.6 segments for |n| ≥ 2^55 becomes about 2^45.8 here.

**Results by |n|-octave** (best of the methods):

| \|n\| | ops per octave | total | notes |
|---|---|---|---|
| ≤ 2^10 | 2^36 → 2^52.8 | **2^53.8 segments** | far region included via the collapse |
| 2^10 … 2^44 | 2^52.8 → 2^63.4 (peak at k = 25–26) → 2^54.4 | | per-n and per-M cross at k ≈ 26 with amortization about 2 (ideal SLZ about 4) |
| ≥ 2^44 | 2^51.7 → 2^39 | **2^53.1 3D ops** | |
| ≥ 2^47 | | 2^51.1 | |

- Using the cheaper of a lattice op (= 2^7 walk steps) and a walk step, the middle band costs about one walk step per pair: **2^69.6 pairs ≈ 2^69.6 steps**.
- This agrees with the model agent: 2^69 near 1, and the hard core δ ∈ [2^-30, 2^-10] × |n| ∈ [2^10, 2^37].
- **P = n·i grouping does not help.**
  - ln x = P·2^-53 − P·i·2^-107 + P·i²·2^-159/3 − ….
  - The second term is below the tolerance 2^-101 only if P·i < 2^6.
  - For a fixed P the members are the divisors i of P. That set is irregular, so there is no lattice, and Σ_P d(P) is just the pair count again.
- **Other things I checked, without gain:**
  - per-n θ-merging. The log J curvature over one wrap is n·R²·2^-55.5 ulps with R = 2^53/n, which is ≤ 1 only for n ≥ 2^50.
  - J-strides, n-strides (qscan-style; amortization N^0.4·2^-10.5).
  - per-x enumeration, which has 2^(30+) times more trials.
  - mixed (n, J) directions: the bilinear term is about ab/2 ulps.
  - Quadratic coefficients reduced mod 1: they are already < 1, so nothing is gained.

## 3. Plan and costs

| region | method | cost | verdict |
|---|---|---|---|
| \|n\| ≤ 2^10 (and all far M) | per-n Lefèvre over J ∈ [2^53, 2^54), all binades at once; 128/192-bit fixed point (hip-experiment chunks: J ↦ J^n is a polynomial) | 2^53.8 segments ≈ **0.5 XTX-yr**. hip-experiment scaling (exp binade × 2^(2e/3)) gives 0.1–0.4. CPU-only would be about 2^60.8 steps ≈ 7× budget | feasible on the GPU. **Better: drop it and use the exact bignum path for \|n\| ≤ 2^10** (avoid agent) |
| \|n\| ≥ 2^44 | per-M θ-merged 3D lattice | 2^53.1 3D ops ≈ 0.5–1.5 XTX-yr (3D op ≈ 2–3 × 2D) | feasible |
| \|n\| ≥ 2^47 (cheaper option) | same | 2^51.1 ≈ 0.1–0.4 XTX-yr | feasible |
| 2^10 < \|n\| < 2^44 | walk / best 1D lattice | 2^69.6 steps ≈ **2^11.6 × the CPU budget**, ≈ 240 XTX-years | **infeasible by about 2^8 even on the GPU** |
| n = −1, 2 | Liouville | 0 | proven for T_x ≥ 108 |
| exact cases | closed-form enumeration | small | |

**Fallback for the middle band** (no known method):
- The final phase is accurate to x-side 2^-140 (triple-double or 192-bit fixed point on log2 x − n·log2 M; n·log2 M needs relative 2^-134 for M near 1).
- The heuristic worst case is 2^-124, so the expected number of failures over all 2^70.5 pairs is 2^-16.
- If the Ziv test still fails, go to a multiprecision loop (or mathri's mayFail precedent, as for pown_cr).
- The loop terminates provably without a TMD bound: Λ = n·ln J − ln X − e·ln 2 ≠ 0 unless J^n = X·2^e. That equality is decidable, and only small odd parts or powers of two can satisfy it for |n| ≥ 2. In Lean, Nat.find on ∃p, |Λ| > 2^-p.
- The searched regions can still be axiomatized (`rootn_tmd` restricted to |n| ≥ 2^44), with mayFail only in between.

**Verification:**
1. Reduced scale (toy.py extended):
   - P = 10–14 with all pairs brute-forced exactly in integers.
   - Run per-n Lefèvre, per-M θ-merged 3D and the walk on the same scaled parameters.
   - Require identical lists at each τ and the heuristic 2^(log2(2·pairs·E[X]) − T) counts.
2. Full scale:
   - Overlap octaves (for example |n| ∈ [2^44, 2^46]) run by both per-M θ-merged and per-M plain segments.
   - A random 2^-20 sample of M checked by a 192-bit walk.
3. Stage 2: every candidate recomputed exactly.
   - For |n| ≤ 2^16: exact integers (J^|n| against X·2^E, ≤ 54·2^16 bits).
   - Otherwise arb at 256 bits on n·log2 J − log2 X.
   - Record the signed x-side distance; the CORE-MATH .wc format with the triple (x, n, distance).

## 4. Proven, heuristic, open

- **Proven:**
  - the counts (up to bucket integration, ±0.05 in log2);
  - the q-collapse;
  - the int64 and near-1 boundaries;
  - Liouville for n = −1, 2;
  - exactness: never at midpoints, closed form for floats;
  - the x-side reduction is exact to first order. Rigorously, |Δlog2| = |log2(x/M^n)| is the exact decision quantity.
- **Heuristic:**
  - the list sizes and worst cases (supported by the toy run);
  - all costs: amortization formulas with constants of about 2^±1, and 3D op costs not measured.
- **Unresolved:** any sub-linear method for the band 2^10 < |n| < 2^44.
  - At |n| ≈ 2^25 every 1D direction has second differences ≥ 1 ulp.
  - The 2D structure is bilinear (n·ln M).
  - This is the same core as pown64 and compoundn near 1.
