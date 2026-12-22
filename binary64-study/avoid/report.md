# Angle: avoid searching, by co-designing the CR program and the proof obligation

Scripts: `avoid/count.py` (region counts), `avoid/collapse.py` (collapse region, rootn cost).
Notation: s = (1+x)·2^a is an integer (a = max(0, 52-ex), ex = exponent of x), y = n·log1p(x), and B = J·2^q is a boundary (J ≤ 2^54).

## 0. A precedent that sets the shape: mathri already has a "may fail" CR family
`mathri_pown_cr` for |n| > 2^53 (docs/pow.md; `PownSpec64CR f fails` in Mathri/Pow/Spec.lean) has a 256-bit accurate path that calls `mathri_fail` when it cannot decide. The spec is in two parts:
- `fails x n = false → RN64 (f x n) …`, proved with no axiom;
- `PownNF64 fails`: no failure for |n| ≤ 2^53, by `pow_tmd`.

`pow_tmd` (2^-248) is itself **not backed by a complete search**: it rests on the published partial searches (pow.wc). So mathri already accepts (a) region-limited noFail and (b) a heuristic axiom. Everything below plugs into that shape.

## 1. What the program needs, and whether a weaker statement helps
The obligation is "no non-exact input in region R lies within 2^-K of a boundary". **The search threshold T and the program's K are independent**:
- The search reports every input with m ≥ T and checks each one exactly inline, at about 2^12 cycles per hit.
- The axiom then needs only max m < K.
- T is set by the hit budget: T ≳ log2|R| − 45 (2^45 hits ≈ 2^57 cycles, which is negligible).
- K can be 248, reusing pow's accurate path. Heuristic margins:
  - compoundn: 2^123 pairs, so about 2^(123+1−195) = 2^-71 expected counterexamples (2^-248 relative is 2^-195 in Z units);
  - rootn: about 2^-68.

So a K(n) that grows for huge |n| does **not** lower the search cost: the cost is set by T (hits) and by segment length (curvature), never by K. The only weakening that buys anything changes the *region*, not K: noFail proved on some regions, `fails` allowed elsewhere.

## 2. Exact decision, and the Liouville bound
Algebraic comparisons:
- compoundn, n > 0: compare s^|n| with J·2^E;
- compoundn, n < 0: compare 2^(a|n|) with J·2^E·s^|n|;
- rootn: compare X·2^e with J^|n|·2^E.

When the two sides differ, they differ by at least 1 ulp of an integer. This gives a separation **K_L** with no search:
- compoundn: K_L ≈ |n|·log2 s + 54 ≤ |n|·(106 + log2|n|) + 1130 bits on the nontrivial range (|y| ≥ 2^-54).
- rootn: K_L ≈ 54|n| + log2|n| bits, independent of x.

What this decides:
- **With the 248-bit accurate path alone** (no new code, no axiom): compoundn n = 1 (fl(1+x)) and n = −1 (K_L ≤ 161), plus n = ±2 when |x| ≥ 2^-40; rootn |n| ≤ 4 (K_L ≤ 218).
- **With an exact bignum cold path** (power by squaring, then compare), the sizes are:

| |n| | compoundn bits | rootn bits |
|---|---|---|
| 8 | 2.0k | 0.4k |
| 64 | 8.3k (130 limbs, ~10 µs) | 3.5k |
| 128 | 15.6k | 6.9k |
| 1024 | 120k (~1 ms, Karatsuba) | 55k |

  This is a bounded-time, axiom-free noFail for |n| ≤ N_exact. It also absorbs every exact case:
  - compoundn: midpoints need s^n < 2^54, so n ≤ 54 (or 1+x a power of 2);
  - rootn: x = m^n with n ≤ 53 (or x a power of 2 with n | e).
- **Beyond that, no analytic bound is usable.**
  - Laurent's two-log bound (|n·ln α1 − ln α2|, h(α1) ≈ 78, h(α2) ≈ 37–780, log b' ≈ 40) gives about 1.7e8–3.5e9 bits; Matveev gives about 1e16.
  - A Ziv loop up to Laurent's bound terminates provably in principle, but it needs 10^8-bit arithmetic and a Lean formalisation of Laurent, which is not realistic; it would be a "published theorem" axiom.
  - An unbounded Ziv loop: termination can be proved non-constructively (measure = −log2|R−B|), but it needs unbounded bignums in the IR and has no time bound.
  - Recommendation: no. `fails` is the honest finite version of "would need more precision".

Counted with count.py, the exact/Liouville regions are tiny. For compoundn, K_L ≤ 248 covers 2^61.7 pairs, ≤ 8192 bits 2^67.1, and ≤ 65536 bits 2^69.7, out of 2^123. For rootn, |n| ≤ 1024 is 2^73 out of 2^126. Their value is that they cover the commonly used small n with no axiom at all.

## 3. Region shortcuts (proved, no search)
- **|y| < 2^-54·(1−ε)**: decided by the sign of y. This is all of |x| < 2^-117 and is excluded from the 2^123 count.
- **1+x = 2^k**: the result is exact, so the exact path handles it.
- **compoundn n = ±1, ±2 and rootn |n| ≤ 4**: Liouville, as above.
- **compoundn when 1+x is exact (lsb(x) ≥ 2^-52, e.g. x ≥ 1) and |n| ≤ 2^53**: this is pown(1+x, n). It is already covered by the existing `pow_tmd`, and it is the same axiom, not a new one.
- **compoundn x ≥ 2^52**: s^n has at most about 1130 bits, so it is decided exactly.

All of these are negligible by count (< 2^70).

## 4. Splitting by |n|
**compoundn, per-n univariate search** of x ↦ (1+x)^n:
- Each |n| has about 64 x-binades per sign of x and of n. The top y-octaves (y ~ 2^8–745) behave like exp near 512, where the hip run took 724 s for 2^50.6 inputs.
- So each |n| costs about **one exp-like univariate search**: about 3–5 GPU-hours on the RX 7900 XTX with the hip kernel, or about 2 CPU-years on the CPU scale the user quotes.
- Within 10 CPU-years that is **N0 ≈ 4**, which adds nothing over the exact path. On the GPU, **N0 ≈ 2^11 per GPU-year**.
- Coverage: |n| ≤ 2^10 is 2^70 pairs, |n| ≤ 2^13 is 2^73, out of 2^123. The share of pairs left over is unchanged to about 2^-50; what it buys is coverage of the n values people actually use (interest periods, ≤ 2^15).

**compoundn, the collapse I found** (collapse.py):
- With x = X·u (u = 2^(ex−52)) and v = n·X (an integer), y = v·u·(1 − x/2 + …), so Z = Z0(v) − 2^52·y·x·e^y + ….
- Wherever 2^52·|x|·|y|·e^y ≤ 2^-W, Z depends **only on v** (per x-binade and signs), within 2^-W. The 2D problem becomes one univariate search per (ex, sign) over the integers v.
  - Z0 is 2^53·exp(v·u); its curvature 2^(2ex−51) allows Lefèvre segments of 2^(27−W/2−ex).
  - Each hit v is then factored to find its (n, X) pairs.
- At W = T = 90 this covers 2^120.8 pairs (22%) with 2^33.6 segments and 2^31.8 hits. That is trivial work, plus factoring 2^32 integers of about 110 bits, roughly 0.5 CPU-years. At W = 80 it covers 30%, but needs 2^42 factorisations.
- It does **not** change the verdict. What remains is 2^122.5 pairs, dominated by |n| ≥ 2^56 with y ≳ 2^-30, where the x-dependent term is large and the coordinator's bilinear n·i obstruction is real.

**rootn: the collapse onto few boundaries near 1 for huge |n|** (my main positive finding):
- For |n| ≥ 2^55, R = x^(1/n) lies in [1−2^-45.5, 1+2^-45.5]. The only boundaries there are M = 1 + k·2^-53 (k ≤ 186) and 1 − k·2^-54 (k ≤ 372): **558 boundaries**.
- These pairs are **2^126 of the 2^126 rootn inputs** (all but 2^-8 of them), and only 2^66.4 (M, n) pairs per sign of n.
- For a fixed M, n ↦ M^n = exp(n·ln M) is exp on an arithmetic progression, so the univariate machinery applies unchanged.
- The x-side tolerance loosens with n. R within 2^-T in Z-units means x within |n|·2^-(T+1), so the x-side threshold is **T' = T + 1 − log2|n|**. Running mout = 36 x-side means R-side T ≥ 90, with about 2^33 hits, all checked inline.
- Segments of the hip kernel at the same curvature as an exp binade: L ≈ 2^22/k. That gives 2^49.6 segments in total, **≈ 0.5 GPU-year** (hip: 2^30 segments per ~20 s).
- Cost per |n|-octave doubles going down: n_min = 2^50 costs ≈ 20–35 GPU-years.
- Small |n|: each n costs about one univariate search (≤ 1 GPU-day), but the exact path already covers |n| ≤ 128–1024 for free.

## 5. Recommendation

**Programs.** `compoundn_cr` and `rootn_cr` follow pown_cr's design:
1. the p0 core plus a Ziv test;
2. a 256-bit accurate path at 2^-248:
   - compoundn: log of the exact double-double 1+x, times n (pown_accurate already takes a 64-bit Y);
   - rootn: 256-bit log2|x| divided by n;
3. an exact bignum cold path when K_L ≤ B_max:
   - B_max ≈ 8–16k bits, so compoundn |n| ≤ 64–128;
   - rootn |n| ≤ 128–256, or 1024 at about 1 ms;
4. otherwise `mathri_fail(x, n)`.

**Lean.** The specs are `CompoundnSpec64CR f fails` and `RootnSpec64CR f fails`, as `PownSpec64CR`:
- `fails = false → RN64 …`, with **no axiom**;
- `NF fails`: noFail on these regions:

| region | how | axiom |
|---|---|---|
| trivial \|y\|, 1+x = 2^k, x ≥ 2^52, \|n\| ≤ N_exact | exact path / Liouville | none |
| 1+x exact, \|n\| ≤ 2^53 (compoundn) | pown reduction | existing `pow_tmd` |
| rootn \|n\| ≥ 2^55 | per-M exp-progression search, ~0.5 GPU-yr | `rootn_tmd_large` (searched, complete) |
| compoundn collapse (x·\|y\|·e^y ≤ 2^-142) | v-space search, ~0.5 CPU-yr | `compoundn_tmd_collapse` (complete) |
| optional: N_exact < \|n\| ≤ N0 | per-n searches, ~2^11 n per GPU-yr | `*_tmd_small` |

**Unproven and heuristic, said plainly.**
- compoundn: everything else. That is **2^122.5 of 2^123 pairs**, mainly |n| > 2^13 with |y| ≳ 2^-30. Expected failures there are about 2^-71, by the uniform heuristic only.
- rootn: N_exact < |n| < 2^55. That is 2^118 inputs and 2^70 (M, n) pairs, with about 2^-68 expected failures.

Two ways to state those regions:
- (a) leave them outside `NF` (mayFail, like pown |n| > 2^53). This is what I recommend.
- (b) state one global axiom like `pow_tmd`, which mathri already accepts, but it would be backed only by the searched regions and random sampling.

**Not verified.** The GPU costs extrapolate the hip kernel's measured rates to the new functions, by curvature analogy only. Chunk generation and edge cases (subnormal x = M^n, overflow edges) are not costed. The collapse's factoring step and the rootn per-M kernel are unprototyped.
