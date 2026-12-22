# NT / dynamical reformulations: report

Budget used: 2^58 steps (corrected). Notation: x = t·u, u = 2^(e-52), t ∈ [2^52,2^53), N = n·t, y = n·ℓ(x), τ = 2^-100 (Z units), Z ≈ 2^53 e^y.

## 1. Rotation, Ostrowski, three-distance (idea 1): negative
- α = log2(1+x) ≈ x/ln2 ≤ 2^-53 over the bulk. For n < 2^63 the orbit nα wraps only y/ln2 ≤ 2^10.5 times, once per output binade q. Within one wrap it is an AP of step α. a1 ≈ 1/α is larger than the n-range per wrap, so no deeper continued-fraction level comes into play. The Ostrowski/3-gap structure is just the y-view (geometric sequence per binade), so it adds nothing.
- Making S "AP enough": log2 J has curvature 2^-106/ln2 against ε ≈ 2^-153. An AP piece therefore needs W² < 2^-47, i.e. W < 1 target. There are no pieces; the count is 2^56.5 per x, which is the sweep.
- Per-x cost is ruled out by the budget alone: 2^58 relevant x means even 1 step per x uses the whole budget. Every viable method must merge many x into one object.

## 2. Hessian invariant (new; negative for all 2D linear methods)
- At leading order, det Hess_(n,t) Z = −Z²u²(1+2y): H = Z[[x², u(1+y)],[u(1+y), n²u²]].
- A linear (Lefèvre-2D) region of any shape (any unimodular shear or rotation of the box) therefore holds at most τ/√|det| ≈ 2^(-101-e)/√(1+2y) lattice points.
- For e ≥ −101, no 2D linear box in any basis contains two points. Changing variables to (t,J) or (n,J) does not help; the same invariant shows up there (mixed term 2^(-106-e) against tolerance 2^(-153-e)).
- rootn (M = 1+j·2^-54): det = −Z²·2^-108·(1+2y). Box area ≈ n·2^(-T+2) < 2^-37 for n ≤ 2^63.
- Degree-d (SLZ) patches must lie along the level sets of y, which are the hyperbolas n·ℓ(tu) = const; Z is exactly constant along them.
  - Points per patch ≈ ΔY^1.5/(u·√Y0), with ΔY = (τ(d+1)!/Z)^(1/(d+1)).
  - d = 2: ΔY = 2^-50. A patch has 2^37 points at e = −60 and covers only about 8 targets J, so 2^78 patches per binade.
  - d = 10: ΔY ≈ 2^-12, about 2^94 points, 2^21 patches per binade. That needs a 66-monomial bivariate Coppersmith lattice whose feasibility I could not settle (lattice angle). Heuristic sanity check: the univariate noisy bound X^δ·Y < M (derived via the Newton triangle) already fails for generic coefficients at these sizes. It can only work thanks to Taylor coefficient decay.

## 3. N-collapse extended past the negligible-correction zone (new, toy-validated)
Other agents covered the zone where the correction is negligible. This extends it.
- Given N, Z = F(N) − F(N)·N·u²·t/2 + O(2^(117+3e)). This is linear in t with a known slope.
- Run 1D Lefèvre over N. The target band per N has width ℓ(N) = N·2^(2e), the range of the correction over t.
  - Windows: R_e = 2^(-24.5-e). That gives 2^(140.5+e) windows per binade (2^40.5 at e = −100).
  - Candidates per binade and sign combo: 2^(232+2e) + 2^18.
  - Each candidate N comes with an exact t-interval I_N of length L_t = 2^(-48-2e)/N. One must then find divisors of N in I_N with cofactor < 2^63.
  - Divisor search uses Coppersmith (divisor in an interval, ≤ 2^23.7 per LLL) or factoring of numbers ≤ 116 bits: about 2^20 steps.
- Why not trial division: trial division costs candidates × L_t = 2^69 per binade, which is all the relaxed (N,t) pairs. Divisibility is the only filter, so the divisor test must be sublinear in L_t.
- t-blocks or n-blocks do not help: their window cost is about 2^(362.5+3e).
- Cost with 4 sign combos (cumulative from e = −117):

  | covers e ≤ | cumulative log2 steps |
  |---|---|
  | −104 | 47.2 |
  | −102 | 50.6 |
  | −100 | 54.5 |
  | −99 | 56.4 |
  | −98 | 58.4 |
  | −96 | 62.4 |

  Feasible cutoff: e ≤ −100 (≈2^54.5, about 0.8 CPU-years) or e ≤ −99 (≈2^56.4). That is 18–19 of 64 small-x binades (about 28–30% of pairs, versus about 22% for the negligible-correction zone alone). Every extra binade costs 4×, so this is a hard wall.
- Toy check (`toy_ncollapse.py`): P = 10, 8-bit t, 12-bit n, τ = 2^-11, e = −22…−13, brute force against N-collapse with real-t intervals plus divisor check.
  - All 620–1015 hits per binade were found, with 0 missing and 0 extra.
  - Candidate growth matches 2^(2e): ×3.0, ×4.0 per binade at the end. At e = −13 the excess was 2^15.7 against the predicted 2^16.

## 4. Exact algebra and 2-adics (idea 2): negative
- (1+x)^n = s^n/2^(kn). Hardness is about the LEADING 54+T bits of s^n, which is an archimedean condition.
- Truncated binomial: A(n,t) = 2^K·Z is an integer polynomial, and the condition is that bits [K−T, K) are constant. Those bits depend on all bits of n and t, so Hensel lifting (low bits) has nothing to act on.
- Writing the condition as A(n,t) − r ≡ c mod 2^(K−1) with r < 2^(K−T+1) is a small-root problem with 3 unknowns, and it has the same 2^(117−T) solution count.
- The only usable exact structure is the dyadic leading term 2^53·y = N·2^(e+1). Its fractional part depends on N mod 2^(-e-2), which is the N-collapse again.

## 5. Dualities (idea 3): no reduction
- x' = −x/(1+x) is not representable, so the identity (1+x)^n = (1+x')^(-n) does not map the input set to itself. n → −n maps Z to 1/Z, and boundaries are not preserved.
- rootn output side is compoundn restricted to the coarse grid μ ∈ 2^-53·Z (or 2^-54·Z), with tolerance n·2^-T and float boundaries only.
- rootn has no N-collapse: the correction there is 2^52·y·μ/2 = e^y·y·j/4 Z-units, far above n·2^-T. The relaxed (N = n·j, j) search has j× more points than per-j walking.

## 6. Hyperbola / per-target (idea 4): negative
- Per target, n = Y0/ℓ(tu) must be within 2^(-153-e) of an integer.
- Over 2^52 values of t the curvature is 2^-41, so there are no linear windows. With 2^65 targets this is worse than per-x.
- Amortising over J hits the Hessian invariant (§2). Enumerating N = n·t is exactly §3.

## 7. Provable exclusions (idea 5): essentially none
- Baker/Matveev bounds for 3 logarithms of heights about 2^53–2^170 give |Λ| > exp(−10^15+), which is useless.
- The rational size bound |Z − J| ≥ 2^-(kn+q) is useless.
- The only free exclusions:
  - |y| < 2^-54: decided, except y ≈ 2^-54·(1 ± …) near the first midpoint.
  - Exact cases: s^n with ≤ 54 bits, which needs n ≤ 54/log2(s).
  - Below e = −117, everything is trivial.

## Bottom line
- Proven or validated: the Hessian invariant (rules out 2D linear methods for e ≥ −101 in any basis), and the N-collapse extension to e ≤ −100 at about 2^54.5 steps (toy-complete).
- Heuristic: patch counts for degree-d SLZ along hyperbolas.
- Unresolved: whether high-degree (d ≈ 10) bivariate lattices on hyperbola-aligned patches of about 2^94 points are feasible. That is the only route I found that could still reach the bulk; there it would be about 2^21 patches per binade × 46 binades.
