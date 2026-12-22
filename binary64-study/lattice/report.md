# Lattice / geometry-of-numbers angle: report

Budget used: 2^58 steps (the coordinator's corrected figure). Notation: ε = 2^-(53+T) is the log-space tolerance, N = 2^63 is the n-range, and x = t·2^e.

## 0. Bottom line (negative, partly measured)
- **compoundn.** No lattice construction tried here gets anywhere near the budget.
  - The only direction a lattice can absorb is J: about 2^19–2^23 boundaries per reduction at T = 100, measured at real scale.
  - The t direction (the n·i bilinear coupling) cannot be absorbed at all. The lattices return only multiples of a single bilinear relation, which is measured below.
  - Even at zero reduction cost, 2^58 relevant x times 2^53/L J-boxes is about 2^90 reductions.
  - At about 2^27 cycles per reduction that is about 2^117 steps. This is worse than the 2^103 best-known model and 2^59 over the budget.
- **rootn.** Per-M lattices over (n, X-box) cover 2^(a+log L−53) output pairs per reduction for n ~ 2^a. This beats walking (≥ 2^27 pairs per reduction needed) only for a ≳ 60. That range is already handled by the collapse near 1. So there is no gain on the open core |n| ∈ [2^10, 2^55].
- **NT agent's hyperbola-aligned patch idea (d ≈ 10).** It is not feasible with Coppersmith/SLZ (see §4).

## 1. Determinant condition used (JM modular, leading monomial r)
- **Setup.** F(v) − r ≡ 0 mod C, with |r| ≤ Cε, after dividing by ln2 so that q becomes the "mod 1". The shifts are v^a·F^c·C^(m−c) for a ∈ (m−c)·Base.
- **C cancels.** With r as the leading monomial, C drops out exactly. The condition becomes (D+1)·centroid(Base)·log X + log ε < 0, where D = dim Base.
- **Choice of Base.** Base can be any convex set containing supp(F)∖{r} and 0. A fatter Base can beat the Newton polygon.
- **Numbers.** Calculator in `jm.py`, output in `jm_out.txt`.

| construction | monomials | asymptotic condition | T=100 | T=70 |
|---|---|---|---|---|
| A: J fixed, (n,i), thin Base | n, n·i^1..d | N²·I^d·ε < 1 | I ≤ 2^27 (d=1), 2^13 (d=2) | none |
| A: same, square/trapezoid Base | (n centred) | a−b+2√(b(a+b)) < −log ε, b = d·log I | I ≤ 2^41 (d=1), 2^20.7 (d=2) | 2^19 / 2^9.5 |
| B: t fixed, (n,j) | n, j..j^d | N·L^d·ε < 1 and L ≤ 2^(53−(53+T)/(d+1)) | L ≤ 2^22.4 (d=4) | 2^20 (d=3) |
| C: (n,i,j) jointly | both | for d_i = 2, d_j = 3 (T = 100): log I = 5 → L ≤ 2^14.8; log I = 10 → L ≤ 2^9.9; log I = 15 → L ≤ 2^5.2 | — | worse |

- **Bilinear cost.** The bilinear n·i term costs a second copy of log N, so it is fatal. Adding a third variable raises the factor D+1, so joint boxes are smaller than either pure box.
- **Dependence on T.** It is weak. Case B gives L ≈ 2^16.5 at T = 43, 2^20 at T = 70 and 2^22.4 at T = 100, because N·ε, not T, is what binds.

## 2. Numerical tests at real scale (python-flint LLL, arb at 800 bits)
Test setup:
- x ≈ 2^-60, N = 2^63, T = 100, with a planted root; sources are `cop.py`, `check.py` and `copA.py`.
- **Exhaustive check.** For L ≤ 2^13, every j is checked by an exact per-j 2D CVP.
- **Success criterion.** The short polynomials must have no common factor, and a resultant chain over (r, n) must give a univariate polynomial in j whose integer roots are exactly the plant.

**Case B (t fixed, d = 4).** It works and agrees with the exhaustive check: the lattice found exactly the planted root and nothing else, every time.

| m | dim | LLL time | largest log2 L that works | JM prediction at this m | asymptotic |
|---|---|---|---|---|---|
| 2 | 22 | 0.01 s | 19 (fails at 20) | 11.7 | 22.5 |
| 3 | 50 | 0.1 s | 21 | 13.8 | 22.5 |
| 4 | 95 | 2 s | 23 | 15.1 | 22.5 |

- These runs match the analysis and beat the finite-m prediction, probably because the Taylor coefficients of ln J decay.
- For example, at m = 2 and L = 2^19 the resultant has degree 31 in j and its only integer root is the plant. At m = 3 and L = 2^21 the degree is 154, again with only the plant as root.
- At L ≥ 2^23 the degree-4 truncation exceeds ε anyway (the approximation limit is 2^22.4). So **about 2^21–2^22 is a real ceiling for the J direction**.

**Case A (J fixed, bilinear (n, i), centred n, square Base).** It fails at every I tried, from I = 2^4 up.
- All short vectors share a common factor: G² at m = 2 and degree 4 at m = 3. G = a·k·i + b·k + c·i + d·r + e is the single linearization relation.
- G does hold at the root, but the lattice never produces a second, independent relation, so the method cannot solve for the root.
- The "I ≤ 2^41" from the trapezoid Base is therefore an artefact of the JM independence heuristic. In practice only the linearization relation exists.
- Solving G is a bilinear Diophantine inequality, (a·k + c)(a·i + b) ∈ [window]. That is a factoring-in-short-intervals problem with no budget-fitting algorithm known to me. Done per i, it is the trivial per-(t, J) CVP.

## 3. Answers to the four questions
1. **Joint lattice and change of variables.**
   - Absorbing w = n·i as a variable is linearization, I < 1/(N²·ε) = 2^27 at T = 100. Even that holds only per J, and only if the n·i² term is negligible, which needs x < 2^-111.
   - Coppersmith in (n, i, q, j) is §1 row C: worse than either pure box.
   - Log of both sides (ln n + ln ℓ(t) ≈ ln Y) destroys the exact linearity. ln n has curvature 1/n², so linear boxes in n are smaller than 1, and it is an approximate 3SUM on sets of 2^63, 2^52 and 2^64 elements.
   - **Dead.**
2. **Incremental basis updates.**
   - The per-(t, J) (n, q) lattice has det = 1/(N·ε) = 2^90, so its reduced vectors have |n| ~ 2^108.
   - Stepping t → t+1 shears coordinate 2 by n·u/ε ≈ 2^(108−112+153) = 2^149, far more than the vector length of 2^45. The basis is not reusable; ℓ/ln2 would have to move by less than 2^-216.
   - Saving the about 2^7 Euclid steps would not matter anyway: there are 2^105 (t, J) pairs per binade.
   - The J loop can only be "cut" by case B (2^21-sized boxes).
3. **SLZ with mixed variables.** Exactly-linear huge variables are free only when they enter alone. Then N·L^d·ε < 1, which is what makes case B work.
   - Once a huge linear variable multiplies a smooth one, it enters the determinant twice (N²), and in practice it gives only one relation (case A experiment).
   - They do not enlarge the box in the smooth variables beyond generic SLZ. Generic univariate SLZ at the same ε/N gives the same L^d bound.
4. **Points near curves.**
   - Per curve (q, J) in (t, n), the tolerance on n is about 2^-93 and the curvature n'' ≈ 2^-40, so linear segments are shorter than 1.
   - Degree-4 SLZ segments are about 2^21, giving 2^31 reductions per curve, times 2^65 curves.
   - Bombieri–Pila, Huxley and Swinnerton-Dyer are counting bounds of order N^(1/2) to N^(3/5) per curve. Elkies and Brisebarre–Hanrot are per-curve algorithms. None amortizes over a 2^65-member family; doing so is exactly the 4-variable problem above.
   - The hyperbola t·(n − D) ≈ C is not a divisor problem, because D·t ~ 2^61 depends on t.

## 4. Hyperbola-aligned patches (NT agent's lead)
- **Setup.** In Z-space, J is free (mod 1). On a patch, Z = G_d(φ(k, i)) with φ = (n0+k)·ℓ(t0+i) bilinear, so the support is that of φ^d: a [0, d]² square, or at best the degree-d triangle.
- **Bound.** JM gives (K·I)^(1.5d)·2^-T < 1 for the square and (K·I)^d·2^-T < 1 for the triangle, where K·I counts the lattice points of the enclosing parallelogram in integer coordinates.
- **Alignment does not help.** Any unimodular change preserves area, and a curved patch of P points needs a parallelogram of at least P points. So P ≤ 2^(T/d): 2^10 at d = 10, versus the 2^94 needed. The same holds in log space: that patch is case C with L = 2^53·ΔY, and case A shows that the along-curve (t) direction gives no independent relations.
- **Verdict.** Infeasible by a factor of at least 2^84 per reduction. This is a determinant-heuristic bound, not a proof, but the measured case-A degeneracy points the same way.

## 5. What is proven, heuristic, or open
- **Proven:**
  - Exact cancellation of C, and the centroid form of the JM condition with lm = r.
  - The bilinear support forces the N² factor in the thin construction.
  - The basis-shear number in Q2.
  - The patch area argument, conditional on the Coppersmith bound.
- **Heuristic:** JM/Howgrave-Graham box sizes. They were checked experimentally only for cases A and B at m ≤ 4.
- **Open:**
  - Case A with JM extra shifts or other leading monomials (lm ≠ r) was not tried empirically.
  - A short-interval factoring approach to the bilinear relation G might be interesting for the tiniest x. It is unquantified.

Files (all in this folder): `jm.py`, `jm_out.txt`, `cop.py`, `copA.py`, `check.py`, `solve.py`, `sweepB.py`, `sweepB_100b.txt`, `copA_100.txt`.
