# Literature and prior art: TMD search for binary64 compoundn / rootn / pown

Primary-source status: V = text read from the PDF or local source in this session; S = search snippet only; B = my background knowledge, not re-checked.
The papers were downloaded during the study and are not kept here; the citations identify them.

## Bottom line
1. No paper or CORE-MATH artifact computes hard cases of ANY bivariate binary64 function. The literature explicitly calls the binary64 bivariate TMD "out of reach" (V: Brisebarre-Hanrot-Muller-Zimmermann, ACM CSUR 2025/26, sect. 5.1.2 and 5.1.3).
2. Nothing exists for compoundn, rootn or pown in binary64. The local CORE-MATH checkout (HEAD e2e6db2, Dec 2026) has no pown, rootn or compoundn. binary64 has `pow`, binary32 has `compound` (compoundf, i.e. y binary32). The CORE-MATH homepage lists none of the three (V). A third-party note says CORE-MATH has no rootn or compoundn (S, weak).
3. Reference approach for binary64 `pow` is NOT a TMD search. It is a 3-phase Ziv scheme whose last phase (256-bit, error 2^-240.07, `pow.c` l.1954) prints an error if its rounding test fails. Correctness is "modulo the (unknown) hardest cases" (V: Hubrecht-Jeannerod-Zimmermann, sect. III).
4. Bivariate SLZ costs, by the only published measurement (Turelier 2022), scale almost linearly in the number of pairs, so it is hopeless at 2^122 pairs.
5. Everything sublinear in the literature (Lefèvre, SLZ, BH) is univariate. The only "special structure" results are: (a) fixed-n x^n and x^(1/n) searches for small n (Lefèvre), (b) the progression/brute-force trick for sin and cos, (c) the exact and midpoint-case characterizations of Lauter-Lefèvre.

## Annotated bibliography

**A. Kornerup, Lefèvre, Muller, "Computing integer powers in floating-point arithmetic", LIP RR 2007-23 / arXiv 0705.4369 (V).**
- It reports Lefèvre's adaptation of his method "to x^n and x^(1/n), n integer". It gives a worst-case table for binary64 x^n for 3 <= n <= 145 only (Table 4).
- Worst case is x^51 (and n = 35, 144 at 59): 59 identical bits after the round bit, so |y - midpoint| ~ 2^-113.
- For n > 145 they have no worst cases. They expect "around 50" bits of run "for some range of n above 145", and write "unlikely that we will be able to show correct rounding for n larger than 1000".
- The table for x^(1/n) is NOT in this paper. I could not find Lefèvre's x^(1/n) table in any primary source I could open (not verified).
- Follow-up (S only): Kornerup, Lauter, Louvet, Lefèvre, Muller, "Computing correctly rounded integer powers in floating-point arithmetic" (ACM TOMS 2010): worst-case search for n = 3..733.
- Design fact: per-n univariate search. The cost per n is one univariate-function-sized job, so this approach scales as (number of n) x (univariate cost). It cannot cover 2^63 values of n. Realistic range with 10 core-years is n up to about 10^3 to 10^4 (my inference).

**B. Brisebarre, Muller, "Correct rounding of algebraic functions", RAIRO ITA 41 (2007) 71-83 (V).**
- It covers x^(p/q) via Liouville-type separation of the algebraic number x^(p/q) (a root of t^q - x^p). Rigorous bound on the worst-case run mu(n) is ~ max(p,q)(n-1) + (q-1)(k+1) + log(q) + ... bits.
- For rootn with q = n up to 2^63, this gives mu ~ n*53 bits, so it is useless for large n. It is useful only as a rigorous proof for tiny n (q = 2: 2n+1 bits). It proposes "Diophantine problems" (Problems 3-5) to sharpen it, with no numbers.
- Implication: there is no free algebraic worst-case bound for rootn with big n. The true worst case must be searched or assumed heuristically.

**C. Lauter, Lefèvre, "An efficient rounding boundary test for pow(x,y) in double precision", IEEE TC 58(2) 2009 (V); Lauter's thesis 2008 (S).**
- "Currently worst-case accuracy computation [for pow] unfeasible for double precision in reasonable time"; x,y in D has about 2^112 regular arguments (V, sect. II).
- Exact and midpoint cases of x^y: ~2^27 exact, ~2^25.5 midpoint cases (37,500,822) for y non-trivial. Detected via a small subset of (x,y), then a few comparisons with precomputed constants. They searched worst cases only on that small subset. This is the "novel use": TMD bounds restricted to a structured subset.
- Implication: exactly the same classification (m odd, x = m 2^e, y = n 2^f) is needed for the exact and midpoint cases of compoundn. For compoundn, 1+x exact needs |x| >= 2^-53 etc. (compare `compoundf.c` l.525-544 in the checkout, V).

**D. Hubrecht, Jeannerod, Zimmermann, "Towards a correctly-rounded and fast power function in binary64 arithmetic", ARITH 2023; HAL hal-04159652 (V for the ARITH PDF).**
- Sect. V/VI: "Lauter estimates 2^112 the number of pairs (x,y)... Thus a full search for hardest-to-round cases is not possible, even with clever algorithms like SLZ." Hence a possible, "albeit extremely unlikely", failure of the third phase: an error message is printed so the user can enrich the known list. "This guarantees that whenever the function does not print this error message, the returned value is correctly rounded."
- They computed hard cases only for the exact and midpoint set S (y in 2..35, or y = n 2^F with -5 <= F < 0), and tested 917,231 pairs including Lefèvre's worst cases for x^n and x^(1/n).
- Phase 3 accuracy 2^-240, phase 2 about 2^-117 (relative). Probability of calling phase 2: about 1/1000.
- The CORE-MATH pow (checked in the checkout: `src/binary64/pow/pow.c`, references [2]-[6] and the error constants) follows this. Zimmermann et al. 2026 pen-and-paper proof of pow is mentioned in talks (S), conditional on the same assumption.
- Implication for us: the accepted CR standard for a bivariate binary64 function is "3-phase Ziv, last phase ~2^-240, heuristic". An honest compoundn that does the same is state of the art. The expected worst case at 2^122 pairs is m ~ 122-125, far below 240.

**E. Turelier, "Extension of the SLZ algorithm to bivariate functions", INRIA Nancy internship report 2022, hal-03740209 (V).**
- The only published implementation and timing of bivariate SLZ, for x^y. Parameters (d, delta) = polynomial degrees in the two variables.
- Binary32 pow, M = 2^57: 0.041 s per square for (2,2), total about 6.4 years ((1,1): 15.9 y, (3,2): 10.6 y, (3,3): 19 y). Optimal T = 2^5.9 for (2,2).
- Binary64 pow (2^112 pairs): total about 2*10^13 to 4*10^14 core-years depending on (d,delta) (e.g. (2,2): 3.9*10^13 y at M = 2^108; T = 2^14.2).
- Scaling from 2^64 to 2^112 pairs (x2^48) costs a factor 2^42.5, i.e. cost ~ pairs^0.89: essentially LINEAR in the number of pairs. This matches the heuristic that a T x T box holds only ~T^2 candidate points, so each box needs one LLL. Extrapolating to 2^122 pairs gives ~10^16 core-years (my extrapolation).
- Conclusion by Turelier: "optimal parameters d = delta = 2"; suggests generalising to n variables as future work. Nothing further published (the survey says "it is highly likely that Lefèvre, SLZ, BH can be adapted", S/V).

**F. Brisebarre, Hanrot, Muller, Zimmermann, "Correctly-rounded evaluation of a function: why, how, and at what cost?", ACM Computing Surveys 58(1), 2025/26, hal-04474530 (V).**
- sect. 4.4.4: "The landscape is much more unclear regarding bivariate functions - except for hypot where results on algebraic functions apply." sect. 5.1.1: binary32 bivariate: "difficulty similar to univariate binary64" (done in CORE-MATH, see H). sect. 5.1.2/5.1.3: bivariate binary64 is "out of reach at the current state of knowledge".

**G. Stehlé-Lefèvre-Zimmermann, IEEE TC 54(3) 2005 (SLZ) and Stehlé, "On the randomness of bits generated by sufficiently smooth functions", ANTS VII, LNCS 4076, 2006.**
- (V via the BH2026 summary, not the originals). Stehlé (Thm 2.1 as restated in BH2026): heuristic time 2^{(1+eps)p/2}... for p-bit univariate smooth function; polynomial-time algorithm for the weaker bound 2^{-4p}-type closeness. Lefèvre's algorithm: ~2^{2p/3}. So univariate sublinear exponent is 1/2 to 2/3 of p, bivariate cost is ~linear (see E): the extra variable removes the entire gain.
- The ANTS paper is univariate. I found no complexity statement for several variables in it. Not verified from the original.

**H. Brisebarre-Hanrot, "Integer points close to a transcendental curve: an algorithmic approach", arXiv 2606.04858 v2 (Nov 2026) (V).**
- Univariate (curve) problem: finds integers (a,b) near the curve y = f(x) via Chebyshev-interpolation lattices, "prereduction trick", up to 3 orders of magnitude over BaCSeL/SLZ. First binary128 results: exp, a 113-bit worst case bound C(113) <= 11*113+1 in "a few days" on 1 thread.
- The "bivariate" statements there are about the 2D interpolant of the curve (Lemma A.8), not about functions of two variables. Exponent: complexity ~ N^{delta(nu)} with delta -> 2sqrt2/3 ... (garbled in extraction, not reliable).
- Does not treat f(n*g(x)) or algebraic functions. No multivariate case.

**I. Brisebarre, Hanrot, Robert, "Exponential sums and correctly-rounded functions", IEEE TC 66(12) 2017 (V, partial).**
- Rigorous counting of m-bad cases (not finding them): binary64, m = 11: ~2^42 +/- 5.8% bad cases for cbrt-like and exp. Works for m up to roughly p/3 bits only. It is a counting result for univariate functions on [1/2,1). Useful to justify the randomness heuristic, not for search. Nothing multivariate.

**J. Lefèvre, Ly, Zimmermann, "Computing hard-to-round cases of sin, cos, tan in double precision", ARITH 2026 (V).**
- Brute force (linear, not sublinear): per binade u = 2^(h-53); pick denominator q of a convergent of u/(2 pi) so that delta = q*u cmod 2pi is tiny; then q arithmetic progressions x0 + j*q*u, on which sin(x0 + j*delta) is a cubic in j plus tiny remainder; update by finite differences, a few cycles per input. Cost: full binade in <4 h on a 512-core node; average q = 1.4e11, n ~ 87,000 per progression.
- Predecessor (Hanrot, Lefèvre, Stehlé, Zimmermann, ARITH 2007, S): BaCSeL for the single binade [2^1023, 2^1024) took 847 h wall = about 6 core-years (102 days on one 64-core node), estimated 6000 core-years in total (Table: 1038 hard cases with 43+ bits).
- Fact that matters: the trick exploits a variable that is exactly linear in the progress (x mod 2pi). The same structure exists for compoundn in log space: n and q are exactly linear (see brief), t only nearly. It does not remove the 2^122 count.

**K. de Dinechin, Muller, Pasca, Plesco, "An FPGA architecture for solving the Table Maker's Dilemma", ASAP 2011 (S via J).**
- Table-of-differences brute force: 125 h for one exp binade with 100 cores at 100 MHz (never built). The "few cycles per input" exhaustive route already used by compoundnf-colab.

**L. Zimmermann et al., ARITH 2025 (Corbineau-Zimmermann, Jeannerod-Zimmermann) and CORE-MATH `compoundf.c` (V).**
- The binary32 compound(x,y) (y binary32, 2^64 pairs) is validated by Ziv-style two-path implementation and error checks (compoundf.c l.505, 786: "Rounding test of accurate path failed"), not by a complete TMD list. Worst-case search for the binary32 pow exists (`src/binary32/pow/worst.c`: -m, -ymin/-ymax, -d, per-y search with polynomial degree 0..2, i.e. a univariate search for each fixed y). This is the same "fix one variable, search the other" structure as the 2^93 compoundnf search of the repo.

## Question 5 (leading digits of a^n, lattice points near hyperbolas): not found in the TMD literature
- No paper I could find applies equidistribution or Benford-style results to a TMD search (S: nothing returned). Background (B, unverified): |x^n - M| lower bounds (Baker, Mahler/Mignotte type) are exponentially weaker than the heuristic, so they cannot prove anything useful at 2^-120.
- The relevant "linear variable" results are J (progressions) and the 2-D (n, q) lattice reduction in the brief; I know of no published treatment.

## What the literature implies

Feasible
- Univariate per fixed n (x^n, x^(1/n)), n up to ~10^3-10^4 within 10 core-years (Lefèvre: n <= 145 and 733 done; cost per n is one univariate job). Needs the exact cases only at the structured subset (C).
- Fix-one-variable searches where the other variable has few values: binary32 pow, binary32 compound, the repo's compoundnf (2^93 pairs, 43 GPU-h).
- Exhaustive brute force with a linear variable, few cycles per input: J. Gives the budget estimate: 2^70 cycles total is about 2^70 inputs at 1 cycle each; so a search is feasible only if the TOTAL number of (item, step) operations is < ~2^66-2^68.
- Exact and midpoint cases of x^y type via Lauter-Lefèvre style characterization.

Infeasible with published techniques
- Bivariate SLZ or Lefèvre-style box search for 2^122 pairs: Turelier extrapolation gives ~10^16 core-years; ~linear in pairs, so no sublinear gain. Even binary64 pow (2^112 pairs) was judged unfeasible (C, D, E, F).
- Algebraic (Liouville) rigorous bounds for rootn with q = n large (B).

Practice
- The accepted standard for a bivariate binary64 function (pow) is the 3-phase Ziv scheme with a ~2^-240 last phase and an error exit; heuristic worst case for compoundn (~2^122 pairs) is m ~ 122-125, well below 2^-240, so the same standard is achievable without any TMD search. This is exactly the logic of D; a proof "modulo hard cases" is what CORE-MATH publishes for pow (pen-and-paper, S).
- pown/rootn/compoundn have an additional structure I could not find in the literature: the sequence x^n over n is a geometric recurrence (exactly what the repo's walk uses), x^(1/n) over fixed M likewise. Any sublinear gain would be novel research; no prior art found.

## Not verified from a primary source
- Lefèvre x^(1/n) table, Kornerup-Lauter-Louvet-Lefèvre-Muller n <= 733 (only snippet).
- Stehlé ANTS 2006 and SLZ 2005 original statements (only via BH2026 and the CSUR survey).
- CORE-MATH 2026 proofs of pow (talk snippets only); absence of pown/rootn/compoundn in upstream CORE-MATH beyond the homepage and the local checkout.
- BH2026 exponent delta(nu) (text garbled by pdftotext).
- Hubrecht's HAL extended version (access denied; ARITH conference version read instead).
