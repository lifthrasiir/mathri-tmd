# Cost model: binary64 compoundn / rootn TMD (angle: quantitative decomposition)

Script: `cost.py` (pure Python, ~10 s), output `out.txt`.
It integrates over x (or the output boundary M) and over log2|n| in 1/4-bit bins. For each cell it takes the cheapest method.

## 0. Budget correction (important)
The brief's figure is wrong: 1e18 cycles is 2^59.8, not 2^70.
- **CPU budget.** 10 CPU-years at 1e9 elementary steps/s is 3.16e17 = **2^58.1 steps**. A CPU core-year is 2^54.8 steps.
- **GPU.** One RX 7900 XTX-year is 2^61.7 128-bit walk steps (1.2e11/s), or 2^54.5 Lefèvre segments (7.8e8/s at 64.64 precision, measured in hip-experiment). So 1 XTX is about 120 cores (about 60 at 192-bit).
- Everything below is compared against 2^58.1.

**Step weights (assumed):**
- walk step (192-bit multiply + check) = 1
- sweep J-step = 1
- 1D Lefèvre segment = 2^7. This is the measured GPU ratio of segments to walk steps (about 160).
- 2D/3D lattice box = 2^9 (a guess, not measured).

**Segment size.** A 1D segment holds N = (4/|Z''|)^(1/3) inputs: about one candidate per segment, with the window set by curvature. This reproduces lgN = 19 for exp on [1/4, 1/2).

## 1. Populations
**compoundn.** The non-trivial pairs (|y| ≥ 2^-54, no saturation, both signs of x and n) number **2^123.0**. The brief's 2^122 is off by 2×, most likely from counting one sign of x.
- e ∈ [-116, -54]: **2^117 pairs per binade** (2^53 x × 2^64 n).
- e ∈ [-53, -1]: about 2^(63-e) per binade.
- x ≥ 1: 2^65.8 in total.
- Within one x, the pair density is ∝ |y|. Each log2|y| octave from -54 to 9 therefore holds about 2^117 pairs, concentrated at e ≈ log2|y| - 63.

**rootn.** Take x > 0, and count output boundaries M = J·2^(q-53), J ∈ [2^53, 2^54).

| region | output pairs (M, n) | input pairs (x, n) |
|---|---|---|
| near 1 (q ∈ {-1, 0}) | 2^70.3 | 2^125.8 |
| away from 1 | 2^67.4 | 2^73.0 |
| total | **2^70.5** | **2^125.8** |

- The brief's 2^68–2^70 for the output side is confirmed, at its top end.
- **Periodicity.** rootn(2^n·x, n) = 2·rootn(x, n), so per n only one M binade is distinct. This brings the away-from-1 part to about 2^65 distinct pairs. It does not change the total (2^70.2) or the cost (see §2).

## 2. Cost per region (log2 steps; "-" means the method degenerates, segment < 2)

**compoundn**, by x-binade e:

| e band | pairs | walk | sweep | per-n Lef over x | per-x Lef over n | per-x Lef over J (all q, 3D) | 2D skew box | **best** |
|---|---|---|---|---|---|---|---|---|
| [-117, -101] | 121.0 | 121.0 | 71.1 | 81.9 | 76.5 | – | 78.0 | **71.1** |
| [-100, -91] | 120.3 | 120.3 | 81.1 | 88.5 | 82.3 | 84.3 | 83.0 | **81.1** |
| [-90, -81] | 120.3 | 120.3 | 91.1 | 95.2 | 89.0 | 91.0 | 88.0 | **88.0** |
| [-80, -71] | 120.3 | 120.3 | 101.1 | 101.8 | 95.6 | 97.6 | 93.0 | **93.0** |
| [-70, -61] | 120.3 | 120.3 | 108.6 | 108.5 | 102.3 | 102.9 | 98.9 | **98.9** |
| [-60, -54] | 119.8 | 119.8 | 108.8 | 113.1 | 106.9 | 103.0 | 103.8 | **102.6** |
| [-53, -41] | 117.0 | 117.0 | 109.7 | 111.7 | 107.4 | 102.0 | 104.1 | **102.0** |
| [-40, -31] | 104.0 | 104.0 | 109.3 | 98.7 | 102.9 | 97.6 | 99.4 | **97.2** |
| [-30, -21] | 94.0 | 94.0 | – | 88.7 | – | 94.3 | 94.4 | **88.7** |
| [-20, -11] | 84.0 | 84.0 | – | 78.7 | – | 91.0 | – | **78.7** |
| [-10, -1] | 74.0 | 74.0 | – | 73.9 | – | 87.6 | – | **68.7** |
| [0, 1023] | 66.3 | 66.3 | – | 58.8 | – | 88.8 | – | **58.8** |
| **total** | 123.0 | 123.0 | 115.2 | | | | | **103.4** |

The best total is 2^103.4 steps: **2^45 over budget**, or about 2^41.7 XTX-years.

The per-pair cost of each method:
- **(a) walk:** 1.
- **(b) sweep:** min(2^53, boundaries reached)/pairs_x ≈ 2^53.6·|ℓ| for e < -54.
- **(c) per-n Lefèvre over x:** 2^7·(Z(nu)²/4)^(1/3) ≈ 2^(-10 + 2/3·log2|y|), with u = ulp(x). This is cheap per pair, but there are 2^123 pairs.
- **(d1) per-x Lefèvre over n:** 2^7·(Zℓ²/4)^(1/3) ≈ 2^(24.5 + 2e/3).
- **(d2) per-x Lefèvre over J:** one 3D lattice (i, q, n) per box of N_J × Q points, where N_J = (4J²|ℓ|/Q)^(1/3). It is about 2^3 better than (d1) at e ≈ -60.
- **2D skew box** in (x, n), along the null direction of ∇y:
  - Points: P ≈ [Z(2·sqrt(AB) + ℓ' + ℓ²/2)]^(-1/2), with A = ℓ²/4 + |n|ℓ'²(1 + 2/|ℓ|), B = ℓ² and ℓ' = u/(1+x).
  - So P ≈ 2^(-0.75 - e/2)/sqrt(1 + 2.8·sqrt|y|). That is 2^24–2^29 at e = -60 (it confirms the brief) and 2^49 at e = -100.
  - It wins for e ∈ [-90, -61].
- **SLZ in place of Lefèvre (heuristic):** the segment grows from c^(-1/3) to at most about c^(-3/7). That gains 2^(c-exponent·2/21) ≤ 2^4–2^5 at c ≈ 2^-45, before the much higher cost of each reduction. It cannot close a 2^45 gap. The 2D Coppersmith variant is bounded the same way by the cross term.

**rootn**, near 1 (q ∈ {-1, 0}). Best cost (log2) by |δ| = |ln M| (rows) and |n| (columns):

| δ \ n | 2^1–9 | 2^10–19 | 2^20–26 | 2^27–31 | 2^32–36 | 2^37–44 | 2^45–52 | 2^53–63 |
|---|---|---|---|---|---|---|---|---|
| 2^-54..-50 | 1.6 | 11.6 | 18.6 | 23.5 | 28.5 | 36.6 | 44.6 | 51.3 |
| 2^-44..-40 | 18.3 | 28.3 | 35.3 | 40.3 | 45.3 | 53.3 | 58.0 | 50.1 |
| 2^-34..-30 | 30.6 | 45.0 | 52.0 | 57.0 | 62.0 | 64.5 | | |
| 2^-29..-25 | 35.6 | 51.4 | 58.5 | 63.5 | 66.5 | 63.3 | | |
| 2^-24..-20 | 40.6 | 56.4 | 63.5 | 66.5 | 63.7 | | | |
| 2^-19..-15 | 45.6 | 61.4 | 66.7 | 63.7 | | | | |
| 2^-14..-10 | 50.6 | 65.8 | 65.7 | | | | | |
| 2^-4..0 | 58.9 | 61.5 | | | | | | |

The best method per cell:
- **Per-n Lefèvre over M** for |n| < 2^10. Per pair: 2^7·(2^-54.5·n²)^(1/3). This is the same cost as the per-n univariate search over x.
- **Walk** in the band δ ∈ [2^-29, 2^-10], n ∈ [2^10, 2^36]. Both 1D Lefèvre variants are worse than one step per pair there: at the crossing, per-n over M and per-M over n each cost 2^2.7 per pair.
- **Per-M 3D Lefèvre over the x-grid K** (all x-binades p at once) for δ < 2^-30.
- **2D boxes never apply.** The M-grid is as fine as the output grid, so the cross term gives P < 2.

| rootn region | best cost | over budget by |
|---|---|---|
| near 1 | **2^69.0** | 2^10.9 (≈19,000 CPU-years, or ≈160 XTX-years at the walk rate) |
| away from 1 | **2^59.7** | 2^1.6 (≈2^52.7 Lefèvre segments, ≈107 XTX-days at the measured 64.64 rate, ×2–4 for 192-bit) |

## 3. Hard core

**compoundn.** Almost everything is hard core.

What fits the budget:
- **x ≥ 1** (e ≥ 0): 2^58.8 with per-n Lefèvre over x, which is existing univariate tooling (`pown`-like, |n| ≤ 2^10.5). On GPU that is about 50–100 XTX-days. e ≥ 10 alone is 2^56.5.
- **Tiny x** (e ≤ -114): 2^58.0 with the per-x sweep. This is essentially touching each x once (2^53 per binade).

Cumulative best cost (log2), for comparison with the 2^58.1 budget:

| from the top, e ≥ | cost | from the bottom, e ≤ | cost |
|---|---|---|---|
| 0 | 58.8 | -116 | 55.7 |
| -1 | 59.8 | -114 | 58.0 |
| -5 | 63.8 | -110 | 62.1 |
| -10 | 68.7 | -105 | 67.1 |
| -20 | 78.7 | -100 | 72.1 |

**The hard core is e ∈ [-113, -1], all |y| octaves.** It holds 2^122.9 pairs, with a best-known cost of 2^103.4. That cost peaks at e ∈ [-60, -41] (2^102–103), where the cheapest method is per-x Lefèvre over J or 2D boxes. Its exact solution set is listed in pieces. By |y| octave, the cheapest cells are:
- **|y| < 2^-41:** for e ≥ -90 these cost below 2^66 per e-band. For e ≥ -70 they cost below 2^47.
- **|y| ≥ 2^-20:** these cost 2^86–2^102 per band.

**Structure the other angles should use.** For |y| < 1, (1+x)^n = Σ_k C(n,k)·t^k·2^(k(e-52)) is an **exact integer polynomial** in (n, t) with dyadic/k! coefficients. The fractional part of Z is then a bivariate polynomial congruence with no approximation error. The degree d needed for 2^-100 accuracy is the smallest d with 2^53|y|^(d+1)/(d+1)! < 2^-100.

| d | pairs | best-known cost |
|---|---|---|
| 2 | 2^118.9 | 2^61.3 |
| 3 | 2^120.7 | 2^74.2 |
| 4 | 2^120.0 | 2^81.3 |
| 5 | 2^119.4 | 2^85.1 |
| 6 | 2^119.0 | 2^87.1 |
| ≥ 7, \|y\| < 1 | 2^121.3 | 2^98.1 |
| \|y\| ≥ 1 | 2^120.2 | 2^103.4 |

- d = 1 never occurs, because |y| ≥ 2^-54 implies d ≥ 2.
- About 2^122 of the pairs have d ≤ 6. A method that handles low-degree exact congruences in O(1) per x (or better) would cover most of the population. The |y| ≥ 1 part (2^120.2 pairs, 2^103 cost) is the true hard core.
- rootn near 1 has the same structure: M^n = (1 + k·2^-53)^n.

**rootn.**
- **Hard core:** δ ∈ [2^-30, 2^-10] × |n| ∈ [2^10, 2^37], along nδ ≈ ln(range).
  - It holds about 2^69 of the 2^70.3 near-1 output pairs. Every known method there costs at least about one step per pair (walk).
  - Per cell the cost is 2^63–2^66.7, 2^69 in total: 2^11 over budget.
- **Cheap:**
  - |n| < 2^10: per-n univariate searches, essentially existing tools (2^59.7 for away-from-1 plus small near-1 cells). That is about the budget on CPU and months on one GPU.
  - δ < 2^-40: per-M lattice over the x-grid, below 2^58 per cell row.

## 4. Threshold T
- **Window widths.** In every method the window is curvature-limited. The smallest windows used are about 2^-60 (1D at e = -117) and 1/P ≥ 2^-49 (2D), and both are well above 2^-T for T ≈ 100. So **the costs do not depend on T**, except through the arithmetic width: 53 + T + log(steps) fraction bits means 192-bit for T ≤ 120.
  - In rootn the x-side tolerance is |n|·2^-T ≤ 2^(63-T), which is negligible against curvature for T ≥ 80.
  - Lowering T does not make anything cheaper. Raising it costs only stage 2.
- **List size.** The expected count is pairs·2^(1-T).

| | T | list size |
|---|---|---|
| compoundn | 97 | 2^27 |
| | 98 | 2^26 |
| | 100 | 2^24 |
| rootn (input pairs 2^125.8) | 100 | 2^26.8 |
| | 101 | 2^25.8 |

  To keep the list below about 1e8 (2^26.6) needs **T ≥ 98 for compoundn and T ≥ 101 for rootn**. The heuristic worst cases are about 124 (compoundn) and 127 (rootn), plus structured families such as x = 2^k, n = -1.

## Caveats
- Heuristic: uniform fractional parts, and order-1 constants in the box sizes. The 2D/3D box weight of 2^9 is unmeasured. Subnormal outputs and saturation edges are ignored; they are small.
- Not modelled: the binomial or exact-polynomial approaches (above), and any amortization across x of the per-x setup.
- The rootn and compoundn "near 1" cells are the same problem in different coordinates.
