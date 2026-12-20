# mathri-tmd

mathri-tmd finds hard-to-round cases of univariate binary64 functions on a GPU. It searches one input binade at a time and reports every input `x` whose `f(x)` lies within `2^-mout` half-ulps of a rounding boundary (representable values and midpoints, so all rounding modes are covered). The search is run per binade so that the hardest case of each binade is known. It is meant to supply the table-maker's-dilemma bounds that mathri needs.

It is written in HIP and was developed on an RX 7900 XTX (gfx1100) with ROCm 7.2 on Windows.

## How it works

1. **Chunks: `tools/gen.py`.** Inputs are `x = ±t·2^(e−53)` with `t ∈ [2^52, 2^53)`.
   - The binade is cut into chunks of consecutive `t` on which the output binade `q = ⌊log2 |f(x)|⌋` is constant.
   - On a chunk, `Z = 2^(53−q)·|f(x)| ∈ [2^53, 2^54)`, so the rounding boundaries are exactly the integers.
   - Each chunk carries a polynomial `P(u)`, with `u = (t − t0)/2^lgc ∈ [0, 1/2]`, such that `|P − Z| ≤ 2^-48`.
     - The bound is proven with arb: the coefficients and a Lagrange remainder over a ball.
     - Chunks are split until `q` is constant, the degree is at most `--maxdeg`, and the coefficients fit 64.64 fixed point.
   - Inputs whose result overflows or is subnormal are excluded and listed.
   - Every chunk's polynomial is spot-checked against direct evaluation.
   - A function is one entry in `tools/funcs.py`, a map of arb power series.
2. **Search: `src/mathri-tmd.hip`.** A chunk is cut into segments of `N = 2^lgN` inputs.
   - **Segment size, per chunk.** It is the largest `lgN`, up to the one requested, for which all of these hold:
     - The 4th-order Taylor tail fits the error budget.
     - The curvature window stays far below 2^64.
     - About one stage-1 candidate is expected per segment (the performance optimum). This picks 19 for `exp` at `e = −1`, 11 at `e = 10`, and much less near a pole of `tan`.
   - **Tail of a chunk.** A chunk's leftover tail is split into power-of-two segments, so every chord stays inside the chunk's inputs.
   - **Chord and window.** On a segment, `Z` is the chord `b + a·k` plus a deviation bounded by the 2nd and 3rd derivatives. The `k` with `(b + a·k) mod 1` in the widened window are the stage-1 candidates.
   - **Enumeration.**
     - Segments of at most 64 inputs are scanned directly.
     - Larger ones use a Lagrange–Gauss reduced basis, carried from segment to segment. It is used only while its determinant is exactly ±2^64; otherwise it is reduced afresh.
     - A Euclid first-hit recursion is the fallback.
   - **Stage 2.** The candidates are re-checked with the quadratic and cubic terms.
   - **Arithmetic and error budget.** `P` is evaluated with Horner's rule in signed 64.64 fixed point. The error budget, checked per chunk, stays below a 2^-40 margin. The output is therefore a superset of the inputs at distance `< 2^-mout`.
3. **Large binades of `sin`: `tools/qgen.py` and `src/qscan.hip`.** The chunks above grow like 2^e for `sin` (15.8M chunks and 18 minutes of `gen.py` at `e = 16`), and the search time like 2^(0.72e). For larger binades, `qscan` follows Zimmermann et al., "Computing hard-to-round cases of sin, cos, tan in double precision" (Arith 2026).
   - **Progressions.** `qgen.py` picks `q`, 1 or a convergent denominator of `u/(2π)` with `u = 2^(e−53)`, such that `δ = q·u cmod 2π` is small. The inputs `t = 2^52 + i + j·q` then form `q` progressions along which the argument advances by `δ`.
   - **Pieces.** Each progression is cut into pieces of at most 2^14 inputs. `sin` and `cos` at a piece's start come from 256-bit fixed-point rotation tables on the GPU, so nothing per chunk is precomputed.
   - **Scan.** A piece is scanned with a cubic table of differences mod 2^64, in units of 2^-64 half-ulps. The bound covers coefficient rounding, `(1 + n + n² + n³)/2`, and the Taylor remainder, at most 2^40.
   - **Candidates and binade changes.** Candidates are re-evaluated exactly by rotation. A piece over which `|sin|` may change binade is halved.
   - **Cost.** It is linear: every input costs a few 64-bit additions. So a binade costs the same at any `e`, and `lat` is faster below `e ≈ 12`.
4. **Exact check: `tools/verify.py`.** It recomputes every hit with arb and checks the GPU's distance estimate. It can also compare the hits with a reference list such as CORE-MATH's `.wc` files, or with another run.

The output is a list of candidates checked exactly. It is not a certificate: trusting completeness means trusting the program, or re-running it independently.

## Setup

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python -m pip install --only-binary=:all: -r requirements.txt
.\build.ps1                         # build\mathri-tmd.exe; -Arch gfx.... for another GPU
.\build\mathri-tmd.exe test         # selftest of the first-hit routine and fixed-point multiply
```

## Usage

```sh
python tools/gen.py FUNC e [--neg] [--tmin T] [--tmax T] [--lgc 44] [--maxdeg 12] [--tol 48] -o out/chunks.txt
build/mathri-tmd lat|brute|cpulat out/chunks.txt lgN mout S per out/hits.txt [c0 c1 gmax]
python tools/qgen.py e [--qmin Q] -o out/q.txt          # sin only
build/qscan out/q.txt mout out/hits.txt [i0 i1 l0 l1]
python tools/verify.py out/hits.txt --mout M [--ref core-math/src/binary64/FUNC/FUNC.wc] [--cmp other-hits.txt]
```

- **Modes:**
  - `lat` is the search.
  - `brute` checks every input against `P`; it is for validating the filter on partial runs.
  - `cpulat` runs the search on the CPU.
  - `dbg chunks lgN mout ci pos [S]` traces the segment that holds input `pos` of chunk `ci`.
- **`lgN`:** the largest segment size, at most 22.
  - Each chunk lowers it as needed, so `22` is the normal choice.
  - The environment variable `TMD_HMAX` (default 1) sets the expected stage-1 candidates per segment that the choice aims at.
- **`S`:** segments per GPU thread (64 works well).
- **`per`:** segments per kernel launch; it must be a multiple of `S`.
- **`c0 c1 gmax`:** restrict the run to chunks `[c0, c1)` and at most `gmax` segments per chunk.
- **`qscan` ranges:** `i0 i1 l0 l1` restrict a run to progressions `[i0, i1)` and to their pieces `[l0, l1)` of 2^14 inputs.
  - Its hit file has one span with `q = −1`; `q` then varies per input and `verify.py` recomputes it.
  - A partial run adds an `R Q i0 i1` line for the residues searched.
  - `--qmin` forces a larger `q`; it is for testing the `q > 1` path.
- **Hit file:**
  - `F` and `E` lines give the function and the binade.
  - Each `V ta tb q` line gives a searched span.
  - Each hit is a `t q d` line, where `d·2^-64` is the estimated signed distance.

## Measured on an RX 7900 XTX

Full binades (2^52 inputs) with `lgN 22`, `mout 36` and `S 64`, checked by `verify.py` against CORE-MATH's `src/binary64/FUNC/FUNC.wc`.

- **Accuracy:** every run had no estimate mismatch, no overflow marker, and no reference case with m ≥ 36 missing.
- **Brute-force check:** a partial run of each binade (64 segments per chunk) gave exactly the same hits from `lat` and `brute`.

| function, binade | time | hits | exact m ≥ 36 | hardest case |
|---|---|---|---|---|
| exp, [1/4, 1/2) | 11.2 s | 138,889 | 130,839 | `0x1.1a0408712e00ap-2`, m = 52.45 |
| exp, −[1/4, 1/2) | 10.5 s | 138,425 | 130,311 | `-0x1.cc83748b7669ep-2`, m = 51.97 |
| exp, [512, 709.78] | 724.5 s (2^50.6 inputs) | 53,857 | 50,674 | `0x1.2c1e030b5decdp+9`, m = 53.79 |
| exp2, [1, 2) | 20.8 s | 139,501 | 131,178 | `0x1.25dd9eedac79ap+0`, m = 53.16 |
| log, [4, 8) | 18.4 s | 139,013 | 130,798 | `0x1.91a8dff540ff7p+2`, m = 54.09 |
| log2, [1, 2) | 36.6 s | 139,442 | 131,118 | `0x1.b4ebe40c95a01p+0`, m = 53.52 |
| sin, [2, 4) | 41.9 s | 139,943 | 131,674 | `0x1.6756745770a51p+1`, m = 54.55 |
| cos, [4, 8) | 64.8 s | 139,490 | 131,477 | `0x1.b4b9fbb0c373dp+2`, m = 52.61 |
| sin, [512, 1024) | 2238 s | 139,333 | 131,143 | `0x1.3ed15577189e6p+9`, m = 53.97 |
| tan, [1, 2) | 156.7 s | 139,102 | 130,983 | `0x1.ccaffe66878dbp+0`, m = 56.93 |

- Reference entries with m < 36 are not reported. They are special test inputs, such as exact results and the overflow threshold.
- For `log`, the run found 31 cases with 46 ≤ m < 47 that are not in CORE-MATH's list. The list states that it holds all cases with at least 47 identical bits after the round bit, so this is not a contradiction.
- For `exp`, time per binade grows roughly like `2^(2e/3)`; for `sin`, like `2^(0.72e)`.

`qscan`, checked the same way:

| function, binade | time | hits | exact m ≥ 36 | hardest case |
|---|---|---|---|---|
| sin, [1024, 2048), q = 1 | 5840 s | 131,014 | 131,014 | `0x1.1fa4f6c3eb138p+10`, m = 56.60 |

- **Against CORE-MATH:** no reference case with m ≥ 36 is missing. No hit with m ≥ 39 is absent from CORE-MATH's list, which is complete above 39 bits in this range.
- **Cross-checks:**
  - On 2^37 inputs of `e = 11`, `qscan` gave the same hits as `lat` (mout 24).
  - With `q` forced to 2^44.7, it gave the same hits as `q = 1` (mout 20).
  - On 2^42 inputs of `e = 1024` (`q = 15106909301`, the paper's), all 2.39M hits were exact (mout 22), and both CORE-MATH cases in range were found.
- **Throughput:** about 7.5·10^11 inputs/s on the RX 7900 XTX, so a binade takes about 1.6 h. [2^10, 2^1024) would take about 70 days.

## Limitations

- Results in the subnormal range are excluded rather than searched; their ulp does not scale with `q`.
- Chunk generation for functions with many output binades per input binade (`sin` and `cos` at large `x`) works but produces many small chunks. `qscan` covers `sin`; `cos` and `tan` would need the same treatment.
- `tan` near its pole spends most of its time in many small chunks with short segments. It is 2–4 times slower per binade than the other functions.

## License

Mathri is a Public Domain ([equivalent](../LICENSE.txt)) software. This software was mostly written by Claude Opus 5.5 with some human guidance.

