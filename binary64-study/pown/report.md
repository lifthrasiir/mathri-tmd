# pown: the cost of a binary64 search

`pown(x, n) = x^n` for binary64 `x` and 64-bit `n`. Its search mirrors the output side of `rootn` ([../rootn/report.md](../rootn/report.md)):
- for `rootn`, a 54-bit boundary `M` is raised to `n` and compared with the 53-bit inputs;
- for `pown`, a 53-bit input `x` is raised to `n` and compared with the 54-bit boundaries (floats and midpoints).

`pown_count.py` is `rootn/count.py` adapted to that. Its output is in `out.txt`. All numbers are heuristic, like the rest of this study: uniform fractional parts, and the 3D lattice step is not measured.

## Context in mathri

`mathri_pown_cr` (mathri `docs/pow.md`, section `pown`) runs `pow`'s accurate path to `2^-248`.
- **`|n| ≤ 2^53`.** No run fails, by the axiom `Mathri.TMD.pow_tmd`. That axiom is backed only by the published, partial `pow` searches: `y = 2..35`, the exact and midpoint subsets, and `x^n` for `n ≤ 145` (Kornerup, Lefèvre, Muller; `n ≤ 733` in a follow-up seen only as a search snippet).
- **`|n| > 2^53`.** The program fails when the accurate path cannot decide, because no search covers these pairs.

## Size

- **Pairs.** There are 2^69.49 non-trivial pairs: `x > 0`, `x ≠ 1`, `n ≠ 0, 1`, and `x^n` in `[2^-1075, 2^1024)`. The sign of `x` only flips the result.
- **Per octave.** Every `|n|`-octave from 2^4 to 2^60 holds about 2^63.5 pairs.
- **Worst case.** In the metric `|Z − round Z| < 2^-m`, with `Z ∈ [2^53, 2^54)`, the heuristic worst case is `m ≈ 70.5`. That is a relative distance of about 2^-124, against the accurate path's 2^-248.
- **List size.** About 2^(70.5 − m) entries: 2^23.5 at `m = 47`, 2^20.5 at `m = 50`.

## Cost per region

A lattice operation counts as 2^7 walk steps, as in the [cost model](../model/report.md).

| `\|n\|` | pairs | best cost (lattice ops) | method |
|---|---|---|---|
| < 2^11 | 2^66.9 | 2^53.4 | per-`n` search over `x` |
| [2^11, 2^44) | 2^68.6 | 2^61.2 (about 2^68 walk steps) | about one walk step per pair |
| [2^44, 2^53) | 2^66.7 | 2^52.4 | per-`x` 3D lattice |
| ≥ 2^53 | 2^66.7 | **2^46.4** | per-`x` 3D lattice |

- **Per-`n` search over `x`.** `x ↦ 2x` multiplies `x^n` by `2^n`, so each `n` needs only one binade.
- **Per-`x` 3D lattice.** This is `rootn`'s per-`M` method with the roles swapped.
  - For fixed `x`, `n·log2 x mod 1` is an exact 2D lattice slice, and every output binade wraps onto [0, 1).
  - Each window of [0, 1) on which `2^(53+θ)` is nearly linear is one 3D lattice problem.
  - Each `x` needs about (number of `n` · 2^50.4)^(1/3) windows; 2^50.4 is `rootn`'s constant, doubled for 54-bit targets.
- **The middle band** costs 2^56.6 ops per octave over most of its width. The per-`n` and per-`x` methods cross near `|n| ≈ 2^26`, with only about 2 pairs per operation.

## Reading

- **The region where `pown_cr` fails is the cheapest one.**
  - For `|n| > 2^53`, only about a thousand `x` near 1 have a result in range: `|x − 1| ≲ 1100·2^-53`.
  - One lattice per `x` covers every `n` and every output binade.
  - 2^46.4 lattice operations is about a few XTX-days, or about 1–2 core-years.
  - A search there, with its own axiom, would let mathri prove that `pown_cr` never fails for `|n| > 2^53` too.
- **The region `pow_tmd` covers is the expensive one.** `|n| ∈ [2^11, 2^44)` is the same core as `rootn` and `compoundn` near 1. There `pow_tmd` holds only heuristically.
- **The searchable regions are `|n| < 2^11` and `|n| ≥ 2^44`.** They cost about 2^53.4 + 2^52.4 + 2^46.4 lattice operations, roughly 1 XTX-year.
- **Cost does not depend on the threshold.** Run the search at `m ≈ 47`, and check that nothing beyond the listed cases comes within `2^-248`.

## Not checked

- The cost of a 3D lattice operation, assumed to be about 2–3 times a 2D one. It is not measured, so the times above can be off by a few times.
- Subnormal results and the overflow edge, which are not modelled separately.
