# mathri-tmd

Searches for hard-to-round cases (the table-maker's dilemma) that mathri needs.

- [`hip-experiment/`](hip-experiment/): the first experiment, a HIP search for univariate binary64 functions (`exp`, `log`, `sin`, ...) on an AMD GPU. It is kept for reference and is no longer developed.
- [`compoundnf-colab/`](compoundnf-colab/): the search for C23 `compoundnf(x, n) = (1+x)^n` with binary32 `x` and 64-bit `n`, run on Colab GPUs. The search is done.
- [`pown-big/`](pown-big/): the search for binary64 `pown(x, n)` with `|n| > 2^53`, on the local RX 7900 XTX: one 3D lattice per window of `frac(n·log2 x)`. The search is done; the worst case is `m = 121.23`.
- [`binary64-study/`](binary64-study/): a feasibility study of the same search for binary64 `compoundn`, `rootn` and `pown` with 64-bit `n`. With the best method known, a complete search costs about 2^103 elementary steps for `compoundn`, 2^69 for `rootn` and 2^68 for `pown`. The `|n| > 2^53` part of `pown` is cheap. The study gives the cost of each region and a correctly rounded design that may fail outside the searched regions.

## License

Mathri is a Public Domain ([equivalent](./LICENSE.txt)) software. This software was mostly written by Claude Opus 5.5 with some human guidance.
