// mathri-tmd: GPU search for hard-to-round cases of univariate binary64 functions (HIP).
//
// The input is a chunk file from tools/gen.py: per chunk of consecutive inputs t0 .. t0+len-1 a polynomial
// P(u), u = (t - t0) / 2^lgc in [0, 1/2], approximating Z = 2^(53-q) |f(x)| within 2^-48, where the rounding
// boundaries of f(x) (all rounding modes) are the integers. A chunk is cut into segments of N = 2^lgN inputs, where
// lgN is the requested size lowered per chunk until the curvature window and the order >= 4 terms are bounded.
// On a segment, Z is the chord b + a k plus a deviation bounded from the 2nd and 3rd derivatives; the inputs
// with (b + a k) mod 1 inside the widened window are found with a reduced lattice basis (Euclid first-hit as
// fallback) and then re-checked with the quadratic and cubic terms. The output is a superset of the inputs
// whose distance to the nearest integer is below 2^-mout.
//
// Fixed point: P's coefficients and values are signed 64.64 (i128). Error budget, in units of 2^-64,
// against eta = 2^24 (2^-40): polynomial error 2^16, chord slope truncation N <= 2^22, Taylor terms of order
// >= 4 at most 2^20 (checked per chunk at load), Horner and coefficient rounding a few units.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

typedef unsigned __int128 u128;
typedef __int128 i128;
typedef uint64_t u64;
typedef int64_t i64;
typedef uint32_t u32;
#define HD __host__ __device__ inline
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); exit(1); } } while (0)
static const u64 NONE = ~0ull;
static const u64 ETA = 1ull << 24;  // 2^-40 in units of 2^-64

HD double u128d(u128 n) { return (double)(u64)(n >> 64) * 18446744073709551616.0 + (double)(u64)n; }
HD double i128d(i128 r) { u128 m = r < 0 ? (u128)0 - (u128)r : (u128)r; double d = u128d(m); return r < 0 ? -d : d; }
// floor(y * u / 2^64) for signed 64.64 y and unsigned 0.64 u
HD i128 mulfrac(i128 y, u64 u) {
  u128 uy = (u128)y;
  u128 r = (u128)(u64)(uy >> 64) * u + (((u128)(u64)uy * u) >> 64);
  if (y < 0) r -= (u128)u << 64;
  return (i128)r;
}
// floor(n/d) when the quotient is known to be < 2^50
HD u64 divsmall(u128 n, u64 d) {
  u64 q = (u64)(u128d(n) / (double)d);
  u128 qd = (u128)q * d;
  while (qd > n) { q--; qd -= d; }
  while (n - qd >= d) { q++; qd += d; }
  return q;
}

// ---------------- Euclid first hit ----------------
#define MAXD 40
// min x in [0,lim) with L <= (a*x mod 2^64) <= R, 1 <= L <= R; NONE if none, NONE-1 on stack overflow
HD u64 go64(u64 a, u64 L, u64 R, u64 lim, int* depth) {
  u64 sa[MAXD], sL[MAXD];
  int d = 0;
  u64 m = 0;  // 0 encodes 2^64
  u64 res;
  for (;;) {
    if (a == 0) return NONE;
    u64 qq = L / a, r = L - qq * a;
    u64 x0 = qq + (r != 0);
    if (x0 >= lim) return NONE;
    u64 gap = r ? a - r : 0;
    if (gap <= R - L) { res = x0; break; }
    u128 num = (u128)a * (lim - 1) - L;
    u64 jl = (m == 0 ? (u64)(num >> 64) : divsmall(num, m)) + 1;
    if (jl <= 1) return NONE;
    u64 nm = (m == 0) ? (0 - a) % a : m % a;
    u64 nL = a - R % a, nR = a - r;
    if (d >= MAXD) return NONE - 1;
    sa[d] = a; sL[d] = L; d++;
    m = a; a = nm; L = nL; R = nR; lim = jl;
  }
  if (depth && d > *depth) *depth = d;
  while (d > 0) {
    d--;
    u128 num = (d == 0 ? ((u128)res << 64) : (u128)sa[d - 1] * res) + sL[d] + (sa[d] - 1);
    res = divsmall(num, sa[d]);
  }
  return res;
}
// min k in [0,lim) with (c + a*k) mod 2^64 < W  (W >= 1)
HD u64 firsthit(u64 a, u64 c, u64 W, u64 lim, int* depth) {
  if (c < W) return 0;
  u64 L = 0 - c;
  return go64(a, L, L + W - 1, lim, depth);
}

// ---------------- reduced basis ----------------
template <class R> HD double rd(R r) { return (double)r; }
template <> HD double rd<i128>(i128 r) { return i128d(r); }
// Lagrange-Gauss reduction of (q1,r1),(q2,r2) in the metric (q/N, r/W); exact integer updates
template <class R>
HD bool lagrange(i64& q1, R& r1, i64& q2, R& r2, double sN, double sW, int maxit, unsigned long long* steps) {
  for (int it = 0; it < maxit; it++) {
    double X1 = (double)q1 * sN, Y1 = rd(r1) * sW, X2 = (double)q2 * sN, Y2 = rd(r2) * sW;
    double n1 = X1 * X1 + Y1 * Y1, n2 = X2 * X2 + Y2 * Y2;
    if (n1 < n2) {
      i64 tq = q1; q1 = q2; q2 = tq; R tr = r1; r1 = r2; r2 = tr;
      double t = X1; X1 = X2; X2 = t; t = Y1; Y1 = Y2; Y2 = t; t = n1; n1 = n2; n2 = t;
    }
    double mu = rint((X1 * X2 + Y1 * Y2) / n2);
    if (mu == 0) return true;
    if (fabs(mu) > 4e18) return false;
    i64 m = (i64)mu;
    q1 -= m * q2; r1 -= (R)m * r2;
    (*steps)++;
  }
  return false;
}
#define MAXLH 32
#define LGDIRECT 6  // segments of at most 2^LGDIRECT inputs are scanned directly
// all k in [0,N) with (c + a k) mod 2^64 < W, via basis (qu,ru),(qv,rv); false if the enumeration box is too large
HD bool lat_enum(u64 a, u64 c, u64 W, u64 N, i64 qu, i64 ru, i64 qv, i64 rv, u64* ks, int* nk) {
  *nk = 0;
  if (qv == 0 || rv == 0 || qu == 0 || ru == 0) return false;
  // The coordinates below assume a basis of the whole lattice {(k, a k - 2^64 j)}, i.e. det = +-2^64. A basis carried
  // over from the previous segment, with r recomputed as the representative a q mod 2^64, may span a sublattice only.
  i128 det = (i128)qu * rv - (i128)qv * ru;
  if (det != ((i128)1 << 64) && det != -((i128)1 << 64)) return false;
  double inv = (det > 0 ? 1.0 : -1.0) * 5.421010862427522e-20;  // 2^-64
  double cs = (double)(i64)c, kN = (double)(N - 1), yW = (double)(W - 1);
  double frv = (double)rv, fqv = (double)qv;
  double i00 = (cs * fqv) * inv, di_k = kN * frv * inv, di_y = -yW * fqv * inv;
  double ilo = i00 + fmin(di_k, 0.0) + fmin(di_y, 0.0), ihi = i00 + fmax(di_k, 0.0) + fmax(di_y, 0.0);
  i64 ia = (i64)ceil(ilo - 1e-6), ib = (i64)floor(ihi + 1e-6);
  if (ib - ia > 8) return false;
  for (i64 i = ia; i <= ib; i++) {
    double bk = (double)i * (double)qu, by = i128d((i128)(i64)c + (i128)i * ru);  // exact sum: no cancellation
    double l1 = -bk / fqv, l2 = (kN - bk) / fqv, l3 = -by / frv, l4 = (yW - by) / frv;
    double lo = fmax(fmin(l1, l2), fmin(l3, l4)), hi = fmin(fmax(l1, l2), fmax(l3, l4));
    i64 la = (i64)ceil(lo - 1e-6), lb = (i64)floor(hi + 1e-6);
    if (lb - la > 8) return false;
    for (i64 l = la; l <= lb; l++) {
      i64 k = i * qu + l * qv;
      if (k < 0 || (u64)k >= N) continue;
      if (c + a * (u64)k < W) { if (*nk >= MAXLH) return false; ks[(*nk)++] = (u64)k; }
    }
  }
  return true;
}

// ---------------- chunks ----------------
#define DMAX 16
struct Chunk {
  i128 c[DMAX + 1];               // P(u) = sum c[j] u^j, signed 64.64
  double e2[DMAX + 1], e3[DMAX + 1];  // binom(j,2) c[j] and binom(j,3) c[j] (as reals), j >= 2 resp. 3, index j-2 resp. j-3
  u64 t0, len, nseg, blk0;        // inputs t0 .. t0+len-1; segments searched; first work block
  double t4;                      // bound on the Taylor terms of order >= 4 over a segment, in units of 2^-64
  int q, lgc, deg, lgN;           // lgN: this chunk's segment size
};
struct Prm {
  const Chunk* ch;
  u32 nch;
  u64 lo, thr, S;  // window half-width and output threshold (eps + eta), segments per work block
};
struct Hit { u64 pos; i64 d; u32 ch; };
enum { ST_STAGE1, ST_FALLBACK, ST_GAUSS, ST_TAIL, NST };

HD i128 horner(const Chunk& C, u64 u) {
  i128 y = C.c[C.deg];
  for (int j = C.deg - 1; j >= 0; j--) y = mulfrac(y, u) + C.c[j];
  return y;
}
HD double horner_d(const double* e, int n, double u) {
  double y = 0;
  for (int j = n - 1; j >= 0; j--) y = y * u + e[j];
  return y;
}
HD void emit(Hit* out, unsigned long long* cnt, u64 maxout, u32 ch, u64 pos, i64 d) {
#ifdef __HIP_DEVICE_COMPILE__
  unsigned long long i = atomicAdd(cnt, 1ull);
#else
  unsigned long long i = (*cnt)++;
#endif
  if (i < maxout) { out[i].ch = ch; out[i].pos = pos; out[i].d = d; }
}
HD u32 find_chunk(const Prm& p, u64 B) {
  u32 lo = 0, hi = p.nch - 1;
  while (lo < hi) { u32 mid = (lo + hi + 1) / 2; if (p.ch[mid].blk0 <= B) lo = mid; else hi = mid - 1; }
  return lo;
}

// Lattice basis carried from segment to segment within a work block.
struct Basis { i64 qu, qv; bool have; };

// One segment: inputs anchor .. anchor+2^lgNp-1 of chunk ci, chord over [anchor, anchor + 2^lgNp] with P values
// Q0, Q1 at its ends. The chord end may be one past the chunk's last input: P is only a polynomial there, and the
// deviation from the chord is a polynomial identity, so only P's derivative bounds matter.
struct Win { u64 b, a, c, W; double c2, c3, fN; bool ok; };
// The search window of a segment: k is a candidate iff (c + a k) mod 2^64 < W.
HD Win window(const Prm& p, const Chunk& C, u64 anchor, int lgNp, i128 Q0, i128 Q1) {
  Win w;
  u64 Np = 1ull << lgNp;
  u64 b = (u64)(u128)Q0;                  // frac(P) at the anchor
  u64 a = (u64)((Q1 - Q0) >> lgNp);       // frac of the chord slope
  double uu = ldexp((double)anchor, -C.lgc);
  double c2 = C.deg >= 2 ? ldexp(horner_d(C.e2, C.deg - 1, uu), 64 - 2 * C.lgc) : 0.0;  // per input, units of 2^-64
  double c3 = C.deg >= 3 ? ldexp(horner_d(C.e3, C.deg - 2, uu), 64 - 3 * C.lgc) : 0.0;
  double fN = (double)Np;
  double D2 = c2 * fN * fN * 0.25, R3 = fabs(c3) * 0.38490017945975052 * fN * fN * fN;
  if (lgNp == 0) D2 = R3 = 0;  // a single input: the chord is exact at k = 0
  w.ok = R3 + fabs(D2) <= 0x1p58;  // always, given load()'s bound
  // P(k) - (b + a k) = -c2 k(Np-k) - c3 k(Np^2-k^2) + O(t4): widen the window by its range
  u64 L = p.lo + (u64)ceil(R3 + fmax(0.0, -D2)), U = p.lo + (u64)ceil(R3 + fmax(0.0, D2));
  w.b = b; w.a = a; w.c = b + L; w.W = L + U + 1; w.c2 = c2; w.c3 = c3; w.fN = fN;
  return w;
}

HD void segment(const Prm& p, const Chunk& C, u32 ci, u64 anchor, int lgNp, i128 Q0, i128 Q1, Basis& bs,
                Hit* out, unsigned long long* cnt, u64 maxout, unsigned long long* st) {
  u64 n = 1ull << lgNp;
  Win w = window(p, C, anchor, lgNp, Q0, Q1);
  if (!w.ok) { emit(out, cnt, maxout, ci, NONE, (i64)anchor); return; }
  u64 b = w.b, a = w.a, c = w.c, W = w.W;
  double c2 = w.c2, c3 = w.c3, fN = w.fN;
  auto stage2 = [&](u64 k) {
    st[ST_STAGE1]++;
    double kd = (double)k;
    double e = -c2 * kd * (fN - kd) - c3 * kd * (fN * fN - kd * kd);
    i64 dd = (i64)(b + a * k + (u64)(i64)e);
    if ((u64)(dd < 0 ? -dd : dd) < p.thr) emit(out, cnt, maxout, ci, anchor + k, dd);
  };
  if (lgNp <= LGDIRECT) {  // small segment (near poles and zeros): scanning beats a fresh lattice reduction
    for (u64 k = 0; k < n; k++) if (c + a * k < W) stage2(k);
    return;
  }
  bool ok = false;
  u64 ks[MAXLH]; int nk = 0;
  {
    double sN = 1.0 / fN, sW = 1.0 / (double)W;
    if (bs.have) {
      i64 ru = (i64)(a * (u64)bs.qu), rv = (i64)(a * (u64)bs.qv);
      if (lagrange<i64>(bs.qu, ru, bs.qv, rv, sN, sW, 16, &st[ST_GAUSS])) ok = lat_enum(a, c, W, n, bs.qu, ru, bs.qv, rv, ks, &nk);
    }
    if (!ok) {
      i64 q1 = 1, q2 = 0; i128 r1 = (i64)a, r2 = (i128)1 << 64;
      const i128 B62 = (i128)1 << 62;
      bs.have = lagrange<i128>(q1, r1, q2, r2, sN, sW, 400, &st[ST_GAUSS]) && r1 > -B62 && r1 < B62 && r2 > -B62 && r2 < B62;
      if (bs.have) { bs.qu = q1; bs.qv = q2; ok = lat_enum(a, c, W, n, bs.qu, (i64)r1, bs.qv, (i64)r2, ks, &nk); }
    }
  }
  if (ok) {
    for (int h = 0; h < nk; h++) stage2(ks[h]);
    return;
  }
  st[ST_FALLBACK]++;  // Euclid first-hit enumeration, uncapped
  u64 k0 = 0, kend = n;
  while (k0 < kend) {
    u64 k = firsthit(a, c + a * k0, W, kend - k0, nullptr);
    if (k == NONE) break;
    if (k == NONE - 1) { emit(out, cnt, maxout, ci, NONE, (i64)(anchor + k0)); break; }  // overflow marker
    stage2(k0 + k);
    k0 += k + 1;
  }
}

// Work block B: segments [g0, g0+S) of one chunk.
HD void lat_block(const Prm& p, u64 B, Hit* out, unsigned long long* cnt, u64 maxout, unsigned long long* st) {
  u32 ci = find_chunk(p, B);
  const Chunk& C = p.ch[ci];
  u64 N = 1ull << C.lgN;
  int sh = 64 - C.lgc;
  u64 g0 = (B - C.blk0) * p.S, g1 = g0 + p.S < C.nseg ? g0 + p.S : C.nseg;
  Basis bs = {0, 0, false};
  i128 Qa = horner(C, (g0 * N) << sh);
  for (u64 g = g0; g < g1; g++) {
    u64 s = g * N, n = C.len - s < N ? C.len - s : N;
    if (n == N) {
      i128 Qb = horner(C, (s + N) << sh);
      segment(p, C, ci, s, C.lgN, Qa, Qb, bs, out, cnt, maxout, st);
      Qa = Qb;
    } else {  // short tail: power-of-two pieces by the binary digits of n, all chords inside the chunk
      for (int lg = C.lgN - 1; lg >= 0; lg--) {
        if (!((n >> lg) & 1)) continue;
        st[ST_TAIL]++;
        i128 Qb = horner(C, (s + (1ull << lg)) << sh);
        segment(p, C, ci, s, lg, Qa, Qb, bs, out, cnt, maxout, st);
        Qa = Qb; s += 1ull << lg;
      }
    }
  }
}

__global__ void klat(Prm p, u64 bbase, u64 nb, Hit* out, unsigned long long* cnt, u64 maxout, unsigned long long* st) {
  u64 tid = blockIdx.x * (u64)blockDim.x + threadIdx.x;
  unsigned long long ls[NST] = {0, 0, 0, 0};
  if (tid < nb) lat_block(p, bbase + tid, out, cnt, maxout, ls);
  for (int i = 0; i < NST; i++) if (ls[i]) atomicAdd(st + i, ls[i]);
}
// brute force: one thread per segment (S = 1), every input
__global__ void kbrute(Prm p, u64 bbase, u64 nb, Hit* out, unsigned long long* cnt, u64 maxout) {
  u64 tid = blockIdx.x * (u64)blockDim.x + threadIdx.x;
  if (tid >= nb) return;
  u64 B = bbase + tid;
  u32 ci = find_chunk(p, B);
  const Chunk& C = p.ch[ci];
  u64 N = 1ull << C.lgN, s = (B - C.blk0) * N, e = C.len - s < N ? C.len : s + N;
  for (u64 k = s; k < e; k++) {
    i64 dd = (i64)(u64)(u128)horner(C, k << (64 - C.lgc));
    if ((u64)(dd < 0 ? -dd : dd) < p.thr) emit(out, cnt, maxout, ci, k, dd);
  }
}

// ---------------- host ----------------
struct Input {
  std::string func, header;
  int e = 0, sgn = 1;
  std::vector<Chunk> ch;
};
static Input load(const char* fn) {
  Input in;
  FILE* f = fopen(fn, "r");
  if (!f) { perror(fn); exit(1); }
  char line[16384];
  while (fgets(line, sizeof line, f)) {
    char* s = line;
    if (s[0] == 'F' && s[1] == ' ') { char nm[64]; sscanf(s + 2, "%63s", nm); in.func = nm; }
    else if (s[0] == 'E' && s[1] == ' ') sscanf(s + 2, "%d %d", &in.e, &in.sgn);
    else if (s[0] == 'C' && s[1] == ' ') {
      Chunk C; memset(&C, 0, sizeof C);
      int nr, off; unsigned long long t0, len; int errbits;
      s += 2;
      if (sscanf(s, "%llu %llu %d %d %d %d%n", &t0, &len, &C.q, &C.lgc, &C.deg, &errbits, &off) != 6 || C.deg > DMAX || C.lgc > 62 || C.lgc < 1) {
        fprintf(stderr, "bad chunk line: %s", line); exit(1);
      }
      C.t0 = t0; C.len = len; s += off;
      for (int j = 0; j <= C.deg; j++) {
        long long hi; unsigned long long lo;
        if (sscanf(s, "%lld %llu%n", &hi, &lo, &nr) != 2) { fprintf(stderr, "bad coefficients: %s", line); exit(1); }
        s += nr;
        C.c[j] = (i128)(((u128)(u64)hi << 64) | lo);
      }
      for (int j = 2; j <= C.deg; j++) C.e2[j - 2] = (double)(j * (j - 1) / 2) * ldexp(i128d(C.c[j]), -64);
      for (int j = 3; j <= C.deg; j++) C.e3[j - 3] = (double)(j * (j - 1) * (j - 2) / 6) * ldexp(i128d(C.c[j]), -64);
      in.ch.push_back(C);
    }
  }
  fclose(f);
  if (in.ch.empty()) { fprintf(stderr, "%s: no chunks\n", fn); exit(1); }
  return in;
}
// max over the chunk's inputs, u in [0, len/2^lgc], of |P^(i)(u)/i!|
static double dbound(const Chunk& C, int i) {
  double Bi = 0, bin = 1, um = ldexp((double)C.len, -C.lgc);  // binom(j,i), j from i
  for (int j = i; j <= C.deg; j++) {
    Bi += bin * fabs(ldexp(i128d(C.c[j]), -64)) * pow(um, j - i);
    bin = bin * (j + 1) / (j + 1 - i);
  }
  return Bi;
}
// Over a segment of min(2^lgN, 2^(lgc-1)) inputs at any anchor in the chunk, in units of 2^-64: the Taylor terms of order >= 4
// (part of the error budget) and the curvature window of the 2nd and 3rd order terms (keeps W far below 2^64).
static double tail4(const Chunk& C, int lgN) {
  double d = ldexp(1.0, std::min(lgN, C.lgc - 1) - C.lgc), t = 0;
  for (int i = 4; i <= C.deg; i++) t += dbound(C, i) * pow(d, i);
  return ldexp(t, 64);
}
static double curv(const Chunk& C, int lgN) {
  double d = ldexp(1.0, std::min(lgN, C.lgc - 1) - C.lgc);
  return ldexp(dbound(C, 2) * d * d * 0.25 + dbound(C, 3) * 0.38490017945975052 * d * d * d, 64);
}
static const double T4MAX = 0x1p20, CURVMAX = 0x1p56;
// Performance: expected stage-1 candidates per segment, about N * curv / 2^64. The measured optimum is about 1 for
// exp e = -1, exp e = 10 and tan e = 1 alike, which picks lgN 19, 11 and 16 .. 19 respectively; larger segments
// flood stage 2, smaller ones pay the per-segment overhead.
static double hits_per_segment(const Chunk& C, int lgN) { return ldexp(curv(C, lgN), std::min(lgN, C.lgc - 1) - 64); }

static int selftest(int iters) {
  std::mt19937_64 rng(12345);
  int bad = 0, maxd = 0;
  for (int it = 0; it < iters; it++) {
    u64 a = rng(), c = rng();
    if (it % 4 == 1) a >>= rng() % 60;
    if (it % 4 == 2) a = 0 - (a >> (rng() % 60));
    u64 W = rng() >> (20 + rng() % 44); if (!W) W = 1;
    u64 lim = 1 + (rng() % 20000);
    u64 ref = NONE;
    for (u64 k = 0; k < lim; k++) if (c + a * k < W) { ref = k; break; }
    int dp = 0;
    u64 got = firsthit(a, c, W, lim, &dp);
    if (dp > maxd) maxd = dp;
    if (got != ref && bad++ < 10)
      printf("MISMATCH a=%llx c=%llx W=%llx lim=%llu ref=%llx got=%llx\n", (unsigned long long)a, (unsigned long long)c, (unsigned long long)W,
             (unsigned long long)lim, (unsigned long long)ref, (unsigned long long)got);
  }
  // mulfrac against a slow reference on random signed values
  int badm = 0;
  for (int it = 0; it < iters; it++) {
    i128 y = (i128)(((u128)rng() << 64) | rng()) >> (rng() % 64);
    u64 u = rng() >> (rng() % 64);
    i128 got = mulfrac(y, u);
    // reference: split y = yh*2^64 + yl with yl unsigned, floor((yh*2^64*u + yl*u)/2^64) = yh*u + floor(yl*u/2^64)
    i64 yh = (i64)(y >> 64); u64 yl = (u64)y;
    i128 ref = (i128)yh * (i128)(u128)u + (i128)(((u128)yl * u) >> 64);
    if (got != ref && badm++ < 10) printf("MULFRAC MISMATCH\n");
  }
  printf("selftest: %d iters, firsthit mismatches %d (max depth %d), mulfrac mismatches %d\n", iters, bad, maxd, badm);
  return bad != 0 || badm != 0;
}

static void usage(const char* a0) {
  fprintf(stderr,
          "usage: %s test [iters]\n"
          "       %s lat|brute|cpulat chunks.txt lgN mout S per out.txt [c0 c1 gmax]\n"
          "  lgN   largest segment size 2^lgN (<= 22)  mout  report distances < 2^-mout (plus 2^-40 slack)\n"
          "  S     segments per GPU thread (lat)        per   segments per kernel launch (multiple of S)\n"
          "  c0 c1 chunk index range                   gmax  at most gmax segments per chunk (partial runs)\n",
          a0, a0);
  exit(1);
}

int main(int argc, char** argv) {
  if (argc >= 2 && !strcmp(argv[1], "test")) return selftest(argc > 2 ? atoi(argv[2]) : 100000);
  if (argc >= 7 && !strcmp(argv[1], "dbg")) {  // dbg chunks.txt lgN mout ci pos: trace the full segment holding input pos of chunk ci
    Input in = load(argv[2]);
    int lgN = atoi(argv[3]), mout = atoi(argv[4]);
    Chunk C = in.ch.at(strtoull(argv[5], 0, 0));
    u64 pos = strtoull(argv[6], 0, 0), N = 1ull << lgN, s = pos & ~(N - 1), k = pos - s;
    int sh = 64 - C.lgc;
    Prm p; p.lo = p.thr = (1ull << (64 - mout)) + ETA;
    i128 Q0 = horner(C, s << sh), Q1 = horner(C, (s + N) << sh), Qk = horner(C, pos << sh);
    Win w = window(p, C, s, lgN, Q0, Q1);
    double e = -w.c2 * (double)k * (w.fN - (double)k) - w.c3 * (double)k * (w.fN * w.fN - (double)k * (double)k);
    printf("segment at %llu, k=%llu: b=%llx a=%llx c=%llx W=%.6g c2=%.6g c3=%.6g ok=%d\n", (unsigned long long)s, (unsigned long long)k,
           (unsigned long long)w.b, (unsigned long long)w.a, (unsigned long long)w.c, (double)w.W, w.c2, w.c3, w.ok);
    printf("frac P(k)=%lld  chord b+ak=%lld  chord+e=%lld  (c+ak)=%.6g < W: %d\n", (long long)(i64)(u64)(u128)Qk,
           (long long)(i64)(w.b + w.a * k), (long long)(i64)(w.b + w.a * k + (u64)(i64)e), (double)(w.c + w.a * k), w.c + w.a * k < w.W);
    i64 q1 = 1, q2 = 0; i128 r1 = (i64)w.a, r2 = (i128)1 << 64; unsigned long long gs = 0;
    bool ok = lagrange<i128>(q1, r1, q2, r2, 1.0 / (double)N, 1.0 / (double)w.W, 400, &gs);
    u64 ks[MAXLH]; int nk = 0;
    bool en = ok && lat_enum(w.a, w.c, w.W, N, q1, (i64)r1, q2, (i64)r2, ks, &nk);
    printf("lagrange ok=%d (%llu steps) basis (%lld,%.6g) (%lld,%.6g); enum ok=%d:", ok, gs, (long long)q1, i128d(r1), (long long)q2, i128d(r2), en);
    for (int h = 0; h < nk; h++) printf(" %llu", (unsigned long long)ks[h]);
    printf("\nfirsthit:");
    for (u64 k0 = 0; k0 < N;) { u64 kk = firsthit(w.a, w.c + w.a * k0, w.W, N - k0, nullptr); if (kk >= NONE - 1) break; printf(" %llu", (unsigned long long)(k0 + kk)); k0 += kk + 1; }
    printf("\nbrute:");
    for (u64 kk = 0; kk < N; kk++) if (w.c + w.a * kk < w.W) printf(" %llu", (unsigned long long)kk);
    printf("\n");
    // replay the work block (S from argv[7], default 64) up to this segment, then the carried-basis path
    u64 S = argc > 7 ? strtoull(argv[7], 0, 0) : 64, g = s >> lgN, gb = g - g % S;
    std::vector<Hit> hh(1 << 16); unsigned long long cnt = 0, st[NST] = {0, 0, 0, 0};
    Basis bs = {0, 0, false};
    for (u64 gg = gb; gg < g; gg++)
      segment(p, C, 0, gg * N, lgN, horner(C, (gg * N) << sh), horner(C, (gg * N + N) << sh), bs, hh.data(), &cnt, hh.size(), st);
    printf("carried basis have=%d (%lld,%lld)", bs.have, (long long)bs.qu, (long long)bs.qv);
    if (bs.have) {
      i64 ru = (i64)(w.a * (u64)bs.qu), rv = (i64)(w.a * (u64)bs.qv);
      bool lo = lagrange<i64>(bs.qu, ru, bs.qv, rv, 1.0 / (double)N, 1.0 / (double)w.W, 16, &gs);
      nk = 0;
      bool e2 = lo && lat_enum(w.a, w.c, w.W, N, bs.qu, ru, bs.qv, rv, ks, &nk);
      printf(" -> lagrange ok=%d (%lld,%lld) (%lld,%lld); enum ok=%d:", lo, (long long)bs.qu, (long long)ru, (long long)bs.qv, (long long)rv, e2);
      for (int h = 0; h < nk; h++) printf(" %llu", (unsigned long long)ks[h]);
    }
    printf("\n");
    return 0;
  }
  if (argc < 8) usage(argv[0]);
  const char* mode = argv[1];
  bool brute = !strcmp(mode, "brute"), cpu = !strcmp(mode, "cpulat");
  if (!brute && !cpu && strcmp(mode, "lat")) usage(argv[0]);
  Input in = load(argv[2]);
  int lgN = atoi(argv[3]), mout = atoi(argv[4]);
  u64 S = strtoull(argv[5], 0, 0), per = strtoull(argv[6], 0, 0);
  const char* ofn = argv[7];
  size_t c0 = argc > 8 ? strtoull(argv[8], 0, 0) : 0, c1 = argc > 9 ? strtoull(argv[9], 0, 0) : in.ch.size();
  u64 gmax = argc > 10 ? strtoull(argv[10], 0, 0) : ~0ull;
  double hmax = getenv("TMD_HMAX") ? atof(getenv("TMD_HMAX")) : 1.0;  // tuning knob for hits_per_segment
  c1 = std::min(c1, in.ch.size());
  if (lgN < 1 || lgN > 22 || mout < 1 || mout > 39 || S < 1 || per < S || per % S || c0 >= c1) usage(argv[0]);
  if (brute) S = 1;

  std::vector<Chunk> ch(in.ch.begin() + c0, in.ch.begin() + c1);
  u64 nblk = 0, inputs = 0, nlow = 0;
  double t4max = 0;
  int lgmin = lgN;
  for (auto& C : ch) {
    C.lgN = lgN;  // one input per segment (lgN 0) needs no bound: the chord is exact at k = 0
    while (C.lgN > 0 && (tail4(C, C.lgN) > T4MAX || curv(C, C.lgN) > CURVMAX || hits_per_segment(C, C.lgN) > hmax)) C.lgN--;
    if (C.lgN < lgN) nlow++;
    lgmin = std::min(lgmin, C.lgN);
    u64 N = 1ull << C.lgN;
    C.nseg = std::min((C.len + N - 1) / N, gmax);
    C.blk0 = nblk;
    nblk += (C.nseg + S - 1) / S;
    inputs += std::min(C.len, C.nseg * N);
    C.t4 = C.lgN ? tail4(C, C.lgN) : 0;
    t4max = std::max(t4max, C.t4);
  }

  Prm p;
  p.nch = (u32)ch.size(); p.S = S;
  p.lo = (1ull << (64 - mout)) + ETA;
  p.thr = (1ull << (64 - mout)) + ETA;  // output is a superset of all inputs at distance < 2^-mout

  FILE* of = fopen(ofn, "w");
  if (!of) { perror(ofn); return 1; }
  fprintf(of, "F %s\nE %d %d\n", in.func.c_str(), in.e, in.sgn);
  for (auto& C : ch) fprintf(of, "V %llu %llu %d\n", (unsigned long long)C.t0, (unsigned long long)(C.t0 + std::min(C.len, C.nseg << C.lgN)), C.q);

  const u64 maxout = 1ull << 22;
  std::vector<Hit> hh(maxout);
  unsigned long long st[NST] = {0, 0, 0, 0};
  u64 total = 0, overflow = 0;
  auto flush = [&](u64 cnt) {
    for (u64 i = 0; i < cnt; i++) {
      const Chunk& C = ch[hh[i].ch];
      if (hh[i].pos == NONE) { overflow++; fprintf(of, "OVERFLOW %llu %d\n", (unsigned long long)(C.t0 + (u64)hh[i].d), C.q); }
      else fprintf(of, "%llu %d %lld\n", (unsigned long long)(C.t0 + hh[i].pos), C.q, (long long)hh[i].d);
    }
    total += cnt;
  };
  auto T0 = std::chrono::steady_clock::now();
  if (cpu) {
    p.ch = ch.data();
    for (u64 B = 0; B < nblk; B++) {
      unsigned long long cnt = 0;
      lat_block(p, B, hh.data(), &cnt, maxout, st);
      if (cnt > maxout) { fprintf(stderr, "hit buffer overflow\n"); return 1; }
      flush(cnt);
    }
  } else {
    Chunk* dch; Hit* dh; unsigned long long *dc, *ds;
    CK(hipMalloc(&dch, ch.size() * sizeof(Chunk)));
    CK(hipMemcpy(dch, ch.data(), ch.size() * sizeof(Chunk), hipMemcpyHostToDevice));
    CK(hipMalloc(&dh, maxout * sizeof(Hit))); CK(hipMalloc(&dc, 8)); CK(hipMalloc(&ds, sizeof st));
    CK(hipMemset(ds, 0, sizeof st));
    p.ch = dch;
    u64 bper = per / S;
    for (u64 B = 0; B < nblk; B += bper) {
      u64 nb = std::min(bper, nblk - B);
      CK(hipMemset(dc, 0, 8));
      unsigned bsz = 256, ngrid = (unsigned)((nb + bsz - 1) / bsz);
      if (brute) hipLaunchKernelGGL(kbrute, dim3(ngrid), dim3(bsz), 0, 0, p, B, nb, dh, dc, maxout);
      else hipLaunchKernelGGL(klat, dim3(ngrid), dim3(bsz), 0, 0, p, B, nb, dh, dc, maxout, ds);
      CK(hipGetLastError()); CK(hipDeviceSynchronize());
      unsigned long long cnt; CK(hipMemcpy(&cnt, dc, 8, hipMemcpyDeviceToHost));
      if (cnt > maxout) { fprintf(stderr, "hit buffer overflow %llu\n", cnt); return 1; }
      CK(hipMemcpy(hh.data(), dh, cnt * sizeof(Hit), hipMemcpyDeviceToHost));
      flush(cnt);
    }
    CK(hipMemcpy(st, ds, sizeof st, hipMemcpyDeviceToHost));
    CK(hipFree(dch)); CK(hipFree(dh)); CK(hipFree(dc)); CK(hipFree(ds));
  }
  fclose(of);
  double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - T0).count();
  printf("%s %s e=%d chunks=[%zu,%zu) lgN=%d (lowered in %llu chunks, min %d) S=%llu inputs=2^%.2f hits=%llu overflow=%llu stage1=%llu fallback=%llu tail=%llu "
         "max-t4=2^%.1f time=%.3fs\n",
         mode, in.func.c_str(), in.e, c0, c1, lgN, (unsigned long long)nlow, lgmin, (unsigned long long)S, log2((double)inputs), (unsigned long long)total,
         (unsigned long long)overflow, st[ST_STAGE1], st[ST_FALLBACK], st[ST_TAIL], t4max > 0 ? log2(t4max) : -INFINITY, el);
  return overflow != 0;
}
