// qscan: exhaustive search for hard-to-round cases of sin over one binade by q-decomposition (HIP).
//
// Parameters come from tools/qgen.py. The inputs t = 2^52 + i + j q (0 <= i < q) of the binade [2^(e-1), 2^e)
// form q arithmetic progressions; along one, the argument advances by delta = q u (mod 2 pi), |delta| small.
// Each progression is cut into pieces of at most NMAX = 2^14 inputs. For a piece starting at x0 with s = sin x0,
// c = cos x0 (256-bit fixed point, from rotation tables), on which |sin| stays in one binade [2^(L-1), 2^L):
//   2^S |sin(x0 + j delta)| = A + B j + C j^2 + D j^3 + R,  S = 118 - L (units of 2^-64 half-ulp),
//   A = 2^S s, B = 2^S delta c, C = -2^S delta^2 s / 2, D = -2^S delta^3 c / 6 (signs flipped where sin < 0),
// |R| <= 2^118 (n delta)^4 / 24 = T4. A, B, C, D are rounded to integers and kept mod 2^64, which only drops
// whole multiples of the rounding-boundary spacing; the rounding adds at most (1 + n + n^2 + n^3) / 2. A table of
// differences scans the piece; candidates are re-evaluated exactly by rotating (s, c) by j delta and the hits
// with distance below 2^-mout are written. A piece over which |sin| may leave its binade is halved.
//
// Fixed point: signed 256-bit two's complement, value I * 2^-254. Table entries carry an error below 2^-255,
// every product truncates by at most 2^-254, and at most about 150 rotations are chained, so a value is off by
// less than 2^-240; scaled by 2^S <= 2^179 that is far below one unit.
#include <hip/hip_runtime.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

typedef unsigned __int128 u128;
typedef __int128 i128;
typedef uint64_t u64;
typedef int64_t i64;
typedef uint32_t u32;
#define HD __host__ __device__ inline
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); exit(1); } } while (0)

static const int LGNMAX = 14;
static const u64 T52 = 1ull << 52;

// ---------------- 256-bit signed fixed point ----------------
struct W4 { u64 w[4]; };
HD bool neg_p(const W4& a) { return (i64)a.w[3] < 0; }
HD W4 add4(const W4& a, const W4& b) {
  W4 r; u64 cy = 0;
  for (int i = 0; i < 4; i++) { u128 t = (u128)a.w[i] + b.w[i] + cy; r.w[i] = (u64)t; cy = (u64)(t >> 64); }
  return r;
}
HD W4 neg4(const W4& a) {
  W4 r; u64 cy = 1;
  for (int i = 0; i < 4; i++) { u128 t = (u128)(~a.w[i]) + cy; r.w[i] = (u64)t; cy = (u64)(t >> 64); }
  return r;
}
HD W4 sub4(const W4& a, const W4& b) { return add4(a, neg4(b)); }
// a * b, truncated toward zero at 2^-254 (|a|, |b| < 2, |a b| < 2)
HD W4 mul4(W4 a, W4 b) {
  bool na = neg_p(a), nb = neg_p(b);
  if (na) a = neg4(a);
  if (nb) b = neg4(b);
  u64 p[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int i = 0; i < 4; i++) {
    u64 cy = 0;
    for (int j = 0; j < 4; j++) {
      u128 t = (u128)a.w[i] * b.w[j] + p[i + j] + cy;
      p[i + j] = (u64)t; cy = (u64)(t >> 64);
    }
    p[i + 4] = cy;
  }
  W4 r;  // bits [254, 510)
  for (int k = 0; k < 4; k++) r.w[k] = (p[3 + k] >> 62) | (p[4 + k] << 2);
  return na != nb ? neg4(r) : r;
}
// (s, c) rotated by the angle with cosine cr and sine sr
HD void rot(W4& s, W4& c, const W4& cr, const W4& sr) {
  W4 s2 = add4(mul4(s, cr), mul4(c, sr));
  W4 c2 = sub4(mul4(c, cr), mul4(s, sr));
  s = s2; c = c2;
}
HD double tod(const W4& a) {  // to double, error about 2^-126
  i128 hi = (i128)(((u128)a.w[3] << 64) | a.w[2]);
  double m = hi < 0 ? -(double)(u128)(-hi) : (double)(u128)hi;
  return ldexp(m, -126);
}
// low 64 bits of round(I / 2^r), 64 <= r <= 254
HD u64 ext(W4 a, int r) {
  W4 half = {{0, 0, 0, 0}};
  half.w[(r - 1) / 64] = 1ull << ((r - 1) % 64);
  a = add4(a, half);
  int idx = r / 64, off = r % 64;
  u64 lo = a.w[idx];
  u64 hi = idx + 1 < 4 ? a.w[idx + 1] : (neg_p(a) ? ~0ull : 0ull);
  return off ? (lo >> off) | (hi << (64 - off)) : lo;
}

// ---------------- parameters ----------------
struct Prm {
  W4 base_s, base_c, delta, d2h, d3s;
  W4 ruc[52], rus[52], rdc[LGNMAX + 1], rds[LGNMAX + 1];
  u64 q, nprog0;          // progressions; length of progression 0 (the longest)
  u64 i0, i1, l0, l1;     // range searched: progressions [i0, i1), pieces [l0, l1) of each
  u64 ki, kl, iblocks;    // work block: ki progressions x kl pieces
  double t4, deltad;
  u64 thr;                // output threshold 2^(64 - mout)
};
struct Hit { u64 t; i64 d; int q; };
enum { ST_PIECE, ST_SPLIT, ST_CAND, ST_MARK, NST };

HD void emit(Hit* out, unsigned long long* cnt, u64 maxout, u64 t, int q, i64 d) {
#ifdef __HIP_DEVICE_COMPILE__
  unsigned long long k = atomicAdd(cnt, 1ull);
#else
  unsigned long long k = (*cnt)++;
#endif
  if (k < maxout) { out[k].t = t; out[k].q = q; out[k].d = d; }
}

// Scan one piece: inputs t + j q, j < n, with |sin| in [2^(L-1), 2^L) throughout; (s, c) at j = 0, sign
// already flipped so that s > 0.
HD void scan(const Prm& p, const W4& s, const W4& c, u64 t, u32 n, int L, Hit* out, unsigned long long* cnt,
             u64 maxout, unsigned long long* st) {
  int r = 254 - (118 - L);  // 2^S = 2^(254 - r) * 2^-254
  u64 A = ext(s, r), B = ext(mul4(p.delta, c), r), C = 0 - ext(mul4(p.d2h, s), r), D = 0 - ext(mul4(p.d3s, c), r);
  u64 d1 = B + C + D, d2 = 2 * C + 6 * D, d3 = 6 * D;
  double fn = (double)n;
  u64 E = (u64)ceil((1 + fn + fn * fn + fn * fn * fn) * 0.5 + p.t4) + 8;
  u64 T = E + p.thr, T2 = 2 * T;
  u64 a = A + T;
  for (u32 j = 0; j < n; j++) {
    if (a < T2) {  // stage 2: exact value at j
      st[ST_CAND]++;
      W4 sj = s, cj = c;
      for (int k = 0; k < LGNMAX; k++) if ((j >> k) & 1) rot(sj, cj, p.rdc[k], p.rds[k]);
      i64 d = (i64)ext(sj, r);
      if ((u64)(d < 0 ? -d : d) < p.thr) emit(out, cnt, maxout, t + (u64)j * p.q, L - 1, d);
    }
    a += d1; d1 += d2; d2 += d3;
  }
}

// One piece, halved while |sin| may leave its binade (or change sign) over it.
HD void piece(const Prm& p, W4 s, W4 c, u64 t, u32 n, Hit* out, unsigned long long* cnt, u64 maxout,
              unsigned long long* st) {
  struct Fr { W4 s, c; u64 t; u32 n; };
  Fr stk[2 * LGNMAX + 4];
  int sp = 0;
  stk[sp++] = {s, c, t, n};
  st[ST_PIECE]++;
  while (sp > 0) {
    Fr f = stk[--sp];
    double sd = tod(f.s), cd = tod(f.c), w = (double)(f.n - 1) * p.deltad;
    double dv = fabs(cd) * w + 0.5 * w * w;  // |sin(x0 + y) - sin x0| <= |cos x0| |y| + y^2 / 2
    // Margins cover the conversion (2^-126) and double rounding; |sin x| < 1 for every binary64 x != 0.
    double lo = (fabs(sd) - dv) * (1 - 0x1p-40) - 0x1p-100, hi = (fabs(sd) + dv) * (1 + 0x1p-40) + 0x1p-100;
    if (hi >= 1) hi = 0x1.fffffffffffffp-1;
    if (f.n == 1) {  // one input: its binade from the exact bit length of |s| (off by < 2^-240)
      if (neg_p(f.s)) { f.s = neg4(f.s); f.c = neg4(f.c); }
      int b = -1;
      for (int i = 3; i >= 0 && b < 0; i--) if (f.s.w[i]) b = 64 * i + 63 - __builtin_clzll(f.s.w[i]);
      if (b < 0) { st[ST_MARK]++; emit(out, cnt, maxout, f.t, -9999, 0); continue; }  // sin x = 0: impossible
      scan(p, f.s, f.c, f.t, 1, b - 253, out, cnt, maxout, st);  // |s| in [2^(b-254), 2^(b-253))
      continue;
    }
    if (lo > 0 && ilogb(lo) == ilogb(hi)) {
      if (sd < 0) { f.s = neg4(f.s); f.c = neg4(f.c); }
      scan(p, f.s, f.c, f.t, f.n, ilogb(lo) + 1, out, cnt, maxout, st);
      continue;
    }
    st[ST_SPLIT]++;
    int k = 31 - __builtin_clz(f.n - 1);  // h = 2^k < n
    u32 hlen = 1u << k;
    W4 s2 = f.s, c2 = f.c;
    rot(s2, c2, p.rdc[k], p.rds[k]);
    stk[sp++] = {s2, c2, f.t + (u64)hlen * p.q, f.n - hlen};
    stk[sp++] = {f.s, f.c, f.t, hlen};
  }
}

// Work block w: progressions [ib*ki, ...) x pieces [lb*kl, ...), both clipped to the searched range.
HD void block(const Prm& p, u64 w, Hit* out, unsigned long long* cnt, u64 maxout, unsigned long long* st) {
  u64 ib = w % p.iblocks, lb = w / p.iblocks;
  u64 is = p.i0 + ib * p.ki, ls = p.l0 + lb * p.kl;
  if (is >= p.i1 || ls >= p.l1) return;
  u64 off = is + (ls << LGNMAX) * p.q;  // offset of the first piece's first input from 2^52
  if (off >= T52) return;
  W4 s = p.base_s, c = p.base_c;
  for (int k = 0; k < 52; k++) if ((off >> k) & 1) rot(s, c, p.ruc[k], p.rus[k]);
  for (u64 i = is; i < is + p.ki && i < p.i1; i++) {
    u64 ni = (T52 - i + p.q - 1) / p.q;  // inputs of progression i
    W4 s1 = s, c1 = c;
    for (u64 l = ls; l < ls + p.kl && l < p.l1; l++) {
      u64 jb = l << LGNMAX;
      if (jb >= ni) break;
      u64 n = ni - jb < (1ull << LGNMAX) ? ni - jb : (1ull << LGNMAX);
      piece(p, s1, c1, T52 + i + jb * p.q, (u32)n, out, cnt, maxout, st);
      rot(s1, c1, p.rdc[LGNMAX], p.rds[LGNMAX]);
    }
    rot(s, c, p.ruc[0], p.rus[0]);
  }
}

__global__ void kscan(Prm p, u64 wbase, u64 nw, Hit* out, unsigned long long* cnt, u64 maxout, unsigned long long* gst) {
  u64 tid = blockIdx.x * (u64)blockDim.x + threadIdx.x;
  unsigned long long st[NST] = {0, 0, 0, 0};
  if (tid < nw) block(p, wbase + tid, out, cnt, maxout, st);
  for (int i = 0; i < NST; i++) if (st[i]) atomicAdd(gst + i, st[i]);
}

// ---------------- host ----------------
static W4 parse_w4(const char* sx) {
  bool ng = sx[0] == '-';
  if (ng) sx++;
  if (sx[0] != '0' || sx[1] != 'x') { fprintf(stderr, "bad number %s\n", sx); exit(1); }
  sx += 2;
  W4 r = {{0, 0, 0, 0}};
  for (const char* q = sx; *q; q++) {
    int d = *q <= '9' ? *q - '0' : (*q | 32) - 'a' + 10;
    for (int i = 3; i > 0; i--) r.w[i] = (r.w[i] << 4) | (r.w[i - 1] >> 60);
    r.w[0] = (r.w[0] << 4) | (u64)d;
  }
  return ng ? neg4(r) : r;
}

int main(int argc, char** argv) {
  if (argc < 4) {
    fprintf(stderr,
            "usage: %s params.txt mout out.txt [i0 i1 l0 l1]\n"
            "  params from tools/qgen.py; reports inputs whose sin is within 2^-mout half-ulps of a rounding boundary\n"
            "  i0 i1 l0 l1: restrict to progressions [i0, i1) and their pieces [l0, l1) of 2^14 inputs\n", argv[0]);
    return 1;
  }
  int mout = atoi(argv[2]);
  if (mout < 20 || mout > 60) { fprintf(stderr, "mout out of range\n"); return 1; }
  static Prm p;
  memset(&p, 0, sizeof p);
  int e = 0;
  FILE* f = fopen(argv[1], "r");
  if (!f) { perror(argv[1]); return 1; }
  char line[4096];
  while (fgets(line, sizeof line, f)) {
    char k[16], a[256], b[256], c[256];
    int nf = sscanf(line, "%15s %255s %255s %255s", k, a, b, c);
    if (nf < 2) continue;
    std::string key = k;
    if (key == "E") e = atoi(a);
    else if (key == "Q") p.q = strtoull(a, 0, 10);
    else if (key == "NMAX") { if (atoi(a) != 1 << LGNMAX) { fprintf(stderr, "NMAX mismatch\n"); return 1; } }
    else if (key == "T4") p.t4 = atof(a);
    else if (key == "BASE") { p.base_s = parse_w4(a); p.base_c = parse_w4(b); }
    else if (key == "DELTA") { p.delta = parse_w4(a); p.d2h = parse_w4(b); p.d3s = parse_w4(c); }
    else if (key == "RU") { int i = atoi(a); p.ruc[i] = parse_w4(b); p.rus[i] = parse_w4(c); }
    else if (key == "RD") { int i = atoi(a); p.rdc[i] = parse_w4(b); p.rds[i] = parse_w4(c); }
  }
  fclose(f);
  p.deltad = fabs(tod(p.delta));
  p.thr = 1ull << (64 - mout);
  p.nprog0 = (T52 + p.q - 1) / p.q;
  u64 lcount = (p.nprog0 + (1ull << LGNMAX) - 1) >> LGNMAX;
  p.i0 = 0; p.i1 = p.q; p.l0 = 0; p.l1 = lcount;
  if (argc >= 8) {
    p.i0 = strtoull(argv[4], 0, 0); p.i1 = std::min<u64>(strtoull(argv[5], 0, 0), p.q);
    p.l0 = strtoull(argv[6], 0, 0); p.l1 = std::min<u64>(strtoull(argv[7], 0, 0), lcount);
  }
  if (p.i0 >= p.i1 || p.l0 >= p.l1) { fprintf(stderr, "empty range\n"); return 1; }
  u64 nl = p.l1 - p.l0, ni = p.i1 - p.i0;
  p.kl = std::min<u64>(64, nl);
  p.ki = std::max<u64>(1, std::min<u64>(64 / p.kl, ni));
  p.iblocks = (ni + p.ki - 1) / p.ki;
  u64 nw = p.iblocks * ((nl + p.kl - 1) / p.kl);

  const u64 maxout = 1ull << 23;
  Hit* dh; unsigned long long *dc, *ds;
  CK(hipMalloc(&dh, maxout * sizeof(Hit))); CK(hipMalloc(&dc, 8)); CK(hipMalloc(&ds, NST * 8));
  CK(hipMemset(dc, 0, 8)); CK(hipMemset(ds, 0, NST * 8));
  const u64 per = 1ull << 18;
  auto t0 = std::chrono::steady_clock::now();
  for (u64 wb = 0; wb < nw; wb += per) {
    u64 nb = std::min(per, nw - wb);
    hipLaunchKernelGGL(kscan, dim3((nb + 255) / 256), dim3(256), 0, 0, p, wb, nb, dh, dc, maxout, ds);
    CK(hipGetLastError());
    if ((wb / per) % 64 == 63) {
      CK(hipDeviceSynchronize());
      double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      fprintf(stderr, "\r%.2f%% %.0fs ", 100.0 * (wb + nb) / nw, el);
    }
  }
  CK(hipDeviceSynchronize());
  double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  unsigned long long cnt, st[NST];
  CK(hipMemcpy(&cnt, dc, 8, hipMemcpyDeviceToHost)); CK(hipMemcpy(st, ds, NST * 8, hipMemcpyDeviceToHost));
  std::vector<Hit> hh(std::min<u64>(cnt, maxout));
  if (!hh.empty()) CK(hipMemcpy(hh.data(), dh, hh.size() * sizeof(Hit), hipMemcpyDeviceToHost));

  FILE* of = fopen(argv[3], "w");
  if (!of) { perror(argv[3]); return 1; }
  fprintf(of, "F sin\nE %d 1\n", e);
  // spans: the inputs searched are t = 2^52 + i + j q with i in [i0, i1), j in [l0 2^14, l1 2^14)
  u64 ta = T52 + (p.l0 << LGNMAX) * p.q, tb = std::min<u64>(2 * T52, T52 + (p.l1 << LGNMAX) * p.q);
  fprintf(of, "V %llu %llu -1\n", (unsigned long long)ta, (unsigned long long)tb);
  if (p.i0 != 0 || p.i1 != p.q) fprintf(of, "R %llu %llu %llu\n", (unsigned long long)p.q, (unsigned long long)p.i0, (unsigned long long)p.i1);
  u64 marks = 0;
  for (auto& x : hh) {
    if (x.q == -9999) { marks++; fprintf(of, "OVERFLOW %llu\n", (unsigned long long)x.t); continue; }
    fprintf(of, "%llu %d %lld\n", (unsigned long long)x.t, x.q, (long long)x.d);
  }
  if (cnt > maxout) fprintf(of, "OVERFLOW buffer\n");
  fclose(of);
  printf("\rqscan sin e=%d q=%llu progressions [%llu,%llu) pieces [%llu,%llu) mout=%d: pieces=%llu splits=%llu cand=%llu hits=%llu marks=%llu time=%.1fs\n",
         e, (unsigned long long)p.q, (unsigned long long)p.i0, (unsigned long long)p.i1, (unsigned long long)p.l0,
         (unsigned long long)p.l1, mout, st[ST_PIECE], st[ST_SPLIT], st[ST_CAND], cnt, st[ST_MARK], el);
  return cnt > maxout ? 2 : 0;
}
