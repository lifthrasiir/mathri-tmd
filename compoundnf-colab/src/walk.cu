// compoundnf search, walk kernel: for each binary32 x, run n -> (1+x)^n by Z_{n+1} = Z_n * (1+x).
//
// State: r = Z * 2^(q - 127) with Z in [2^127, 2^128) (128-bit, always normalized), so the binade is q and
// Z * 2^-103 is the reference's Z in [2^24, 2^25): the rounding boundaries are the multiples of 2^103 for
// normal q, and of 2^(103+s) for the subnormal grid at q = -126 - s (s <= 24).
// Anchors: exact powers (1+x)^|n0| by square-and-multiply in 128-bit floating point, and a reciprocal by long
// division for n0 < 0. Every truncation is accounted for in E, the error bound in units of Z (relative 2^-128).
// A pair is a candidate when Z is within 2^-mout * spacing + E of a boundary; stage 2 (tools/cnwalk.py)
// re-checks every candidate exactly.
//
//   cnwalk list ITEMS mout B OUT              ITEMS: lines "xhex n0 n1"; one thread per line
//   cnwalk binade SIGN EXPO T0 T1 mout B OUT   x = (-1)^SIGN * t * 2^(EXPO-23), t in [T0, T1) within [2^23, 2^24)
#include "gpu.h"
#include <chrono>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

struct Cand {
    u32 xbits, pad;
    i64 n;
    u64 dhi, dlo, e;  // distance to the boundary (two's complement, 128 bits) and the error bound, in units of Z
};

struct Fp {  // m * 2^E, m in [2^127, 2^128)
    u128 m;
    int E;
};

__device__ inline int clz128(u128 v) {
    u64 h = (u64)(v >> 64);
    return h ? __clzll(h) : 64 + __clzll((u64)v);
}

// Top 128 bits of a*b, truncated: relative error below 2^-127.
__device__ inline Fp fmul(Fp a, Fp b) {
    u64 ah = (u64)(a.m >> 64), al = (u64)a.m, bh = (u64)(b.m >> 64), bl = (u64)b.m;
    u128 ll = (u128)al * bl, lh = (u128)al * bh, hl = (u128)ah * bl, hh = (u128)ah * bh;
    u128 mid = (ll >> 64) + (u64)lh + (u64)hl;
    u128 hi = hh + (lh >> 64) + (hl >> 64) + (mid >> 64);
    Fp r;
    if (hi >> 127) {
        r.m = hi;
        r.E = a.E + b.E + 128;
    } else {
        r.m = (hi << 1) | (u128)((u64)mid >> 63);
        r.E = a.E + b.E + 127;
    }
    return r;
}

// b^n for n >= 1, left to right. Relative error below 4n * 2^-127 (each squaring doubles the error so far).
__device__ Fp fpow(Fp b, u64 n) {
    Fp r = b;
    for (int i = 62 - __clzll(n); i >= 0; --i) {
        r = fmul(r, r);
        if ((n >> i) & 1) r = fmul(r, b);
    }
    return r;
}

// 1/v = floor(2^255 / m) * 2^(-255 - E): relative error below 2^-127.
__device__ Fp frecip(Fp v) {
    const u128 top = (u128)1 << 127;
    Fp r;
    if (v.m == top) {
        r.m = top;
        r.E = -254 - v.E;
        return r;
    }
    u128 rem = top, q = 0;  // bits 255..128 of 2^255 leave remainder 2^127 < m
    for (int i = 0; i < 128; ++i) {
        u128 carry = rem >> 127;
        rem <<= 1;
        q <<= 1;
        if (carry || rem >= v.m) {
            rem -= v.m;
            q |= 1;
        }
    }
    r.m = q;
    r.E = -255 - v.E;
    return r;
}

struct Xd {  // x = (neg ? -1 : 1) * t * 2^(expo - 23), normal binary32
    bool neg;
    int expo;
    u32 t;
    Fp one;  // 1 + x, exact
};

__device__ inline Xd decode(u32 xb) {
    Xd d;
    d.neg = xb >> 31;
    d.expo = (int)((xb >> 23) & 255) - 127;
    d.t = (xb & 0x7fffff) | 0x800000;
    u128 num;
    int E;
    if (d.expo >= 23) {  // integer x
        num = ((u128)d.t << (d.expo - 23)) + 1;
        E = 0;
    } else {  // (2^sh +- t) / 2^sh; the walk only sees expo >= -100
        int sh = 23 - d.expo;
        num = d.neg ? ((u128)1 << sh) - d.t : ((u128)1 << sh) + d.t;
        E = -sh;
    }
    int k = clz128(num);
    d.one.m = num << k;
    d.one.E = E - k;
    return d;
}

__device__ inline void emit(u32 xb, i64 n, u128 res, u128 E, Cand* out, u32* cnt, u32 cap) {
    u32 i = atomicAdd(cnt, 1u);
    if (i < cap) {
        out[i].xbits = xb;
        out[i].pad = 0;
        out[i].n = n;
        out[i].dhi = (u64)(res >> 64);
        out[i].dlo = (u64)res;
        out[i].e = (u64)E;
    }
}

// Check one n: the subnormal binades and the binade under 2^-150 (rare) are handled here.
__device__ __noinline__ void check_sub(u32 xb, i64 n, u128 Z, int q, u128 W0, u128 E, Cand* out, u32* cnt, u32 cap) {
    if (n == 0 || n == 1 || q > 127) return;  // q > 127: saturated (r >= 2^128)
    if (q >= -150) {
        int s = -126 - q;
        u128 W = (W0 << s) + E;
        u128 mask = ((u128)1 << (103 + s)) - 1;
        if (((Z + W) & mask) <= 2 * W) emit(xb, n, ((Z + W) & mask) - W, E, out, cnt, cap);
    } else if (q == -151) {
        // r in [2^-151, 2^-150): the only boundary near is the midpoint 2^-150, Z = 2^128 here
        if ((u128)0 - Z <= (W0 << 25) + E) emit(xb, n, Z, E, out, cnt, cap);
    }
}

// MODE 0: 0 < x < 1; 1: -1/2 < x < 0; 2: -1 < x <= -1/2; 3: x >= 1.
template <int MODE>
__device__ void walk_loop(u32 xb, const Xd& d, i64 n0, i64 n1, u128 Z, int q, u128 W0, u128 E, Cand* out, u32* cnt,
                          u32 cap) {
    const u128 one127 = (u128)1 << 127, M103 = ((u128)1 << 103) - 1;
    const u128 W = W0 + E, W2 = 2 * W;
    const int sh = 23 - d.expo;
    const u64 t = d.t;
    for (i64 n = n0; n < n1; ++n) {
        if ((unsigned)(q + 126) <= 253u) {  // normal binade
            if (((Z + W) & M103) <= W2 && n != 0 && n != 1) emit(xb, n, ((Z + W) & M103) - W, E, out, cnt, cap);
        } else {
            if (MODE == 0 || MODE == 3 ? q > 127 : q < -151) break;
            check_sub(xb, n, Z, q, W0, E, out, cnt, cap);
        }
        if (MODE == 3) {
            Fp w;
            w.m = Z;
            w.E = q - 127;
            w = fmul(w, d.one);
            Z = w.m;
            q = w.E + 127;
            continue;
        }
        // S = floor(Z * t / 2^sh), from 32x32-bit products (t < 2^24, 24 <= sh)
        u64 z1 = (u64)(Z >> 64), z0 = (u64)Z;
        u128 hi = ((u128)((z1 >> 32) * t) << 32) + (u64)((u32)z1) * t;
        u128 lo = ((u128)((z0 >> 32) * t) << 32) + (u64)((u32)z0) * t;
        u128 S = sh <= 64 ? (hi << (64 - sh)) + (lo >> sh) : (hi + (lo >> 64)) >> (sh - 64);
        if (MODE == 0) {
            u128 Zn = Z + S;
            if (Zn < Z) {
                Z = (Zn >> 1) | one127;
                ++q;
            } else
                Z = Zn;
        } else if (MODE == 1) {
            Z -= S;
            if (!(Z >> 127)) {
                Z <<= 1;
                --q;
            }
        } else {
            Z -= S;
            int k = clz128(Z);
            Z <<= k;
            q -= k;
        }
    }
}

// Walk n in [n0, n1) for one x, anchored at n0.
__device__ void walk_block(u32 xb, const Xd& d, i64 n0, i64 n1, int mout, Cand* out, u32* cnt, u32 cap) {
    Fp v;
    if (n0 > 0)
        v = fpow(d.one, (u64)n0);
    else if (n0 < 0)
        v = frecip(fpow(d.one, (u64)(-n0)));
    else {
        v.m = (u128)1 << 127;
        v.E = -127;
    }
    // Error bound, in units of Z: anchor 4|n0|*2^-127 (+2^-126 for the reciprocal), then per step 1 truncated
    // unit (2^-127 relative) before normalization; a step down to (1+x)*Z scales it by 1/(1+x).
    u64 an = (u64)(n0 < 0 ? -n0 : n0);
    u64 per = 3;
    if (d.neg) {
        int sh = 23 - d.expo;  // 1/(1+x) = 2^sh / (2^sh - t) <= 2^24
        double inv = ldexp(1.0, sh) / (ldexp(1.0, sh) - (double)d.t);
        per = (u64)(2.0 * inv) + 2;
    }
    u128 E = (u128)(9 * an + 8) + (u128)per * (u64)(n1 - n0);
    const u128 W0 = (u128)1 << (103 - mout);
    int q = v.E + 127;
    if (d.expo >= 0)
        walk_loop<3>(xb, d, n0, n1, v.m, q, W0, E, out, cnt, cap);
    else if (!d.neg)
        walk_loop<0>(xb, d, n0, n1, v.m, q, W0, E, out, cnt, cap);
    else if (d.expo <= -2)
        walk_loop<1>(xb, d, n0, n1, v.m, q, W0, E, out, cnt, cap);
    else
        walk_loop<2>(xb, d, n0, n1, v.m, q, W0, E, out, cnt, cap);
}

struct Item {
    u32 xbits, pad;
    i64 n0, n1;
};

__global__ void k_list(const Item* items, u32 count, i64 B, int mout, Cand* out, u32* cnt, u32 cap) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    Item it = items[i];
    Xd d = decode(it.xbits);
    for (i64 a = it.n0; a < it.n1; a += B) walk_block(it.xbits, d, a, a + B < it.n1 ? a + B : it.n1, mout, out, cnt, cap);
}

// Thread (i, side, k): x = t0 + i, n > 0 (side 0) or n < 0 (side 1), the k-th block of B values of n.
__global__ void k_binade(u32 sign, int expo, u32 t0, u32 nx, u32 kmax, i64 B, int mout, Cand* out, u32* cnt, u32 cap) {
    u64 tid = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 per_x = 2 * (u64)kmax;
    if (tid >= (u64)nx * per_x) return;
    u32 i = (u32)(tid / per_x), rem = (u32)(tid % per_x), side = rem / kmax, k = rem % kmax;
    u32 t = t0 + i;
    u32 xb = (sign << 31) | ((u32)(expo + 127) << 23) | (t & 0x7fffff);
    Xd d = decode(xb);
    if (d.one.m == ((u128)1 << 127)) return;  // 1+x = 2^k: exact for every n
    float xf;
    memcpy(&xf, &xb, 4);
    double l = fabs(log1p((double)xf));
    bool rbig = (side == 0) != d.neg;  // r > 1 on this side
    double ylim = (rbig ? 128.0 : 151.0) * 0.69314718055994531;
    i64 N = (i64)floor(ylim / l) + 2;
    i64 lo = side == 0 ? 2 : -N, end = side == 0 ? N + 1 : 0;
    i64 a = lo + (i64)k * B;
    if (a >= end) return;
    i64 b = a + B < end ? a + B : end;
    walk_block(xb, d, a, b, mout, out, cnt, cap);
}

static void usage() {
    fprintf(stderr,
            "usage: cnwalk list ITEMS mout B OUT\n"
            "       cnwalk binade SIGN EXPO T0 T1 mout B OUT\n");
    exit(1);
}

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv) {
    if (argc < 2) usage();
    std::string mode = argv[1];
    const u32 cap = 1u << 22;
    Cand* dout;
    u32* dcnt;
    CK(cudaMalloc(&dout, sizeof(Cand) * cap));
    CK(cudaMalloc(&dcnt, sizeof(u32)));
    CK(cudaMemset(dcnt, 0, sizeof(u32)));
    const char* outpath;
    double t_start = now();
    double steps = 0;
    if (mode == "list" && argc == 6) {
        int mout = atoi(argv[3]);
        i64 B = atoll(argv[4]);
        outpath = argv[5];
        std::vector<Item> items;
        FILE* f = fopen(argv[2], "r");
        if (!f) usage();
        char xs[64];
        long long a, b;
        while (fscanf(f, "%63s %lld %lld", xs, &a, &b) == 3) {
            float x = (float)strtod(xs, nullptr);
            Item it;
            memcpy(&it.xbits, &x, 4);
            it.pad = 0;
            it.n0 = a;
            it.n1 = b;
            items.push_back(it);
            steps += (double)(b - a);
        }
        fclose(f);
        Item* ditems;
        CK(cudaMalloc(&ditems, sizeof(Item) * items.size()));
        CK(cudaMemcpy(ditems, items.data(), sizeof(Item) * items.size(), cudaMemcpyHostToDevice));
        u32 n = (u32)items.size();
        k_list<<<(n + 255) / 256, 256>>>(ditems, n, B, mout, dout, dcnt, cap);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        CK(cudaFree(ditems));
    } else if (mode == "binade" && argc == 9) {
        u32 sign = (u32)atoi(argv[2]);
        int expo = atoi(argv[3]);
        u32 t0 = (u32)strtoul(argv[4], nullptr, 0), t1 = (u32)strtoul(argv[5], nullptr, 0);
        int mout = atoi(argv[6]);
        i64 B = atoll(argv[7]);
        outpath = argv[8];
        if (t0 < (1u << 23) || t1 > (1u << 24) || t0 >= t1 || expo < -100 || expo > 127) usage();
        // the largest n range in the chunk: smallest |log1p(x)|
        auto lx = [&](u32 t) { return fabs(log1p((sign ? -1.0 : 1.0) * ldexp((double)t, expo - 23))); };
        double lmin = fmin(lx(t0), lx(t1 - 1));
        i64 N = (i64)floor(151.0 * 0.69314718055994531 / lmin) + 2;
        u32 kmax = (u32)((N + B - 1) / B);
        u32 nx = t1 - t0;
        u64 total = (u64)nx * 2 * kmax;
        for (u32 t = t0; t < t1; ++t) steps += 2.0 * fmin((151.0 * 0.69314718055994531) / lx(t), (double)N);
        k_binade<<<(unsigned)((total + 255) / 256), 256>>>(sign, expo, t0, nx, kmax, B, mout, dout, dcnt, cap);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
    } else
        usage();
    double dt = now() - t_start;
    u32 cnt;
    CK(cudaMemcpy(&cnt, dcnt, sizeof(u32), cudaMemcpyDeviceToHost));
    u32 m = cnt < cap ? cnt : cap;
    std::vector<Cand> c(m);
    if (m) CK(cudaMemcpy(c.data(), dout, sizeof(Cand) * m, cudaMemcpyDeviceToHost));
    const bool brief = getenv("CN_BRIEF") != nullptr;  // production: no distances
    FILE* o = fopen(outpath, "w");
    if (!o) usage();
    for (u32 i = 0; i < m; ++i) {
        float x;
        memcpy(&x, &c[i].xbits, 4);
        if (brief)
            fprintf(o, "%a %lld\n", (double)x, (long long)c[i].n);
        else
            fprintf(o, "%a %lld %016llx%016llx %llu\n", (double)x, (long long)c[i].n, c[i].dhi, c[i].dlo, c[i].e);
    }
    fclose(o);
    fprintf(stderr, "%u candidates%s, %.3g steps, %.3f s, %.3g steps/s\n", cnt, cnt > cap ? " (OVERFLOW)" : "", steps, dt,
            steps / dt);
    return cnt > cap ? 3 : 0;
}
