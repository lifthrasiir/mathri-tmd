// 256-bit unsigned fixed point for the sweep's per-x and per-piece setup (device side).
#pragma once
#include "gpu.h"

struct U256 {
    u64 w[4];  // little endian
};

__device__ inline U256 u256_zero() {
    U256 r;
    r.w[0] = r.w[1] = r.w[2] = r.w[3] = 0;
    return r;
}

__device__ inline U256 u256_add(const U256& a, const U256& b) {
    U256 r;
    u64 c = 0;
    for (int i = 0; i < 4; ++i) {
        u128 s = (u128)a.w[i] + b.w[i] + c;
        r.w[i] = (u64)s;
        c = (u64)(s >> 64);
    }
    return r;
}

__device__ inline U256 u256_sub(const U256& a, const U256& b) {
    U256 r;
    u64 br = 0;
    for (int i = 0; i < 4; ++i) {
        u128 d = (u128)a.w[i] - b.w[i] - br;
        r.w[i] = (u64)d;
        br = (u64)(d >> 64) & 1;
    }
    return r;
}

// Full 512-bit product.
__device__ inline void u256_mul(const U256& a, const U256& b, u64 out[8]) {
    for (int i = 0; i < 8; ++i) out[i] = 0;
    for (int i = 0; i < 4; ++i) {
        u64 c = 0;
        for (int j = 0; j < 4; ++j) {
            u128 p = (u128)a.w[i] * b.w[j] + out[i + j] + c;
            out[i + j] = (u64)p;
            c = (u64)(p >> 64);
        }
        out[i + 4] = c;
    }
}

// Bits [s, s + 256) of an n-limb array (missing limbs are zero).
__device__ inline U256 bits256(const u64* a, int n, int s) {
    U256 r;
    int li = s >> 6, sh = s & 63;
    for (int k = 0; k < 4; ++k) {
        u64 lo = li + k < n ? a[li + k] : 0, hi = li + k + 1 < n ? a[li + k + 1] : 0;
        r.w[k] = sh ? (lo >> sh) | (hi << (64 - sh)) : lo;
    }
    return r;
}

__device__ inline u128 bits128(const u64* a, int n, int s) {
    U256 r = bits256(a, n, s);
    return r.w[0] | ((u128)r.w[1] << 64);
}

// (a * b) >> 254: products of numbers in 2.254 fixed point.
__device__ inline U256 mulfix254(const U256& a, const U256& b) {
    u64 p[8];
    u256_mul(a, b, p);
    return bits256(p, 8, 254);
}

// a * m mod 2^256.
__device__ inline U256 u256_mulsmall(const U256& a, u32 m) {
    U256 r;
    u64 c = 0;
    for (int i = 0; i < 4; ++i) {
        u128 x = (u128)a.w[i] * m + c;
        r.w[i] = (u64)x;
        c = (u64)(x >> 64);
    }
    return r;
}

// floor(a / d), d < 2^32.
__device__ inline U256 u256_divsmall(const U256& a, u32 d) {
    U256 q;
    u64 rem = 0;
    for (int i = 3; i >= 0; --i) {
        u64 cur = (rem << 32) | (a.w[i] >> 32);
        u64 qh = cur / d;
        rem = cur % d;
        cur = (rem << 32) | (a.w[i] & 0xffffffffull);
        u64 ql = cur / d;
        rem = cur % d;
        q.w[i] = (qh << 32) | ql;
    }
    return q;
}

// floor(a * t / 2^sh), for a result below 2^256.
__device__ inline U256 u256_mulsmall_shr(const U256& a, u32 t, int sh) {
    u64 p[5];
    u64 c = 0;
    for (int i = 0; i < 4; ++i) {
        u128 x = (u128)a.w[i] * t + c;
        p[i] = (u64)x;
        c = (u64)(x >> 64);
    }
    p[4] = c;
    return bits256(p, 5, sh);
}

__device__ inline U256 u256_shr(const U256& a, int s) {
    return bits256(a.w, 4, s);
}

// d in [0, 4) to 2.254 fixed point (53 bits).
__device__ inline U256 u256_from_double(double d) {
    U256 r = u256_zero();
    r.w[3] = (u64)ldexp(d, 62);
    return r;
}

__device__ inline double u256_to_double(const U256& a) {  // 2.254 fixed point
    return ldexp((double)a.w[3], -62) + ldexp((double)a.w[2], -126);
}

// A nonnegative double as u128, rounded up (an upper bound), saturating at 2^128 - 1.
__device__ inline u128 d2u128_up(double d) {
    if (d >= 3.4e38) return ~(u128)0;
    if (d < 1.8e19) return (u128)(u64)d + 1;
    int e;
    double m = frexp(d, &e);  // d = m * 2^e with e > 64; m * 2^64 is an integer
    return (u128)(u64)ldexp(m, 64) << (e - 64);
}
