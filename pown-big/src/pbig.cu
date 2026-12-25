// pown search for |n| > 2^53: x^n near a boundary of binary64, for the ~2200 x near 1 where x^n stays in range.
//
// A task (tools/tasks.py) is x and the sign of n: n = sg*m, m in [M0, M1], lam = sg*log2(x), theta = frac(m*lam),
// Z = 2^(53+theta) in [2^53, 2^54). Every boundary (float, midpoint, 2^-1075, the overflow threshold) is an integer
// Z, so a case is m with |Z - round Z| < 2^-mout.
//
//   pbig brute TASKS mout OUT              every m of every task, by theta += lam (only for short ranges)
//   pbig lattice TASKS mout OUT [C0 C1]    every window of every task (chunks C0..C1 of K windows)
//
// lattice: theta in [theta0 - w, theta0 + w], w = 2^-s, theta0 = (2i+1)w. The points of the 2D lattice
// {(m, v = m*lam - e)} are r + a'*b1 + c'*b2 (b1, b2 from the task line, r near the window's center), and
// Z = Z0 + c1*u + c2*u^2 + c3*u^3 + ... with u = v - theta0, c1 = Z0 ln2, c2 = Z0 ln2^2/2. A case satisfies
// |y| <= 1 componentwise with
//   y1 = (m - mmid)/Mh,  y2 = u/w,  y3 = (Z0 + c1*u + c2*w^2/2 - J)/eps,  eps = 2^-mout + c2*w^2/2 + c3*w^3 + slack,
// which is linear in the integers (a', c', J): a 3D lattice, reduced (LLL, warm-started from the previous window)
// and enumerated through its dual. Each point found is checked in fixed point and emitted with its distance.
#include "../../compoundnf-colab/src/gpu.h"
#include <chrono>
#include <thread>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>
#include "consts.h"

typedef __int128 i128;

struct Task {
    u64 lam[4];  // lam mod 1, 256-bit fraction, little endian
    u64 M0, M1, mmid;
    i64 m1, e1, m2, e2;
    i128 v1q, v2q;  // v_i * 2^126
    double v1, v2, Mh;
    u64 nw;   // windows over [0, 1): w = 1/(2 nw), theta0 = (2i+1) w
    u128 thq; // floor(2^128 / (2 nw)): theta0 = (2i+1) thq in Q0.128
    int id, k, side, sg;
    u64 w0, nwin;  // the windows w0 .. w0 + nwin - 1, modulo 2^(s-1)
    u64 cbase;  // first global chunk of the task
    u64 nchunk;
};

struct Cand {
    u32 task, pad;
    u64 m;
    double d;  // Z - round(Z), approximately
};

struct Stats {
    unsigned long long windows, iters, combos, points, lll_fail, enum_over, big_coef, heavy, heavy_combos;
};

#ifndef PROF
#define PROF 0
#endif
#define WINS_PER_CHUNK 4096

// ---------- fixed point ----------

__device__ __host__ inline void mul128(u128 a, u128 b, u128& hi, u128& lo) {
    u64 ah = (u64)(a >> 64), al = (u64)a, bh = (u64)(b >> 64), bl = (u64)b;
    u128 ll = (u128)al * bl, lh = (u128)al * bh, hl = (u128)ah * bl, hh = (u128)ah * bh;
    u128 mid = (ll >> 64) + (u64)lh + (u64)hl;
    lo = (mid << 64) | (u64)ll;
    hi = hh + (lh >> 64) + (hl >> 64) + (mid >> 64);
}

// Q1.127: (a*b) >> 127.
__device__ inline u128 mulq(u128 a, u128 b) {
    u128 hi, lo;
    mul128(a, b, hi, lo);
    return (hi << 1) | (lo >> 127);
}

// frac(m * lam), 256 bits.
__device__ inline void frac_mul(u64 m, const u64* lam, u64* r) {
    u64 c = 0;
    for (int i = 0; i < 4; ++i) {
        u128 p = (u128)m * lam[i] + c;
        r[i] = (u64)p;
        c = (u64)(p >> 64);
    }
}

// Bits [136, 200) of a * b, a unsigned, b signed: frac64 of the product of a value with 74 fraction bits and one
// with 126.
__device__ inline u64 frac_prod(u128 a, i128 b) {
    bool neg = b < 0;
    u128 bb = neg ? (u128)(-b) : (u128)b;
    u128 hi, lo;
    mul128(a, bb, hi, lo);
    if (neg) {  // negate the 256-bit value
        lo = ~lo + 1;
        hi = ~hi + (lo == 0 ? 1 : 0);
    }
    // bits 136..199: lo holds 0..127, hi 128..255
    return (u64)(hi >> 8);
}

__constant__ u128 c_tab[4096];  // 2^(h/4096) in Q1.127
__constant__ u128 c_inv[16];    // 1/i in Q1.127
__constant__ u128 c_ln2;        // ln 2 in Q1.127

// 2^theta in Q1.127 from the top 128 bits of theta (Q0.128).
__device__ inline u128 exp2q(u128 th) {
    u32 h = (u32)(th >> 116);
    u128 r = (th & (((u128)1 << 116) - 1)) >> 1;  // Q1.127, below 2^-12
    u128 x = mulq(r, c_ln2);
    const u128 one = (u128)1 << 127;
    u128 s = one;
    for (int i = 9; i >= 1; --i) s = one + mulq(mulq(x, s), c_inv[i]);
    return mulq(c_tab[h], s);
}

__device__ inline double i128_to_d(i128 x) {
    bool neg = x < 0;
    u128 u = neg ? (u128)(-x) : (u128)x;
    double d = (double)(u64)(u >> 64) * 18446744073709551616.0 + (double)(u64)u;
    return neg ? -d : d;
}

__device__ inline void emit(u32 task, u64 m, double d, Cand* out, u32* cnt, u32 cap) {
    u32 i = atomicAdd(cnt, 1u);
    if (i < cap) {
        out[i].task = task;
        out[i].pad = 0;
        out[i].m = m;
        out[i].d = d;
    }
}

// ---------- brute force ----------

__global__ void k_brute(const Task* tasks, int ntask, u64 B, u64 maxblocks, u64 b0, u64 nb, int mout, Cand* out,
                        u32* cnt, u32 cap) {
    u64 tid = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 t = tid / nb, b = b0 + tid % nb;
    if (b >= maxblocks) return;
    if (t >= (u64)ntask) return;
    const Task& T = tasks[t];
    u64 a = T.M0 + b * B;
    if (a > T.M1 || a < T.M0) return;
    u64 e = T.M1 - a + 1 < B ? T.M1 + 1 : a + B;
    u64 th[4];
    frac_mul(a, T.lam, th);
    const double lim = ldexp(1.0, -mout);
    for (u64 m = a; m != e; ++m) {
        u128 top = ((u128)th[3] << 64) | th[2];
        u128 P = exp2q(top);  // Z * 2^74
        u64 f = (u64)(P >> 10);  // frac(Z) * 2^64
        double d = (double)(i64)f * 0x1p-64;
        if (fabs(d) < lim) emit(T.id, m, d, out, cnt, cap);
        u64 c = 0;
        for (int i = 0; i < 4; ++i) {
            u128 s = (u128)th[i] + T.lam[i] + c;
            th[i] = (u64)s;
            c = (u64)(s >> 64);
        }
    }
}

// ---------- lattice ----------

struct Win {
    double Y0[3];
    double iMh, iw, ieps;
    u64 alpha, beta, F;  // fractions * 2^64 (F with the shift c2*w^2/2)
    double shift, c2, c3;
};

struct V {  // an integer vector (a, c, J) and its image y
    i64 a, c, J;
    double y0, y1, y2;
};

__device__ inline void yvec(const Task& T, const Win& W, V& b) {
    i128 mm = (i128)b.a * T.m1 + (i128)b.c * T.m2;
    b.y0 = i128_to_d(mm) * W.iMh;
    b.y1 = ((double)b.a * T.v1 + (double)b.c * T.v2) * W.iw;
    i128 z = (i128)b.a * (i64)W.alpha + (i128)b.c * (i64)W.beta - ((i128)b.J << 64);
    b.y2 = i128_to_d(z) * 0x1p-64 * W.ieps;
}

__device__ inline double dotv(const V& p, const V& q) { return p.y0 * q.y0 + p.y1 * q.y1 + p.y2 * q.y2; }

__device__ inline void subq(V& p, double q, const V& r) {  // p -= q r (integers; y recomputed by the caller)
    i64 qi = (i64)q;
    p.a -= qi * r.a;
    p.c -= qi * r.c;
    p.J -= qi * r.J;
}

__device__ inline void swapv(V& p, V& q) {
    V t = p;
    p = q;
    q = t;
}

// LLL (delta = 0.99) on b0, b1, b2, written out for dimension 3 so that nothing is indexed at run time.
// Returns the iterations, or -1.
__device__ int lll3(const Task& T, const Win& W, V& b0, V& b1, V& b2) {
    for (int it = 1; it <= 200; ++it) {
        double B0 = dotv(b0, b0), iB0 = 1.0 / B0;
        double mu10 = dotv(b1, b0) * iB0;
        if (fabs(mu10) > 0.5) {
            double q = rint(mu10);
            if (fabs(q) > 4.0e15) return -1;
            subq(b1, q, b0);
            yvec(T, W, b1);
            mu10 = dotv(b1, b0) * iB0;
        }
        double B1 = dotv(b1, b1) - mu10 * mu10 * B0;
        if (B1 < (0.99 - mu10 * mu10) * B0) {
            swapv(b0, b1);
            continue;
        }
        double s0 = b1.y0 - mu10 * b0.y0, s1 = b1.y1 - mu10 * b0.y1, s2 = b1.y2 - mu10 * b0.y2;  // b1*
        double iB1 = 1.0 / B1;
        double mu20 = dotv(b2, b0) * iB0;
        double mu21 = (b2.y0 * s0 + b2.y1 * s1 + b2.y2 * s2) * iB1;
        if (fabs(mu21) > 0.5 || fabs(mu20) > 0.5) {
            double q1 = rint(mu21);
            if (fabs(q1) > 4.0e15) return -1;
            if (q1 != 0.0) {
                subq(b2, q1, b1);
                mu20 -= q1 * mu10;
            }
            double q0 = rint(mu20);
            if (fabs(q0) > 4.0e15) return -1;
            if (q0 != 0.0) subq(b2, q0, b0);
            yvec(T, W, b2);
            mu20 = dotv(b2, b0) * iB0;
            mu21 = (b2.y0 * s0 + b2.y1 * s1 + b2.y2 * s2) * iB1;
            if (fabs(mu21) > 0.51 || fabs(mu20) > 0.51) continue;  // large steps lose precision: again
        }
        double B2 = dotv(b2, b2) - mu20 * mu20 * B0 - mu21 * mu21 * B1;
        if (B2 < (0.99 - mu21 * mu21) * B1) {
            swapv(b1, b2);
            continue;
        }
        return it;
    }
    return -1;
}

// One window, theta0 = (2 wi + 1) 2^-s; P = Z0 * 2^74 (Q1.127 of 2^theta0) from the caller.
__device__ void window(const Task& T, u64 wi, u128 P, int mout, V& b0, V& b1, V& b2, bool warm, Stats& st, Cand* out,
                       u32* cnt, u32 cap) {
    Win W;
    // thq rounds 1/(2 nw) down by less than 2^-128, so the windows' edges move by less than 2^-88: widen w
    const double w = 0.5 / (double)T.nw * (1 + 0x1p-30);
    u128 th0 = (u128)(2 * wi + 1) * T.thq;
    double th0d = (double)(2 * wi + 1) * (0.5 / (double)T.nw);
    u128 C1 = mulq(P, c_ln2);  // c1 * 2^74
    double Z0 = (double)(u64)(P >> 64) * 0x1p-10;
    const double ln2 = 0.69314718055994530942;
    W.c2 = Z0 * ln2 * ln2 * 0.5;
    W.c3 = Z0 * ln2 * ln2 * ln2 / 6.0;
    W.shift = W.c2 * w * w * 0.5;
    double eps = ldexp(1.0, -mout) + W.shift + W.c3 * w * w * w + 0x1p-50;
    W.ieps = 1.0 / eps;
    W.iw = 1.0 / w;
    W.iMh = 1.0 / T.Mh;
    // the lattice point nearest the center (mmid, theta0)
    double D = (double)(i64)(-(i128)T.m1 * T.e2 + (i128)T.m2 * T.e1);  // det = +-1
    double mm = (double)T.mmid;
    double ac = (T.v2 * mm - (double)T.m2 * th0d) / D, cc = ((double)T.m1 * th0d - T.v1 * mm) / D;
    i64 ar = llrint(ac), cr = llrint(cc);
    i128 mr = (i128)ar * T.m1 + (i128)cr * T.m2;
    u64 th[4];
    frac_mul((u64)mr, T.lam, th);
    u128 top = ((u128)th[3] << 64) | th[2];
    i128 ur = (i128)(top - th0) >> 2;  // u_r * 2^126 (centered)
    u64 fZ = (u64)(P >> 10);
    u64 fcu = frac_prod(C1, ur);
    W.F = fZ + fcu + (u64)(W.shift * 0x1p64);
    W.alpha = frac_prod(C1, T.v1q);
    W.beta = frac_prod(C1, T.v2q);
    W.Y0[0] = i128_to_d(mr - (i128)T.mmid) * W.iMh;
    W.Y0[1] = i128_to_d(ur) * 0x1p-126 * W.iw;
    W.Y0[2] = (double)(i64)W.F * 0x1p-64 * W.ieps;
#if PROF == 2
    if (W.F == 12345) st.points++;
    return;
#endif
    if (!warm) {
        b0.a = 1, b0.c = 0, b0.J = 0;
        b1.a = 0, b1.c = 1, b1.J = 0;
        b2.a = 0, b2.c = 0, b2.J = 1;
    }
    yvec(T, W, b0);
    yvec(T, W, b1);
    yvec(T, W, b2);
    int it = lll3(T, W, b0, b1, b2);
    if (it < 0) {  // restart cold once
        b0.a = 1, b0.c = 0, b0.J = 0;
        b1.a = 0, b1.c = 1, b1.J = 0;
        b2.a = 0, b2.c = 0, b2.J = 1;
        yvec(T, W, b0);
        yvec(T, W, b1);
        yvec(T, W, b2);
        it = lll3(T, W, b0, b1, b2);
        if (it < 0) {
            st.lll_fail++;
            return;
        }
    }
    st.iters += it;
#if PROF == 1
    return;
#endif
    // dual: k_i = row i of M^-1 applied to (y - Y0), M = [b0 b1 b2] as columns
    double M00 = b0.y0, M01 = b1.y0, M02 = b2.y0, M10 = b0.y1, M11 = b1.y1, M12 = b2.y1, M20 = b0.y2, M21 = b1.y2,
           M22 = b2.y2;
    double c00 = M11 * M22 - M12 * M21, c01 = M12 * M20 - M10 * M22, c02 = M10 * M21 - M11 * M20;
    double idet = 1.0 / (M00 * c00 + M01 * c01 + M02 * c02);
    double r0[3] = {c00 * idet, (M02 * M21 - M01 * M22) * idet, (M01 * M12 - M02 * M11) * idet};
    double r1[3] = {c01 * idet, (M00 * M22 - M02 * M20) * idet, (M02 * M10 - M00 * M12) * idet};
    double r2[3] = {c02 * idet, (M01 * M20 - M00 * M21) * idet, (M00 * M11 - M01 * M10) * idet};
    auto rng = [&](const double* r, i64& lo, i64& hi) {
        double c = -(r[0] * W.Y0[0] + r[1] * W.Y0[1] + r[2] * W.Y0[2]);
        double h = (fabs(r[0]) + fabs(r[1]) + fabs(r[2])) * (1 + 1e-3) + 1e-6;
        lo = (i64)ceil(c - h);
        hi = (i64)floor(c + h);
    };
    i64 lo0, hi0, lo1, hi1, lo2, hi2;
    rng(r0, lo0, hi0);
    rng(r1, lo1, hi1);
    rng(r2, lo2, hi2);
    if (hi0 < lo0 || hi1 < lo1 || hi2 < lo2) return;
    // the widest range innermost, where its bounds are exact for each (k0, k1)
    if (hi0 - lo0 > hi2 - lo2) {
        swapv(b0, b2);
        i64 t = lo0; lo0 = lo2; lo2 = t;
        t = hi0; hi0 = hi2; hi2 = t;
    }
    if (hi1 - lo1 > hi2 - lo2) {
        swapv(b1, b2);
        i64 t = lo1; lo1 = lo2; lo2 = t;
        t = hi1; hi1 = hi2; hi2 = t;
    }
    double combos = (double)(hi0 - lo0 + 1) * (double)(hi1 - lo1 + 1) * (double)(hi2 - lo2 + 1);
    if (combos > 16777216.0) {
        st.enum_over++;
        return;
    }
    st.combos += (unsigned long long)combos;
    if (combos > 256) {
        st.heavy++;
        st.heavy_combos += (unsigned long long)combos;
    }
    const double lim = ldexp(1.0, -mout);
    // Enumerate from the corner (lo0, lo1, lo2), whose image is computed in double; the steps are then small
    // multiples of the b_i, which float carries well enough when the whole box is small (mag < 64), with the
    // bound widened to 1.002. Otherwise (resonance windows) all in double.
    double Cy0 = W.Y0[0] + lo0 * b0.y0 + lo1 * b1.y0 + lo2 * b2.y0;
    double Cy1 = W.Y0[1] + lo0 * b0.y1 + lo1 * b1.y1 + lo2 * b2.y1;
    double Cy2 = W.Y0[2] + lo0 * b0.y2 + lo1 * b1.y2 + lo2 * b2.y2;
    i64 n0 = hi0 - lo0, n1 = hi1 - lo1, n2 = hi2 - lo2;
    auto nrm = [](double x, double y, double z) { return fmax(fabs(x), fmax(fabs(y), fabs(z))); };
    double mag = fmax(fabs(Cy0), fmax(fabs(Cy1), fabs(Cy2))) + n0 * nrm(b0.y0, b0.y1, b0.y2) +
                 n1 * nrm(b1.y0, b1.y1, b1.y2) + n2 * nrm(b2.y0, b2.y1, b2.y2);
    const double urd = i128_to_d(ur) * 0x1p-126;
    const float urf = (float)urd, v1f = (float)T.v1, v2f = (float)T.v2, shiftf = (float)W.shift, c2f = (float)W.c2;
    // the float terms are below 2*eps in size, so their error is below 2^-20 eps; 2^-38 covers err for
    // |a| + |c| < 2^25
    const float limf = (float)(lim + eps * 0x1p-16 + 0x1p-38);
    auto point = [&](i64 k0, i64 k1, i64 k2) {
        i64 a = k0 * b0.a + k1 * b1.a + k2 * b2.a;
        i64 c = k0 * b0.c + k1 * b1.c + k2 * b2.c;
        if (a > (1ll << 25) || a < -(1ll << 25) || c > (1ll << 25) || c < -(1ll << 25)) {
            st.big_coef++;
            return;
        }
        st.points++;
        u64 Df = W.F + (u64)a * W.alpha + (u64)c * W.beta;
        // float pre-filter, with the margin of limf
        float uf = urf + ((float)a * v1f + (float)c * v2f);
        float df = (float)(i64)Df * 0x1p-64f - shiftf + c2f * uf * uf;
        if (fabsf(df) > limf) return;
        i128 m = mr + (i128)a * T.m1 + (i128)c * T.m2;
        if (m < (i128)T.M0 || m > (i128)T.M1) return;
        double u = urd + ((double)a * T.v1 + (double)c * T.v2);
        double d = (double)(i64)Df * 0x1p-64 - W.shift + W.c2 * u * u + W.c3 * u * u * u;
        double err = (double)((a < 0 ? -a : a) + (c < 0 ? -c : c) + 8) * 0x1p-63 + 0x1p-58;
        if (fabs(d) < lim + err) emit(T.id, (u64)m, d, out, cnt, cap);
    };
    if (mag < 64) {
        const float Bx = 1.002f;
        float c0 = (float)Cy0, c1 = (float)Cy1, c2 = (float)Cy2;
        float p0 = (float)b0.y0, p1 = (float)b0.y1, p2 = (float)b0.y2;
        float q0 = (float)b1.y0, q1 = (float)b1.y1, q2 = (float)b1.y2;
        float r0 = (float)b2.y0, r1 = (float)b2.y1, r2 = (float)b2.y2;
        float ir0 = 1.0f / r0, ir1 = 1.0f / r1, ir2 = 1.0f / r2;
        auto clip = [&](float base, float bd, float ib, float& lo, float& hi) {
            if (bd != 0.0f) {
                float p = (-Bx - base) * ib, q = (Bx - base) * ib;
                lo = fmaxf(lo, fminf(p, q));
                hi = fminf(hi, fmaxf(p, q));
            } else if (fabsf(base) > Bx)
                hi = lo - 1;
        };
        for (i64 j0 = 0; j0 <= n0; ++j0)
            for (i64 j1 = 0; j1 <= n1; ++j1) {
                float x0 = c0 + j0 * p0 + j1 * q0, x1 = c1 + j0 * p1 + j1 * q1, x2 = c2 + j0 * p2 + j1 * q2;
                float flo = 0.0f, fhi = (float)n2;
                clip(x0, r0, ir0, flo, fhi);
                clip(x1, r1, ir1, flo, fhi);
                clip(x2, r2, ir2, flo, fhi);
                i64 l2 = (i64)ceilf(flo - 1e-3f), h2 = (i64)floorf(fhi + 1e-3f);
                for (i64 j2 = l2 < 0 ? 0 : l2; j2 <= h2 && j2 <= n2; ++j2) {
                    float y0 = x0 + j2 * r0, y1 = x1 + j2 * r1, y2 = x2 + j2 * r2;
                    if (fabsf(y0) > Bx || fabsf(y1) > Bx || fabsf(y2) > Bx) continue;
                    point(lo0 + j0, lo1 + j1, lo2 + j2);
                }
            }
    } else {
        const double Bx = 1.001;
        double ir0 = 1.0 / b2.y0, ir1 = 1.0 / b2.y1, ir2 = 1.0 / b2.y2;
        auto clip = [&](double base, double bd, double ib, double& lo, double& hi) {
            if (bd != 0.0) {
                double p = (-Bx - base) * ib, q = (Bx - base) * ib;
                lo = fmax(lo, fmin(p, q));
                hi = fmin(hi, fmax(p, q));
            } else if (fabs(base) > Bx)
                hi = lo - 1;
        };
        for (i64 k0 = lo0; k0 <= hi0; ++k0)
            for (i64 k1 = lo1; k1 <= hi1; ++k1) {
                double x0 = W.Y0[0] + k0 * b0.y0 + k1 * b1.y0;
                double x1 = W.Y0[1] + k0 * b0.y1 + k1 * b1.y1;
                double x2 = W.Y0[2] + k0 * b0.y2 + k1 * b1.y2;
                double flo = (double)lo2, fhi = (double)hi2;
                clip(x0, b2.y0, ir0, flo, fhi);
                clip(x1, b2.y1, ir1, flo, fhi);
                clip(x2, b2.y2, ir2, flo, fhi);
                i64 l2 = (i64)ceil(flo - 1e-9), h2 = (i64)floor(fhi + 1e-9);
                for (i64 k2 = l2; k2 <= h2; ++k2) {
                    double y0 = x0 + k2 * b2.y0, y1 = x1 + k2 * b2.y1, y2 = x2 + k2 * b2.y2;
                    if (fabs(y0) > Bx || fabs(y1) > Bx || fabs(y2) > Bx) continue;
                    point(k0, k1, k2);
                }
            }
    }
}

__device__ int find_task(const Task* tasks, int ntask, u64 g) {
    int lo = 0, hi = ntask - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) / 2;
        if (tasks[mid].cbase <= g)
            lo = mid;
        else
            hi = mid - 1;
    }
    return lo;
}

__global__ void k_lattice(const Task* tasks, int ntask, u64 g0, u64 g1, u64 s0, u64 s1, int mout, Cand* out, u32* cnt,
                          u32 cap, Stats* gst) {
    u64 g = g0 + (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= g1) return;
    int t = find_task(tasks, ntask, g);
    const Task& T = tasks[t];
    u64 c = g - T.cbase;

    // the windows s0 .. s1 - 1 of the chunk (a slice: launches stay short), cold at s0
    u64 w0 = c * WINS_PER_CHUNK + s0, w1 = c * WINS_PER_CHUNK + s1;
    if (w1 > T.nwin) w1 = T.nwin;
    if (w0 >= w1) return;
    Stats st = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    V b0, b1, b2;
    // Z0 by the recurrence P <- P * 2^(2w), exact at the start of the chunk and after each wrap of theta0.
    u128 rho = exp2q(2 * T.thq);
    u64 prev = 0;
    u128 P = 0;
    for (u64 wi = w0; wi < w1; ++wi) {
        u64 wj = (T.w0 + wi) % T.nw;
        if (wi == w0 || wj != prev + 1)
            P = exp2q((u128)(2 * wj + 1) * T.thq);
        else
            P = mulq(P, rho);
        prev = wj;
        window(T, wj, P, mout, b0, b1, b2, wi != w0, st, out, cnt, cap);
        st.windows++;
    }
    atomicAdd(&gst->windows, st.windows);
    atomicAdd(&gst->iters, st.iters);
    atomicAdd(&gst->combos, st.combos);
    atomicAdd(&gst->points, st.points);
    if (st.lll_fail) atomicAdd(&gst->lll_fail, st.lll_fail);
    if (st.enum_over) atomicAdd(&gst->enum_over, st.enum_over);
    if (st.big_coef) atomicAdd(&gst->big_coef, st.big_coef);
    if (st.heavy) atomicAdd(&gst->heavy, st.heavy);
    if (st.heavy_combos) atomicAdd(&gst->heavy_combos, st.heavy_combos);
}

// ---------- host ----------

static void usage() {
    fprintf(stderr,
            "usage: pbig brute TASKS mout OUT\n"
            "       pbig lattice TASKS mout OUT [C0 C1]\n");
    exit(1);
}

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// PBIG_DUTY in (0, 1]: the GPU's share of the time; after a launch of t seconds, sleep t*(1/duty - 1).
static void throttle(double t) {
    static double duty = -1;
    if (duty < 0) {
        const char* d = getenv("PBIG_DUTY");
        duty = d ? atof(d) : 1.0;
        if (!(duty > 0 && duty <= 1)) duty = 1.0;
    }
    if (duty < 1) std::this_thread::sleep_for(std::chrono::duration<double>(t * (1 / duty - 1)));
}

static u64 hx(const char* s) { return strtoull(s, nullptr, 16); }

static std::vector<Task> read_tasks(const char* path) {
    FILE* f = fopen(path, "r");
    if (!f) usage();
    std::vector<Task> v;
    char buf[2048];
    while (fgets(buf, sizeof buf, f)) {
        char* tok[32];
        int n = 0;
        for (char* p = strtok(buf, " \n"); p && n < 32; p = strtok(nullptr, " \n")) tok[n++] = p;
        if (n != 25) continue;
        Task T;
        memset(&T, 0, sizeof T);
        T.id = atoi(tok[0]);
        T.k = atoi(tok[1]);
        T.side = atoi(tok[2]);
        T.sg = atoi(tok[3]);
        T.nw = strtoull(tok[4], nullptr, 10);
        T.M0 = strtoull(tok[5], nullptr, 10);
        T.M1 = strtoull(tok[6], nullptr, 10);
        T.m1 = strtoll(tok[7], nullptr, 10);
        T.e1 = strtoll(tok[8], nullptr, 10);
        T.m2 = strtoll(tok[9], nullptr, 10);
        T.e2 = strtoll(tok[10], nullptr, 10);
        for (int i = 0; i < 4; ++i) T.lam[i] = hx(tok[11 + i]);
        T.v1q = (i128)(((u128)hx(tok[15]) << 64) | hx(tok[16]));
        T.v2q = (i128)(((u128)hx(tok[17]) << 64) | hx(tok[18]));
        T.v1 = strtod(tok[19], nullptr);
        T.v2 = strtod(tok[20], nullptr);
        T.w0 = strtoull(tok[21], nullptr, 10);
        T.nwin = strtoull(tok[22], nullptr, 10);
        T.thq = ((u128)hx(tok[23]) << 64) | hx(tok[24]);
        T.mmid = T.M0 + (T.M1 - T.M0) / 2;
        T.Mh = (double)(T.M1 - T.M0) / 2 + 0.5;
        v.push_back(T);
    }
    fclose(f);
    return v;
}

static void init_consts() {
    CK(cudaMemcpyToSymbol(c_tab, h_tab, sizeof h_tab));
    CK(cudaMemcpyToSymbol(c_inv, h_inv, sizeof h_inv));
    CK(cudaMemcpyToSymbol(c_ln2, &h_ln2, sizeof h_ln2));
}

int main(int argc, char** argv) {
    if (argc < 5) usage();
    std::string mode = argv[1];
    std::vector<Task> tasks = read_tasks(argv[2]);
    int mout = atoi(argv[3]);
    const char* outpath = argv[4];
    init_consts();
    const u32 cap = 1u << 24;
    Cand* dout;
    u32* dcnt;
    CK(cudaMalloc(&dout, sizeof(Cand) * cap));
    CK(cudaMalloc(&dcnt, sizeof(u32)));
    CK(cudaMemset(dcnt, 0, sizeof(u32)));
    u64 cb = 0;
    for (auto& T : tasks) {
        T.cbase = cb;
        T.nchunk = (T.nwin + WINS_PER_CHUNK - 1) / WINS_PER_CHUNK;
        cb += T.nchunk;
    }
    Task* dt;
    CK(cudaMalloc(&dt, sizeof(Task) * tasks.size()));
    CK(cudaMemcpy(dt, tasks.data(), sizeof(Task) * tasks.size(), cudaMemcpyHostToDevice));
    double t0 = now();
    Stats hs = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    if (mode == "brute" && argc == 5) {
        u64 maxlen = 0;
        for (auto& T : tasks) maxlen = std::max(maxlen, T.M1 - T.M0 + 1);
        const u64 B = 1 << 14;
        u64 maxblocks = (maxlen + B - 1) / B;
        // launches of about 2^29 values of m, about 0.1 s each
        u64 nb = std::max<u64>(1, ((u64)1 << 29) / B / tasks.size());
        for (u64 b0 = 0; b0 < maxblocks; b0 += nb) {
            u64 total = nb * tasks.size();
            double tl = now();
            k_brute<<<(unsigned)((total + 255) / 256), 256>>>(dt, (int)tasks.size(), B, maxblocks, b0, nb, mout, dout,
                                                              dcnt, cap);
            CK(cudaGetLastError());
            CK(cudaDeviceSynchronize());
            throttle(now() - tl);
        }
        double steps = 0;
        for (auto& T : tasks) steps += (double)(T.M1 - T.M0 + 1);
        fprintf(stderr, "brute: %.3g m, %.3f s, %.3g m/s\n", steps, now() - t0, steps / (now() - t0));
    } else if (mode == "lattice" && (argc == 5 || argc == 7)) {
        u64 c0 = 0, c1 = cb;
        if (argc == 7) {
            c0 = strtoull(argv[5], nullptr, 10);
            c1 = std::min(cb, (u64)strtoull(argv[6], nullptr, 10));
        }
        Stats* dst;
        CK(cudaMalloc(&dst, sizeof(Stats)));
        CK(cudaMemset(dst, 0, sizeof(Stats)));
        const u64 per = 1 << 16;
        const char* sl = getenv("PBIG_SLICE");  // windows per thread and launch: about 0.1 s at 256
        const u64 slice = sl ? strtoull(sl, nullptr, 10) : 256;
        for (u64 g = c0; g < c1; g += per) {
            u64 e = std::min(c1, g + per);
            for (u64 s0 = 0; s0 < WINS_PER_CHUNK; s0 += slice) {
                double tl = now();
                k_lattice<<<(unsigned)((e - g + 127) / 128), 128>>>(dt, (int)tasks.size(), g, e, s0,
                                                                    std::min<u64>(WINS_PER_CHUNK, s0 + slice), mout,
                                                                    dout, dcnt, cap, dst);
                CK(cudaGetLastError());
                CK(cudaDeviceSynchronize());
                throttle(now() - tl);
            }
            CK(cudaMemcpy(&hs, dst, sizeof(Stats), cudaMemcpyDeviceToHost));
            double dtm = now() - t0;
            fprintf(stderr, "chunks %llu/%llu: %.3g windows, %.3f s, %.3g windows/s\n", (unsigned long long)(e - c0),
                    (unsigned long long)(c1 - c0), (double)hs.windows, dtm, hs.windows / dtm);
        }
        fprintf(stderr,
                "lattice: windows %llu, lll iters/window %.2f, combos/window %.2f, points/window %.2f, lll_fail %llu, "
                "enum_over %llu, big_coef %llu, heavy %llu (%.3g of the combos)\n",
                hs.windows, (double)hs.iters / hs.windows, (double)hs.combos / hs.windows,
                (double)hs.points / hs.windows, hs.lll_fail, hs.enum_over, hs.big_coef, hs.heavy,
                (double)hs.heavy_combos / hs.combos);
    } else
        usage();
    u32 cnt;
    CK(cudaMemcpy(&cnt, dcnt, sizeof(u32), cudaMemcpyDeviceToHost));
    u32 m = cnt < cap ? cnt : cap;
    std::vector<Cand> c(m);
    if (m) CK(cudaMemcpy(c.data(), dout, sizeof(Cand) * m, cudaMemcpyDeviceToHost));
    FILE* o = fopen(outpath, "w");
    if (!o) usage();
    for (u32 i = 0; i < m; ++i) fprintf(o, "%u %llu %a\n", c[i].task, (unsigned long long)c[i].m, c[i].d);
    fclose(o);
    fprintf(stderr, "%u candidates%s\n", cnt, cnt > cap ? " (OVERFLOW)" : "");
    return (cnt > cap || hs.lll_fail || hs.enum_over || hs.big_coef) ? 3 : 0;
}
