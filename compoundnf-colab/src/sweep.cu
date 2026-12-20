// compoundnf search, sweep kernel: for each binary32 x with small |log1p(x)|, run over the boundaries J*2^(q-24)
// (J in [2^24, 2^25), all reachable binades q at once) and find those with an integer n near
//     n*(J, q) = g(J) + q*kappa,   g(J) = ln(J / 2^24) / l,   kappa = ln2 / l,   l = log1p(x).
//
// Everything is mod 1 in 128-bit fixed point (units of 2^-128). Per x (one workgroup): 1/l in 96.160 fixed point
// from the series of log1p and a Newton reciprocal, and the sorted table of q*kappa mod 1 with a bucket index.
// Per piece of P = 256 boundaries (one thread at a time): the forward differences of the degree-5 Taylor
// polynomial of g at J0, from the table of ln(J0 / 2^24) (tools/ltab.py). Per boundary: the table lookup of -g(J)
// and five 128-bit additions.
// A boundary is a candidate when some n is within w = 2^-mout / ((J >> s) * |l|) of n*, s the subnormal shift of q;
// stage 2 (tools/cnsweep.py) computes n and checks it exactly.
//
//   cnsweep list ITEMS mout LTAB OUT               ITEMS: lines "xhex Ja Jb qa qb"; one workgroup per line
//   cnsweep binade SIGN EXPO T0 T1 mout LTAB OUT   x = (-1)^SIGN * t * 2^(EXPO-23), t in [T0, T1), EXPO <= -17
#include "fixed.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

#define P 256
#define D 5
#define QMAX 288
#define NB 256  // buckets: the top 8 bits

struct Item {
    u32 xbits, Ja, Jb;
    int qa, qb;
};

struct Cand {
    u32 xbits, J;
    int q, pad;
    u64 dhi, dlo;  // g(J) + q*kappa mod 1, two's complement, units of 2^-128
    double e;      // error bound in the same units
};

__constant__ u64 LN2_256[4];  // ln 2 * 2^256

__device__ inline void emit(u32 xb, u32 J, int q, u128 dd, double e, Cand* out, u32* cnt, u32 cap) {
    u32 i = atomicAdd(cnt, 1u);
    if (i < cap) {
        out[i].xbits = xb;
        out[i].J = J;
        out[i].q = q;
        out[i].pad = 0;
        out[i].dhi = (u64)(dd >> 64);
        out[i].dlo = (u64)dd;
        out[i].e = e;
    }
}

// |1/l| in 96.160 fixed point, and |l| as a double. x = +-t * 2^(e-23), -100 <= e <= -17.
__device__ void inv_log1p(bool neg, int e, u32 t, U256& inv, double& lab) {
    U256 one = u256_zero();
    one.w[3] = 1ull << 62;  // 1 in 2.254 fixed point
    // u = log1p(x)/x = sum_k (-x)^k / (k+1), Horner; |x|^K < 2^-258
    int K = (258 + (-e) - 1) / (-e);
    U256 acc = u256_divsmall(one, K + 1);
    for (int k = K - 1; k >= 0; --k) {
        U256 xu = u256_mulsmall_shr(acc, t, 23 - e);
        U256 ck = u256_divsmall(one, k + 1);
        acc = neg ? u256_add(ck, xu) : u256_sub(ck, xu);
    }
    // l = t*u * 2^(e-23) = w * 2^(e+1) with w = t*u / 2^24 in [1/2, 1.01)
    U256 w = u256_mulsmall_shr(acc, t, 24);
    double wd = u256_to_double(w);
    lab = ldexp(wd, e + 1);
    U256 v = u256_from_double(1.0 / wd), two = u256_zero();
    two.w[3] = 1ull << 63;
    for (int i = 0; i < 3; ++i) v = mulfix254(v, u256_sub(two, mulfix254(w, v)));
    // 1/l = v * 2^(-e-1): from 2.254 to 96.160 fixed point is a right shift by 94 - (-e-1) = e + 95
    inv = u256_shr(v, e + 95);
}

__global__ void k_sweep(const Item* items, u32 nitems, int mout, const u64* ltab, Cand* out, u32* cnt, u32 cap) {
    __shared__ u128 sv[QMAX];
    __shared__ short sq[QMAX];
    __shared__ u128 tv[QMAX];
    __shared__ short tq[QMAX];
    __shared__ unsigned short bstart[NB + 1];
    __shared__ U256 s_inv;
    __shared__ double s_lab;
    __shared__ u128 s_kf;
    __shared__ int s_neg;
    __shared__ U256 s_rinv[D + 1];  // 2^256 / j
    if (blockIdx.x >= nitems) return;
    Item it = items[blockIdx.x];
    const int tid = threadIdx.x, nt = blockDim.x;
    if (tid == 0) {
        bool neg = it.xbits >> 31;
        int e = (int)((it.xbits >> 23) & 255) - 127;
        u32 t = (it.xbits & 0x7fffff) | 0x800000;
        U256 inv;
        double lab;
        inv_log1p(neg, e, t, inv, lab);
        s_inv = inv;
        s_lab = lab;
        s_neg = neg;
        U256 ln2;
        for (int i = 0; i < 4; ++i) ln2.w[i] = LN2_256[i];
        u64 p[8];
        u256_mul(ln2, inv, p);
        u128 kf = bits128(p, 8, 288);  // ln2 * |1/l| mod 1
        s_kf = neg ? (u128)0 - kf : kf;
    }
    U256 ones;
    for (int i = 0; i < 4; ++i) ones.w[i] = ~0ull;
    if (tid >= 1 && tid <= D) s_rinv[tid] = u256_divsmall(ones, (u32)tid);
    __syncthreads();
    const int nq = it.qb - it.qa + 1;
    for (int i = tid; i < nq; i += nt) {
        tv[i] = (u128)(i64)(it.qa + i) * s_kf;
        tq[i] = (short)(it.qa + i);
    }
    __syncthreads();
    for (int i = tid; i < nq; i += nt) {  // rank sort
        int r = 0;
        for (int j = 0; j < nq; ++j) r += tv[j] < tv[i] || (tv[j] == tv[i] && j < i);
        sv[r] = tv[i];
        sq[r] = tq[i];
    }
    __syncthreads();
    for (int b = tid; b <= NB; b += nt) {
        u128 key = (u128)b << 120;
        int lo = 0, hi = nq;
        if (b < NB)
            while (lo < hi) {
                int m = (lo + hi) / 2;
                if (sv[m] < key)
                    lo = m + 1;
                else
                    hi = m;
            }
        else
            lo = nq;
        bstart[b] = (unsigned short)lo;
    }
    __syncthreads();

    const U256 inv = s_inv;
    const double lab = s_lab;
    const bool neg = s_neg;
    const u128 J_LO = (u128)1 << 24;
    // k! * S(j, k), j = 1..5 (rows), k = 1..5 (columns)
    const u64 KS[5][5] = {{1, 0, 0, 0, 0}, {1, 2, 0, 0, 0}, {1, 6, 6, 0, 0}, {1, 14, 36, 24, 0}, {1, 30, 150, 240, 120}};
    double ecoef = 0, cb = 1;  // sum_k C(P, k) / 2
    for (int kk = 0; kk <= D; ++kk) {
        ecoef += cb / 2;
        cb = cb * (P - kk) / (kk + 1);
    }
    // the remainder bound P^6 / (6 J0^6 |l|) and the window 2^-mout / (J0 |l|) (units of 2^-128) are RBASE / J0^6
    // and WBASE / J0
    const double RBASE = ldexp(pow((double)P, 6) / (6.0 * lab), 128) * (1 + ldexp(1.0, -39));
    const double WBASE = ldexp(1.0, 128 - mout) / lab * (1 + ldexp(1.0, 1 - mout) + ldexp(1.0, -20)) * (1 + ldexp(1.0, -39));
    const u32 k0 = (it.Ja - (1u << 24)) / P, k1 = (it.Jb - (1u << 24) + P - 1) / P;
    for (u32 k = k0 + tid; k < k1; k += nt) {
        const u32 J0 = (1u << 24) + k * P;
        // Forward differences of the Taylor polynomial of g at J0, sum_j c_j i^j with
        // c_0 = L(J0)/l, c_j = (-1)^(j-1) / (j J0^j l), computed with 160 fractional bits (mod 2^96 above),
        // then rounded once to 128 fractional bits: each difference is within 1/2 unit (2^-128).
        u128 df[D + 1];
        {
            U256 L;
            for (int i = 0; i < 4; ++i) L.w[i] = ltab[4 * (size_t)k + i];
            u64 p[8];
            u256_mul(L, inv, p);
            U256 c[D + 1];
            c[0] = bits256(p, 8, 256);
            U256 rJ = u256_divsmall(ones, J0);  // 2^256 / J0, relative error 2^-231
            U256 dj = inv;
            for (int j = 1; j <= D; ++j) {
                u256_mul(dj, rJ, p);
                dj = bits256(p, 8, 256);
                u256_mul(dj, s_rinv[j], p);
                c[j] = bits256(p, 8, 256);
                if (!(j & 1)) c[j] = u256_sub(u256_zero(), c[j]);
            }
            if (neg)
                for (int j = 0; j <= D; ++j) c[j] = u256_sub(u256_zero(), c[j]);
            U256 half = u256_zero();
            half.w[0] = 1ull << 31;
            for (int kk = 0; kk <= D; ++kk) {
                U256 sum = kk ? u256_zero() : c[0];
                if (kk)
                    for (int j = kk; j <= D; ++j) sum = u256_add(sum, u256_mulsmall(c[j], (u32)KS[j - 1][kk - 1]));
                sum = u256_add(sum, half);
                df[kk] = bits128(sum.w, 4, 32);
            }
        }
        // Error bound (units of 2^-128):
        //  - the Taylor remainder i^6/6! * max|g^(6)| = i^6 / (6 J0^6 |l|) for i < P;
        //  - the rounded differences: sum_k C(P, k) / 2 after P steps;
        //  - the table q*kappa: |q| <= 150 units, and the truncations above, far below 1 unit.
        // Few FP64 operations here: some GPUs run them at 1/64 rate. 1/J0 to 2^-47 from a float reciprocal and one
        // Newton step; RBASE and WBASE carry a 2^-40 margin for it.
        const double jd = (double)J0, r0 = (double)(1.0f / (float)J0), r = r0 * (2.0 - jd * r0), r2 = r * r;
        const double E = RBASE * (r2 * r2 * r2) + ecoef + 256.0;
        const double W0 = WBASE * r;
        const u128 Wn = d2u128_up(W0 + E);  // the window plus the error, for normal binades
        const u128 WIDE = (u128)1 << 126;
        u32 ja = J0 > it.Ja ? J0 : it.Ja, jb = J0 + P < it.Jb ? J0 + P : it.Jb;
        for (u32 J = J0; J < jb; ++J) {
            if (J >= ja) {
                const u128 G = df[0];
                int tz = __ffs((int)J) - 1;
                if (tz > 24) tz = 24;
                // the widest window of J's binades: subnormal q = -126 - s needs s <= tz and 2^s times the window
                bool wide = Wn >= (WIDE >> tz);
                u128 W = Wn << tz;
                const u128 tg = (u128)0 - G;
                u128 lo = tg - W, hi = tg + W;
                // scan [lo, hi] (circular) in the sorted table
                for (int pass = 0; pass < 2; ++pass) {
                    u128 a, b;
                    if (wide) {
                        if (pass) break;
                        a = 0;
                        b = ~(u128)0;
                    } else if (lo <= hi) {
                        if (pass) break;
                        a = lo;
                        b = hi;
                    } else {
                        a = pass ? 0 : lo;
                        b = pass ? hi : ~(u128)0;
                    }
                    int i = bstart[(int)(a >> 120)];
                    while (i < nq && sv[i] < a) ++i;
                    for (; i < nq && sv[i] <= b; ++i) {
                        int q = sq[i];
                        int sh = q < -126 ? -126 - q : 0;
                        if (sh > tz || (J == J_LO && q == 0)) continue;
                        u128 dd = G + sv[i];
                        u128 dist = dd >> 127 ? (u128)0 - dd : dd;
                        if (Wn >= (WIDE >> sh) || dist <= (Wn << sh)) emit(it.xbits, J, q, dd, E, out, cnt, cap);
                    }
                }
            }
        for (int kk = 0; kk < D; ++kk) df[kk] += df[kk + 1];
        }
    }
}

static void usage() {
    fprintf(stderr,
            "usage: cnsweep list ITEMS mout LTAB OUT\n"
            "       cnsweep binade SIGN EXPO T0 T1 mout LTAB OUT\n");
    exit(1);
}

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// The items of one x: the boundaries its n in [-2^63, 2^63) can reach.
static void items_of(u32 xb, std::vector<Item>& v) {
    float xf;
    memcpy(&xf, &xb, 4);
    const double LN2 = 0.69314718055994531;
    double l = fabs(log1p((double)xf));
    double Y = ldexp(l, 63);  // max |y|
    if (Y < ldexp(1.0, -26)) return;
    if (Y < LN2 / 2) {  // less than a binade on each side of 1
        double up = ldexp(expm1(Y), 24), dn = ldexp(-expm1(-Y), 25);
        v.push_back({xb, 1u << 24, (u32)((1u << 24) + (u32)ceil(up) + 2), 0, 0});
        v.push_back({xb, (u32)((1u << 25) - (u32)ceil(dn) - 2), 1u << 25, -1, -1});
        return;
    }
    int qb = (int)floor(fmin(Y, 128 * LN2) / LN2) + 1;
    int qa = -(int)floor(fmin(Y, 151 * LN2) / LN2) - 2;
    if (qb > 127) qb = 127;
    if (qa < -150) qa = -150;
    v.push_back({xb, 1u << 24, 1u << 25, qa, qb});
}

int main(int argc, char** argv) {
    if (argc < 2) usage();
    std::string mode = argv[1];
    std::vector<Item> items;
    int mout;
    const char *ltabpath, *outpath;
    double jsteps = 0;
    if (mode == "list" && argc == 6) {
        mout = atoi(argv[3]);
        ltabpath = argv[4];
        outpath = argv[5];
        FILE* f = fopen(argv[2], "r");
        if (!f) usage();
        char xs[64];
        unsigned a, b;
        int qa, qb;
        while (fscanf(f, "%63s %u %u %d %d", xs, &a, &b, &qa, &qb) == 5) {
            float x = (float)strtod(xs, nullptr);
            Item it;
            memcpy(&it.xbits, &x, 4);
            it.Ja = a;
            it.Jb = b;
            it.qa = qa;
            it.qb = qb;
            items.push_back(it);
        }
        fclose(f);
    } else if (mode == "binade" && argc == 9) {
        u32 sign = (u32)atoi(argv[2]);
        int expo = atoi(argv[3]);
        u32 t0 = (u32)strtoul(argv[4], nullptr, 0), t1 = (u32)strtoul(argv[5], nullptr, 0);
        mout = atoi(argv[6]);
        ltabpath = argv[7];
        outpath = argv[8];
        if (t0 < (1u << 23) || t1 > (1u << 24) || t0 >= t1 || expo < -100 || expo > -17) usage();
        for (u32 t = t0; t < t1; ++t) items_of((sign << 31) | ((u32)(expo + 127) << 23) | (t & 0x7fffff), items);
    } else
        usage();
    for (auto& it : items) {
        if (it.Ja < (1u << 24) || it.Jb > (1u << 25) || it.Ja >= it.Jb || it.qb - it.qa + 1 > QMAX || it.qa < -150 ||
            it.qb > 127) {
            fprintf(stderr, "bad item\n");
            return 1;
        }
        jsteps += (double)(it.Jb - it.Ja);
    }
    // ln(J0 / 2^24) table
    std::vector<u64> lt(4u << 16);
    FILE* f = fopen(ltabpath, "rb");
    if (!f || fread(lt.data(), 8, lt.size(), f) != lt.size()) {
        fprintf(stderr, "cannot read %s\n", ltabpath);
        return 1;
    }
    fclose(f);
    // ln 2 * 2^256, rounded (from python-flint)
    const u64 ln2[4] = {0x8a0d175b8baafa2cull, 0x40f343267298b62dull, 0xc9e3b39803f2f6afull, 0xb17217f7d1cf79abull};
    CK(cudaMemcpyToSymbol(LN2_256, ln2, sizeof ln2));
    u64* dlt;
    CK(cudaMalloc(&dlt, 8 * lt.size()));
    CK(cudaMemcpy(dlt, lt.data(), 8 * lt.size(), cudaMemcpyHostToDevice));
    const u32 cap = 1u << 22;
    Cand* dout;
    u32* dcnt;
    CK(cudaMalloc(&dout, sizeof(Cand) * cap));
    CK(cudaMalloc(&dcnt, sizeof(u32)));
    CK(cudaMemset(dcnt, 0, sizeof(u32)));
    Item* ditems;
    CK(cudaMalloc(&ditems, sizeof(Item) * (items.size() ? items.size() : 1)));
    CK(cudaMemcpy(ditems, items.data(), sizeof(Item) * items.size(), cudaMemcpyHostToDevice));
    double t_start = now();
    // at most 2^20 workgroups per launch: HIP refuses grids of 2^32 threads or more
    for (size_t off = 0; off < items.size(); off += 1u << 20) {
        u32 m = (u32)std::min(items.size() - off, (size_t)1 << 20);
        k_sweep<<<m, 256>>>(ditems + off, m, mout, dlt, dout, dcnt, cap);
        CK(cudaGetLastError());
    }
    CK(cudaDeviceSynchronize());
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
            fprintf(o, "%a %u %d\n", (double)x, c[i].J, c[i].q);
        else
            fprintf(o, "%a %u %d %016llx%016llx %.17g\n", (double)x, c[i].J, c[i].q, c[i].dhi, c[i].dlo, c[i].e);
    }
    fclose(o);
    fprintf(stderr, "%u candidates%s, %zu items, %.3g J-steps, %.3f s, %.3g J-steps/s\n", cnt,
            cnt > cap ? " (OVERFLOW)" : "", items.size(), jsteps, dt, jsteps / dt);
    return cnt > cap ? 3 : 0;
}
