#include <cuda_runtime.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static volatile sig_atomic_t g_stop = 0;
static void on_sig(int) { g_stop = 1; }

__device__ __constant__ uint64_t D_RC[24] = {
    0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL, 0x8000000080008000ULL,
    0x000000000000808bULL, 0x0000000080000001ULL, 0x8000000080008081ULL, 0x8000000000008009ULL,
    0x000000000000008aULL, 0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
    0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL, 0x8000000000008003ULL,
    0x8000000000008002ULL, 0x8000000000000080ULL, 0x000000000000800aULL, 0x800000008000000aULL,
    0x8000000080008081ULL, 0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL,
};

static const uint64_t H_RC[24] = {
    0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL, 0x8000000080008000ULL,
    0x000000000000808bULL, 0x0000000080000001ULL, 0x8000000080008081ULL, 0x8000000000008009ULL,
    0x000000000000008aULL, 0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
    0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL, 0x8000000000008003ULL,
    0x8000000000008002ULL, 0x8000000000000080ULL, 0x000000000000800aULL, 0x800000008000000aULL,
    0x8000000080008081ULL, 0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL,
};

__device__ __forceinline__ uint64_t rotl64_d(uint64_t x, int n) {
    uint32_t lo = (uint32_t)x;
    uint32_t hi = (uint32_t)(x >> 32);
    if (n == 32) {
        return ((uint64_t)lo << 32) | hi;
    } else if (n < 32) {
        uint32_t rhi = __funnelshift_l(lo, hi, n);
        uint32_t rlo = __funnelshift_l(hi, lo, n);
        return ((uint64_t)rhi << 32) | rlo;
    } else {
        int m = n - 32;
        uint32_t rhi = __funnelshift_l(hi, lo, m);
        uint32_t rlo = __funnelshift_l(lo, hi, m);
        return ((uint64_t)rhi << 32) | rlo;
    }
}

template <int IMM>
__device__ __forceinline__ uint64_t lop3_64(uint64_t a, uint64_t b, uint64_t c) {
    uint32_t al = (uint32_t)a, ah = (uint32_t)(a >> 32);
    uint32_t bl = (uint32_t)b, bh = (uint32_t)(b >> 32);
    uint32_t cl = (uint32_t)c, ch = (uint32_t)(c >> 32);
    uint32_t rl, rh;
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(rl) : "r"(al), "r"(bl), "r"(cl), "n"(IMM));
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(rh) : "r"(ah), "r"(bh), "r"(ch), "n"(IMM));
    return ((uint64_t)rh << 32) | rl;
}

__device__ __forceinline__ void keccak_round_d(uint64_t s[25], uint64_t rc) {
    uint64_t c0 = lop3_64<0x96>(lop3_64<0x96>(s[0], s[5], s[10]), s[15], s[20]);
    uint64_t c1 = lop3_64<0x96>(lop3_64<0x96>(s[1], s[6], s[11]), s[16], s[21]);
    uint64_t c2 = lop3_64<0x96>(lop3_64<0x96>(s[2], s[7], s[12]), s[17], s[22]);
    uint64_t c3 = lop3_64<0x96>(lop3_64<0x96>(s[3], s[8], s[13]), s[18], s[23]);
    uint64_t c4 = lop3_64<0x96>(lop3_64<0x96>(s[4], s[9], s[14]), s[19], s[24]);

    { uint64_t r = rotl64_d(c1, 1); s[0]=lop3_64<0x96>(s[0],c4,r); s[5]=lop3_64<0x96>(s[5],c4,r); s[10]=lop3_64<0x96>(s[10],c4,r); s[15]=lop3_64<0x96>(s[15],c4,r); s[20]=lop3_64<0x96>(s[20],c4,r); }
    { uint64_t r = rotl64_d(c2, 1); s[1]=lop3_64<0x96>(s[1],c0,r); s[6]=lop3_64<0x96>(s[6],c0,r); s[11]=lop3_64<0x96>(s[11],c0,r); s[16]=lop3_64<0x96>(s[16],c0,r); s[21]=lop3_64<0x96>(s[21],c0,r); }
    { uint64_t r = rotl64_d(c3, 1); s[2]=lop3_64<0x96>(s[2],c1,r); s[7]=lop3_64<0x96>(s[7],c1,r); s[12]=lop3_64<0x96>(s[12],c1,r); s[17]=lop3_64<0x96>(s[17],c1,r); s[22]=lop3_64<0x96>(s[22],c1,r); }
    { uint64_t r = rotl64_d(c4, 1); s[3]=lop3_64<0x96>(s[3],c2,r); s[8]=lop3_64<0x96>(s[8],c2,r); s[13]=lop3_64<0x96>(s[13],c2,r); s[18]=lop3_64<0x96>(s[18],c2,r); s[23]=lop3_64<0x96>(s[23],c2,r); }
    { uint64_t r = rotl64_d(c0, 1); s[4]=lop3_64<0x96>(s[4],c3,r); s[9]=lop3_64<0x96>(s[9],c3,r); s[14]=lop3_64<0x96>(s[14],c3,r); s[19]=lop3_64<0x96>(s[19],c3,r); s[24]=lop3_64<0x96>(s[24],c3,r); }

    uint64_t t0 = s[1], t1;
    s[1]  = rotl64_d(s[6],  44); s[6]  = rotl64_d(s[9],  20); s[9]  = rotl64_d(s[22], 61); s[22] = rotl64_d(s[14], 39);
    s[14] = rotl64_d(s[20], 18); s[20] = rotl64_d(s[2],  62); s[2]  = rotl64_d(s[12], 43); s[12] = rotl64_d(s[13], 25);
    s[13] = rotl64_d(s[19],  8); s[19] = rotl64_d(s[23], 56); s[23] = rotl64_d(s[15], 41); s[15] = rotl64_d(s[4],  27);
    s[4]  = rotl64_d(s[24], 14); s[24] = rotl64_d(s[21],  2); s[21] = rotl64_d(s[8],  55); s[8]  = rotl64_d(s[16], 45);
    s[16] = rotl64_d(s[5],  36); s[5]  = rotl64_d(s[3],  28); s[3]  = rotl64_d(s[18], 21); s[18] = rotl64_d(s[17], 15);
    s[17] = rotl64_d(s[11], 10); s[11] = rotl64_d(s[7],   6); s[7]  = rotl64_d(s[10],  3); s[10] = rotl64_d(t0,     1);

    t0 = s[0]; t1 = s[1];
    s[0] = lop3_64<0xD2>(t0, t1, s[2]) ^ rc;
    s[1] = lop3_64<0xD2>(t1, s[2], s[3]);
    s[2] = lop3_64<0xD2>(s[2], s[3], s[4]);
    s[3] = lop3_64<0xD2>(s[3], s[4], t0);
    s[4] = lop3_64<0xD2>(s[4], t0, t1);

    t0 = s[5]; t1 = s[6];
    s[5] = lop3_64<0xD2>(t0, t1, s[7]);
    s[6] = lop3_64<0xD2>(t1, s[7], s[8]);
    s[7] = lop3_64<0xD2>(s[7], s[8], s[9]);
    s[8] = lop3_64<0xD2>(s[8], s[9], t0);
    s[9] = lop3_64<0xD2>(s[9], t0, t1);

    t0 = s[10]; t1 = s[11];
    s[10] = lop3_64<0xD2>(t0, t1, s[12]);
    s[11] = lop3_64<0xD2>(t1, s[12], s[13]);
    s[12] = lop3_64<0xD2>(s[12], s[13], s[14]);
    s[13] = lop3_64<0xD2>(s[13], s[14], t0);
    s[14] = lop3_64<0xD2>(s[14], t0, t1);

    t0 = s[15]; t1 = s[16];
    s[15] = lop3_64<0xD2>(t0, t1, s[17]);
    s[16] = lop3_64<0xD2>(t1, s[17], s[18]);
    s[17] = lop3_64<0xD2>(s[17], s[18], s[19]);
    s[18] = lop3_64<0xD2>(s[18], s[19], t0);
    s[19] = lop3_64<0xD2>(s[19], t0, t1);

    t0 = s[20]; t1 = s[21];
    s[20] = lop3_64<0xD2>(t0, t1, s[22]);
    s[21] = lop3_64<0xD2>(t1, s[22], s[23]);
    s[22] = lop3_64<0xD2>(s[22], s[23], s[24]);
    s[23] = lop3_64<0xD2>(s[23], s[24], t0);
    s[24] = lop3_64<0xD2>(s[24], t0, t1);
}

__device__ __forceinline__ void keccak_f1600_d(uint64_t s[25]) {
    #pragma unroll 1
    for (int r = 0; r < 24; r++) keccak_round_d(s, D_RC[r]);
}

__device__ __forceinline__ uint64_t keccak_f1600_s1_after_r0_d(uint64_t s[25]) {
    #pragma unroll 1
    for (int r = 1; r < 23; r++) keccak_round_d(s, D_RC[r]);
    uint64_t c0 = lop3_64<0x96>(lop3_64<0x96>(s[0], s[5], s[10]), s[15], s[20]);
    uint64_t c1 = lop3_64<0x96>(lop3_64<0x96>(s[1], s[6], s[11]), s[16], s[21]);
    uint64_t c2 = lop3_64<0x96>(lop3_64<0x96>(s[2], s[7], s[12]), s[17], s[22]);
    uint64_t c3 = lop3_64<0x96>(lop3_64<0x96>(s[3], s[8], s[13]), s[18], s[23]);
    uint64_t c4 = lop3_64<0x96>(lop3_64<0x96>(s[4], s[9], s[14]), s[19], s[24]);

    uint64_t b01 = rotl64_d(lop3_64<0x96>(s[6],  c0, rotl64_d(c2, 1)), 44);
    uint64_t b02 = rotl64_d(lop3_64<0x96>(s[12], c1, rotl64_d(c3, 1)), 43);
    uint64_t b03 = rotl64_d(lop3_64<0x96>(s[18], c2, rotl64_d(c4, 1)), 21);
    return lop3_64<0xD2>(b01, b02, b03);
}

/* Sparse Round 0 when ONLY s0, s1, s2, s16=0x8000000000000000ULL (and optionally s3=1) are non-zero. */
__device__ __forceinline__ void keccak_round0_sparse_d(uint64_t s[25], uint64_t s0, uint64_t s1, uint64_t s2, bool has_s3_one, uint64_t d0, uint64_t d4) {
    constexpr uint64_t PAD = 0x8000000000000000ULL;
    uint64_t c1 = s1 ^ PAD;
    uint64_t d1 = s0 ^ rotl64_d(s2, 1);
    uint64_t d2 = has_s3_one ? (c1 ^ 2ULL) : c1;
    uint64_t d3 = s2;

    uint64_t b00 = s0 ^ d0;
    uint64_t b01 = rotl64_d(d1, 44);
    uint64_t b02 = rotl64_d(d2, 43);
    uint64_t b03 = rotl64_d(d3, 21);
    uint64_t b04 = rotl64_d(d4, 14);

    uint64_t b05 = rotl64_d(has_s3_one ? (1ULL ^ d3) : d3, 28);
    uint64_t b06 = rotl64_d(d4, 20);
    uint64_t b07 = rotl64_d(d0, 3);
    uint64_t b08 = rotl64_d(PAD ^ d1, 45);
    uint64_t b09 = rotl64_d(d2, 61);

    uint64_t b10 = rotl64_d(s1 ^ d1, 1);
    uint64_t b11 = rotl64_d(d2, 6);
    uint64_t b12 = rotl64_d(d3, 25);
    uint64_t b13 = rotl64_d(d4, 8);
    uint64_t b14 = rotl64_d(d0, 18);

    uint64_t b15 = rotl64_d(d4, 27);
    uint64_t b16 = rotl64_d(d0, 36);
    uint64_t b17 = rotl64_d(d1, 10);
    uint64_t b18 = rotl64_d(d2, 15);
    uint64_t b19 = rotl64_d(d3, 56);

    uint64_t b20 = rotl64_d(s2 ^ d2, 62);
    uint64_t b21 = rotl64_d(d3, 55);
    uint64_t b22 = rotl64_d(d4, 39);
    uint64_t b23 = rotl64_d(d0, 41);
    uint64_t b24 = rotl64_d(d1, 2);

    s[0]  = lop3_64<0xD2>(b00, b01, b02) ^ 1ULL;
    s[1]  = lop3_64<0xD2>(b01, b02, b03);
    s[2]  = lop3_64<0xD2>(b02, b03, b04);
    s[3]  = lop3_64<0xD2>(b03, b04, b00);
    s[4]  = lop3_64<0xD2>(b04, b00, b01);

    s[5]  = lop3_64<0xD2>(b05, b06, b07);
    s[6]  = lop3_64<0xD2>(b06, b07, b08);
    s[7]  = lop3_64<0xD2>(b07, b08, b09);
    s[8]  = lop3_64<0xD2>(b08, b09, b05);
    s[9]  = lop3_64<0xD2>(b09, b05, b06);

    s[10] = lop3_64<0xD2>(b10, b11, b12);
    s[11] = lop3_64<0xD2>(b11, b12, b13);
    s[12] = lop3_64<0xD2>(b12, b13, b14);
    s[13] = lop3_64<0xD2>(b13, b14, b10);
    s[14] = lop3_64<0xD2>(b14, b10, b11);

    s[15] = lop3_64<0xD2>(b15, b16, b17);
    s[16] = lop3_64<0xD2>(b16, b17, b18);
    s[17] = lop3_64<0xD2>(b17, b18, b19);
    s[18] = lop3_64<0xD2>(b18, b19, b15);
    s[19] = lop3_64<0xD2>(b19, b15, b16);

    s[20] = lop3_64<0xD2>(b20, b21, b22);
    s[21] = lop3_64<0xD2>(b21, b22, b23);
    s[22] = lop3_64<0xD2>(b22, b23, b24);
    s[23] = lop3_64<0xD2>(b23, b24, b20);
    s[24] = lop3_64<0xD2>(b24, b20, b21);
}


__device__ __constant__ uint32_t D_RC_E[24] = {
    0x00000001U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000001U, 0x00000001U, 0x00000001U, 0x00000001U, 0x00000000U, 0x00000000U, 0x00000001U, 0x00000000U, 0x00000001U, 0x00000001U, 0x00000001U, 0x00000001U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000001U, 0x00000000U, 0x00000001U, 0x00000000U
};
__device__ __constant__ uint32_t D_RC_O[24] = {
    0x00000000U, 0x00000089U, 0x8000008bU, 0x80008080U, 0x0000008bU, 0x00008000U, 0x80008088U, 0x80000082U, 0x0000000bU, 0x0000000aU, 0x00008082U, 0x00008003U, 0x0000808bU, 0x8000000bU, 0x8000008aU, 0x80000081U, 0x80000081U, 0x80000008U, 0x00000083U, 0x80008003U, 0x80008088U, 0x80000088U, 0x00008000U, 0x80008082U
};
__device__ __constant__ uint32_t D_BI_K1_E[256];
__device__ __constant__ uint32_t D_BI_K1_O[256];
__device__ __constant__ uint32_t D_BI_K2_E[256];
__device__ __constant__ uint32_t D_BI_K2_O[256];

__host__ __device__ __forceinline__ uint32_t bi_compact16(uint32_t x) {
    x &= 0x55555555U; x = (x | (x >> 1)) & 0x33333333U;
    x = (x | (x >> 2)) & 0x0F0F0F0FU; x = (x | (x >> 4)) & 0x00FF00FFU;
    x = (x | (x >> 8)) & 0x0000FFFFU; return x;
}
__host__ __device__ __forceinline__ uint32_t bi_spread16(uint32_t x) {
    x &= 0x0000FFFFU; x = (x | (x << 8)) & 0x00FF00FFU;
    x = (x | (x << 4)) & 0x0F0F0F0FU; x = (x | (x << 2)) & 0x33333333U;
    x = (x | (x << 1)) & 0x55555555U; return x;
}
__device__ __forceinline__ uint32_t prep_to_bi_32(uint32_t w) {
    uint32_t t;
    t = (w ^ (w >> 1)) & 0x22222222U; w = w ^ t ^ (t << 1);
    t = (w ^ (w >> 2)) & 0x0C0C0C0CU; w = w ^ t ^ (t << 2);
    t = (w ^ (w >> 4)) & 0x00F000F0U; w = w ^ t ^ (t << 4);
    return w;
}
__device__ __forceinline__ uint32_t prep_from_bi_32(uint32_t w) {
    uint32_t t;
    t = (w ^ (w >> 4)) & 0x00F000F0U; w = w ^ t ^ (t << 4);
    t = (w ^ (w >> 2)) & 0x0C0C0C0CU; w = w ^ t ^ (t << 2);
    t = (w ^ (w >> 1)) & 0x22222222U; w = w ^ t ^ (t << 1);
    return w;
}
__host__ __device__ __forceinline__ void pack_bi(uint64_t x, uint32_t &e, uint32_t &o) {
#ifdef __CUDA_ARCH__
    uint32_t t0 = prep_to_bi_32((uint32_t)x);
    uint32_t t1 = prep_to_bi_32((uint32_t)(x >> 32));
    e = __byte_perm(t0, t1, 0x6420);
    o = __byte_perm(t0, t1, 0x7531);
#else
    uint32_t lo = (uint32_t)x, hi = (uint32_t)(x >> 32);
    e = bi_compact16(lo) | (bi_compact16(hi) << 16);
    o = bi_compact16(lo >> 1) | (bi_compact16(hi >> 1) << 16);
#endif
}
__device__ __forceinline__ uint64_t unpack_bi(uint32_t e, uint32_t o) {
    uint32_t lo = prep_from_bi_32(__byte_perm(e, o, 0x5140));
    uint32_t hi = prep_from_bi_32(__byte_perm(e, o, 0x7362));
    return ((uint64_t)hi << 32) | lo;
}
__device__ __forceinline__ uint32_t rotl32_d(uint32_t x, int n) {
    return n == 0 ? x : __funnelshift_l(x, x, n);
}
template <int N>
__device__ __forceinline__ uint32_t rotl32_c(uint32_t x) {
    if constexpr (N == 0) return x;
    else { uint32_t r; asm("shf.l.wrap.b32 %0, %1, %1, %2;" : "=r"(r) : "r"(x), "n"(N)); return r; }
}
template <int IMM>
__device__ __forceinline__ uint32_t lop3_32(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(r) : "r"(a), "r"(b), "r"(c), "n"(IMM));
    return r;
}

__host__ __device__ constexpr uint32_t rc_e_at(int r) {
    constexpr uint32_t t[24] = {
        0x00000001U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000001U, 0x00000001U, 0x00000001U, 0x00000001U,
        0x00000000U, 0x00000000U, 0x00000001U, 0x00000000U, 0x00000001U, 0x00000001U, 0x00000001U, 0x00000001U,
        0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000001U, 0x00000000U, 0x00000001U, 0x00000000U
    };
    return t[r];
}
__host__ __device__ constexpr uint32_t rc_o_at(int r) {
    constexpr uint32_t t[24] = {
        0x00000000U, 0x00000089U, 0x8000008bU, 0x80008080U, 0x0000008bU, 0x00008000U, 0x80008088U, 0x80000082U,
        0x0000000bU, 0x0000000aU, 0x00008082U, 0x00008003U, 0x0000808bU, 0x8000000bU, 0x8000008aU, 0x80000081U,
        0x80000081U, 0x80000008U, 0x00000083U, 0x80008003U, 0x80008088U, 0x80000088U, 0x00008000U, 0x80008082U
    };
    return t[r];
}
template <int N>
__device__ __forceinline__ uint32_t rotl32_shf(uint32_t x) {
    if constexpr (N == 0) return x;
    else if constexpr (N == 8) return __byte_perm(x, 0, 0x2103);
    else { uint32_t r; asm("shf.l.wrap.b32 %0, %1, %1, %2;" : "=r"(r) : "r"(x), "n"(N)); return r; }
}
template <int N>
__device__ __forceinline__ void rotl_bi_shf(uint32_t e, uint32_t o, uint32_t &eo, uint32_t &oo) {
    if constexpr ((N & 1) == 0) { constexpr int M = N >> 1; eo = rotl32_shf<M>(e); oo = rotl32_shf<M>(o); }
    else { constexpr int M = N >> 1; constexpr int M1 = (M + 1) & 31; oo = rotl32_shf<M>(e); eo = rotl32_shf<M1>(o); }
}

template <int R>
__device__ __forceinline__ void keccak_round_bi_ce(uint32_t se[25], uint32_t so[25]) {
    uint32_t c0e = lop3_32<0x96>(lop3_32<0x96>(se[0], se[5], se[10]), se[15], se[20]);
    uint32_t c1e = lop3_32<0x96>(lop3_32<0x96>(se[1], se[6], se[11]), se[16], se[21]);
    uint32_t c2e = lop3_32<0x96>(lop3_32<0x96>(se[2], se[7], se[12]), se[17], se[22]);
    uint32_t c3e = lop3_32<0x96>(lop3_32<0x96>(se[3], se[8], se[13]), se[18], se[23]);
    uint32_t c4e = lop3_32<0x96>(lop3_32<0x96>(se[4], se[9], se[14]), se[19], se[24]);

    uint32_t c0o = lop3_32<0x96>(lop3_32<0x96>(so[0], so[5], so[10]), so[15], so[20]);
    uint32_t c1o = lop3_32<0x96>(lop3_32<0x96>(so[1], so[6], so[11]), so[16], so[21]);
    uint32_t c2o = lop3_32<0x96>(lop3_32<0x96>(so[2], so[7], so[12]), so[17], so[22]);
    uint32_t c3o = lop3_32<0x96>(lop3_32<0x96>(so[3], so[8], so[13]), so[18], so[23]);
    uint32_t c4o = lop3_32<0x96>(lop3_32<0x96>(so[4], so[9], so[14]), so[19], so[24]);

    { uint32_t rc1e = rotl32_shf<1>(c1o);
      se[0]=lop3_32<0x96>(se[0],c4e,rc1e); se[5]=lop3_32<0x96>(se[5],c4e,rc1e); se[10]=lop3_32<0x96>(se[10],c4e,rc1e); se[15]=lop3_32<0x96>(se[15],c4e,rc1e); se[20]=lop3_32<0x96>(se[20],c4e,rc1e);
      so[0]=lop3_32<0x96>(so[0],c4o,c1e);  so[5]=lop3_32<0x96>(so[5],c4o,c1e);  so[10]=lop3_32<0x96>(so[10],c4o,c1e);  so[15]=lop3_32<0x96>(so[15],c4o,c1e);  so[20]=lop3_32<0x96>(so[20],c4o,c1e); }
    { uint32_t rc2e = rotl32_shf<1>(c2o);
      se[1]=lop3_32<0x96>(se[1],c0e,rc2e); se[6]=lop3_32<0x96>(se[6],c0e,rc2e); se[11]=lop3_32<0x96>(se[11],c0e,rc2e); se[16]=lop3_32<0x96>(se[16],c0e,rc2e); se[21]=lop3_32<0x96>(se[21],c0e,rc2e);
      so[1]=lop3_32<0x96>(so[1],c0o,c2e);  so[6]=lop3_32<0x96>(so[6],c0o,c2e);  so[11]=lop3_32<0x96>(so[11],c0o,c2e);  so[16]=lop3_32<0x96>(so[16],c0o,c2e);  so[21]=lop3_32<0x96>(so[21],c0o,c2e); }
    { uint32_t rc3e = rotl32_shf<1>(c3o);
      se[2]=lop3_32<0x96>(se[2],c1e,rc3e); se[7]=lop3_32<0x96>(se[7],c1e,rc3e); se[12]=lop3_32<0x96>(se[12],c1e,rc3e); se[17]=lop3_32<0x96>(se[17],c1e,rc3e); se[22]=lop3_32<0x96>(se[22],c1e,rc3e);
      so[2]=lop3_32<0x96>(so[2],c1o,c3e);  so[7]=lop3_32<0x96>(so[7],c1o,c3e);  so[12]=lop3_32<0x96>(so[12],c1o,c3e);  so[17]=lop3_32<0x96>(so[17],c1o,c3e);  so[22]=lop3_32<0x96>(so[22],c1o,c3e); }
    { uint32_t rc4e = rotl32_shf<1>(c4o);
      se[3]=lop3_32<0x96>(se[3],c2e,rc4e); se[8]=lop3_32<0x96>(se[8],c2e,rc4e); se[13]=lop3_32<0x96>(se[13],c2e,rc4e); se[18]=lop3_32<0x96>(se[18],c2e,rc4e); se[23]=lop3_32<0x96>(se[23],c2e,rc4e);
      so[3]=lop3_32<0x96>(so[3],c2o,c4e);  so[8]=lop3_32<0x96>(so[8],c2o,c4e);  so[13]=lop3_32<0x96>(so[13],c2o,c4e);  so[18]=lop3_32<0x96>(so[18],c2o,c4e);  so[23]=lop3_32<0x96>(so[23],c2o,c4e); }
    { uint32_t rc0e = rotl32_shf<1>(c0o);
      se[4]=lop3_32<0x96>(se[4],c3e,rc0e); se[9]=lop3_32<0x96>(se[9],c3e,rc0e); se[14]=lop3_32<0x96>(se[14],c3e,rc0e); se[19]=lop3_32<0x96>(se[19],c3e,rc0e); se[24]=lop3_32<0x96>(se[24],c3e,rc0e);
      so[4]=lop3_32<0x96>(so[4],c3o,c0e);  so[9]=lop3_32<0x96>(so[9],c3o,c0e);  so[14]=lop3_32<0x96>(so[14],c3o,c0e);  so[19]=lop3_32<0x96>(so[19],c3o,c0e);  so[24]=lop3_32<0x96>(so[24],c3o,c0e); }

    uint32_t te = se[1], to = so[1];
    rotl_bi_shf<44>(se[6],  so[6],  se[1],  so[1]);
    rotl_bi_shf<20>(se[9],  so[9],  se[6],  so[6]);
    rotl_bi_shf<61>(se[22], so[22], se[9],  so[9]);
    rotl_bi_shf<39>(se[14], so[14], se[22], so[22]);
    rotl_bi_shf<18>(se[20], so[20], se[14], so[14]);
    rotl_bi_shf<62>(se[2],  so[2],  se[20], so[20]);
    rotl_bi_shf<43>(se[12], so[12], se[2],  so[2]);
    rotl_bi_shf<25>(se[13], so[13], se[12], so[12]);
    rotl_bi_shf<8> (se[19], so[19], se[13], so[13]);
    rotl_bi_shf<56>(se[23], so[23], se[19], so[19]);
    rotl_bi_shf<41>(se[15], so[15], se[23], so[23]);
    rotl_bi_shf<27>(se[4],  so[4],  se[15], so[15]);
    rotl_bi_shf<14>(se[24], so[24], se[4],  so[4]);
    rotl_bi_shf<2> (se[21], so[21], se[24], so[24]);
    rotl_bi_shf<55>(se[8],  so[8],  se[21], so[21]);
    rotl_bi_shf<45>(se[16], so[16], se[8],  so[8]);
    rotl_bi_shf<36>(se[5],  so[5],  se[16], so[16]);
    rotl_bi_shf<28>(se[3],  so[3],  se[5],  so[5]);
    rotl_bi_shf<21>(se[18], so[18], se[3],  so[3]);
    rotl_bi_shf<15>(se[17], so[17], se[18], so[18]);
    rotl_bi_shf<10>(se[11], so[11], se[17], so[17]);
    rotl_bi_shf<6> (se[7],  so[7],  se[11], so[11]);
    rotl_bi_shf<3> (se[10], so[10], se[7],  so[7]);
    rotl_bi_shf<1> (te,     to,     se[10], so[10]);

    uint32_t t0, t1;
    t0 = se[0]; t1 = se[1];
    se[0] = lop3_32<0xD2>(t0, t1, se[2]);
    if constexpr (rc_e_at(R) != 0U) se[0] ^= rc_e_at(R);
    se[1] = lop3_32<0xD2>(t1, se[2], se[3]); se[2] = lop3_32<0xD2>(se[2], se[3], se[4]); se[3] = lop3_32<0xD2>(se[3], se[4], t0); se[4] = lop3_32<0xD2>(se[4], t0, t1);
    t0 = so[0]; t1 = so[1];
    so[0] = lop3_32<0xD2>(t0, t1, so[2]);
    if constexpr (rc_o_at(R) != 0U) so[0] ^= rc_o_at(R);
    so[1] = lop3_32<0xD2>(t1, so[2], so[3]); so[2] = lop3_32<0xD2>(so[2], so[3], so[4]); so[3] = lop3_32<0xD2>(so[3], so[4], t0); so[4] = lop3_32<0xD2>(so[4], t0, t1);

    #pragma unroll
    for (int r = 5; r < 25; r += 5) {
        t0 = se[r]; t1 = se[r+1];
        se[r]=lop3_32<0xD2>(t0,t1,se[r+2]); se[r+1]=lop3_32<0xD2>(t1,se[r+2],se[r+3]); se[r+2]=lop3_32<0xD2>(se[r+2],se[r+3],se[r+4]); se[r+3]=lop3_32<0xD2>(se[r+3],se[r+4],t0); se[r+4]=lop3_32<0xD2>(se[r+4],t0,t1);
        t0 = so[r]; t1 = so[r+1];
        so[r]=lop3_32<0xD2>(t0,t1,so[r+2]); so[r+1]=lop3_32<0xD2>(t1,so[r+2],so[r+3]); so[r+2]=lop3_32<0xD2>(so[r+2],so[r+3],so[r+4]); so[r+3]=lop3_32<0xD2>(so[r+3],so[r+4],t0); so[r+4]=lop3_32<0xD2>(so[r+4],t0,t1);
    }
}
template <int R, int END>
__device__ __forceinline__ void unroll_rounds_ce(uint32_t se[25], uint32_t so[25]) {
    keccak_round_bi_ce<R>(se, so);
    if constexpr (R + 1 < END) unroll_rounds_ce<R + 1, END>(se, so);
}
__device__ __forceinline__ void keccak_f1600_s1_after_r0_bi_unroll(uint32_t se[25], uint32_t so[25], uint32_t &s1e, uint32_t &s1o) {
    unroll_rounds_ce<1, 23>(se, so);
    uint32_t c0e = lop3_32<0x96>(lop3_32<0x96>(se[0], se[5], se[10]), se[15], se[20]);
    uint32_t c1e = lop3_32<0x96>(lop3_32<0x96>(se[1], se[6], se[11]), se[16], se[21]);
    uint32_t c2e = lop3_32<0x96>(lop3_32<0x96>(se[2], se[7], se[12]), se[17], se[22]);
    uint32_t c3e = lop3_32<0x96>(lop3_32<0x96>(se[3], se[8], se[13]), se[18], se[23]);
    uint32_t c4e = lop3_32<0x96>(lop3_32<0x96>(se[4], se[9], se[14]), se[19], se[24]);
    uint32_t c0o = lop3_32<0x96>(lop3_32<0x96>(so[0], so[5], so[10]), so[15], so[20]);
    uint32_t c1o = lop3_32<0x96>(lop3_32<0x96>(so[1], so[6], so[11]), so[16], so[21]);
    uint32_t c2o = lop3_32<0x96>(lop3_32<0x96>(so[2], so[7], so[12]), so[17], so[22]);
    uint32_t c3o = lop3_32<0x96>(lop3_32<0x96>(so[3], so[8], so[13]), so[18], so[23]);
    uint32_t c4o = lop3_32<0x96>(lop3_32<0x96>(so[4], so[9], so[14]), so[19], so[24]);
    uint32_t b01e, b01o, b02e, b02o, b03e, b03o;
    rotl_bi_shf<44>(lop3_32<0x96>(se[6],  c0e, rotl32_shf<1>(c2o)), lop3_32<0x96>(so[6],  c0o, c2e), b01e, b01o);
    rotl_bi_shf<43>(lop3_32<0x96>(se[12], c1e, rotl32_shf<1>(c3o)), lop3_32<0x96>(so[12], c1o, c3e), b02e, b02o);
    rotl_bi_shf<21>(lop3_32<0x96>(se[18], c2e, rotl32_shf<1>(c4o)), lop3_32<0x96>(so[18], c2o, c4e), b03e, b03o);
    s1e = lop3_32<0xD2>(b01e, b02e, b03e);
    s1o = lop3_32<0xD2>(b01o, b02o, b03o);
}

template <int N>
__device__ __forceinline__ void rotl_bi(uint32_t e, uint32_t o, uint32_t &eo, uint32_t &oo) {
    if constexpr ((N & 1) == 0) {
        constexpr int M = N >> 1;
        eo = (M == 0) ? e : rotl32_d(e, M);
        oo = (M == 0) ? o : rotl32_d(o, M);
    } else {
        constexpr int M = N >> 1;
        constexpr int M1 = (M + 1) & 31;
        oo = (M == 0) ? e : rotl32_d(e, M);
        eo = (M1 == 0) ? o : rotl32_d(o, M1);
    }
}
__device__ __forceinline__ void keccak_round_bi(uint32_t se[25], uint32_t so[25], uint32_t rce, uint32_t rco) {
    uint32_t c0e = lop3_32<0x96>(lop3_32<0x96>(se[0], se[5], se[10]), se[15], se[20]);
    uint32_t c1e = lop3_32<0x96>(lop3_32<0x96>(se[1], se[6], se[11]), se[16], se[21]);
    uint32_t c2e = lop3_32<0x96>(lop3_32<0x96>(se[2], se[7], se[12]), se[17], se[22]);
    uint32_t c3e = lop3_32<0x96>(lop3_32<0x96>(se[3], se[8], se[13]), se[18], se[23]);
    uint32_t c4e = lop3_32<0x96>(lop3_32<0x96>(se[4], se[9], se[14]), se[19], se[24]);

    uint32_t c0o = lop3_32<0x96>(lop3_32<0x96>(so[0], so[5], so[10]), so[15], so[20]);
    uint32_t c1o = lop3_32<0x96>(lop3_32<0x96>(so[1], so[6], so[11]), so[16], so[21]);
    uint32_t c2o = lop3_32<0x96>(lop3_32<0x96>(so[2], so[7], so[12]), so[17], so[22]);
    uint32_t c3o = lop3_32<0x96>(lop3_32<0x96>(so[3], so[8], so[13]), so[18], so[23]);
    uint32_t c4o = lop3_32<0x96>(lop3_32<0x96>(so[4], so[9], so[14]), so[19], so[24]);

    { uint32_t rc1e = rotl32_d(c1o, 1);
      se[0]=lop3_32<0x96>(se[0],c4e,rc1e); se[5]=lop3_32<0x96>(se[5],c4e,rc1e); se[10]=lop3_32<0x96>(se[10],c4e,rc1e); se[15]=lop3_32<0x96>(se[15],c4e,rc1e); se[20]=lop3_32<0x96>(se[20],c4e,rc1e);
      so[0]=lop3_32<0x96>(so[0],c4o,c1e);  so[5]=lop3_32<0x96>(so[5],c4o,c1e);  so[10]=lop3_32<0x96>(so[10],c4o,c1e);  so[15]=lop3_32<0x96>(so[15],c4o,c1e);  so[20]=lop3_32<0x96>(so[20],c4o,c1e); }
    { uint32_t rc2e = rotl32_d(c2o, 1);
      se[1]=lop3_32<0x96>(se[1],c0e,rc2e); se[6]=lop3_32<0x96>(se[6],c0e,rc2e); se[11]=lop3_32<0x96>(se[11],c0e,rc2e); se[16]=lop3_32<0x96>(se[16],c0e,rc2e); se[21]=lop3_32<0x96>(se[21],c0e,rc2e);
      so[1]=lop3_32<0x96>(so[1],c0o,c2e);  so[6]=lop3_32<0x96>(so[6],c0o,c2e);  so[11]=lop3_32<0x96>(so[11],c0o,c2e);  so[16]=lop3_32<0x96>(so[16],c0o,c2e);  so[21]=lop3_32<0x96>(so[21],c0o,c2e); }
    { uint32_t rc3e = rotl32_d(c3o, 1);
      se[2]=lop3_32<0x96>(se[2],c1e,rc3e); se[7]=lop3_32<0x96>(se[7],c1e,rc3e); se[12]=lop3_32<0x96>(se[12],c1e,rc3e); se[17]=lop3_32<0x96>(se[17],c1e,rc3e); se[22]=lop3_32<0x96>(se[22],c1e,rc3e);
      so[2]=lop3_32<0x96>(so[2],c1o,c3e);  so[7]=lop3_32<0x96>(so[7],c1o,c3e);  so[12]=lop3_32<0x96>(so[12],c1o,c3e);  so[17]=lop3_32<0x96>(so[17],c1o,c3e);  so[22]=lop3_32<0x96>(so[22],c1o,c3e); }
    { uint32_t rc4e = rotl32_d(c4o, 1);
      se[3]=lop3_32<0x96>(se[3],c2e,rc4e); se[8]=lop3_32<0x96>(se[8],c2e,rc4e); se[13]=lop3_32<0x96>(se[13],c2e,rc4e); se[18]=lop3_32<0x96>(se[18],c2e,rc4e); se[23]=lop3_32<0x96>(se[23],c2e,rc4e);
      so[3]=lop3_32<0x96>(so[3],c2o,c4e);  so[8]=lop3_32<0x96>(so[8],c2o,c4e);  so[13]=lop3_32<0x96>(so[13],c2o,c4e);  so[18]=lop3_32<0x96>(so[18],c2o,c4e);  so[23]=lop3_32<0x96>(so[23],c2o,c4e); }
    { uint32_t rc0e = rotl32_d(c0o, 1);
      se[4]=lop3_32<0x96>(se[4],c3e,rc0e); se[9]=lop3_32<0x96>(se[9],c3e,rc0e); se[14]=lop3_32<0x96>(se[14],c3e,rc0e); se[19]=lop3_32<0x96>(se[19],c3e,rc0e); se[24]=lop3_32<0x96>(se[24],c3e,rc0e);
      so[4]=lop3_32<0x96>(so[4],c3o,c0e);  so[9]=lop3_32<0x96>(so[9],c3o,c0e);  so[14]=lop3_32<0x96>(so[14],c3o,c0e);  so[19]=lop3_32<0x96>(so[19],c3o,c0e);  so[24]=lop3_32<0x96>(so[24],c3o,c0e); }

    uint32_t te = se[1], to = so[1];
    rotl_bi<44>(se[6],  so[6],  se[1],  so[1]);
    rotl_bi<20>(se[9],  so[9],  se[6],  so[6]);
    rotl_bi<61>(se[22], so[22], se[9],  so[9]);
    rotl_bi<39>(se[14], so[14], se[22], so[22]);
    rotl_bi<18>(se[20], so[20], se[14], so[14]);
    rotl_bi<62>(se[2],  so[2],  se[20], so[20]);
    rotl_bi<43>(se[12], so[12], se[2],  so[2]);
    rotl_bi<25>(se[13], so[13], se[12], so[12]);
    rotl_bi<8> (se[19], so[19], se[13], so[13]);
    rotl_bi<56>(se[23], so[23], se[19], so[19]);
    rotl_bi<41>(se[15], so[15], se[23], so[23]);
    rotl_bi<27>(se[4],  so[4],  se[15], so[15]);
    rotl_bi<14>(se[24], so[24], se[4],  so[4]);
    rotl_bi<2> (se[21], so[21], se[24], so[24]);
    rotl_bi<55>(se[8],  so[8],  se[21], so[21]);
    rotl_bi<45>(se[16], so[16], se[8],  so[8]);
    rotl_bi<36>(se[5],  so[5],  se[16], so[16]);
    rotl_bi<28>(se[3],  so[3],  se[5],  so[5]);
    rotl_bi<21>(se[18], so[18], se[3],  so[3]);
    rotl_bi<15>(se[17], so[17], se[18], so[18]);
    rotl_bi<10>(se[11], so[11], se[17], so[17]);
    rotl_bi<6> (se[7],  so[7],  se[11], so[11]);
    rotl_bi<3> (se[10], so[10], se[7],  so[7]);
    rotl_bi<1> (te,     to,     se[10], so[10]);

    uint32_t t0, t1;
    t0 = se[0]; t1 = se[1];
    se[0] = lop3_32<0xD2>(t0, t1, se[2]) ^ rce;
    se[1] = lop3_32<0xD2>(t1, se[2], se[3]);
    se[2] = lop3_32<0xD2>(se[2], se[3], se[4]);
    se[3] = lop3_32<0xD2>(se[3], se[4], t0);
    se[4] = lop3_32<0xD2>(se[4], t0, t1);
    t0 = so[0]; t1 = so[1];
    so[0] = lop3_32<0xD2>(t0, t1, so[2]) ^ rco;
    so[1] = lop3_32<0xD2>(t1, so[2], so[3]);
    so[2] = lop3_32<0xD2>(so[2], so[3], so[4]);
    so[3] = lop3_32<0xD2>(so[3], so[4], t0);
    so[4] = lop3_32<0xD2>(so[4], t0, t1);

    #pragma unroll
    for (int r = 5; r < 25; r += 5) {
        t0 = se[r]; t1 = se[r+1];
        se[r]   = lop3_32<0xD2>(t0, t1, se[r+2]);
        se[r+1] = lop3_32<0xD2>(t1, se[r+2], se[r+3]);
        se[r+2] = lop3_32<0xD2>(se[r+2], se[r+3], se[r+4]);
        se[r+3] = lop3_32<0xD2>(se[r+3], se[r+4], t0);
        se[r+4] = lop3_32<0xD2>(se[r+4], t0, t1);
        t0 = so[r]; t1 = so[r+1];
        so[r]   = lop3_32<0xD2>(t0, t1, so[r+2]);
        so[r+1] = lop3_32<0xD2>(t1, so[r+2], so[r+3]);
        so[r+2] = lop3_32<0xD2>(so[r+2], so[r+3], so[r+4]);
        so[r+3] = lop3_32<0xD2>(so[r+3], so[r+4], t0);
        so[r+4] = lop3_32<0xD2>(so[r+4], t0, t1);
    }
}

__device__ __forceinline__ void keccak_f1600_bi(uint32_t se[25], uint32_t so[25]) {
    #pragma unroll 1
    for (int r = 0; r < 24; r++) keccak_round_bi(se, so, D_RC_E[r], D_RC_O[r]);
}

__device__ __forceinline__ void keccak_f1600_s1_after_r0_bi(uint32_t se[25], uint32_t so[25], uint32_t &s1e, uint32_t &s1o) {
    #pragma unroll 1
    for (int r = 1; r < 23; r++) keccak_round_bi(se, so, D_RC_E[r], D_RC_O[r]);
    uint32_t c0e = lop3_32<0x96>(lop3_32<0x96>(se[0], se[5], se[10]), se[15], se[20]);
    uint32_t c1e = lop3_32<0x96>(lop3_32<0x96>(se[1], se[6], se[11]), se[16], se[21]);
    uint32_t c2e = lop3_32<0x96>(lop3_32<0x96>(se[2], se[7], se[12]), se[17], se[22]);
    uint32_t c3e = lop3_32<0x96>(lop3_32<0x96>(se[3], se[8], se[13]), se[18], se[23]);
    uint32_t c4e = lop3_32<0x96>(lop3_32<0x96>(se[4], se[9], se[14]), se[19], se[24]);

    uint32_t c0o = lop3_32<0x96>(lop3_32<0x96>(so[0], so[5], so[10]), so[15], so[20]);
    uint32_t c1o = lop3_32<0x96>(lop3_32<0x96>(so[1], so[6], so[11]), so[16], so[21]);
    uint32_t c2o = lop3_32<0x96>(lop3_32<0x96>(so[2], so[7], so[12]), so[17], so[22]);
    uint32_t c3o = lop3_32<0x96>(lop3_32<0x96>(so[3], so[8], so[13]), so[18], so[23]);
    uint32_t c4o = lop3_32<0x96>(lop3_32<0x96>(so[4], so[9], so[14]), so[19], so[24]);

    uint32_t b01e, b01o, b02e, b02o, b03e, b03o;
    rotl_bi<44>(lop3_32<0x96>(se[6],  c0e, rotl32_d(c2o, 1)), lop3_32<0x96>(so[6],  c0o, c2e), b01e, b01o);
    rotl_bi<43>(lop3_32<0x96>(se[12], c1e, rotl32_d(c3o, 1)), lop3_32<0x96>(so[12], c1o, c3e), b02e, b02o);
    rotl_bi<21>(lop3_32<0x96>(se[18], c2e, rotl32_d(c4o, 1)), lop3_32<0x96>(so[18], c2o, c4e), b03e, b03o);
    s1e = lop3_32<0xD2>(b01e, b02e, b03e);
    s1o = lop3_32<0xD2>(b01o, b02o, b03o);
}

__device__ __forceinline__ void keccak_round0_sparse_bi(
    uint32_t se[25], uint32_t so[25],
    uint32_t s0e, uint32_t s0o, uint32_t s1e, uint32_t s1o, uint32_t s2e, uint32_t s2o,
    bool has_s3_one, uint32_t d0e, uint32_t d0o, uint32_t d4e, uint32_t d4o)
{
    constexpr uint32_t PADO = 0x80000000U;
    uint32_t c1e = s1e, c1o = s1o ^ PADO;
    uint32_t r2e, r2o;
    rotl_bi<1>(s2e, s2o, r2e, r2o);
    uint32_t d1e = s0e ^ r2e, d1o = s0o ^ r2o;
    uint32_t d2e = c1e, d2o = has_s3_one ? (c1o ^ 1U) : c1o;
    uint32_t d3e = s2e, d3o = s2o;

    uint32_t b00e=s0e^d0e, b00o=s0o^d0o, b01e,b01o,b02e,b02o,b03e,b03o,b04e,b04o;
    uint32_t b05e,b05o,b06e,b06o,b07e,b07o,b08e,b08o,b09e,b09o;
    uint32_t b10e,b10o,b11e,b11o,b12e,b12o,b13e,b13o,b14e,b14o;
    uint32_t b15e,b15o,b16e,b16o,b17e,b17o,b18e,b18o,b19e,b19o;
    uint32_t b20e,b20o,b21e,b21o,b22e,b22o,b23e,b23o,b24e,b24o;

    rotl_bi<44>(d1e, d1o, b01e, b01o);
    rotl_bi<43>(d2e, d2o, b02e, b02o);
    rotl_bi<21>(d3e, d3o, b03e, b03o);
    rotl_bi<14>(d4e, d4o, b04e, b04o);
    rotl_bi<28>(has_s3_one ? (1U ^ d3e) : d3e, d3o, b05e, b05o);
    rotl_bi<20>(d4e, d4o, b06e, b06o);
    rotl_bi<3> (d0e, d0o, b07e, b07o);
    rotl_bi<45>(d1e, PADO ^ d1o, b08e, b08o);
    rotl_bi<61>(d2e, d2o, b09e, b09o);
    rotl_bi<1> (s1e ^ d1e, s1o ^ d1o, b10e, b10o);
    rotl_bi<6> (d2e, d2o, b11e, b11o);
    rotl_bi<25>(d3e, d3o, b12e, b12o);
    rotl_bi<8> (d4e, d4o, b13e, b13o);
    rotl_bi<18>(d0e, d0o, b14e, b14o);
    rotl_bi<27>(d4e, d4o, b15e, b15o);
    rotl_bi<36>(d0e, d0o, b16e, b16o);
    rotl_bi<10>(d1e, d1o, b17e, b17o);
    rotl_bi<15>(d2e, d2o, b18e, b18o);
    rotl_bi<56>(d3e, d3o, b19e, b19o);
    rotl_bi<62>(s2e ^ d2e, s2o ^ d2o, b20e, b20o);
    rotl_bi<55>(d3e, d3o, b21e, b21o);
    rotl_bi<39>(d4e, d4o, b22e, b22o);
    rotl_bi<41>(d0e, d0o, b23e, b23o);
    rotl_bi<2> (d1e, d1o, b24e, b24o);

    se[0]=lop3_32<0xD2>(b00e,b01e,b02e)^1U; se[1]=lop3_32<0xD2>(b01e,b02e,b03e); se[2]=lop3_32<0xD2>(b02e,b03e,b04e); se[3]=lop3_32<0xD2>(b03e,b04e,b00e); se[4]=lop3_32<0xD2>(b04e,b00e,b01e);
    so[0]=lop3_32<0xD2>(b00o,b01o,b02o);    so[1]=lop3_32<0xD2>(b01o,b02o,b03o); so[2]=lop3_32<0xD2>(b02o,b03o,b04o); so[3]=lop3_32<0xD2>(b03o,b04o,b00o); so[4]=lop3_32<0xD2>(b04o,b00o,b01o);
    se[5]=lop3_32<0xD2>(b05e,b06e,b07e);    se[6]=lop3_32<0xD2>(b06e,b07e,b08e); se[7]=lop3_32<0xD2>(b07e,b08e,b09e); se[8]=lop3_32<0xD2>(b08e,b09e,b05e); se[9]=lop3_32<0xD2>(b09e,b05e,b06e);
    so[5]=lop3_32<0xD2>(b05o,b06o,b07o);    so[6]=lop3_32<0xD2>(b06o,b07o,b08o); so[7]=lop3_32<0xD2>(b07o,b08o,b09o); so[8]=lop3_32<0xD2>(b08o,b09o,b05o); so[9]=lop3_32<0xD2>(b09o,b05o,b06o);
    se[10]=lop3_32<0xD2>(b10e,b11e,b12e);   se[11]=lop3_32<0xD2>(b11e,b12e,b13e); se[12]=lop3_32<0xD2>(b12e,b13e,b14e); se[13]=lop3_32<0xD2>(b13e,b14e,b10e); se[14]=lop3_32<0xD2>(b14e,b10e,b11e);
    so[10]=lop3_32<0xD2>(b10o,b11o,b12o);   so[11]=lop3_32<0xD2>(b11o,b12o,b13o); so[12]=lop3_32<0xD2>(b12o,b13o,b14o); so[13]=lop3_32<0xD2>(b13o,b14o,b10o); so[14]=lop3_32<0xD2>(b14o,b10o,b11o);
    se[15]=lop3_32<0xD2>(b15e,b16e,b17e);   se[16]=lop3_32<0xD2>(b16e,b17e,b18e); se[17]=lop3_32<0xD2>(b17e,b18e,b19e); se[18]=lop3_32<0xD2>(b18e,b19e,b15e); se[19]=lop3_32<0xD2>(b19e,b15e,b16e);
    so[15]=lop3_32<0xD2>(b15o,b16o,b17o);   so[16]=lop3_32<0xD2>(b16o,b17o,b18o); so[17]=lop3_32<0xD2>(b17o,b18o,b19o); so[18]=lop3_32<0xD2>(b18o,b19o,b15o); so[19]=lop3_32<0xD2>(b19o,b15o,b16o);
    se[20]=lop3_32<0xD2>(b20e,b21e,b22e);   se[21]=lop3_32<0xD2>(b21e,b22e,b23e); se[22]=lop3_32<0xD2>(b22e,b23e,b24e); se[23]=lop3_32<0xD2>(b23e,b24e,b20e); se[24]=lop3_32<0xD2>(b24e,b20e,b21e);
    so[20]=lop3_32<0xD2>(b20o,b21o,b22o);   so[21]=lop3_32<0xD2>(b21o,b22o,b23o); so[22]=lop3_32<0xD2>(b22o,b23o,b24o); so[23]=lop3_32<0xD2>(b23o,b24o,b20o); so[24]=lop3_32<0xD2>(b24o,b20o,b21o);
}

struct R0HoistBI {
    uint32_t b00e,b00o, b02e,b02o, b04e,b04o, b06e,b06o, b07e,b07o, b09e,b09o;
    uint32_t b11e,b11o, b13e,b13o, b14e,b14o, b15e,b15o, b16e,b16o, b18e,b18o, b22e,b22o, b23e,b23o;
};
__device__ __forceinline__ R0HoistBI make_r0_hoist_bi(uint32_t s0e, uint32_t s0o, uint32_t c1e, uint32_t c1o, bool has_s3_one, uint32_t d0e, uint32_t d0o, uint32_t d4e, uint32_t d4o) {
    R0HoistBI h;
    uint32_t d2e = c1e, d2o = has_s3_one ? (c1o ^ 1U) : c1o;
    h.b00e = s0e ^ d0e; h.b00o = s0o ^ d0o;
    rotl_bi<43>(d2e, d2o, h.b02e, h.b02o);
    rotl_bi<14>(d4e, d4o, h.b04e, h.b04o);
    rotl_bi<20>(d4e, d4o, h.b06e, h.b06o);
    rotl_bi<3> (d0e, d0o, h.b07e, h.b07o);
    rotl_bi<61>(d2e, d2o, h.b09e, h.b09o);
    rotl_bi<6> (d2e, d2o, h.b11e, h.b11o);
    rotl_bi<8> (d4e, d4o, h.b13e, h.b13o);
    rotl_bi<18>(d0e, d0o, h.b14e, h.b14o);
    rotl_bi<27>(d4e, d4o, h.b15e, h.b15o);
    rotl_bi<36>(d0e, d0o, h.b16e, h.b16o);
    rotl_bi<15>(d2e, d2o, h.b18e, h.b18o);
    rotl_bi<39>(d4e, d4o, h.b22e, h.b22o);
    rotl_bi<41>(d0e, d0o, h.b23e, h.b23o);
    return h;
}
__device__ __forceinline__ void keccak_round0_hoisted_bi(
    uint32_t se[25], uint32_t so[25], const R0HoistBI &h,
    uint32_t s0e, uint32_t s0o, uint32_t s1e, uint32_t s1o, uint32_t s2e, uint32_t s2o, uint32_t c1e, uint32_t c1o, bool has_s3_one)
{
    constexpr uint32_t PADO = 0x80000000U;
    uint32_t r2e, r2o;
    rotl_bi<1>(s2e, s2o, r2e, r2o);
    uint32_t d1e = s0e ^ r2e, d1o = s0o ^ r2o;
    uint32_t d3e = s2e, d3o = s2o;
    uint32_t b01e,b01o,b03e,b03o,b05e,b05o,b08e,b08o,b10e,b10o,b12e,b12o,b17e,b17o,b19e,b19o,b20e,b20o,b21e,b21o,b24e,b24o;
    rotl_bi<44>(d1e, d1o, b01e, b01o);
    rotl_bi<21>(d3e, d3o, b03e, b03o);
    rotl_bi<28>(has_s3_one ? (1U ^ d3e) : d3e, d3o, b05e, b05o);
    rotl_bi<45>(d1e, PADO ^ d1o, b08e, b08o);
    rotl_bi<1> (s1e ^ d1e, s1o ^ d1o, b10e, b10o);
    rotl_bi<25>(d3e, d3o, b12e, b12o);
    rotl_bi<10>(d1e, d1o, b17e, b17o);
    rotl_bi<56>(d3e, d3o, b19e, b19o);
    rotl_bi<62>(s2e ^ c1e, has_s3_one ? lop3_32<0x96>(s2o, c1o, 1U) : (s2o ^ c1o), b20e, b20o);
    rotl_bi<55>(d3e, d3o, b21e, b21o);
    rotl_bi<2> (d1e, d1o, b24e, b24o);

    se[0]=lop3_32<0xD2>(h.b00e,b01e,h.b02e)^1U; se[1]=lop3_32<0xD2>(b01e,h.b02e,b03e); se[2]=lop3_32<0xD2>(h.b02e,b03e,h.b04e); se[3]=lop3_32<0xD2>(b03e,h.b04e,h.b00e); se[4]=lop3_32<0xD2>(h.b04e,h.b00e,b01e);
    so[0]=lop3_32<0xD2>(h.b00o,b01o,h.b02o);    so[1]=lop3_32<0xD2>(b01o,h.b02o,b03o); so[2]=lop3_32<0xD2>(h.b02o,b03o,h.b04o); so[3]=lop3_32<0xD2>(b03o,h.b04o,h.b00o); so[4]=lop3_32<0xD2>(h.b04o,h.b00o,b01o);
    se[5]=lop3_32<0xD2>(b05e,h.b06e,h.b07e);    se[6]=lop3_32<0xD2>(h.b06e,h.b07e,b08e); se[7]=lop3_32<0xD2>(h.b07e,b08e,h.b09e); se[8]=lop3_32<0xD2>(b08e,h.b09e,b05e); se[9]=lop3_32<0xD2>(h.b09e,b05e,h.b06e);
    so[5]=lop3_32<0xD2>(b05o,h.b06o,h.b07o);    so[6]=lop3_32<0xD2>(h.b06o,h.b07o,b08o); so[7]=lop3_32<0xD2>(h.b07o,b08o,h.b09o); so[8]=lop3_32<0xD2>(b08o,h.b09o,b05o); so[9]=lop3_32<0xD2>(h.b09o,b05o,h.b06o);
    se[10]=lop3_32<0xD2>(b10e,h.b11e,b12e);     se[11]=lop3_32<0xD2>(h.b11e,b12e,h.b13e); se[12]=lop3_32<0xD2>(b12e,h.b13e,h.b14e); se[13]=lop3_32<0xD2>(h.b13e,h.b14e,b10e); se[14]=lop3_32<0xD2>(h.b14e,b10e,h.b11e);
    so[10]=lop3_32<0xD2>(b10o,h.b11o,b12o);     so[11]=lop3_32<0xD2>(h.b11o,b12o,h.b13o); so[12]=lop3_32<0xD2>(b12o,h.b13o,h.b14o); so[13]=lop3_32<0xD2>(h.b13o,h.b14o,b10o); so[14]=lop3_32<0xD2>(h.b14o,b10o,h.b11o);
    se[15]=lop3_32<0xD2>(h.b15e,h.b16e,b17e);   se[16]=lop3_32<0xD2>(h.b16e,b17e,h.b18e); se[17]=lop3_32<0xD2>(b17e,h.b18e,b19e); se[18]=lop3_32<0xD2>(h.b18e,b19e,h.b15e); se[19]=lop3_32<0xD2>(b19e,h.b15e,h.b16e);
    so[15]=lop3_32<0xD2>(h.b15o,h.b16o,b17o);   so[16]=lop3_32<0xD2>(h.b16o,b17o,h.b18o); so[17]=lop3_32<0xD2>(b17o,h.b18o,b19o); so[18]=lop3_32<0xD2>(h.b18o,b19o,h.b15o); so[19]=lop3_32<0xD2>(b19o,h.b15o,h.b16o);
    se[20]=lop3_32<0xD2>(b20e,b21e,h.b22e);     se[21]=lop3_32<0xD2>(b21e,h.b22e,h.b23e); se[22]=lop3_32<0xD2>(h.b22e,h.b23e,b24e); se[23]=lop3_32<0xD2>(h.b23e,b24e,b20e); se[24]=lop3_32<0xD2>(b24e,b20e,b21e);
    so[20]=lop3_32<0xD2>(b20o,b21o,h.b22o);     so[21]=lop3_32<0xD2>(b21o,h.b22o,h.b23o); so[22]=lop3_32<0xD2>(h.b22o,h.b23o,b24o); so[23]=lop3_32<0xD2>(h.b23o,b24o,b20o); so[24]=lop3_32<0xD2>(b24o,b20o,b21o);
}

struct FoundHit {
    uint32_t n;
    uint32_t bits;
    uint32_t nonce;
    uint32_t pfx_idx;
    uint64_t addr_hi;
    uint64_t addr_mid;
    uint32_t addr_lo;
};

struct DevTables {
    uint64_t a[11];
    uint64_t b[11];
};

__device__ __noinline__ uint32_t eval_bits_tail(uint64_t bs0_d6, uint64_t bs1, uint64_t bs2, uint32_t nonce, int is_createx, uint64_t *hi, uint64_t *mid, uint32_t *lo) {
    uint64_t s[25];
    uint64_t nv = is_createx ? 1ULL : (uint64_t)(nonce + 1U);
    if (is_createx || nv <= 0x7fULL) {
        s[0] = bs0_d6;
        s[1] = bs1;
        s[2] = bs2 | (nv << 48) | (1ULL << 56);
        for (int k = 3; k < 25; k++) s[k] = 0ULL;
    } else {
        s[0] = bs0_d6 ^ 1ULL;
        s[1] = bs1;
        s[2] = bs2 | (0x81ULL << 48) | (nv << 56);
        s[3] = 1ULL;
        for (int k = 4; k < 25; k++) s[k] = 0ULL;
    }
    s[16] = 0x8000000000000000ULL;
    keccak_f1600_d(s);

    uint32_t w0 = (uint32_t)(s[1] >> 32);
    uint32_t bits = __clz(__byte_perm(w0, 0, 0x0123));
    if (bits == 32U) {
        bits += __clz(__byte_perm((uint32_t)(s[2] & 0xFFFFFFFFULL), 0, 0x0123));
        if (bits == 64U) bits += __clz(__byte_perm((uint32_t)(s[2] >> 32), 0, 0x0123));
    }
    *hi = (s[1] >> 32) | ((s[2] & 0xFFFFFFFFULL) << 32);
    *mid = (s[2] >> 32) | ((s[3] & 0xFFFFFFFFULL) << 32);
    *lo = (uint32_t)(s[3] >> 32);
    return bits;
}

/* Pointer-free fast bit evaluator for hot market loop (avoids local stack frame spills). */
__device__ __noinline__ uint32_t eval_bits_only(uint64_t bs0_d6, uint64_t bs1, uint64_t bs2, uint32_t nonce) {
    uint64_t s[25];
    uint64_t nv = (uint64_t)(nonce + 1U);
    if (nv <= 0x7fULL) {
        s[0] = bs0_d6;
        s[1] = bs1;
        s[2] = bs2 | (nv << 48) | (1ULL << 56);
        for (int k = 3; k < 25; k++) s[k] = 0ULL;
    } else {
        s[0] = bs0_d6 ^ 1ULL;
        s[1] = bs1;
        s[2] = bs2 | (0x81ULL << 48) | (nv << 56);
        s[3] = 1ULL;
        for (int k = 4; k < 25; k++) s[k] = 0ULL;
    }
    s[16] = 0x8000000000000000ULL;
    keccak_f1600_d(s);

    uint32_t w0 = (uint32_t)(s[1] >> 32);
    uint32_t bits = __clz(__byte_perm(w0, 0, 0x0123));
    if (bits == 32U) {
        bits += __clz(__byte_perm((uint32_t)(s[2] & 0xFFFFFFFFULL), 0, 0x0123));
        if (bits == 64U) bits += __clz(__byte_perm((uint32_t)(s[2] >> 32), 0, 0x0123));
    }
    return bits;
}

/* Pointer-free market hit recorder invoked once per winning outer n. */
__device__ __noinline__ void record_market_hit(uint64_t bs0_d6, uint64_t bs1, uint64_t bs2, uint32_t n, uint32_t pfx_idx, uint32_t bits, uint32_t best_nonce, FoundHit *out, uint32_t *out_count, uint32_t max_out) {
    uint64_t s[25];
    uint64_t nv = (uint64_t)(best_nonce + 1U);
    if (nv <= 0x7fULL) {
        s[0] = bs0_d6;
        s[1] = bs1;
        s[2] = bs2 | (nv << 48) | (1ULL << 56);
        for (int k = 3; k < 25; k++) s[k] = 0ULL;
    } else {
        s[0] = bs0_d6 ^ 1ULL;
        s[1] = bs1;
        s[2] = bs2 | (0x81ULL << 48) | (nv << 56);
        s[3] = 1ULL;
        for (int k = 4; k < 25; k++) s[k] = 0ULL;
    }
    s[16] = 0x8000000000000000ULL;
    keccak_f1600_d(s);
    uint32_t idx = atomicAdd(out_count, 1);
    if (idx < max_out) {
        out[idx].n = n;
        out[idx].bits = bits;
        out[idx].nonce = best_nonce;
        out[idx].pfx_idx = pfx_idx;
        out[idx].addr_hi = (s[1] >> 32) | ((s[2] & 0xFFFFFFFFULL) << 32);
        out[idx].addr_mid = (s[2] >> 32) | ((s[3] & 0xFFFFFFFFULL) << 32);
        out[idx].addr_lo = (uint32_t)(s[3] >> 32);
    }
}

__device__ __noinline__ void record_createx_hit(uint32_t s0e, uint32_t s0o, uint32_t s1e, uint32_t s1o, uint32_t bs2e, uint32_t bs2o, uint32_t n, uint32_t pfx_idx, uint32_t min_bits, FoundHit *out, uint32_t *out_count, uint32_t max_out) {
    uint64_t s[25];
    s[0] = unpack_bi(s0e, s0o);
    s[1] = unpack_bi(s1e, s1o);
    s[2] = unpack_bi(bs2e, bs2o) | (1ULL << 48) | (1ULL << 56);
    for (int k = 3; k < 25; k++) s[k] = 0ULL;
    s[16] = 0x8000000000000000ULL;
    keccak_f1600_d(s);
    uint32_t w0 = (uint32_t)(s[1] >> 32);
    uint32_t bits = __clz(__byte_perm(w0, 0, 0x0123));
    if (bits == 32U) {
        bits += __clz(__byte_perm((uint32_t)(s[2] & 0xFFFFFFFFULL), 0, 0x0123));
        if (bits == 64U) bits += __clz(__byte_perm((uint32_t)(s[2] >> 32), 0, 0x0123));
    }
    if (bits >= min_bits) {
        uint32_t idx = atomicAdd(out_count, 1);
        if (idx < max_out) {
            out[idx].n = n; out[idx].bits = bits; out[idx].nonce = 0; out[idx].pfx_idx = pfx_idx;
            out[idx].addr_hi = (s[1] >> 32) | ((s[2] & 0xFFFFFFFFULL) << 32);
            out[idx].addr_mid = (s[2] >> 32) | ((s[3] & 0xFFFFFFFFULL) << 32);
            out[idx].addr_lo = (uint32_t)(s[3] >> 32);
        }
    }
}



__global__ void __launch_bounds__(128, 5) grind_createx_kernel(DevTables tbl, uint32_t pfx_idx, uint32_t base_n, uint32_t steps_per_thread, uint32_t min_bits, FoundHit *out, uint32_t *out_count, uint32_t max_out) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t start_n = base_n + tid * steps_per_thread;
    uint32_t fast_min = min_bits < 32U ? min_bits : 32U;
    uint32_t fast_mask = fast_min == 0U ? 0U : __byte_perm(0xFFFFFFFFU << (32U - fast_min), 0, 0x0123);
    uint32_t fmask_e, fmask_o;
    pack_bi(((uint64_t)fast_mask) << 32, fmask_e, fmask_o);
    uint32_t a0e,a0o,a1e,a1o,a2e,a2o,a3e,a3o,a4e,a4o,a5e,a5o,a6e,a6o;
    pack_bi(tbl.a[0],a0e,a0o); pack_bi(tbl.a[1],a1e,a1o); pack_bi(tbl.a[2],a2e,a2o);
    pack_bi(tbl.a[3],a3e,a3o); pack_bi(tbl.a[4],a4e,a4o); pack_bi(tbl.a[5],a5e,a5o); pack_bi(tbl.a[6],a6e,a6o);
    uint32_t a7_lo_prep = prep_to_bi_32((uint32_t)tbl.a[7]);
    uint32_t c0e = a0e ^ a5e, c0o = a0o ^ a5o;
    uint32_t c1e = a1e ^ a6e, c1o = a1o ^ a6o ^ 0x80000000U;
    uint32_t c3e = a3e ^ 1U,  c3o = a3o;
    uint32_t c4e = a4e,       c4o = a4o;
    uint32_t d0e = c4e ^ rotl32_c<1>(c1o), d0o = c4o ^ c1e;
    uint32_t d2e = c1e ^ rotl32_c<1>(c3o), d2o = c1o ^ c3e;
    uint32_t d4e = c3e ^ rotl32_c<1>(c0o), d4o = c3o ^ c0e;

    uint32_t tb0e,tb0o, tb1e,tb1o, tb2loe,tb2loo, tb6hie,tb6hio, tb7e,tb7o, tb8e,tb8o, tb9e,tb9o, tb10e,tb10o;
    pack_bi(tbl.b[0], tb0e, tb0o); pack_bi(tbl.b[1], tb1e, tb1o);
    pack_bi(tbl.b[2] & 0x000000FFFFFFFFFFULL, tb2loe, tb2loo);
    pack_bi(tbl.b[6] & 0xFFFFFF0000000000ULL, tb6hie, tb6hio);
    pack_bi(tbl.b[7], tb7e, tb7o); pack_bi(tbl.b[8], tb8e, tb8o);
    pack_bi(tbl.b[9], tb9e, tb9o); pack_bi(tbl.b[10], tb10e, tb10o);

    for (uint32_t i = 0; i < steps_per_thread; i++) {
        uint32_t n = start_n + i;
        uint32_t se[25], so[25];

        /* Stage 1 Pruned Round 0 (only 9 nonzero lanes + PAD, row-by-row to minimize register pressure) */
        {
            uint32_t t1 = prep_to_bi_32(n);
            uint32_t a7e = __byte_perm(a7_lo_prep, t1, 0x6420);
            uint32_t a7o = __byte_perm(a7_lo_prep, t1, 0x7531);
            uint32_t c2e = a2e ^ a7e, c2o = a2o ^ a7o;
            uint32_t d1e = c0e ^ rotl32_c<1>(c2o), d1o = c0o ^ c2e;
            uint32_t d3e = c2e ^ rotl32_c<1>(c4o), d3o = c2o ^ c4e;

            uint32_t b0e,b0o, b1e,b1o, b2e,b2o, b3e,b3o, b4e,b4o;
            b0e = a0e ^ d0e; b0o = a0o ^ d0o;
            rotl_bi<44>(a6e ^ d1e, a6o ^ d1o, b1e, b1o); rotl_bi<43>(d2e, d2o, b2e, b2o);
            rotl_bi<21>(d3e, d3o, b3e, b3o);             rotl_bi<14>(d4e, d4o, b4e, b4o);
            se[0]=lop3_32<0xD2>(b0e,b1e,b2e)^1U; se[1]=lop3_32<0xD2>(b1e,b2e,b3e); se[2]=lop3_32<0xD2>(b2e,b3e,b4e); se[3]=lop3_32<0xD2>(b3e,b4e,b0e); se[4]=lop3_32<0xD2>(b4e,b0e,b1e);
            so[0]=lop3_32<0xD2>(b0o,b1o,b2o);    so[1]=lop3_32<0xD2>(b1o,b2o,b3o); so[2]=lop3_32<0xD2>(b2o,b3o,b4o); so[3]=lop3_32<0xD2>(b3o,b4o,b0o); so[4]=lop3_32<0xD2>(b4o,b0o,b1o);

            rotl_bi<28>(a3e ^ d3e, a3o ^ d3o, b0e, b0o); rotl_bi<20>(d4e, d4o, b1e, b1o);
            rotl_bi<3> (d0e, d0o, b2e, b2o);             rotl_bi<45>(d1e, 0x80000000U ^ d1o, b3e, b3o);
            rotl_bi<61>(d2e, d2o, b4e, b4o);
            se[5]=lop3_32<0xD2>(b0e,b1e,b2e); se[6]=lop3_32<0xD2>(b1e,b2e,b3e); se[7]=lop3_32<0xD2>(b2e,b3e,b4e); se[8]=lop3_32<0xD2>(b3e,b4e,b0e); se[9]=lop3_32<0xD2>(b4e,b0e,b1e);
            so[5]=lop3_32<0xD2>(b0o,b1o,b2o); so[6]=lop3_32<0xD2>(b1o,b2o,b3o); so[7]=lop3_32<0xD2>(b2o,b3o,b4o); so[8]=lop3_32<0xD2>(b3o,b4o,b0o); so[9]=lop3_32<0xD2>(b4o,b0o,b1o);

            rotl_bi<1> (a1e ^ d1e, a1o ^ d1o, b0e, b0o); rotl_bi<6> (a7e ^ d2e, a7o ^ d2o, b1e, b1o);
            rotl_bi<25>(d3e, d3o, b2e, b2o);             rotl_bi<8> (d4e, d4o, b3e, b3o);
            rotl_bi<18>(d0e, d0o, b4e, b4o);
            se[10]=lop3_32<0xD2>(b0e,b1e,b2e); se[11]=lop3_32<0xD2>(b1e,b2e,b3e); se[12]=lop3_32<0xD2>(b2e,b3e,b4e); se[13]=lop3_32<0xD2>(b3e,b4e,b0e); se[14]=lop3_32<0xD2>(b4e,b0e,b1e);
            so[10]=lop3_32<0xD2>(b0o,b1o,b2o); so[11]=lop3_32<0xD2>(b1o,b2o,b3o); so[12]=lop3_32<0xD2>(b2o,b3o,b4o); so[13]=lop3_32<0xD2>(b3o,b4o,b0o); so[14]=lop3_32<0xD2>(b4o,b0o,b1o);

            rotl_bi<27>(a4e ^ d4e, a4o ^ d4o, b0e, b0o); rotl_bi<36>(a5e ^ d0e, a5o ^ d0o, b1e, b1o);
            rotl_bi<10>(d1e, d1o, b2e, b2o);             rotl_bi<15>(d2e, d2o, b3e, b3o);
            rotl_bi<56>(d3e, d3o, b4e, b4o);
            se[15]=lop3_32<0xD2>(b0e,b1e,b2e); se[16]=lop3_32<0xD2>(b1e,b2e,b3e); se[17]=lop3_32<0xD2>(b2e,b3e,b4e); se[18]=lop3_32<0xD2>(b3e,b4e,b0e); se[19]=lop3_32<0xD2>(b4e,b0e,b1e);
            so[15]=lop3_32<0xD2>(b0o,b1o,b2o); so[16]=lop3_32<0xD2>(b1o,b2o,b3o); so[17]=lop3_32<0xD2>(b2o,b3o,b4o); so[18]=lop3_32<0xD2>(b3o,b4o,b0o); so[19]=lop3_32<0xD2>(b4o,b0o,b1o);

            rotl_bi<62>(a2e ^ d2e, a2o ^ d2o, b0e, b0o); rotl_bi<55>(1U ^ d3e, d3o, b1e, b1o);
            rotl_bi<39>(d4e, d4o, b2e, b2o);             rotl_bi<41>(d0e, d0o, b3e, b3o);
            rotl_bi<2> (d1e, d1o, b4e, b4o);
            se[20]=lop3_32<0xD2>(b0e,b1e,b2e); se[21]=lop3_32<0xD2>(b1e,b2e,b3e); se[22]=lop3_32<0xD2>(b2e,b3e,b4e); se[23]=lop3_32<0xD2>(b3e,b4e,b0e); se[24]=lop3_32<0xD2>(b4e,b0e,b1e);
            so[20]=lop3_32<0xD2>(b0o,b1o,b2o); so[21]=lop3_32<0xD2>(b1o,b2o,b3o); so[22]=lop3_32<0xD2>(b2o,b3o,b4o); so[23]=lop3_32<0xD2>(b3o,b4o,b0o); so[24]=lop3_32<0xD2>(b4o,b0o,b1o);
        }
        unroll_rounds_ce<1, 23>(se, so);

        /* Stage 1 Pruned Round 23 (row 0 g0..g3 only) + direct BI splice into Stage 2 */
        uint32_t s2_in_e, s2_in_o, s3_in_e, s3_in_o, s4_in_e, s4_in_o, s5_in_e, s5_in_o, s6_in_e, s6_in_o;
        {
            uint32_t tc0e = lop3_32<0x96>(lop3_32<0x96>(se[0], se[5], se[10]), se[15], se[20]);
            uint32_t tc1e = lop3_32<0x96>(lop3_32<0x96>(se[1], se[6], se[11]), se[16], se[21]);
            uint32_t tc2e = lop3_32<0x96>(lop3_32<0x96>(se[2], se[7], se[12]), se[17], se[22]);
            uint32_t tc3e = lop3_32<0x96>(lop3_32<0x96>(se[3], se[8], se[13]), se[18], se[23]);
            uint32_t tc4e = lop3_32<0x96>(lop3_32<0x96>(se[4], se[9], se[14]), se[19], se[24]);
            uint32_t tc0o = lop3_32<0x96>(lop3_32<0x96>(so[0], so[5], so[10]), so[15], so[20]);
            uint32_t tc1o = lop3_32<0x96>(lop3_32<0x96>(so[1], so[6], so[11]), so[16], so[21]);
            uint32_t tc2o = lop3_32<0x96>(lop3_32<0x96>(so[2], so[7], so[12]), so[17], so[22]);
            uint32_t tc3o = lop3_32<0x96>(lop3_32<0x96>(so[3], so[8], so[13]), so[18], so[23]);
            uint32_t tc4o = lop3_32<0x96>(lop3_32<0x96>(so[4], so[9], so[14]), so[19], so[24]);

            uint32_t rb0e = lop3_32<0x96>(se[0], tc4e, rotl32_c<1>(tc1o));
            uint32_t rb0o = lop3_32<0x96>(so[0], tc4o, tc1e);
            uint32_t rb1e,rb1o, rb2e,rb2o, rb3e,rb3o, rb4e,rb4o;
            rotl_bi<44>(lop3_32<0x96>(se[6],  tc0e, rotl32_c<1>(tc2o)), lop3_32<0x96>(so[6],  tc0o, tc2e), rb1e, rb1o);
            rotl_bi<43>(lop3_32<0x96>(se[12], tc1e, rotl32_c<1>(tc3o)), lop3_32<0x96>(so[12], tc1o, tc3e), rb2e, rb2o);
            rotl_bi<21>(lop3_32<0x96>(se[18], tc2e, rotl32_c<1>(tc4o)), lop3_32<0x96>(so[18], tc2o, tc4e), rb3e, rb3o);
            rotl_bi<14>(lop3_32<0x96>(se[24], tc3e, rotl32_c<1>(tc0o)), lop3_32<0x96>(so[24], tc3o, tc0e), rb4e, rb4o);

            uint32_t g0e = lop3_32<0xD2>(rb0e, rb1e, rb2e);
            uint32_t g0o = lop3_32<0xD2>(rb0o, rb1o, rb2o) ^ 0x80008082U;
            uint32_t g1e = lop3_32<0xD2>(rb1e, rb2e, rb3e), g1o = lop3_32<0xD2>(rb1o, rb2o, rb3o);
            uint32_t g2e = lop3_32<0xD2>(rb2e, rb3e, rb4e), g2o = lop3_32<0xD2>(rb2o, rb3o, rb4o);
            uint32_t g3e = lop3_32<0xD2>(rb3e, rb4e, rb0e), g3o = lop3_32<0xD2>(rb3o, rb4o, rb0o);

            s2_in_e = tb2loe | (g0e << 20);       s2_in_o = tb2loo | (g0o << 20);
            s3_in_e = __funnelshift_r(g0e,g1e,12); s3_in_o = __funnelshift_r(g0o,g1o,12);
            s4_in_e = __funnelshift_r(g1e,g2e,12); s4_in_o = __funnelshift_r(g1o,g2o,12);
            s5_in_e = __funnelshift_r(g2e,g3e,12); s5_in_o = __funnelshift_r(g2o,g3o,12);
            s6_in_e = (g3e >> 12) | tb6hie;       s6_in_o = (g3o >> 12) | tb6hio;
        }

        /* Stage 2 Pruned Round 0 (row-by-row to minimize register pressure) */
        {

            uint32_t c2_0e = lop3_32<0x96>(tb0e, s5_in_e, tb10e), c2_0o = lop3_32<0x96>(tb0o, s5_in_o, tb10o);
            uint32_t c2_1e = tb1e ^ s6_in_e,                      c2_1o = lop3_32<0x96>(tb1o, s6_in_o, 0x80000000U);
            uint32_t c2_2e = s2_in_e ^ tb7e,                      c2_2o = s2_in_o ^ tb7o;
            uint32_t c2_3e = s3_in_e ^ tb8e,                      c2_3o = s3_in_o ^ tb8o;
            uint32_t c2_4e = s4_in_e ^ tb9e,                      c2_4o = s4_in_o ^ tb9o;

            uint32_t d2_0e = c2_4e ^ rotl32_c<1>(c2_1o), d2_0o = c2_4o ^ c2_1e;
            uint32_t d2_1e = c2_0e ^ rotl32_c<1>(c2_2o), d2_1o = c2_0o ^ c2_2e;
            uint32_t d2_2e = c2_1e ^ rotl32_c<1>(c2_3o), d2_2o = c2_1o ^ c2_3e;
            uint32_t d2_3e = c2_2e ^ rotl32_c<1>(c2_4o), d2_3o = c2_2o ^ c2_4e;
            uint32_t d2_4e = c2_3e ^ rotl32_c<1>(c2_0o), d2_4o = c2_3o ^ c2_0e;

            uint32_t q0e,q0o, q1e,q1o, q2e,q2o, q3e,q3o, q4e,q4o;
            q0e = tb0e ^ d2_0e; q0o = tb0o ^ d2_0o;
            rotl_bi<44>(s6_in_e ^ d2_1e, s6_in_o ^ d2_1o, q1e, q1o);
            rotl_bi<43>(d2_2e, d2_2o, q2e, q2o); rotl_bi<21>(d2_3e, d2_3o, q3e, q3o); rotl_bi<14>(d2_4e, d2_4o, q4e, q4o);
            se[0]=lop3_32<0xD2>(q0e,q1e,q2e)^1U; se[1]=lop3_32<0xD2>(q1e,q2e,q3e); se[2]=lop3_32<0xD2>(q2e,q3e,q4e); se[3]=lop3_32<0xD2>(q3e,q4e,q0e); se[4]=lop3_32<0xD2>(q4e,q0e,q1e);
            so[0]=lop3_32<0xD2>(q0o,q1o,q2o);    so[1]=lop3_32<0xD2>(q1o,q2o,q3o); so[2]=lop3_32<0xD2>(q2o,q3o,q4o); so[3]=lop3_32<0xD2>(q3o,q4o,q0o); so[4]=lop3_32<0xD2>(q4o,q0o,q1o);

            rotl_bi<28>(s3_in_e ^ d2_3e, s3_in_o ^ d2_3o, q0e, q0o);
            rotl_bi<20>(tb9e ^ d2_4e, tb9o ^ d2_4o, q1e, q1o);
            rotl_bi<3> (tb10e ^ d2_0e, tb10o ^ d2_0o, q2e, q2o);
            rotl_bi<45>(d2_1e, 0x80000000U ^ d2_1o, q3e, q3o);
            rotl_bi<61>(d2_2e, d2_2o, q4e, q4o);
            se[5]=lop3_32<0xD2>(q0e,q1e,q2e); se[6]=lop3_32<0xD2>(q1e,q2e,q3e); se[7]=lop3_32<0xD2>(q2e,q3e,q4e); se[8]=lop3_32<0xD2>(q3e,q4e,q0e); se[9]=lop3_32<0xD2>(q4e,q0e,q1e);
            so[5]=lop3_32<0xD2>(q0o,q1o,q2o); so[6]=lop3_32<0xD2>(q1o,q2o,q3o); so[7]=lop3_32<0xD2>(q2o,q3o,q4o); so[8]=lop3_32<0xD2>(q3o,q4o,q0o); so[9]=lop3_32<0xD2>(q4o,q0o,q1o);

            rotl_bi<1> (tb1e ^ d2_1e, tb1o ^ d2_1o, q0e, q0o);
            rotl_bi<6> (tb7e ^ d2_2e, tb7o ^ d2_2o, q1e, q1o);
            rotl_bi<25>(d2_3e, d2_3o, q2e, q2o); rotl_bi<8>(d2_4e, d2_4o, q3e, q3o); rotl_bi<18>(d2_0e, d2_0o, q4e, q4o);
            se[10]=lop3_32<0xD2>(q0e,q1e,q2e); se[11]=lop3_32<0xD2>(q1e,q2e,q3e); se[12]=lop3_32<0xD2>(q2e,q3e,q4e); se[13]=lop3_32<0xD2>(q3e,q4e,q0e); se[14]=lop3_32<0xD2>(q4e,q0e,q1e);
            so[10]=lop3_32<0xD2>(q0o,q1o,q2o); so[11]=lop3_32<0xD2>(q1o,q2o,q3o); so[12]=lop3_32<0xD2>(q2o,q3o,q4o); so[13]=lop3_32<0xD2>(q3o,q4o,q0o); so[14]=lop3_32<0xD2>(q4o,q0o,q1o);

            rotl_bi<27>(s4_in_e ^ d2_4e, s4_in_o ^ d2_4o, q0e, q0o);
            rotl_bi<36>(s5_in_e ^ d2_0e, s5_in_o ^ d2_0o, q1e, q1o);
            rotl_bi<10>(d2_1e, d2_1o, q2e, q2o); rotl_bi<15>(d2_2e, d2_2o, q3e, q3o); rotl_bi<56>(d2_3e, d2_3o, q4e, q4o);
            se[15]=lop3_32<0xD2>(q0e,q1e,q2e); se[16]=lop3_32<0xD2>(q1e,q2e,q3e); se[17]=lop3_32<0xD2>(q2e,q3e,q4e); se[18]=lop3_32<0xD2>(q3e,q4e,q0e); se[19]=lop3_32<0xD2>(q4e,q0e,q1e);
            so[15]=lop3_32<0xD2>(q0o,q1o,q2o); so[16]=lop3_32<0xD2>(q1o,q2o,q3o); so[17]=lop3_32<0xD2>(q2o,q3o,q4o); so[18]=lop3_32<0xD2>(q3o,q4o,q0o); so[19]=lop3_32<0xD2>(q4o,q0o,q1o);

            rotl_bi<62>(s2_in_e ^ d2_2e, s2_in_o ^ d2_2o, q0e, q0o);
            rotl_bi<55>(tb8e ^ d2_3e, tb8o ^ d2_3o, q1e, q1o);
            rotl_bi<39>(d2_4e, d2_4o, q2e, q2o); rotl_bi<41>(d2_0e, d2_0o, q3e, q3o); rotl_bi<2>(d2_1e, d2_1o, q4e, q4o);
            se[20]=lop3_32<0xD2>(q0e,q1e,q2e); se[21]=lop3_32<0xD2>(q1e,q2e,q3e); se[22]=lop3_32<0xD2>(q2e,q3e,q4e); se[23]=lop3_32<0xD2>(q3e,q4e,q0e); se[24]=lop3_32<0xD2>(q4e,q0e,q1e);
            so[20]=lop3_32<0xD2>(q0o,q1o,q2o); so[21]=lop3_32<0xD2>(q1o,q2o,q3o); so[22]=lop3_32<0xD2>(q2o,q3o,q4o); so[23]=lop3_32<0xD2>(q3o,q4o,q0o); so[24]=lop3_32<0xD2>(q4o,q0o,q1o);
        }
        unroll_rounds_ce<1, 23>(se, so);

        /* Stage 2 Pruned Round 23 (row 0 p1..p3 only) + direct BI splice into Stage 3 */
        uint32_t s0e, s0o, s1e_in, s1o_in, bs2e, bs2o;
        {
            uint32_t tc0e = lop3_32<0x96>(lop3_32<0x96>(se[0], se[5], se[10]), se[15], se[20]);
            uint32_t tc1e = lop3_32<0x96>(lop3_32<0x96>(se[1], se[6], se[11]), se[16], se[21]);
            uint32_t tc2e = lop3_32<0x96>(lop3_32<0x96>(se[2], se[7], se[12]), se[17], se[22]);
            uint32_t tc3e = lop3_32<0x96>(lop3_32<0x96>(se[3], se[8], se[13]), se[18], se[23]);
            uint32_t tc4e = lop3_32<0x96>(lop3_32<0x96>(se[4], se[9], se[14]), se[19], se[24]);
            uint32_t tc0o = lop3_32<0x96>(lop3_32<0x96>(so[0], so[5], so[10]), so[15], so[20]);
            uint32_t tc1o = lop3_32<0x96>(lop3_32<0x96>(so[1], so[6], so[11]), so[16], so[21]);
            uint32_t tc2o = lop3_32<0x96>(lop3_32<0x96>(so[2], so[7], so[12]), so[17], so[22]);
            uint32_t tc3o = lop3_32<0x96>(lop3_32<0x96>(so[3], so[8], so[13]), so[18], so[23]);
            uint32_t tc4o = lop3_32<0x96>(lop3_32<0x96>(so[4], so[9], so[14]), so[19], so[24]);

            uint32_t rb0e = lop3_32<0x96>(se[0], tc4e, rotl32_c<1>(tc1o));
            uint32_t rb0o = lop3_32<0x96>(so[0], tc4o, tc1e);
            uint32_t rb1e,rb1o, rb2e,rb2o, rb3e,rb3o, rb4e,rb4o;
            rotl_bi<44>(lop3_32<0x96>(se[6],  tc0e, rotl32_c<1>(tc2o)), lop3_32<0x96>(so[6],  tc0o, tc2e), rb1e, rb1o);
            rotl_bi<43>(lop3_32<0x96>(se[12], tc1e, rotl32_c<1>(tc3o)), lop3_32<0x96>(so[12], tc1o, tc3e), rb2e, rb2o);
            rotl_bi<21>(lop3_32<0x96>(se[18], tc2e, rotl32_c<1>(tc4o)), lop3_32<0x96>(so[18], tc2o, tc4e), rb3e, rb3o);
            rotl_bi<14>(lop3_32<0x96>(se[24], tc3e, rotl32_c<1>(tc0o)), lop3_32<0x96>(so[24], tc3o, tc0e), rb4e, rb4o);

            uint32_t p1e = lop3_32<0xD2>(rb1e, rb2e, rb3e), p1o = lop3_32<0xD2>(rb1o, rb2o, rb3o);
            uint32_t p2e = lop3_32<0xD2>(rb2e, rb3e, rb4e), p2o = lop3_32<0xD2>(rb2o, rb3o, rb4o);
            uint32_t p3e = lop3_32<0xD2>(rb3e, rb4e, rb0e), p3o = lop3_32<0xD2>(rb3o, rb4o, rb0o);

            s0e = (__byte_perm(p1e, p2e, 0x4320) & 0xFFFFFF00U) | 0x0000006eU;
            s0o = (__byte_perm(p1o, p2o, 0x4320) & 0xFFFFFF00U) | 0x00000089U;
            s1e_in = __byte_perm(p2e, p3e, 0x4321);
            s1o_in = __byte_perm(p2o, p3o, 0x4321);
            bs2e = p3e >> 8;
            bs2o = p3o >> 8;
        }
        uint32_t d0e = rotl32_c<1>(s1o_in ^ 0x80000000U), d0o = s1e_in;
        uint32_t d4e = rotl32_c<1>(s0o), d4o = s0e;
        keccak_round0_sparse_bi(se, so, s0e, s0o, s1e_in, s1o_in, bs2e | 0x11000000U, bs2o, false, d0e, d0o, d4e, d4o);
        uint32_t s1e, s1o;
        keccak_f1600_s1_after_r0_bi_unroll(se, so, s1e, s1o);

        if (__builtin_expect(((s1e & fmask_e) | (s1o & fmask_o)) == 0U, 0)) {
            record_createx_hit(s0e, s0o, s1e_in, s1o_in, bs2e, bs2o, n, pfx_idx, min_bits, out, out_count, max_out);
        }
    }
}

__global__ void grind_market_kernel(DevTables tbl, uint32_t pfx_idx, uint32_t base_n, uint32_t steps_per_thread, uint32_t nonce_max, uint32_t min_bits, FoundHit *out, uint32_t *out_count, uint32_t max_out) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t start_n = base_n + tid * steps_per_thread;
    uint64_t tm6_base = tbl.a[6] & 0xFFFFFF00000000FFULL;
    uint32_t fast_min = min_bits < 32U ? min_bits : 32U;
    uint32_t fast_mask = fast_min == 0U ? 0U : __byte_perm(0xFFFFFFFFU << (32U - fast_min), 0, 0x0123);
    uint32_t fmask_e, fmask_o;
    pack_bi(((uint64_t)fast_mask) << 32, fmask_e, fmask_o);

    for (uint32_t i = 0; i < steps_per_thread; i++) {
        uint32_t n = start_n + i;
        uint32_t se[25], so[25];

        #pragma unroll
        for (int k = 0; k < 11; k++) pack_bi(tbl.a[k], se[k], so[k]);
        pack_bi(tm6_base | ((uint64_t)n << 8), se[6], so[6]);
        #pragma unroll
        for (int k = 11; k < 25; k++) { se[k] = 0U; so[k] = 0U; }
        se[16] = 0U; so[16] = 0x80000000U;
        keccak_f1600_bi(se, so);

        uint64_t bs0_d6, bs1, bs2;
        {
            uint64_t p1 = unpack_bi(se[1], so[1]), p2 = unpack_bi(se[2], so[2]), p3 = unpack_bi(se[3], so[3]);
            bs0_d6 = 0x94d6ULL | ((p1 >> 32) << 16) | (p2 << 48);
            bs1    = (p2 >> 16) | (p3 << 48);
            bs2    = (p3 >> 16);
        }
        uint64_t d0     = rotl64_d(bs1 ^ 0x8000000000000000ULL, 1);
        uint64_t d4_lo  = rotl64_d(bs0_d6, 1);

        uint32_t bs0e, bs0o, bs1e, bs1o, bs2e, bs2o, d0e, d0o, d4loe, d4loo;
        pack_bi(bs0_d6, bs0e, bs0o); pack_bi(bs1, bs1e, bs1o); pack_bi(bs2, bs2e, bs2o);
        pack_bi(d0, d0e, d0o); pack_bi(d4_lo, d4loe, d4loo);

        uint32_t best_bits = 0;
        uint32_t best_nonce = 0;

        uint32_t max_k1 = nonce_max < 126U ? (nonce_max + 1U) : 127U;
        uint32_t c1e_in = bs1e, c1o_in = bs1o ^ 0x80000000U;
        R0HoistBI h_lo = make_r0_hoist_bi(bs0e, bs0o, c1e_in, c1o_in, false, d0e, d0o, d4loe, d4loo);
        for (uint32_t k = 1U; k <= max_k1; k++) {
            keccak_round0_hoisted_bi(se, so, h_lo, bs0e, bs0o, bs1e, bs1o, bs2e | D_BI_K1_E[k], bs2o | D_BI_K1_O[k], c1e_in, c1o_in, false);
            uint32_t s1e, s1o;
            keccak_f1600_s1_after_r0_bi(se, so, s1e, s1o);
            if (__builtin_expect(((s1e & fmask_e) | (s1o & fmask_o)) == 0U, 0)) {
                uint32_t bits = eval_bits_only(bs0_d6, bs1, bs2, k - 1U);
                if (bits >= min_bits && bits > best_bits) { best_bits = bits; best_nonce = k - 1U; }
            }
        }
        if (nonce_max >= 127U) {
            uint32_t bs0_hi_e = bs0e ^ 1U, bs0_hi_o = bs0o;
            uint32_t d4hie = d4loe ^ 1U, d4hio = d4loo ^ 1U;
            R0HoistBI h_hi = make_r0_hoist_bi(bs0_hi_e, bs0_hi_o, c1e_in, c1o_in, true, d0e, d0o, d4hie, d4hio);
            uint32_t max_k2 = nonce_max + 1U;
            for (uint32_t k = 128U; k <= max_k2; k++) {
                keccak_round0_hoisted_bi(se, so, h_hi, bs0_hi_e, bs0_hi_o, bs1e, bs1o, bs2e | D_BI_K2_E[k], bs2o | D_BI_K2_O[k], c1e_in, c1o_in, true);
                uint32_t s1e, s1o;
                keccak_f1600_s1_after_r0_bi(se, so, s1e, s1o);
                if (__builtin_expect(((s1e & fmask_e) | (s1o & fmask_o)) == 0U, 0)) {
                    uint32_t bits = eval_bits_only(bs0_d6, bs1, bs2, k - 1U);
                    if (bits >= min_bits && bits > best_bits) { best_bits = bits; best_nonce = k - 1U; }
                }
            }
        }

        if (__builtin_expect(best_bits >= min_bits, 0)) {
            record_market_hit(bs0_d6, bs1, bs2, n, pfx_idx, best_bits, best_nonce, out, out_count, max_out);
        }
    }
}

static void init_bi_tables(void) {
    uint32_t k1e[256] = {0}, k1o[256] = {0}, k2e[256] = {0}, k2o[256] = {0};
    for (int k = 0; k < 256; k++) {
        pack_bi(((uint64_t)k << 48) | (1ULL << 56), k1e[k], k1o[k]);
        pack_bi((0x81ULL << 48) | ((uint64_t)k << 56), k2e[k], k2o[k]);
    }
    cudaMemcpyToSymbol(D_BI_K1_E, k1e, sizeof(k1e));
    cudaMemcpyToSymbol(D_BI_K1_O, k1o, sizeof(k1o));
    cudaMemcpyToSymbol(D_BI_K2_E, k2e, sizeof(k2e));
    cudaMemcpyToSymbol(D_BI_K2_O, k2o, sizeof(k2o));
}
static int hex2bytes(const char *hex, uint8_t *out, int expected_len) {
    if (strncmp(hex, "0x", 2) == 0 || strncmp(hex, "0X", 2) == 0) hex += 2;
    if ((int)strlen(hex) != expected_len * 2) return -1;
    for (int i = 0; i < expected_len; i++) {
        unsigned int v = 0;
        if (sscanf(hex + 2 * i, "%02x", &v) != 1) return -1;
        out[i] = (uint8_t)v;
    }
    return 0;
}

static inline uint64_t rotl64_h(uint64_t x, int n) { return (x << n) | (x >> (64 - n)); }

static void keccak_f1600_host(uint64_t s[25]) {
    for (int r = 0; r < 24; r++) {
        uint64_t c0=s[0]^s[5]^s[10]^s[15]^s[20], c1=s[1]^s[6]^s[11]^s[16]^s[21], c2=s[2]^s[7]^s[12]^s[17]^s[22], c3=s[3]^s[8]^s[13]^s[18]^s[23], c4=s[4]^s[9]^s[14]^s[19]^s[24];
        uint64_t d0=c4^rotl64_h(c1,1), d1=c0^rotl64_h(c2,1), d2=c1^rotl64_h(c3,1), d3=c2^rotl64_h(c4,1), d4=c3^rotl64_h(c0,1);
        uint64_t b00=s[0]^d0, b01=rotl64_h(s[6]^d1,44), b02=rotl64_h(s[12]^d2,43), b03=rotl64_h(s[18]^d3,21), b04=rotl64_h(s[24]^d4,14);
        uint64_t b05=rotl64_h(s[3]^d3,28), b06=rotl64_h(s[9]^d4,20), b07=rotl64_h(s[10]^d0,3), b08=rotl64_h(s[16]^d1,45), b09=rotl64_h(s[22]^d2,61);
        uint64_t b10=rotl64_h(s[1]^d1,1), b11=rotl64_h(s[7]^d2,6), b12=rotl64_h(s[13]^d3,25), b13=rotl64_h(s[19]^d4,8), b14=rotl64_h(s[20]^d0,18);
        uint64_t b15=rotl64_h(s[4]^d4,27), b16=rotl64_h(s[5]^d0,36), b17=rotl64_h(s[11]^d1,10), b18=rotl64_h(s[17]^d2,15), b19=rotl64_h(s[23]^d3,56);
        uint64_t b20=rotl64_h(s[2]^d2,62), b21=rotl64_h(s[8]^d3,55), b22=rotl64_h(s[14]^d4,39), b23=rotl64_h(s[15]^d0,41), b24=rotl64_h(s[21]^d1,2);
        s[0]=b00^((~b01)&b02)^H_RC[r]; s[1]=b01^((~b02)&b03); s[2]=b02^((~b03)&b04); s[3]=b03^((~b04)&b00); s[4]=b04^((~b00)&b01);
        s[5]=b05^((~b06)&b07); s[6]=b06^((~b07)&b08); s[7]=b07^((~b08)&b09); s[8]=b08^((~b09)&b05); s[9]=b09^((~b05)&b06);
        s[10]=b10^((~b11)&b12); s[11]=b11^((~b12)&b13); s[12]=b12^((~b13)&b14); s[13]=b13^((~b14)&b10); s[14]=b14^((~b10)&b11);
        s[15]=b15^((~b16)&b17); s[16]=b16^((~b17)&b18); s[17]=b17^((~b18)&b19); s[18]=b18^((~b19)&b15); s[19]=b19^((~b15)&b16);
        s[20]=b20^((~b21)&b22); s[21]=b21^((~b22)&b23); s[22]=b22^((~b23)&b24); s[23]=b23^((~b24)&b20); s[24]=b24^((~b20)&b21);
    }
}

static uint8_t g_market_proxy_hash[32];

static void init_market_proxy_hash(void) {
    static const uint8_t mkt_init[49] = {
        0x60,0x28,0x80,0x60,0x09,0x3d,0x39,0x3d,0xf3,0x60,0x01,0x60,0x05,0x81,0x36,0x03,
        0x34,0x34,0x84,0x34,0x36,0x34,0x34,0x37,0x6d,0x01,0xe4,0xa8,0x2b,0x33,0x37,0x3d,
        0xe1,0x33,0x4e,0x7d,0x8f,0x48,0x79,0x5a,0xf4,0x92,0x47,0xf0,0x34,0x52,0x1b,0x34,0xf3
    };
    uint8_t blk[200] = {0};
    memcpy(blk, mkt_init, sizeof(mkt_init));
    blk[sizeof(mkt_init)] ^= 0x01;
    blk[135] ^= 0x80;
    uint64_t s[25];
    memcpy(s, blk, 200);
    keccak_f1600_host(s);
    memcpy(g_market_proxy_hash, s, 32);
}

static void init_tables_createx(const uint8_t dep[20], const uint8_t cx[20], uint16_t day, const uint8_t prefix[5], DevTables *tbl) {
    memset(tbl, 0, sizeof(*tbl));
    uint8_t b1[72] = {0};
    memcpy(b1 + 12, dep, 20);
    memcpy(b1 + 32, dep, 20);
    b1[52] = 0x00;
    b1[53] = (uint8_t)((day >> 8) & 0xff);
    b1[54] = (uint8_t)(day & 0xff);
    memcpy(b1 + 55, prefix, 5);
    b1[64] = 0x01;
    memcpy(tbl->a, b1, 72);

    static const uint8_t proxy_init_hash[32] = {
        0x21,0xc3,0x5d,0xbe,0x1b,0x34,0x4a,0x24,0x88,0xcf,0x33,0x21,0xd6,0xce,0x54,0x2f,
        0x8e,0x9f,0x30,0x55,0x44,0xff,0x09,0xe4,0x99,0x3a,0x62,0x31,0x9a,0x49,0x7c,0x1f
    };
    uint8_t b2[88] = {0};
    b2[0] = 0xff;
    memcpy(b2 + 1, cx, 20);
    memcpy(b2 + 53, proxy_init_hash, 32);
    b2[85] = 0x01;
    memcpy(tbl->b, b2, 88);
}

static void init_tables_market(const uint8_t shop[20], const uint8_t mkt[20], uint16_t day, const uint8_t prefix[5], DevTables *tbl) {
    memset(tbl, 0, sizeof(*tbl));
    uint8_t b1[88] = {0};
    b1[0] = 0xff;
    memcpy(b1 + 1, mkt, 20);
    memcpy(b1 + 21, shop, 20);
    b1[41] = 0x00;
    b1[42] = (uint8_t)((day >> 8) & 0xff);
    b1[43] = (uint8_t)(day & 0xff);
    memcpy(b1 + 44, prefix, 5);
    memcpy(b1 + 53, g_market_proxy_hash, 32);
    b1[85] = 0x01;
    memcpy(tbl->a, b1, 88);
}

static void random_prefix(uint8_t prefix[5]) {
    FILE *ur = fopen("/dev/urandom", "rb");
    if (ur) {
        if (fread(prefix, 1, 5, ur) != 5) {
            srand((unsigned)time(NULL) ^ (unsigned)getpid());
            for (int i = 0; i < 5; i++) prefix[i] = (uint8_t)(rand() & 0xff);
        }
        fclose(ur);
    } else {
        srand((unsigned)time(NULL) ^ (unsigned)getpid());
        for (int i = 0; i < 5; i++) prefix[i] = (uint8_t)(rand() & 0xff);
    }
}

static int run_self_tests(const uint8_t dep[20], const uint8_t cx[20], const uint8_t shop[20], const uint8_t mkt[20]) {
    FoundHit *d_out; uint32_t *d_cnt;
    cudaMalloc(&d_out, sizeof(FoundHit) * 16);
    cudaMalloc(&d_cnt, sizeof(uint32_t));
    DevTables tbl{};

    /* 1) CreateX vector: bits=46 */
    uint8_t p[5] = {0xb1, 0x12, 0xea, 0xe1, 0xb6};
    uint32_t target_n = 0x12c14bbcU;
    init_tables_createx(dep, cx, 0x5125, p, &tbl);
    cudaMemset(d_cnt, 0, sizeof(uint32_t));
    grind_createx_kernel<<<1, 1>>>(tbl, 0, target_n, 1, 40, d_out, d_cnt, 16);
    cudaDeviceSynchronize();
    uint32_t cnt = 0; FoundHit hit{};
    cudaMemcpy(&cnt, d_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    if (cnt > 0) cudaMemcpy(&hit, d_out, sizeof(FoundHit), cudaMemcpyDeviceToHost);
    uint8_t addr[20];
    memcpy(addr, &hit.addr_hi, 8); memcpy(addr + 8, &hit.addr_mid, 8); memcpy(addr + 16, &hit.addr_lo, 4);
    printf("SELF_TEST_CREATEX cnt=%u bits=%u addr=0x", cnt, hit.bits);
    for (int i = 0; i < 20; i++) printf("%02x", addr[i]);
    printf("\n");
    if (cnt != 1 || hit.bits != 46U) return 1;

    /* 2) Market vector #1 (nonce=0): bits=50 */
    uint8_t p_m0[5] = {0xc6, 0x47, 0x4e, 0xf5, 0xd6};
    uint32_t target_nm0 = 0x71ac9afdU;
    init_tables_market(shop, mkt, 0x512e, p_m0, &tbl);
    cudaMemset(d_cnt, 0, sizeof(uint32_t));
    grind_market_kernel<<<1, 1>>>(tbl, 0, target_nm0, 1, 7, 40, d_out, d_cnt, 16);
    cudaDeviceSynchronize();
    cnt = 0; hit = FoundHit{};
    cudaMemcpy(&cnt, d_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    if (cnt > 0) cudaMemcpy(&hit, d_out, sizeof(FoundHit), cudaMemcpyDeviceToHost);
    memcpy(addr, &hit.addr_hi, 8); memcpy(addr + 8, &hit.addr_mid, 8); memcpy(addr + 16, &hit.addr_lo, 4);
    printf("SELF_TEST_MARKET_N0 cnt=%u bits=%u nonce=%u addr=0x", cnt, hit.bits, hit.nonce);
    for (int i = 0; i < 20; i++) printf("%02x", addr[i]);
    printf("\n");
    if (cnt != 1 || hit.bits != 50U || hit.nonce != 0U) return 1;

    /* 3) Market vector #2 (nonce=151 >= 127, 24-byte RLP path) */
    uint8_t p_m151[5] = {0x77, 0x77, 0x77, 0x77, 0x77};
    uint32_t target_nm151 = 0x0005ff1bU;
    init_tables_market(shop, mkt, 0x512e, p_m151, &tbl);
    cudaMemset(d_cnt, 0, sizeof(uint32_t));
    grind_market_kernel<<<1, 1>>>(tbl, 0, target_nm151, 1, 254, 26, d_out, d_cnt, 16);
    cudaDeviceSynchronize();
    cnt = 0; hit = FoundHit{};
    cudaMemcpy(&cnt, d_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    if (cnt > 0) cudaMemcpy(&hit, d_out, sizeof(FoundHit), cudaMemcpyDeviceToHost);
    memcpy(addr, &hit.addr_hi, 8); memcpy(addr + 8, &hit.addr_mid, 8); memcpy(addr + 16, &hit.addr_lo, 4);
    printf("SELF_TEST_MARKET_N151 cnt=%u bits=%u nonce=%u addr=0x", cnt, hit.bits, hit.nonce);
    for (int i = 0; i < 20; i++) printf("%02x", addr[i]);
    printf("\n");
    if (cnt != 1 || hit.bits < 27U || hit.nonce != 151U) return 1;

    cudaFree(d_out); cudaFree(d_cnt); cudaDeviceReset();
    return 0;
}

int main(int argc, char **argv) {
    signal(SIGTERM, on_sig);
    signal(SIGINT, on_sig);
    init_market_proxy_hash();
    init_bi_tables();

    const char *dep_hex = "68575b073de49a94e3e3acf6f3a0d6e3b66267c7";
    const char *cx_hex  = "ba5ed099633d3b313e4d5f7bdc1305d3c28ba5ed";
    const char *shop_hex = "00000000000785882df83d4cc6ed45c21eb1176c";
    const char *mkt_hex  = "000000000000b361194cfe6312ee3210d53c15aa";
    const char *scheme   = "createx";
    uint16_t day = 20782;
    uint32_t min_bits = 29;
    uint32_t nonce_max = 254;
    const char *busy_flag = "/dev/shm/tacit_gpu_busy";
    int dev_id = 0;
    int arg_blocks = 0, arg_threads = 0, arg_steps = 0;
    int self_test = 0;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--self-test")) self_test = 1;
        else if (!strcmp(argv[i], "--day") && i + 1 < argc) day = (uint16_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--min-bits") && i + 1 < argc) min_bits = (uint32_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--deployer") && i + 1 < argc) dep_hex = argv[++i];
        else if (!strcmp(argv[i], "--createx") && i + 1 < argc) cx_hex = argv[++i];
        else if (!strcmp(argv[i], "--shop") && i + 1 < argc) shop_hex = argv[++i];
        else if (!strcmp(argv[i], "--market") && i + 1 < argc) mkt_hex = argv[++i];
        else if (!strcmp(argv[i], "--scheme") && i + 1 < argc) scheme = argv[++i];
        else if (!strcmp(argv[i], "--nonce-max") && i + 1 < argc) nonce_max = (uint32_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--busy-flag") && i + 1 < argc) busy_flag = argv[++i];
        else if (!strcmp(argv[i], "--device") && i + 1 < argc) dev_id = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--blocks") && i + 1 < argc) arg_blocks = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) arg_threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--steps") && i + 1 < argc) arg_steps = atoi(argv[++i]);
    }
    if (nonce_max > 254U) nonce_max = 254U;

    cudaSetDevice(dev_id);
    uint8_t dep[20], cx[20], shop[20], mkt[20];
    if (hex2bytes(dep_hex, dep, 20) || hex2bytes(cx_hex, cx, 20) ||
        hex2bytes(shop_hex, shop, 20) || hex2bytes(mkt_hex, mkt, 20)) {
        fprintf(stderr, "invalid hex arg\n");
        return 2;
    }

    if (self_test) return run_self_tests(dep, cx, shop, mkt);

    cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, dev_id);
    int sm = prop.multiProcessorCount > 0 ? prop.multiProcessorCount : 40;

    int scheme_market = (!strcmp(scheme, "market")) ? 1 : 0;
    uint32_t THREADS = arg_threads > 0 ? (uint32_t)arg_threads : 128U;
    uint32_t BLOCKS  = arg_blocks > 0 ? (uint32_t)arg_blocks : (uint32_t)(sm * 15);
    uint32_t STEPS   = arg_steps > 0 ? (uint32_t)arg_steps : (scheme_market ? 16U : 512U);
    const uint64_t IDS_BATCH = (uint64_t)BLOCKS * THREADS * STEPS;
    const uint64_t ADDRS_BATCH = scheme_market ? (IDS_BATCH * (uint64_t)(nonce_max + 1U)) : IDS_BATCH;

    uint8_t prefixes[2][5];
    DevTables tables[2];
    random_prefix(prefixes[0]);
    if (scheme_market) init_tables_market(shop, mkt, day, prefixes[0], &tables[0]);
    else init_tables_createx(dep, cx, day, prefixes[0], &tables[0]);

    const uint32_t MAX_OUT = 1024;
    FoundHit *d_out[2];
    uint32_t *d_cnt[2];
    cudaStream_t streams[2];
    FoundHit h_out[1024];
    for (int s = 0; s < 2; s++) {
        if (cudaMalloc(&d_out[s], sizeof(FoundHit) * MAX_OUT) != cudaSuccess ||
            cudaMalloc(&d_cnt[s], sizeof(uint32_t)) != cudaSuccess ||
            cudaStreamCreateWithFlags(&streams[s], cudaStreamNonBlocking) != cudaSuccess) {
            fprintf(stderr, "cuda init failed\n");
            return 3;
        }
    }

    uint32_t base_n = 0;
    uint32_t cur_pfx_idx = 0;
    uint32_t slot_pfx_idx[2] = {0, 0};
    int launched[2] = {0, 0};

    struct timespec ts0, ts1;
    clock_gettime(CLOCK_MONOTONIC, &ts0);
    uint64_t total_hashes = 0;

    auto launch_slot = [&](int slot) {
        slot_pfx_idx[slot] = cur_pfx_idx;
        cudaMemsetAsync(d_cnt[slot], 0, sizeof(uint32_t), streams[slot]);
        if (scheme_market) {
            grind_market_kernel<<<BLOCKS, THREADS, 0, streams[slot]>>>(
                tables[cur_pfx_idx], cur_pfx_idx, base_n, STEPS, nonce_max, min_bits, d_out[slot], d_cnt[slot], MAX_OUT);
        } else {
            grind_createx_kernel<<<BLOCKS, THREADS, 0, streams[slot]>>>(
                tables[cur_pfx_idx], cur_pfx_idx, base_n, STEPS, min_bits, d_out[slot], d_cnt[slot], MAX_OUT);
        }
        launched[slot] = 1;
        uint64_t next_n = (uint64_t)base_n + IDS_BATCH;
        if (next_n + IDS_BATCH > 0x100000000ULL) {
            base_n = 0;
            cur_pfx_idx ^= 1U;
            random_prefix(prefixes[cur_pfx_idx]);
            if (scheme_market) init_tables_market(shop, mkt, day, prefixes[cur_pfx_idx], &tables[cur_pfx_idx]);
            else init_tables_createx(dep, cx, day, prefixes[cur_pfx_idx], &tables[cur_pfx_idx]);
        } else {
            base_n = (uint32_t)next_n;
        }
    };

    /* Prime double-buffer pipeline */
    launch_slot(0);
    int cur = 0;
    while (!g_stop) {
        struct stat st;
        if (stat(busy_flag, &st) == 0) break;

        int nxt = cur ^ 1;
        if (!launched[nxt]) launch_slot(nxt);

        if (cudaStreamSynchronize(streams[cur]) != cudaSuccess) break;
        launched[cur] = 0;

        uint32_t cnt = 0;
        cudaMemcpy(&cnt, d_cnt[cur], sizeof(uint32_t), cudaMemcpyDeviceToHost);
        if (cnt > 0) {
            uint32_t nread = cnt < MAX_OUT ? cnt : MAX_OUT;
            cudaMemcpy(h_out, d_out[cur], sizeof(FoundHit) * nread, cudaMemcpyDeviceToHost);
            const uint8_t *owner = scheme_market ? shop : dep;
            for (uint32_t k = 0; k < nread; k++) {
                uint8_t salt[32];
                memcpy(salt, owner, 20);
                salt[20] = 0x00;
                salt[21] = (uint8_t)((day >> 8) & 0xff);
                salt[22] = (uint8_t)(day & 0xff);
                memcpy(salt + 23, prefixes[h_out[k].pfx_idx & 1U], 5);
                uint32_t nv = h_out[k].n;
                salt[28] = nv & 0xff;
                salt[29] = (nv >> 8) & 0xff;
                salt[30] = (nv >> 16) & 0xff;
                salt[31] = (nv >> 24) & 0xff;
                printf("HIT %u 0x", h_out[k].bits);
                for (int j = 0; j < 32; j++) printf("%02x", salt[j]);
                if (scheme_market) printf(":%u", h_out[k].nonce);
                printf("\n");
            }
            fflush(stdout);
        }

        total_hashes += ADDRS_BATCH;
        clock_gettime(CLOCK_MONOTONIC, &ts1);
        double dt = (ts1.tv_sec - ts0.tv_sec) + (ts1.tv_nsec - ts0.tv_nsec) * 1e-9;
        if (dt >= 1.0) {
            printf("RATE %.2f\n", (total_hashes / 1e6) / dt);
            fflush(stdout);
            total_hashes = 0;
            ts0 = ts1;
        }

        if (!g_stop && stat(busy_flag, &st) != 0) launch_slot(cur);
        cur = nxt;
    }

    for (int s = 0; s < 2; s++) {
        if (launched[s]) cudaStreamSynchronize(streams[s]);
        cudaStreamDestroy(streams[s]);
        cudaFree(d_out[s]);
        cudaFree(d_cnt[s]);
    }
    cudaDeviceReset();
    return 0;
}
