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

    uint64_t d;
    d = c4 ^ rotl64_d(c1, 1); s[0]^=d; s[5]^=d; s[10]^=d; s[15]^=d; s[20]^=d;
    d = c0 ^ rotl64_d(c2, 1); s[1]^=d; s[6]^=d; s[11]^=d; s[16]^=d; s[21]^=d;
    d = c1 ^ rotl64_d(c3, 1); s[2]^=d; s[7]^=d; s[12]^=d; s[17]^=d; s[22]^=d;
    d = c2 ^ rotl64_d(c4, 1); s[3]^=d; s[8]^=d; s[13]^=d; s[18]^=d; s[23]^=d;
    d = c3 ^ rotl64_d(c0, 1); s[4]^=d; s[9]^=d; s[14]^=d; s[19]^=d; s[24]^=d;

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

    uint64_t d1 = c0 ^ rotl64_d(c2, 1);
    uint64_t d2 = c1 ^ rotl64_d(c3, 1);
    uint64_t d3 = c2 ^ rotl64_d(c4, 1);

    uint64_t b01 = rotl64_d(s[6]  ^ d1, 44);
    uint64_t b02 = rotl64_d(s[12] ^ d2, 43);
    uint64_t b03 = rotl64_d(s[18] ^ d3, 21);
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

__global__ void grind_createx_kernel(DevTables tbl, uint32_t pfx_idx, uint32_t base_n, uint32_t steps_per_thread, uint32_t min_bits, FoundHit *out, uint32_t *out_count, uint32_t max_out) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t start_n = base_n + tid * steps_per_thread;
    uint64_t t1_7_lo = tbl.a[7] & 0x00000000FFFFFFFFULL;
    uint64_t t2_2_lo = tbl.b[2] & 0x000000FFFFFFFFFFULL;
    uint64_t t2_6_hi = tbl.b[6] & 0xFFFFFF0000000000ULL;
    uint32_t fast_min = min_bits < 32U ? min_bits : 32U;

    for (uint32_t i = 0; i < steps_per_thread; i++) {
        uint32_t n = start_n + i;
        uint64_t s[25];

        #pragma unroll
        for (int k = 0; k < 7; k++) s[k] = tbl.a[k];
        s[7] = t1_7_lo | ((uint64_t)n << 32);
        s[8] = 1ULL;
        #pragma unroll
        for (int k = 9; k < 25; k++) s[k] = 0ULL;
        s[16] = 0x8000000000000000ULL;
        keccak_f1600_d(s);

        uint64_t g0 = s[0], g1 = s[1], g2 = s[2], g3 = s[3];
        s[0] = tbl.b[0]; s[1] = tbl.b[1];
        s[2] = t2_2_lo | (g0 << 40);
        s[3] = (g0 >> 24) | (g1 << 40);
        s[4] = (g1 >> 24) | (g2 << 40);
        s[5] = (g2 >> 24) | (g3 << 40);
        s[6] = (g3 >> 24) | t2_6_hi;
        s[7] = tbl.b[7]; s[8] = tbl.b[8]; s[9] = tbl.b[9]; s[10] = tbl.b[10];
        #pragma unroll
        for (int k = 11; k < 25; k++) s[k] = 0ULL;
        s[16] = 0x8000000000000000ULL;
        keccak_f1600_d(s);

        uint64_t p1 = s[1], p2 = s[2], p3 = s[3];
        uint64_t s0 = 0x94d6ULL | ((p1 >> 32) << 16) | (p2 << 48);
        uint64_t s1 = (p2 >> 16) | (p3 << 48);
        uint64_t bs2 = (p3 >> 16);
        uint64_t d0 = rotl64_d(s1 ^ 0x8000000000000000ULL, 1);
        uint64_t d4 = rotl64_d(s0, 1);
        keccak_round0_sparse_d(s, s0, s1, bs2 | (0x0101ULL << 48), false, d0, d4);
        uint64_t s1_out = keccak_f1600_s1_after_r0_d(s);

        uint32_t w0 = (uint32_t)(s1_out >> 32);
        uint32_t b0 = __clz(__byte_perm(w0, 0, 0x0123));
        if (__builtin_expect(b0 >= fast_min, 0)) {
            uint64_t ahi, amid; uint32_t alo;
            uint32_t bits = eval_bits_tail(s0, s1, bs2, 0, 1, &ahi, &amid, &alo);
            if (bits >= min_bits) {
                uint32_t idx = atomicAdd(out_count, 1);
                if (idx < max_out) {
                    out[idx].n = n; out[idx].bits = bits; out[idx].nonce = 0; out[idx].pfx_idx = pfx_idx;
                    out[idx].addr_hi = ahi; out[idx].addr_mid = amid; out[idx].addr_lo = alo;
                }
            }
        }
    }
}

__global__ void grind_market_kernel(DevTables tbl, uint32_t pfx_idx, uint32_t base_n, uint32_t steps_per_thread, uint32_t nonce_max, uint32_t min_bits, FoundHit *out, uint32_t *out_count, uint32_t max_out) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t start_n = base_n + tid * steps_per_thread;
    uint64_t tm6_base = tbl.a[6] & 0xFFFFFF00000000FFULL;
    uint32_t fast_min = min_bits < 32U ? min_bits : 32U;
    uint32_t fast_mask = fast_min == 0U ? 0U : __byte_perm(0xFFFFFFFFU << (32U - fast_min), 0, 0x0123);

    for (uint32_t i = 0; i < steps_per_thread; i++) {
        uint32_t n = start_n + i;
        uint64_t s[25];

        #pragma unroll
        for (int k = 0; k < 11; k++) s[k] = tbl.a[k];
        s[6] = tm6_base | ((uint64_t)n << 8);
        #pragma unroll
        for (int k = 11; k < 25; k++) s[k] = 0ULL;
        s[16] = 0x8000000000000000ULL;
        keccak_f1600_d(s);

        uint64_t bs0_d6, bs1, bs2;
        {
            uint64_t p1 = s[1], p2 = s[2], p3 = s[3];
            bs0_d6 = 0x94d6ULL | ((p1 >> 32) << 16) | (p2 << 48);
            bs1    = (p2 >> 16) | (p3 << 48);
            bs2    = (p3 >> 16);
        }
        uint64_t d0     = rotl64_d(bs1 ^ 0x8000000000000000ULL, 1);
        uint64_t d4_lo  = rotl64_d(bs0_d6, 1);

        uint32_t best_bits = 0;
        uint32_t best_nonce = 0;

        uint32_t max_k1 = nonce_max < 126U ? (nonce_max + 1U) : 127U;
        for (uint32_t k = 1U; k <= max_k1; k++) {
            keccak_round0_sparse_d(s, bs0_d6, bs1, bs2 | ((uint64_t)k << 48) | (1ULL << 56), false, d0, d4_lo);
            uint64_t s1_out = keccak_f1600_s1_after_r0_d(s);
            if (__builtin_expect((((uint32_t)(s1_out >> 32)) & fast_mask) == 0U, 0)) {
                uint32_t bits = eval_bits_only(bs0_d6, bs1, bs2, k - 1U);
                if (bits >= min_bits && bits > best_bits) {
                    best_bits = bits; best_nonce = k - 1U;
                }
            }
        }

        if (nonce_max >= 127U) {
            uint64_t bs0_d7 = bs0_d6 ^ 1ULL;
            uint64_t d4_hi = d4_lo ^ 3ULL;
            uint32_t max_k2 = nonce_max + 1U;
            for (uint32_t k = 128U; k <= max_k2; k++) {
                keccak_round0_sparse_d(s, bs0_d7, bs1, bs2 | (0x81ULL << 48) | ((uint64_t)k << 56), true, d0, d4_hi);
                uint64_t s1_out = keccak_f1600_s1_after_r0_d(s);
                if (__builtin_expect((((uint32_t)(s1_out >> 32)) & fast_mask) == 0U, 0)) {
                    uint32_t bits = eval_bits_only(bs0_d6, bs1, bs2, k - 1U);
                    if (bits >= min_bits && bits > best_bits) {
                        best_bits = bits; best_nonce = k - 1U;
                    }
                }
            }
        }

        if (__builtin_expect(best_bits >= min_bits, 0)) {
            record_market_hit(bs0_d6, bs1, bs2, n, pfx_idx, best_bits, best_nonce, out, out_count, max_out);
        }
    }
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
