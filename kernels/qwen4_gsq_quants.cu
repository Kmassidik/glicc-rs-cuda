// ============================================================================
// GSQ-RCO-IQ3_S Quantization Kernels for glicc-rs-cuda (SM86 / RTX 3070)
//   - Dense GEMV (B=1) + Dequant-to-FP16 (B>1 cuBLAS):
//       Q6_K (14), Q4_K (12), Q5_K (13), IQ4_XS (23), BF16 (30)
//   - MoE Top-8 Decode (__dp4a) + WMMA Grouped Prefill:
//       IQ3_XXS (18), IQ2_S (22), IQ2_XXS (16), IQ2_XS (17), IQ1_M (29)
// ============================================================================
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <stdint.h>
#include <stdio.h>
#include "iq_grids.cuh"

using namespace nvcuda;

// ---- Packed GGML Block Structs (256 weights/block) ----
struct __attribute__((packed)) block_q6_k_g {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t  scales[16];
    __half  d;
}; // 210 bytes

struct __attribute__((packed)) block_q4_k_g {
    __half  d;
    __half  dmin;
    uint8_t scales[12];
    uint8_t qs[128];
}; // 144 bytes

struct __attribute__((packed)) block_q5_k_g {
    __half  d;
    __half  dmin;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
}; // 176 bytes

struct __attribute__((packed)) block_iq4_xs_g {
    __half   d;
    uint16_t scales_h;
    uint8_t  scales_l[4];
    uint8_t  qs[128];
}; // 136 bytes

struct __attribute__((packed)) block_iq3_xxs_g {
    __half  d;
    uint8_t qs[96]; // [0..63] grid indices, [64..95] scales_and_signs (8x u32)
}; // 98 bytes

struct __attribute__((packed)) block_iq2_s_g {
    __half  d;
    uint8_t qs[64]; // [0..31] grid low8, [32..63] signs
    uint8_t qh[8];
    uint8_t scales[8];
}; // 82 bytes

struct __attribute__((packed)) block_iq2_xxs_g {
    __half   d;
    uint16_t qs[32]; // 8 groups of 2x u32
}; // 66 bytes

struct __attribute__((packed)) block_iq2_xs_g {
    __half   d;
    uint16_t qs[32];
    uint8_t  scales[8];
}; // 74 bytes

struct __attribute__((packed)) block_iq1_m_g {
    uint8_t qs[32];
    uint8_t qh[16];
    uint8_t scales[8];
}; // 56 bytes

static __device__ __constant__ const int8_t KVALS_IQ4NL_G[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

// Helper: pack 4 signed int8_t into int32_t for __dp4a
static __device__ __forceinline__ int32_t pack4_i8(int a, int b, int c, int d) {
    return (a & 0xFF) | ((b & 0xFF) << 8) | ((c & 0xFF) << 16) | ((d & 0xFF) << 24);
}

// Helper: sign-apply 4 uint8_t values from a uint32_t word given 4 sign bits in s4
static __device__ __forceinline__ int32_t apply_signs4(uint32_t g4, uint32_t s4) {
    int v0 = (int)(g4 & 0xFF);         if (s4 & 1) v0 = -v0;
    int v1 = (int)((g4 >> 8) & 0xFF);  if (s4 & 2) v1 = -v1;
    int v2 = (int)((g4 >> 16) & 0xFF); if (s4 & 4) v2 = -v2;
    int v3 = (int)((g4 >> 24) & 0xFF); if (s4 & 8) v3 = -v3;
    return pack4_i8(v0, v1, v2, v3);
}

// ============================================================================
static __device__ __forceinline__ float dot_q6_k_coop8(const block_q6_k_g* __restrict__ blk, const int32_t* __restrict__ x_q8, const float* __restrict__ x_scales, int g);
static __device__ __forceinline__ float dot_q4_k_coop8(const block_q4_k_g* __restrict__ blk, const int32_t* __restrict__ x_q8, const float* __restrict__ x_scales, int g);
static __device__ __forceinline__ float dot_q5_k_coop8(const block_q5_k_g* __restrict__ blk, const int32_t* __restrict__ x_q8, const float* __restrict__ x_scales, int g);

// 1. Q6_K (type 14): dot_q6_k_block + dense GEMV + dequant-to-FP16
// ============================================================================
static __device__ __forceinline__ float dot_q6_k_block(
    const block_q6_k_g* __restrict__ blk,
    const int32_t* __restrict__ x_q8,
    const float* __restrict__ x_scales)
{
    const float d = __half2float(blk->d);
    float sum = 0.0f;
    #pragma unroll
    for (int half_idx = 0; half_idx < 2; ++half_idx) {
        const uint8_t* ql = blk->ql + half_idx * 64;
        const uint8_t* qh = blk->qh + half_idx * 32;
        const int8_t*  sc = blk->scales + half_idx * 8;
        const int32_t* xq = x_q8 + half_idx * 32;
        const float*   xs = x_scales + half_idx * 4;

        int32_t dp0_lo = 0, dp0_hi = 0, sx0_lo = 0, sx0_hi = 0;
        int32_t dp1_lo = 0, dp1_hi = 0, sx1_lo = 0, sx1_hi = 0;
        int32_t dp2_lo = 0, dp2_hi = 0, sx2_lo = 0, sx2_hi = 0;
        int32_t dp3_lo = 0, dp3_hi = 0, sx3_lo = 0, sx3_hi = 0;

        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            int l = g * 4;
            uint32_t ql0_w, ql1_w, qh_w;
            memcpy(&ql0_w, ql + l,      4);
            memcpy(&ql1_w, ql + l + 32, 4);
            memcpy(&qh_w,  qh + l,      4);
            int32_t w0 = (int32_t)((ql0_w & 0x0F0F0F0Fu) | ((qh_w & 0x03030303u) << 4));
            int32_t w1 = (int32_t)((ql1_w & 0x0F0F0F0Fu) | ((qh_w & 0x0C0C0C0Cu) << 2));
            int32_t w2 = (int32_t)(((ql0_w >> 4) & 0x0F0F0F0Fu) | (qh_w & 0x30303030u));
            int32_t w3 = (int32_t)(((ql1_w >> 4) & 0x0F0F0F0Fu) | ((qh_w & 0xC0C0C0C0u) >> 2));
            int32_t x0 = xq[0 + g], x1 = xq[8 + g], x2 = xq[16 + g], x3 = xq[24 + g];
            if (g < 4) {
                dp0_lo = __dp4a(w0, x0, dp0_lo); sx0_lo = __dp4a(0x01010101, x0, sx0_lo);
                dp1_lo = __dp4a(w1, x1, dp1_lo); sx1_lo = __dp4a(0x01010101, x1, sx1_lo);
                dp2_lo = __dp4a(w2, x2, dp2_lo); sx2_lo = __dp4a(0x01010101, x2, sx2_lo);
                dp3_lo = __dp4a(w3, x3, dp3_lo); sx3_lo = __dp4a(0x01010101, x3, sx3_lo);
            } else {
                dp0_hi = __dp4a(w0, x0, dp0_hi); sx0_hi = __dp4a(0x01010101, x0, sx0_hi);
                dp1_hi = __dp4a(w1, x1, dp1_hi); sx1_hi = __dp4a(0x01010101, x1, sx1_hi);
                dp2_hi = __dp4a(w2, x2, dp2_hi); sx2_hi = __dp4a(0x01010101, x2, sx2_hi);
                dp3_hi = __dp4a(w3, x3, dp3_hi); sx3_hi = __dp4a(0x01010101, x3, sx3_hi);
            }
        }
        sum += xs[0] * (float)(sc[0] * (dp0_lo - 32 * sx0_lo) + sc[1] * (dp0_hi - 32 * sx0_hi));
        sum += xs[1] * (float)(sc[2] * (dp1_lo - 32 * sx1_lo) + sc[3] * (dp1_hi - 32 * sx1_hi));
        sum += xs[2] * (float)(sc[4] * (dp2_lo - 32 * sx2_lo) + sc[5] * (dp2_hi - 32 * sx2_hi));
        sum += xs[3] * (float)(sc[6] * (dp3_lo - 32 * sx3_lo) + sc[7] * (dp3_hi - 32 * sx3_hi));
    }
    return d * sum;
}

static __device__ __forceinline__ float2 dot_q6_k_coop8_b2(
    const block_q6_k_g* __restrict__ blk,
    const int32_t* __restrict__ x_q8_0, const float* __restrict__ x_sc_0,
    const int32_t* __restrict__ x_q8_1, const float* __restrict__ x_sc_1)
{
    const float d = __half2float(blk->d);
    float sum0 = 0.0f, sum1 = 0.0f;
    #pragma unroll
    for (int half_idx = 0; half_idx < 2; ++half_idx) {
        const uint8_t* ql = blk->ql + half_idx * 64;
        const uint8_t* qh = blk->qh + half_idx * 32;
        const int8_t*  sc = blk->scales + half_idx * 8;
        const int32_t* xqa = x_q8_0 + half_idx * 32;
        const float*   xsa = x_sc_0 + half_idx * 4;
        const int32_t* xqb = x_q8_1 + half_idx * 32;
        const float*   xsb = x_sc_1 + half_idx * 4;

        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, sa0 = 0, sa1 = 0, sa2 = 0, sa3 = 0;
            int32_t b0 = 0, b1 = 0, b2 = 0, b3 = 0, sb0 = 0, sb1 = 0, sb2 = 0, sb3 = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int g = pass * 4 + k;
                int l = g * 4;
                uint32_t ql0_w, ql1_w, qh_w;
                memcpy(&ql0_w, ql + l,      4);
                memcpy(&ql1_w, ql + l + 32, 4);
                memcpy(&qh_w,  qh + l,      4);
                int32_t w0 = (int32_t)((ql0_w & 0x0F0F0F0Fu) | ((qh_w & 0x03030303u) << 4));
                int32_t w1 = (int32_t)((ql1_w & 0x0F0F0F0Fu) | ((qh_w & 0x0C0C0C0Cu) << 2));
                int32_t w2 = (int32_t)(((ql0_w >> 4) & 0x0F0F0F0Fu) | (qh_w & 0x30303030u));
                int32_t w3 = (int32_t)(((ql1_w >> 4) & 0x0F0F0F0Fu) | ((qh_w & 0xC0C0C0C0u) >> 2));
                int32_t xa0 = xqa[0+g], xa1 = xqa[8+g], xa2 = xqa[16+g], xa3 = xqa[24+g];
                int32_t xb0 = xqb[0+g], xb1 = xqb[8+g], xb2 = xqb[16+g], xb3 = xqb[24+g];
                a0 = __dp4a(w0, xa0, a0); sa0 = __dp4a(0x01010101, xa0, sa0);
                a1 = __dp4a(w1, xa1, a1); sa1 = __dp4a(0x01010101, xa1, sa1);
                a2 = __dp4a(w2, xa2, a2); sa2 = __dp4a(0x01010101, xa2, sa2);
                a3 = __dp4a(w3, xa3, a3); sa3 = __dp4a(0x01010101, xa3, sa3);
                b0 = __dp4a(w0, xb0, b0); sb0 = __dp4a(0x01010101, xb0, sb0);
                b1 = __dp4a(w1, xb1, b1); sb1 = __dp4a(0x01010101, xb1, sb1);
                b2 = __dp4a(w2, xb2, b2); sb2 = __dp4a(0x01010101, xb2, sb2);
                b3 = __dp4a(w3, xb3, b3); sb3 = __dp4a(0x01010101, xb3, sb3);
            }
            sum0 += xsa[0] * (float)(sc[0 + pass] * (a0 - 32 * sa0))
                  + xsa[1] * (float)(sc[2 + pass] * (a1 - 32 * sa1))
                  + xsa[2] * (float)(sc[4 + pass] * (a2 - 32 * sa2))
                  + xsa[3] * (float)(sc[6 + pass] * (a3 - 32 * sa3));
            sum1 += xsb[0] * (float)(sc[0 + pass] * (b0 - 32 * sb0))
                  + xsb[1] * (float)(sc[2 + pass] * (b1 - 32 * sb1))
                  + xsb[2] * (float)(sc[4 + pass] * (b2 - 32 * sb2))
                  + xsb[3] * (float)(sc[6 + pass] * (b3 - 32 * sb3));
        }
    }
    return make_float2(d * sum0, d * sum1);
}

__global__ void q6_k_gemv_dense_kernel(
    const block_q6_k_g* __restrict__ W,
    const int32_t* __restrict__ x_q8,
    const float* __restrict__ x_scales,
    float* __restrict__ y,
    int rows, int nb_per_row)
{
    int sub_lane = threadIdx.x & 7;
    int row      = blockIdx.x * 16 + (threadIdx.x >> 3);
    if (row >= rows) return;
    const block_q6_k_g* r = W + (size_t)row * nb_per_row;
    float acc = 0.0f;
    for (int b = 0; b < nb_per_row; ++b) {
        acc += dot_q6_k_coop8(r + b, x_q8 + b * 64, x_scales + b * 8, sub_lane);
    }
    acc += __shfl_down_sync(0xffffffff, acc, 4);
    acc += __shfl_down_sync(0xffffffff, acc, 2);
    acc += __shfl_down_sync(0xffffffff, acc, 1);
    if (sub_lane == 0) y[row] = acc;
}

__global__ void dequant_q6_k_to_fp16_kernel(
    const block_q6_k_g* __restrict__ W,
    __half* __restrict__ dst,
    int total_blocks)
{
    int b = blockIdx.x;
    if (b >= total_blocks) return;
    int tid = threadIdx.x; // 0..63 -> 4 weights each = 256 weights
    int half_idx = tid >> 5;       // 0 or 1
    int l        = tid & 31;       // 0..31
    int is       = l >> 4;         // 0 or 1
    const block_q6_k_g* blk = W + b;
    float d = __half2float(blk->d);
    const uint8_t* ql = blk->ql + half_idx * 64;
    const uint8_t* qh = blk->qh + half_idx * 32;
    const int8_t*  sc = blk->scales + half_idx * 8;
    uint8_t ql0 = ql[l];
    uint8_t ql1 = ql[l + 32];
    uint8_t qhv = qh[l];
    int q1 = (int)((ql0 & 0xF) | (((qhv >> 0) & 3) << 4)) - 32;
    int q2 = (int)((ql1 & 0xF) | (((qhv >> 2) & 3) << 4)) - 32;
    int q3 = (int)((ql0 >>  4) | (((qhv >> 4) & 3) << 4)) - 32;
    int q4 = (int)((ql1 >>  4) | (((qhv >> 6) & 3) << 4)) - 32;
    __half* out = dst + (size_t)b * 256 + half_idx * 128;
    out[l +  0] = __float2half(d * (float)sc[is + 0] * (float)q1);
    out[l + 32] = __float2half(d * (float)sc[is + 2] * (float)q2);
    out[l + 64] = __float2half(d * (float)sc[is + 4] * (float)q3);
    out[l + 96] = __float2half(d * (float)sc[is + 6] * (float)q4);
}

// ============================================================================
// 2. Dense Q4_K / Q5_K / IQ4_XS / BF16 GEMV + Dequant-to-FP16
// ============================================================================
static __device__ __forceinline__ void get_scale_min_k4_g(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >>  4) | ((q[j - 0] >> 6) << 4);
    }
}

static __device__ __forceinline__ float dot_q4_k_dense_block(
    const block_q4_k_g* __restrict__ blk,
    const int32_t* __restrict__ x_q8,
    const float* __restrict__ x_scales)
{
    const float d    = __half2float(blk->d);
    const float dmin = __half2float(blk->dmin);
    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4_g(2 * j + 0, blk->scales, &sc0, &m0);
        get_scale_min_k4_g(2 * j + 1, blk->scales, &sc1, &m1);
        const uint8_t* q = blk->qs + j * 32;
        int32_t dp0 = 0, s0 = 0, dp1 = 0, s1 = 0;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            uint32_t qw;
            memcpy(&qw, q + g * 4, 4);
            int32_t lo = (int32_t)(qw & 0x0F0F0F0Fu);
            int32_t hi = (int32_t)((qw >> 4) & 0x0F0F0F0Fu);
            int32_t x0 = x_q8[(2 * j + 0) * 8 + g];
            int32_t x1 = x_q8[(2 * j + 1) * 8 + g];
            dp0 = __dp4a(lo, x0, dp0);
            s0  = __dp4a(0x01010101, x0, s0);
            dp1 = __dp4a(hi, x1, dp1);
            s1  = __dp4a(0x01010101, x1, s1);
        }
        sum += x_scales[2 * j + 0] * (d * (float)sc0 * (float)dp0 - dmin * (float)m0 * (float)s0);
        sum += x_scales[2 * j + 1] * (d * (float)sc1 * (float)dp1 - dmin * (float)m1 * (float)s1);
    }
    return sum;
}

static __device__ __forceinline__ float dot_q5_k_dense_block(
    const block_q5_k_g* __restrict__ blk,
    const int32_t* __restrict__ x_q8,
    const float* __restrict__ x_scales)
{
    const float d    = __half2float(blk->d);
    const float dmin = __half2float(blk->dmin);
    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4_g(2 * j + 0, blk->scales, &sc0, &m0);
        get_scale_min_k4_g(2 * j + 1, blk->scales, &sc1, &m1);
        const uint8_t* q = blk->qs + j * 32;
        const uint32_t u0_m = 0x01010101u << (2 * j + 0);
        const uint32_t u1_m = 0x01010101u << (2 * j + 1);
        int32_t dp0 = 0, s0 = 0, dp1 = 0, s1 = 0;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            uint32_t qw, hw;
            memcpy(&qw, q + g * 4, 4);
            memcpy(&hw, blk->qh + g * 4, 4);
            uint32_t h0 = (2 * j <= 4) ? ((hw & u0_m) << (4 - 2 * j)) : ((hw & u0_m) >> (2 * j - 4));
            uint32_t h1 = (2 * j + 1 <= 4) ? ((hw & u1_m) << (3 - 2 * j)) : ((hw & u1_m) >> (2 * j - 3));
            int32_t lo = (int32_t)((qw & 0x0F0F0F0Fu) | h0);
            int32_t hi = (int32_t)(((qw >> 4) & 0x0F0F0F0Fu) | h1);
            int32_t x0 = x_q8[(2 * j + 0) * 8 + g];
            int32_t x1 = x_q8[(2 * j + 1) * 8 + g];
            dp0 = __dp4a(lo, x0, dp0);
            s0  = __dp4a(0x01010101, x0, s0);
            dp1 = __dp4a(hi, x1, dp1);
            s1  = __dp4a(0x01010101, x1, s1);
        }
        sum += x_scales[2 * j + 0] * (d * (float)sc0 * (float)dp0 - dmin * (float)m0 * (float)s0);
        sum += x_scales[2 * j + 1] * (d * (float)sc1 * (float)dp1 - dmin * (float)m1 * (float)s1);
    }
    return sum;
}

static __device__ __forceinline__ float2 dot_q5_k_coop8_b2(
    const block_q5_k_g* __restrict__ blk,
    const int32_t* __restrict__ x_q8_0, const float* __restrict__ x_sc_0,
    const int32_t* __restrict__ x_q8_1, const float* __restrict__ x_sc_1)
{
    const float d    = __half2float(blk->d);
    const float dmin = __half2float(blk->dmin);
    float sum0 = 0.0f, sum1 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4_g(2 * j + 0, blk->scales, &sc0, &m0);
        get_scale_min_k4_g(2 * j + 1, blk->scales, &sc1, &m1);
        const uint8_t* q = blk->qs + j * 32;
        const uint32_t u0_m = 0x01010101u << (2 * j + 0);
        const uint32_t u1_m = 0x01010101u << (2 * j + 1);
        int32_t dp0a = 0, s0a = 0, dp1a = 0, s1a = 0;
        int32_t dp0b = 0, s0b = 0, dp1b = 0, s1b = 0;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            uint32_t qw, hw;
            memcpy(&qw, q + g * 4, 4);
            memcpy(&hw, blk->qh + g * 4, 4);
            uint32_t h0 = (2 * j <= 4) ? ((hw & u0_m) << (4 - 2 * j)) : ((hw & u0_m) >> (2 * j - 4));
            uint32_t h1 = (2 * j + 1 <= 4) ? ((hw & u1_m) << (3 - 2 * j)) : ((hw & u1_m) >> (2 * j - 3));
            int32_t lo = (int32_t)((qw & 0x0F0F0F0Fu) | h0);
            int32_t hi = (int32_t)(((qw >> 4) & 0x0F0F0F0Fu) | h1);
            int32_t x0a = x_q8_0[(2 * j + 0) * 8 + g], x1a = x_q8_0[(2 * j + 1) * 8 + g];
            int32_t x0b = x_q8_1[(2 * j + 0) * 8 + g], x1b = x_q8_1[(2 * j + 1) * 8 + g];
            dp0a = __dp4a(lo, x0a, dp0a); s0a = __dp4a(0x01010101, x0a, s0a);
            dp1a = __dp4a(hi, x1a, dp1a); s1a = __dp4a(0x01010101, x1a, s1a);
            dp0b = __dp4a(lo, x0b, dp0b); s0b = __dp4a(0x01010101, x0b, s0b);
            dp1b = __dp4a(hi, x1b, dp1b); s1b = __dp4a(0x01010101, x1b, s1b);
        }
        float ds0 = d * (float)sc0, dm0 = dmin * (float)m0;
        float ds1 = d * (float)sc1, dm1 = dmin * (float)m1;
        sum0 += x_sc_0[2 * j + 0] * (ds0 * (float)dp0a - dm0 * (float)s0a)
              + x_sc_0[2 * j + 1] * (ds1 * (float)dp1a - dm1 * (float)s1a);
        sum1 += x_sc_1[2 * j + 0] * (ds0 * (float)dp0b - dm0 * (float)s0b)
              + x_sc_1[2 * j + 1] * (ds1 * (float)dp1b - dm1 * (float)s1b);
    }
    return make_float2(sum0, sum1);
}

static __device__ __forceinline__ float dot_iq4xs_dense_block(
    const block_iq4_xs_g* __restrict__ blk,
    const int32_t* __restrict__ x_q8,
    const float* __restrict__ x_scales)
{
    const float d = __half2float(blk->d);
    const uint16_t sh = blk->scales_h;
    float sum = 0.0f;
    #pragma unroll
    for (int ib = 0; ib < 8; ++ib) {
        int ls = ((blk->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
        float dl = d * (float)(ls - 32);
        const uint8_t* q = blk->qs + ib * 16;
        int32_t dp = 0;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            int l = g * 4;
            int32_t w_lo = pack4_i8(
                KVALS_IQ4NL_G[q[l + 0] & 0xF], KVALS_IQ4NL_G[q[l + 1] & 0xF],
                KVALS_IQ4NL_G[q[l + 2] & 0xF], KVALS_IQ4NL_G[q[l + 3] & 0xF]);
            int32_t w_hi = pack4_i8(
                KVALS_IQ4NL_G[q[l + 0] >>  4], KVALS_IQ4NL_G[q[l + 1] >>  4],
                KVALS_IQ4NL_G[q[l + 2] >>  4], KVALS_IQ4NL_G[q[l + 3] >>  4]);
            dp = __dp4a(w_lo, x_q8[ib * 8 + g], dp);
            dp = __dp4a(w_hi, x_q8[ib * 8 + 4 + g], dp);
        }
        sum += dl * x_scales[ib] * (float)dp;
    }
    return sum;
}

__global__ void q4_k_gemv_dense_kernel(const block_q4_k_g* __restrict__ W, const int32_t* __restrict__ xq, const float* __restrict__ xs, float* __restrict__ y, int rows, int nb) {
    int sub_lane = threadIdx.x & 7;
    int row = blockIdx.x * 16 + (threadIdx.x >> 3);
    if (row >= rows) return;
    const block_q4_k_g* r = W + (size_t)row * nb;
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) acc += dot_q4_k_coop8(r + b, xq + b * 64, xs + b * 8, sub_lane);
    acc += __shfl_down_sync(0xffffffff, acc, 4);
    acc += __shfl_down_sync(0xffffffff, acc, 2);
    acc += __shfl_down_sync(0xffffffff, acc, 1);
    if (sub_lane == 0) y[row] = acc;
}

__global__ void q5_k_gemv_dense_kernel(const block_q5_k_g* __restrict__ W, const int32_t* __restrict__ xq, const float* __restrict__ xs, float* __restrict__ y, int rows, int nb) {
    int sub_lane = threadIdx.x & 7;
    int row = blockIdx.x * 16 + (threadIdx.x >> 3);
    if (row >= rows) return;
    const block_q5_k_g* r = W + (size_t)row * nb;
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) acc += dot_q5_k_coop8(r + b, xq + b * 64, xs + b * 8, sub_lane);
    acc += __shfl_down_sync(0xffffffff, acc, 4);
    acc += __shfl_down_sync(0xffffffff, acc, 2);
    acc += __shfl_down_sync(0xffffffff, acc, 1);
    if (sub_lane == 0) y[row] = acc;
}

__global__ void iq4xs_gemv_dense_kernel(const block_iq4_xs_g* __restrict__ W, const int32_t* __restrict__ xq, const float* __restrict__ xs, float* __restrict__ y, int rows, int nb) {
    int sub_lane = threadIdx.x & 7;
    int row = blockIdx.x * 16 + (threadIdx.x >> 3);
    if (row >= rows) return;
    const block_iq4_xs_g* r = W + (size_t)row * nb;
    float acc = 0.0f;
    for (int b = sub_lane; b < nb; b += 8) acc += dot_iq4xs_dense_block(r + b, xq + b * 64, xs + b * 8);
    acc += __shfl_down_sync(0xffffffff, acc, 4);
    acc += __shfl_down_sync(0xffffffff, acc, 2);
    acc += __shfl_down_sync(0xffffffff, acc, 1);
    if (sub_lane == 0) y[row] = acc;
}

__global__ void dequant_q4_k_to_fp16_kernel(const block_q4_k_g* __restrict__ W, __half* __restrict__ dst, int total_blocks) {
    int b = blockIdx.x;
    if (b >= total_blocks) return;
    int tid = threadIdx.x; // 0..127 -> 2 weights each
    int j = tid >> 5;
    int l = tid & 31;
    const block_q4_k_g* blk = W + b;
    float d = __half2float(blk->d), dmin = __half2float(blk->dmin);
    uint8_t sc0, m0, sc1, m1;
    get_scale_min_k4_g(2 * j + 0, blk->scales, &sc0, &m0);
    get_scale_min_k4_g(2 * j + 1, blk->scales, &sc1, &m1);
    uint8_t qv = blk->qs[j * 32 + l];
    __half* out = dst + (size_t)b * 256 + j * 64;
    out[l]      = __float2half(d * (float)sc0 * (float)(qv & 0xF) - dmin * (float)m0);
    out[l + 32] = __float2half(d * (float)sc1 * (float)(qv >>  4) - dmin * (float)m1);
}

__global__ void dequant_q5_k_to_fp16_kernel(const block_q5_k_g* __restrict__ W, __half* __restrict__ dst, int total_blocks) {
    int b = blockIdx.x;
    if (b >= total_blocks) return;
    int tid = threadIdx.x; // 0..127 -> 2 weights each
    int j = tid >> 5;
    int l = tid & 31;
    const block_q5_k_g* blk = W + b;
    float d = __half2float(blk->d), dmin = __half2float(blk->dmin);
    uint8_t sc0, m0, sc1, m1;
    get_scale_min_k4_g(2 * j + 0, blk->scales, &sc0, &m0);
    get_scale_min_k4_g(2 * j + 1, blk->scales, &sc1, &m1);
    uint8_t qv = blk->qs[j * 32 + l];
    uint8_t hv = blk->qh[l];
    int v0 = (qv & 0xF) + ((hv & (1u << (2 * j + 0))) ? 16 : 0);
    int v1 = (qv >>  4) + ((hv & (1u << (2 * j + 1))) ? 16 : 0);
    __half* out = dst + (size_t)b * 256 + j * 64;
    out[l]      = __float2half(d * (float)sc0 * (float)v0 - dmin * (float)m0);
    out[l + 32] = __float2half(d * (float)sc1 * (float)v1 - dmin * (float)m1);
}

__global__ void dequant_iq4xs_to_fp16_kernel(const block_iq4_xs_g* __restrict__ W, __half* __restrict__ dst, int total_blocks) {
    int b = blockIdx.x;
    if (b >= total_blocks) return;
    int tid = threadIdx.x; // 0..127 -> 2 weights each
    int ib = tid >> 4;     // 0..7
    int l  = tid & 15;     // 0..15
    const block_iq4_xs_g* blk = W + b;
    float d = __half2float(blk->d);
    int ls = ((blk->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF) | (((blk->scales_h >> (2 * ib)) & 3) << 4);
    float dl = d * (float)(ls - 32);
    uint8_t qv = blk->qs[ib * 16 + l];
    __half* out = dst + (size_t)b * 256 + ib * 32;
    out[l]      = __float2half(dl * (float)KVALS_IQ4NL_G[qv & 0xF]);
    out[l + 16] = __float2half(dl * (float)KVALS_IQ4NL_G[qv >>  4]);
}

__global__ void dequant_bf16_to_fp16_kernel(const __nv_bfloat16* __restrict__ W, __half* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(__bfloat162float(W[i]));
}

// ============================================================================
// 3. 5 NEW MoE IQ Types: dot_*_block (__dp4a) + dequant_*_to_fp16_tile (WMMA)
// ============================================================================

// ---- 3a. IQ3_XXS (type 18, 98 B / 256 weights) ----
static __device__ __forceinline__ float dot_iq3_xxs_block(
    const block_iq3_xxs_g* __restrict__ blk,
    const int32_t* __restrict__ x_q8,
    const float* __restrict__ x_scales)
{
    const float d = __half2float(blk->d);
    const uint8_t* qs = blk->qs;
    const uint8_t* ss = blk->qs + 64;
    float sum = 0.0f;
    #pragma unroll
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        uint32_t aux32;
        memcpy(&aux32, ss + 4 * ib32, 4);
        float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
        int32_t dp = 0;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint8_t signs = GLICC_KSIGNS_IQ2XS[(aux32 >> (7 * l)) & 127];
            uint32_t g1 = GLICC_IQ3XXS_GRID[qs[ib32 * 8 + 2 * l + 0]];
            uint32_t g2 = GLICC_IQ3XXS_GRID[qs[ib32 * 8 + 2 * l + 1]];
            int32_t w1 = apply_signs4(g1, signs & 0xF);
            int32_t w2 = apply_signs4(g2, signs >>  4);
            dp = __dp4a(w1, x_q8[ib32 * 8 + 2 * l + 0], dp);
            dp = __dp4a(w2, x_q8[ib32 * 8 + 2 * l + 1], dp);
        }
        sum += db * x_scales[ib32] * (float)dp;
    }
    return sum;
}

static __device__ __forceinline__ void dequant_iq3_xxs_sub32(
    const block_iq3_xxs_g* __restrict__ blk, int ib32, __half* dst)
{
    float d = __half2float(blk->d);
    uint32_t aux32;
    memcpy(&aux32, blk->qs + 64 + 4 * ib32, 4);
    float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
    const uint8_t* qs = blk->qs + ib32 * 8;
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        uint8_t signs = GLICC_KSIGNS_IQ2XS[(aux32 >> (7 * l)) & 127];
        uint32_t g1 = GLICC_IQ3XXS_GRID[qs[2 * l + 0]];
        uint32_t g2 = GLICC_IQ3XXS_GRID[qs[2 * l + 1]];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v1 = (float)((g1 >> (8 * j)) & 0xFF);
            float v2 = (float)((g2 >> (8 * j)) & 0xFF);
            dst[l * 8 + j + 0] = __float2half((signs & (1u << (j + 0))) ? -db * v1 : db * v1);
            dst[l * 8 + j + 4] = __float2half((signs & (1u << (j + 4))) ? -db * v2 : db * v2);
        }
    }
}

// ---- 3b. IQ2_S (type 22, 82 B / 256 weights) ----
static __device__ __forceinline__ float dot_iq2_s_block(
    const block_iq2_s_g* __restrict__ blk,
    const int32_t* __restrict__ x_q8,
    const float* __restrict__ x_scales)
{
    const float d = __half2float(blk->d);
    const uint8_t* qs    = blk->qs;
    const uint8_t* signs = blk->qs + 32;
    float sum = 0.0f;
    #pragma unroll
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        float db0 = d * (0.5f + (float)(blk->scales[ib32] & 0xF)) * 0.25f;
        float db1 = d * (0.5f + (float)(blk->scales[ib32] >>  4)) * 0.25f;
        uint8_t qh = blk->qh[ib32];
        int32_t dp0 = 0, dp1 = 0;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint32_t idx = (uint32_t)qs[ib32 * 4 + l] | (((uint32_t)qh << (8 - 2 * l)) & 0x300u);
            uint64_t g8  = GLICC_IQ2S_GRID[idx];
            uint8_t  sg  = signs[ib32 * 4 + l];
            int32_t w0 = apply_signs4((uint32_t)(g8 & 0xFFFFFFFFu), sg & 0xF);
            int32_t w1 = apply_signs4((uint32_t)(g8 >> 32),         sg >>  4);
            if (l < 2) {
                dp0 = __dp4a(w0, x_q8[ib32 * 8 + 2 * l + 0], dp0);
                dp0 = __dp4a(w1, x_q8[ib32 * 8 + 2 * l + 1], dp0);
            } else {
                dp1 = __dp4a(w0, x_q8[ib32 * 8 + 2 * l + 0], dp1);
                dp1 = __dp4a(w1, x_q8[ib32 * 8 + 2 * l + 1], dp1);
            }
        }
        sum += x_scales[ib32] * (db0 * (float)dp0 + db1 * (float)dp1);
    }
    return sum;
}

static __device__ __forceinline__ void dequant_iq2_s_sub32(
    const block_iq2_s_g* __restrict__ blk, int ib32, __half* dst)
{
    float d = __half2float(blk->d);
    float db[2];
    db[0] = d * (0.5f + (float)(blk->scales[ib32] & 0xF)) * 0.25f;
    db[1] = d * (0.5f + (float)(blk->scales[ib32] >>  4)) * 0.25f;
    uint8_t qh = blk->qh[ib32];
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        float dl = db[l >> 1];
        uint32_t idx = (uint32_t)blk->qs[ib32 * 4 + l] | (((uint32_t)qh << (8 - 2 * l)) & 0x300u);
        uint64_t g8  = GLICC_IQ2S_GRID[idx];
        uint8_t  sg  = blk->qs[32 + ib32 * 4 + l];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = (float)((g8 >> (8 * j)) & 0xFF);
            dst[l * 8 + j] = __float2half((sg & (1u << j)) ? -dl * v : dl * v);
        }
    }
}

// ---- 3c. IQ2_XXS (type 16, 66 B / 256 weights) ----
static __device__ __forceinline__ float dot_iq2_xxs_block(
    const block_iq2_xxs_g* __restrict__ blk,
    const int32_t* __restrict__ x_q8,
    const float* __restrict__ x_scales)
{
    const float d = __half2float(blk->d);
    float sum = 0.0f;
    #pragma unroll
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        uint32_t aux0, aux1;
        memcpy(&aux0, blk->qs + 4 * ib32 + 0, 4);
        memcpy(&aux1, blk->qs + 4 * ib32 + 2, 4);
        float db = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
        int32_t dp = 0;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint8_t idx = (aux0 >> (8 * l)) & 0xFF;
            uint8_t sg  = GLICC_KSIGNS_IQ2XS[(aux1 >> (7 * l)) & 127];
            uint64_t g8 = GLICC_IQ2XXS_GRID[idx];
            int32_t w0 = apply_signs4((uint32_t)(g8 & 0xFFFFFFFFu), sg & 0xF);
            int32_t w1 = apply_signs4((uint32_t)(g8 >> 32),         sg >>  4);
            dp = __dp4a(w0, x_q8[ib32 * 8 + 2 * l + 0], dp);
            dp = __dp4a(w1, x_q8[ib32 * 8 + 2 * l + 1], dp);
        }
        sum += db * x_scales[ib32] * (float)dp;
    }
    return sum;
}

static __device__ __forceinline__ void dequant_iq2_xxs_sub32(
    const block_iq2_xxs_g* __restrict__ blk, int ib32, __half* dst)
{
    float d = __half2float(blk->d);
    uint32_t aux0, aux1;
    memcpy(&aux0, blk->qs + 4 * ib32 + 0, 4);
    memcpy(&aux1, blk->qs + 4 * ib32 + 2, 4);
    float db = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        uint8_t idx = (aux0 >> (8 * l)) & 0xFF;
        uint8_t sg  = GLICC_KSIGNS_IQ2XS[(aux1 >> (7 * l)) & 127];
        uint64_t g8 = GLICC_IQ2XXS_GRID[idx];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = (float)((g8 >> (8 * j)) & 0xFF);
            dst[l * 8 + j] = __float2half((sg & (1u << j)) ? -db * v : db * v);
        }
    }
}

// ---- 3d. IQ2_XS (type 17, 74 B / 256 weights) ----
static __device__ __forceinline__ float dot_iq2_xs_block(
    const block_iq2_xs_g* __restrict__ blk,
    const int32_t* __restrict__ x_q8,
    const float* __restrict__ x_scales)
{
    const float d = __half2float(blk->d);
    float sum = 0.0f;
    #pragma unroll
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        float db0 = d * (0.5f + (float)(blk->scales[ib32] & 0xF)) * 0.25f;
        float db1 = d * (0.5f + (float)(blk->scales[ib32] >>  4)) * 0.25f;
        int32_t dp0 = 0, dp1 = 0;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint16_t qv = blk->qs[4 * ib32 + l];
            uint64_t g8 = GLICC_IQ2XS_GRID[qv & 511];
            uint8_t  sg = GLICC_KSIGNS_IQ2XS[qv >> 9];
            int32_t w0 = apply_signs4((uint32_t)(g8 & 0xFFFFFFFFu), sg & 0xF);
            int32_t w1 = apply_signs4((uint32_t)(g8 >> 32),         sg >>  4);
            if (l < 2) {
                dp0 = __dp4a(w0, x_q8[ib32 * 8 + 2 * l + 0], dp0);
                dp0 = __dp4a(w1, x_q8[ib32 * 8 + 2 * l + 1], dp0);
            } else {
                dp1 = __dp4a(w0, x_q8[ib32 * 8 + 2 * l + 0], dp1);
                dp1 = __dp4a(w1, x_q8[ib32 * 8 + 2 * l + 1], dp1);
            }
        }
        sum += x_scales[ib32] * (db0 * (float)dp0 + db1 * (float)dp1);
    }
    return sum;
}

static __device__ __forceinline__ void dequant_iq2_xs_sub32(
    const block_iq2_xs_g* __restrict__ blk, int ib32, __half* dst)
{
    float d = __half2float(blk->d);
    float db[2];
    db[0] = d * (0.5f + (float)(blk->scales[ib32] & 0xF)) * 0.25f;
    db[1] = d * (0.5f + (float)(blk->scales[ib32] >>  4)) * 0.25f;
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        float dl = db[l >> 1];
        uint16_t qv = blk->qs[4 * ib32 + l];
        uint64_t g8 = GLICC_IQ2XS_GRID[qv & 511];
        uint8_t  sg = GLICC_KSIGNS_IQ2XS[qv >> 9];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = (float)((g8 >> (8 * j)) & 0xFF);
            dst[l * 8 + j] = __float2half((sg & (1u << j)) ? -dl * v : dl * v);
        }
    }
}

// ---- 3e. IQ1_M (type 29, 56 B / 256 weights) ----
static __device__ __forceinline__ float dot_iq1_m_block(
    const block_iq1_m_g* __restrict__ blk,
    const int32_t* __restrict__ x_q8,
    const float* __restrict__ x_scales)
{
    uint16_t sc[4];
    memcpy(sc, blk->scales, 8);
    uint16_t d_u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) | ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u);
    __half d_h;
    memcpy(&d_h, &d_u16, 2);
    const float d = __half2float(d_h);

    float sum = 0.0f;
    #pragma unroll
    for (int ib = 0; ib < 8; ++ib) {
        float dl1 = d * (float)(2 * ((sc[ib >> 1] >> (6 * (ib & 1) + 0)) & 0x7) + 1);
        float dl2 = d * (float)(2 * ((sc[ib >> 1] >> (6 * (ib & 1) + 3)) & 0x7) + 1);
        const uint8_t* qs = blk->qs + ib * 4;
        const uint8_t* qh = blk->qh + ib * 2;
        uint16_t idx[4];
        idx[0] = qs[0] | (((uint16_t)qh[0] << 8) & 0x700u);
        idx[1] = qs[1] | (((uint16_t)qh[0] << 4) & 0x700u);
        idx[2] = qs[2] | (((uint16_t)qh[1] << 8) & 0x700u);
        idx[3] = qs[3] | (((uint16_t)qh[1] << 4) & 0x700u);
        float delta[4];
        delta[0] = (qh[0] & 0x08) ? -GLICC_IQ1S_DELTA : GLICC_IQ1S_DELTA;
        delta[1] = (qh[0] & 0x80) ? -GLICC_IQ1S_DELTA : GLICC_IQ1S_DELTA;
        delta[2] = (qh[1] & 0x08) ? -GLICC_IQ1S_DELTA : GLICC_IQ1S_DELTA;
        delta[3] = (qh[1] & 0x80) ? -GLICC_IQ1S_DELTA : GLICC_IQ1S_DELTA;

        float acc1 = 0.0f, acc2 = 0.0f;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint32_t g = GLICC_IQ1S_GRID_GPU[idx[l]];
            int32_t w0 = pack4_i8(
                (int)((g >>  0) & 0xF) - 1, (int)((g >>  4) & 0xF) - 1,
                (int)((g >>  8) & 0xF) - 1, (int)((g >> 12) & 0xF) - 1);
            int32_t w1 = pack4_i8(
                (int)((g >> 16) & 0xF) - 1, (int)((g >> 20) & 0xF) - 1,
                (int)((g >> 24) & 0xF) - 1, (int)((g >> 28) & 0xF) - 1);
            int32_t x0 = x_q8[ib * 8 + 2 * l + 0];
            int32_t x1 = x_q8[ib * 8 + 2 * l + 1];
            int32_t dp = __dp4a(w0, x0, __dp4a(w1, x1, 0));
            int32_t sx = __dp4a(0x01010101, x0, __dp4a(0x01010101, x1, 0));
            float val = (float)dp + delta[l] * (float)sx;
            if (l < 2) acc1 += val; else acc2 += val;
        }
        sum += x_scales[ib] * (dl1 * acc1 + dl2 * acc2);
    }
    return sum;
}

static __device__ __forceinline__ void dequant_iq1_m_sub32(
    const block_iq1_m_g* __restrict__ blk, int ib, __half* dst)
{
    uint16_t sc[4];
    memcpy(sc, blk->scales, 8);
    uint16_t d_u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) | ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u);
    __half d_h;
    memcpy(&d_h, &d_u16, 2);
    float d = __half2float(d_h);
    float dl1 = d * (float)(2 * ((sc[ib >> 1] >> (6 * (ib & 1) + 0)) & 0x7) + 1);
    float dl2 = d * (float)(2 * ((sc[ib >> 1] >> (6 * (ib & 1) + 3)) & 0x7) + 1);
    const uint8_t* qs = blk->qs + ib * 4;
    const uint8_t* qh = blk->qh + ib * 2;
    uint16_t idx[4];
    idx[0] = qs[0] | (((uint16_t)qh[0] << 8) & 0x700u);
    idx[1] = qs[1] | (((uint16_t)qh[0] << 4) & 0x700u);
    idx[2] = qs[2] | (((uint16_t)qh[1] << 8) & 0x700u);
    idx[3] = qs[3] | (((uint16_t)qh[1] << 4) & 0x700u);
    float delta[4];
    delta[0] = (qh[0] & 0x08) ? -GLICC_IQ1S_DELTA : GLICC_IQ1S_DELTA;
    delta[1] = (qh[0] & 0x80) ? -GLICC_IQ1S_DELTA : GLICC_IQ1S_DELTA;
    delta[2] = (qh[1] & 0x08) ? -GLICC_IQ1S_DELTA : GLICC_IQ1S_DELTA;
    delta[3] = (qh[1] & 0x80) ? -GLICC_IQ1S_DELTA : GLICC_IQ1S_DELTA;
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        float dl = (l < 2) ? dl1 : dl2;
        uint32_t g = GLICC_IQ1S_GRID_GPU[idx[l]];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = (float)((int)((g >> (4 * j)) & 0xF) - 1) + delta[l];
            dst[l * 8 + j] = __float2half(dl * v);
        }
    }
}

// ============================================================================
// 4. Templated Top-8 MoE Decode + WMMA Grouped Prefill Kernels
// ============================================================================
template<typename BlockT, float (*DotFn)(const BlockT*, const int32_t*, const float*)>
__global__ void iq_gemv_sm86_top8_kernel(
    const BlockT* __restrict__ W_base,
    const int32_t* __restrict__ d_exp_idx,
    const int32_t* __restrict__ x_q8_base,
    const float* __restrict__ x_scales_base,
    float* __restrict__ y_base,
    int rows, int nb_per_row, int x_stride_mode)
{
    int tk     = blockIdx.y;
    int exp_id = d_exp_idx[tk];
    const BlockT* W = W_base + (size_t)exp_id * (size_t)rows * (size_t)nb_per_row;
    int x_idx = (x_stride_mode == 1) ? tk : (tk >> 3);
    const int32_t* x_q8     = x_q8_base     + (size_t)x_idx * (size_t)nb_per_row * 64;
    const float*   x_scales = x_scales_base + (size_t)x_idx * (size_t)nb_per_row * 8;
    float* y = y_base + (size_t)tk * (size_t)rows;

    if (nb_per_row == 2) {
        int sub_lane = threadIdx.x & 1;
        int row      = blockIdx.x * 64 + (threadIdx.x >> 1);
        if (row >= rows) return;
        const BlockT* r = W + (size_t)row * 2;
        float acc = DotFn(r + sub_lane, x_q8 + sub_lane * 64, x_scales + sub_lane * 8);
        acc += __shfl_down_sync(0xffffffff, acc, 1);
        if (sub_lane == 0) y[row] = acc;
    } else {
        int sub_lane = threadIdx.x & 7;
        int row      = blockIdx.x * 16 + (threadIdx.x >> 3);
        if (row >= rows) return;
        const BlockT* r = W + (size_t)row * nb_per_row;
        float acc = 0.0f;
        for (int b = sub_lane; b < nb_per_row; b += 8) {
            acc += DotFn(r + b, x_q8 + b * 64, x_scales + b * 8);
        }
        acc += __shfl_down_sync(0xffffffff, acc, 4);
        acc += __shfl_down_sync(0xffffffff, acc, 2);
        acc += __shfl_down_sync(0xffffffff, acc, 1);
        if (sub_lane == 0) y[row] = acc;
    }
}

template<typename BlockT, void (*DequantSub32Fn)(const BlockT*, int, __half*)>
__global__ __launch_bounds__(128, 8) void iq_wmma_moe_grouped_sm86(
    const BlockT* __restrict__ W_base,
    const int32_t* __restrict__ exp_count,
    const int32_t* __restrict__ exp_offset,
    const int32_t* __restrict__ sorted_tk,
    const float* __restrict__ x_f32_base,
    float* __restrict__ y_f32_base,
    int rows, int nb_per_row, int x_per_tk)
{
    int e = blockIdx.y;
    int count = exp_count[e];
    if (count == 0) return;
    int off = exp_offset[e];
    int cols = nb_per_row * 256;

    int row_tile = blockIdx.x * 64;
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int tid     = threadIdx.x;

    __shared__ union {
        struct {
            __half s_W[64][40];
            __half s_X[16][40];
        } tile;
        float s_C[4][256];
    } smem;

    const BlockT* W_e = W_base + (size_t)e * (size_t)rows * (size_t)nb_per_row;

    for (int t0 = 0; t0 < count; t0 += 16) {
        int m_tile = min(16, count - t0);
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);

        for (int b = 0; b < nb_per_row; ++b) {
            for (int ib = 0; ib < 8; ++ib) {
                int k0 = b * 256 + ib * 32;

                // Dequant 64 rows x 32 cols -> s_W[64][40] (first 64 threads, 1 row each)
                if (tid < 64) {
                    int r_glob = row_tile + tid;
                    if (r_glob < rows) {
                        DequantSub32Fn(W_e + (size_t)r_glob * nb_per_row + b, ib, &smem.tile.s_W[tid][0]);
                    } else {
                        #pragma unroll
                        for (int j = 0; j < 32; ++j) smem.tile.s_W[tid][j] = __float2half(0.0f);
                    }
                }
                // Load 16 tokens x 32 cols -> s_X[16][40]
                for (int idx = tid; idx < 16 * 32; idx += 128) {
                    int m = idx >> 5;
                    int k = idx & 31;
                    if (m < m_tile) {
                        int tk = sorted_tk[off + t0 + m];
                        int x_row = x_per_tk ? tk : (tk >> 3);
                        smem.tile.s_X[m][k] = __float2half(x_f32_base[(size_t)x_row * cols + k0 + k]);
                    } else {
                        smem.tile.s_X[m][k] = __float2half(0.0f);
                    }
                }
                __syncthreads();

                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a0, a1;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b0, b1;
                wmma::load_matrix_sync(a0, &smem.tile.s_X[0][0],  40);
                wmma::load_matrix_sync(b0, &smem.tile.s_W[warp_id * 16][0],  40);
                wmma::mma_sync(acc, a0, b0, acc);
                wmma::load_matrix_sync(a1, &smem.tile.s_X[0][16], 40);
                wmma::load_matrix_sync(b1, &smem.tile.s_W[warp_id * 16][16], 40);
                wmma::mma_sync(acc, a1, b1, acc);
                __syncthreads();
            }
        }

        wmma::store_matrix_sync(&smem.s_C[warp_id][0], acc, 16, wmma::mem_row_major);
        __syncwarp();
        for (int idx = lane; idx < m_tile * 16; idx += 32) {
            int m = idx >> 4;
            int n = idx & 15;
            int r_glob = row_tile + warp_id * 16 + n;
            if (r_glob < rows) {
                int tk = sorted_tk[off + t0 + m];
                y_f32_base[(size_t)tk * rows + r_glob] = smem.s_C[warp_id][m * 16 + n];
            }
        }
        __syncthreads();
    }
}


// ---- Coalesced 8-lane-per-block cooperative dot helpers (sub_lane = 0..7) ----
static __device__ __forceinline__ float dot_q6_k_coop8(
    const block_q6_k_g* __restrict__ blk,
    const int32_t* __restrict__ x_q8,
    const float* __restrict__ x_scales,
    int g)
{
    const float d = __half2float(blk->d);
    const int sc_off = (g >= 4) ? 1 : 0;
    const int l = g * 4;
    float sum = 0.0f;
    #pragma unroll
    for (int half_idx = 0; half_idx < 2; ++half_idx) {
        const uint8_t* ql = blk->ql + half_idx * 64;
        const uint8_t* qh = blk->qh + half_idx * 32;
        const int8_t*  sc = blk->scales + half_idx * 8;
        const int32_t* xq = x_q8 + half_idx * 32;
        const float*   xs = x_scales + half_idx * 4;
        uint32_t ql0_w, ql1_w, qh_w;
        memcpy(&ql0_w, ql + l,      4);
        memcpy(&ql1_w, ql + l + 32, 4);
        memcpy(&qh_w,  qh + l,      4);
        int32_t w0 = (int32_t)((ql0_w & 0x0F0F0F0Fu) | ((qh_w & 0x03030303u) << 4));
        int32_t w1 = (int32_t)((ql1_w & 0x0F0F0F0Fu) | ((qh_w & 0x0C0C0C0Cu) << 2));
        int32_t w2 = (int32_t)(((ql0_w >> 4) & 0x0F0F0F0Fu) | (qh_w & 0x30303030u));
        int32_t w3 = (int32_t)(((ql1_w >> 4) & 0x0F0F0F0Fu) | ((qh_w & 0xC0C0C0C0u) >> 2));
        int32_t x0 = xq[0 + g], x1 = xq[8 + g], x2 = xq[16 + g], x3 = xq[24 + g];
        int32_t dp0 = __dp4a(w0, x0, 0) - 32 * __dp4a(0x01010101, x0, 0);
        int32_t dp1 = __dp4a(w1, x1, 0) - 32 * __dp4a(0x01010101, x1, 0);
        int32_t dp2 = __dp4a(w2, x2, 0) - 32 * __dp4a(0x01010101, x2, 0);
        int32_t dp3 = __dp4a(w3, x3, 0) - 32 * __dp4a(0x01010101, x3, 0);
        sum += xs[0] * (float)(sc[0 + sc_off] * dp0)
             + xs[1] * (float)(sc[2 + sc_off] * dp1)
             + xs[2] * (float)(sc[4 + sc_off] * dp2)
             + xs[3] * (float)(sc[6 + sc_off] * dp3);
    }
    return d * sum;
}

static __device__ __forceinline__ float2 dot_q6_k_coop8_b2(
    const block_q6_k_g* __restrict__ blk,
    const int32_t* __restrict__ x_q8_0, const float* __restrict__ x_sc_0,
    const int32_t* __restrict__ x_q8_1, const float* __restrict__ x_sc_1,
    int g)
{
    const float d = __half2float(blk->d);
    const int sc_off = (g >= 4) ? 1 : 0;
    const int l = g * 4;
    float sum0 = 0.0f, sum1 = 0.0f;
    #pragma unroll
    for (int half_idx = 0; half_idx < 2; ++half_idx) {
        const uint8_t* ql = blk->ql + half_idx * 64;
        const uint8_t* qh = blk->qh + half_idx * 32;
        const int8_t*  sc = blk->scales + half_idx * 8;
        const int32_t* xqa = x_q8_0 + half_idx * 32;
        const float*   xsa = x_sc_0 + half_idx * 4;
        const int32_t* xqb = x_q8_1 + half_idx * 32;
        const float*   xsb = x_sc_1 + half_idx * 4;
        uint32_t ql0_w, ql1_w, qh_w;
        memcpy(&ql0_w, ql + l,      4);
        memcpy(&ql1_w, ql + l + 32, 4);
        memcpy(&qh_w,  qh + l,      4);
        int32_t w0 = (int32_t)((ql0_w & 0x0F0F0F0Fu) | ((qh_w & 0x03030303u) << 4));
        int32_t w1 = (int32_t)((ql1_w & 0x0F0F0F0Fu) | ((qh_w & 0x0C0C0C0Cu) << 2));
        int32_t w2 = (int32_t)(((ql0_w >> 4) & 0x0F0F0F0Fu) | (qh_w & 0x30303030u));
        int32_t w3 = (int32_t)(((ql1_w >> 4) & 0x0F0F0F0Fu) | ((qh_w & 0xC0C0C0C0u) >> 2));
        float s0 = (float)sc[0 + sc_off], s1 = (float)sc[2 + sc_off];
        float s2 = (float)sc[4 + sc_off], s3 = (float)sc[6 + sc_off];
        int32_t xa0 = xqa[0+g], xa1 = xqa[8+g], xa2 = xqa[16+g], xa3 = xqa[24+g];
        int32_t xb0 = xqb[0+g], xb1 = xqb[8+g], xb2 = xqb[16+g], xb3 = xqb[24+g];
        sum0 += xsa[0] * s0 * (float)(__dp4a(w0, xa0, 0) - 32 * __dp4a(0x01010101, xa0, 0))
              + xsa[1] * s1 * (float)(__dp4a(w1, xa1, 0) - 32 * __dp4a(0x01010101, xa1, 0))
              + xsa[2] * s2 * (float)(__dp4a(w2, xa2, 0) - 32 * __dp4a(0x01010101, xa2, 0))
              + xsa[3] * s3 * (float)(__dp4a(w3, xa3, 0) - 32 * __dp4a(0x01010101, xa3, 0));
        sum1 += xsb[0] * s0 * (float)(__dp4a(w0, xb0, 0) - 32 * __dp4a(0x01010101, xb0, 0))
              + xsb[1] * s1 * (float)(__dp4a(w1, xb1, 0) - 32 * __dp4a(0x01010101, xb1, 0))
              + xsb[2] * s2 * (float)(__dp4a(w2, xb2, 0) - 32 * __dp4a(0x01010101, xb2, 0))
              + xsb[3] * s3 * (float)(__dp4a(w3, xb3, 0) - 32 * __dp4a(0x01010101, xb3, 0));
    }
    return make_float2(d * sum0, d * sum1);
}

static __device__ __forceinline__ float dot_q4_k_coop8(
    const block_q4_k_g* __restrict__ blk,
    const int32_t* __restrict__ x_q8,
    const float* __restrict__ x_scales,
    int g)
{
    const float d    = __half2float(blk->d);
    const float dmin = __half2float(blk->dmin);
    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4_g(2 * j + 0, blk->scales, &sc0, &m0);
        get_scale_min_k4_g(2 * j + 1, blk->scales, &sc1, &m1);
        uint32_t qw;
        memcpy(&qw, blk->qs + j * 32 + g * 4, 4);
        int32_t lo = (int32_t)(qw & 0x0F0F0F0Fu);
        int32_t hi = (int32_t)((qw >> 4) & 0x0F0F0F0Fu);
        int32_t x0 = x_q8[(2 * j + 0) * 8 + g];
        int32_t x1 = x_q8[(2 * j + 1) * 8 + g];
        sum += x_scales[2 * j + 0] * (d * (float)sc0 * (float)__dp4a(lo, x0, 0) - dmin * (float)m0 * (float)__dp4a(0x01010101, x0, 0));
        sum += x_scales[2 * j + 1] * (d * (float)sc1 * (float)__dp4a(hi, x1, 0) - dmin * (float)m1 * (float)__dp4a(0x01010101, x1, 0));
    }
    return sum;
}

static __device__ __forceinline__ float dot_q5_k_coop8(
    const block_q5_k_g* __restrict__ blk,
    const int32_t* __restrict__ x_q8,
    const float* __restrict__ x_scales,
    int g)
{
    const float d    = __half2float(blk->d);
    const float dmin = __half2float(blk->dmin);
    uint32_t hw;
    memcpy(&hw, blk->qh + g * 4, 4);
    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4_g(2 * j + 0, blk->scales, &sc0, &m0);
        get_scale_min_k4_g(2 * j + 1, blk->scales, &sc1, &m1);
        uint32_t qw;
        memcpy(&qw, blk->qs + j * 32 + g * 4, 4);
        const uint32_t u0_m = 0x01010101u << (2 * j + 0);
        const uint32_t u1_m = 0x01010101u << (2 * j + 1);
        uint32_t h0 = (2 * j <= 4) ? ((hw & u0_m) << (4 - 2 * j)) : ((hw & u0_m) >> (2 * j - 4));
        uint32_t h1 = (2 * j + 1 <= 4) ? ((hw & u1_m) << (3 - 2 * j)) : ((hw & u1_m) >> (2 * j - 3));
        int32_t lo = (int32_t)((qw & 0x0F0F0F0Fu) | h0);
        int32_t hi = (int32_t)(((qw >> 4) & 0x0F0F0F0Fu) | h1);
        int32_t x0 = x_q8[(2 * j + 0) * 8 + g];
        int32_t x1 = x_q8[(2 * j + 1) * 8 + g];
        sum += x_scales[2 * j + 0] * (d * (float)sc0 * (float)__dp4a(lo, x0, 0) - dmin * (float)m0 * (float)__dp4a(0x01010101, x0, 0));
        sum += x_scales[2 * j + 1] * (d * (float)sc1 * (float)__dp4a(hi, x1, 0) - dmin * (float)m1 * (float)__dp4a(0x01010101, x1, 0));
    }
    return sum;
}

static __device__ __forceinline__ float2 dot_q5_k_coop8_b2(
    const block_q5_k_g* __restrict__ blk,
    const int32_t* __restrict__ x_q8_0, const float* __restrict__ x_sc_0,
    const int32_t* __restrict__ x_q8_1, const float* __restrict__ x_sc_1,
    int g)
{
    const float d    = __half2float(blk->d);
    const float dmin = __half2float(blk->dmin);
    uint32_t hw;
    memcpy(&hw, blk->qh + g * 4, 4);
    float sum0 = 0.0f, sum1 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4_g(2 * j + 0, blk->scales, &sc0, &m0);
        get_scale_min_k4_g(2 * j + 1, blk->scales, &sc1, &m1);
        uint32_t qw;
        memcpy(&qw, blk->qs + j * 32 + g * 4, 4);
        const uint32_t u0_m = 0x01010101u << (2 * j + 0);
        const uint32_t u1_m = 0x01010101u << (2 * j + 1);
        uint32_t h0 = (2 * j <= 4) ? ((hw & u0_m) << (4 - 2 * j)) : ((hw & u0_m) >> (2 * j - 4));
        uint32_t h1 = (2 * j + 1 <= 4) ? ((hw & u1_m) << (3 - 2 * j)) : ((hw & u1_m) >> (2 * j - 3));
        int32_t lo = (int32_t)((qw & 0x0F0F0F0Fu) | h0);
        int32_t hi = (int32_t)(((qw >> 4) & 0x0F0F0F0Fu) | h1);
        float ds0 = d * (float)sc0, dm0 = dmin * (float)m0;
        float ds1 = d * (float)sc1, dm1 = dmin * (float)m1;
        int32_t x0a = x_q8_0[(2 * j + 0) * 8 + g], x1a = x_q8_0[(2 * j + 1) * 8 + g];
        int32_t x0b = x_q8_1[(2 * j + 0) * 8 + g], x1b = x_q8_1[(2 * j + 1) * 8 + g];
        sum0 += x_sc_0[2 * j + 0] * (ds0 * (float)__dp4a(lo, x0a, 0) - dm0 * (float)__dp4a(0x01010101, x0a, 0))
              + x_sc_0[2 * j + 1] * (ds1 * (float)__dp4a(hi, x1a, 0) - dm1 * (float)__dp4a(0x01010101, x1a, 0));
        sum1 += x_sc_1[2 * j + 0] * (ds0 * (float)__dp4a(lo, x0b, 0) - dm0 * (float)__dp4a(0x01010101, x0b, 0))
              + x_sc_1[2 * j + 1] * (ds1 * (float)__dp4a(hi, x1b, 0) - dm1 * (float)__dp4a(0x01010101, x1b, 0));
    }
    return make_float2(sum0, sum1);
}

// ============================================================================
// 5. C-Linkage Entry Points
// ============================================================================
extern "C" void q6_k_gemv_dense_stream(const void* W, const int32_t* xq, const float* xs, float* y, int rows, int cols, cudaStream_t st) {
    int nb = cols / 256;
    q6_k_gemv_dense_kernel<<<(rows + 15) / 16, 128, 0, st>>>((const block_q6_k_g*)W, xq, xs, y, rows, nb);
}
extern "C" void q4_k_gemv_dense_stream(const void* W, const int32_t* xq, const float* xs, float* y, int rows, int cols, cudaStream_t st) {
    int nb = cols / 256;
    q4_k_gemv_dense_kernel<<<(rows + 15) / 16, 128, 0, st>>>((const block_q4_k_g*)W, xq, xs, y, rows, nb);
}
extern "C" void q5_k_gemv_dense_stream(const void* W, const int32_t* xq, const float* xs, float* y, int rows, int cols, cudaStream_t st) {
    int nb = cols / 256;
    q5_k_gemv_dense_kernel<<<(rows + 15) / 16, 128, 0, st>>>((const block_q5_k_g*)W, xq, xs, y, rows, nb);
}
extern "C" void iq4xs_gemv_dense_stream(const void* W, const int32_t* xq, const float* xs, float* y, int rows, int cols, cudaStream_t st) {
    int nb = cols / 256;
    iq4xs_gemv_dense_kernel<<<(rows + 15) / 16, 128, 0, st>>>((const block_iq4_xs_g*)W, xq, xs, y, rows, nb);
}

template<typename BlockT, float (*DotFn)(const BlockT*, const int32_t*, const float*)>
__global__ void dense_gemm_small_batch_kernel(
    const BlockT* __restrict__ W,
    const int32_t* __restrict__ xq_base,
    const float* __restrict__ xs_base,
    float* __restrict__ y_base,
    int rows, int nb, int B)
{
    int sub_lane = threadIdx.x & 7;
    int row = blockIdx.x * 16 + (threadIdx.x >> 3);
    if (row >= rows) return;
    const BlockT* r = W + (size_t)row * nb;
    if (B == 2) {
        const int32_t* xq0 = xq_base;
        const float*   xs0 = xs_base;
        const int32_t* xq1 = xq_base + (size_t)nb * 64;
        const float*   xs1 = xs_base + (size_t)nb * 8;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int b = sub_lane; b < nb; b += 8) {
            const BlockT* blk = r + b;
            acc0 += DotFn(blk, xq0 + b * 64, xs0 + b * 8);
            acc1 += DotFn(blk, xq1 + b * 64, xs1 + b * 8);
        }
        acc0 += __shfl_down_sync(0xffffffff, acc0, 4); acc0 += __shfl_down_sync(0xffffffff, acc0, 2); acc0 += __shfl_down_sync(0xffffffff, acc0, 1);
        acc1 += __shfl_down_sync(0xffffffff, acc1, 4); acc1 += __shfl_down_sync(0xffffffff, acc1, 2); acc1 += __shfl_down_sync(0xffffffff, acc1, 1);
        if (sub_lane == 0) { y_base[row] = acc0; y_base[(size_t)rows + row] = acc1; }
    } else {
        for (int t = 0; t < B; ++t) {
            float acc = 0.0f;
            const int32_t* xqt = xq_base + (size_t)t * nb * 64;
            const float*   xst = xs_base + (size_t)t * nb * 8;
            for (int b = sub_lane; b < nb; b += 8) acc += DotFn(r + b, xqt + b * 64, xst + b * 8);
            acc += __shfl_down_sync(0xffffffff, acc, 4); acc += __shfl_down_sync(0xffffffff, acc, 2); acc += __shfl_down_sync(0xffffffff, acc, 1);
            if (sub_lane == 0) y_base[(size_t)t * rows + row] = acc;
        }
    }
}

template<typename BlockT, float2 (*DotB2Fn)(const BlockT*, const int32_t*, const float*, const int32_t*, const float*, int)>
__global__ void dense_gemm_b2_fused_kernel(
    const BlockT* __restrict__ W,
    const int32_t* __restrict__ xq_base,
    const float* __restrict__ xs_base,
    float* __restrict__ y_base,
    int rows, int nb)
{
    int sub_lane = threadIdx.x & 7;
    int row = blockIdx.x * 16 + (threadIdx.x >> 3);
    if (row >= rows) return;
    const BlockT* r = W + (size_t)row * nb;
    const int32_t* xq0 = xq_base;
    const float*   xs0 = xs_base;
    const int32_t* xq1 = xq_base + (size_t)nb * 64;
    const float*   xs1 = xs_base + (size_t)nb * 8;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        float2 v = DotB2Fn(r + b, xq0 + b * 64, xs0 + b * 8, xq1 + b * 64, xs1 + b * 8, sub_lane);
        acc0 += v.x;
        acc1 += v.y;
    }
    acc0 += __shfl_down_sync(0xffffffff, acc0, 4); acc0 += __shfl_down_sync(0xffffffff, acc0, 2); acc0 += __shfl_down_sync(0xffffffff, acc0, 1);
    acc1 += __shfl_down_sync(0xffffffff, acc1, 4); acc1 += __shfl_down_sync(0xffffffff, acc1, 2); acc1 += __shfl_down_sync(0xffffffff, acc1, 1);
    if (sub_lane == 0) { y_base[row] = acc0; y_base[(size_t)rows + row] = acc1; }
}


static __device__ __forceinline__ float4 dot_q6_k_coop8_b4(
    const block_q6_k_g* __restrict__ blk,
    const int32_t* __restrict__ xq_base, const float* __restrict__ xs_base,
    int b, int nb, int g)
{
    const float d = __half2float(blk->d);
    const int sc_off = (g >= 4) ? 1 : 0;
    const int l = g * 4;
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    const size_t xq_s = (size_t)nb * 64, xs_s = (size_t)nb * 8;
    #pragma unroll
    for (int half_idx = 0; half_idx < 2; ++half_idx) {
        const uint8_t* ql = blk->ql + half_idx * 64;
        const uint8_t* qh = blk->qh + half_idx * 32;
        const int8_t*  sc = blk->scales + half_idx * 8;
        uint32_t ql0_w, ql1_w, qh_w;
        memcpy(&ql0_w, ql + l,      4);
        memcpy(&ql1_w, ql + l + 32, 4);
        memcpy(&qh_w,  qh + l,      4);
        int32_t w0 = (int32_t)((ql0_w & 0x0F0F0F0Fu) | ((qh_w & 0x03030303u) << 4));
        int32_t w1 = (int32_t)((ql1_w & 0x0F0F0F0Fu) | ((qh_w & 0x0C0C0C0Cu) << 2));
        int32_t w2 = (int32_t)(((ql0_w >> 4) & 0x0F0F0F0Fu) | (qh_w & 0x30303030u));
        int32_t w3 = (int32_t)(((ql1_w >> 4) & 0x0F0F0F0Fu) | ((qh_w & 0xC0C0C0C0u) >> 2));
        float s0 = (float)sc[0 + sc_off], s1 = (float)sc[2 + sc_off];
        float s2 = (float)sc[4 + sc_off], s3 = (float)sc[6 + sc_off];
        auto acc_t = [&](int t) -> float {
            const int32_t* xq = xq_base + (size_t)t * xq_s + b * 64 + half_idx * 32;
            const float*   xs = xs_base + (size_t)t * xs_s + b * 8  + half_idx * 4;
            int32_t x0 = xq[0+g], x1 = xq[8+g], x2 = xq[16+g], x3 = xq[24+g];
            return xs[0] * s0 * (float)(__dp4a(w0, x0, 0) - 32 * __dp4a(0x01010101, x0, 0))
                 + xs[1] * s1 * (float)(__dp4a(w1, x1, 0) - 32 * __dp4a(0x01010101, x1, 0))
                 + xs[2] * s2 * (float)(__dp4a(w2, x2, 0) - 32 * __dp4a(0x01010101, x2, 0))
                 + xs[3] * s3 * (float)(__dp4a(w3, x3, 0) - 32 * __dp4a(0x01010101, x3, 0));
        };
        sum0 += acc_t(0); sum1 += acc_t(1); sum2 += acc_t(2); sum3 += acc_t(3);
    }
    return make_float4(d * sum0, d * sum1, d * sum2, d * sum3);
}

static __device__ __forceinline__ float4 dot_q5_k_coop8_b4(
    const block_q5_k_g* __restrict__ blk,
    const int32_t* __restrict__ xq_base, const float* __restrict__ xs_base,
    int b, int nb, int g)
{
    const float d    = __half2float(blk->d);
    const float dmin = __half2float(blk->dmin);
    uint32_t hw;
    memcpy(&hw, blk->qh + g * 4, 4);
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    const size_t xq_s = (size_t)nb * 64, xs_s = (size_t)nb * 8;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4_g(2 * j + 0, blk->scales, &sc0, &m0);
        get_scale_min_k4_g(2 * j + 1, blk->scales, &sc1, &m1);
        uint32_t qw;
        memcpy(&qw, blk->qs + j * 32 + g * 4, 4);
        const uint32_t u0_m = 0x01010101u << (2 * j + 0);
        const uint32_t u1_m = 0x01010101u << (2 * j + 1);
        uint32_t h0 = (2 * j <= 4) ? ((hw & u0_m) << (4 - 2 * j)) : ((hw & u0_m) >> (2 * j - 4));
        uint32_t h1 = (2 * j + 1 <= 4) ? ((hw & u1_m) << (3 - 2 * j)) : ((hw & u1_m) >> (2 * j - 3));
        int32_t lo = (int32_t)((qw & 0x0F0F0F0Fu) | h0);
        int32_t hi = (int32_t)(((qw >> 4) & 0x0F0F0F0Fu) | h1);
        float ds0 = d * (float)sc0, dm0 = dmin * (float)m0;
        float ds1 = d * (float)sc1, dm1 = dmin * (float)m1;
        auto acc_t = [&](int t) -> float {
            const int32_t* xq = xq_base + (size_t)t * xq_s + b * 64;
            const float*   xs = xs_base + (size_t)t * xs_s + b * 8;
            int32_t x0 = xq[(2 * j + 0) * 8 + g], x1 = xq[(2 * j + 1) * 8 + g];
            return xs[2 * j + 0] * (ds0 * (float)__dp4a(lo, x0, 0) - dm0 * (float)__dp4a(0x01010101, x0, 0))
                 + xs[2 * j + 1] * (ds1 * (float)__dp4a(hi, x1, 0) - dm1 * (float)__dp4a(0x01010101, x1, 0));
        };
        sum0 += acc_t(0); sum1 += acc_t(1); sum2 += acc_t(2); sum3 += acc_t(3);
    }
    return make_float4(sum0, sum1, sum2, sum3);
}

template<typename BlockT, float4 (*DotB4Fn)(const BlockT*, const int32_t*, const float*, int, int, int)>
__global__ void dense_gemm_b4_fused_kernel(
    const BlockT* __restrict__ W,
    const int32_t* __restrict__ xq_base,
    const float* __restrict__ xs_base,
    float* __restrict__ y_base,
    int rows, int nb)
{
    int sub_lane = threadIdx.x & 7;
    int row = blockIdx.x * 16 + (threadIdx.x >> 3);
    if (row >= rows) return;
    const BlockT* r = W + (size_t)row * nb;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        float4 v = DotB4Fn(r + b, xq_base, xs_base, b, nb, sub_lane);
        a0 += v.x; a1 += v.y; a2 += v.z; a3 += v.w;
    }
    a0 += __shfl_down_sync(0xffffffff, a0, 4); a0 += __shfl_down_sync(0xffffffff, a0, 2); a0 += __shfl_down_sync(0xffffffff, a0, 1);
    a1 += __shfl_down_sync(0xffffffff, a1, 4); a1 += __shfl_down_sync(0xffffffff, a1, 2); a1 += __shfl_down_sync(0xffffffff, a1, 1);
    a2 += __shfl_down_sync(0xffffffff, a2, 4); a2 += __shfl_down_sync(0xffffffff, a2, 2); a2 += __shfl_down_sync(0xffffffff, a2, 1);
    a3 += __shfl_down_sync(0xffffffff, a3, 4); a3 += __shfl_down_sync(0xffffffff, a3, 2); a3 += __shfl_down_sync(0xffffffff, a3, 1);
    if (sub_lane == 0) {
        y_base[(size_t)0 * rows + row] = a0;
        y_base[(size_t)1 * rows + row] = a1;
        y_base[(size_t)2 * rows + row] = a2;
        y_base[(size_t)3 * rows + row] = a3;
    }
}

extern "C" void dense_gemm_small_batch_stream(int ggml_type, const void* W, const int32_t* xq, const float* xs, float* y, int rows, int cols, int B, cudaStream_t st) {
    int nb = cols / 256;
    int grid = (rows + 15) / 16;
    if (B == 4 && ggml_type == 14)      dense_gemm_b4_fused_kernel<block_q6_k_g, dot_q6_k_coop8_b4><<<grid, 128, 0, st>>>((const block_q6_k_g*)W, xq, xs, y, rows, nb);
    else if (B == 4 && ggml_type == 13) dense_gemm_b4_fused_kernel<block_q5_k_g, dot_q5_k_coop8_b4><<<grid, 128, 0, st>>>((const block_q5_k_g*)W, xq, xs, y, rows, nb);
    else if (B == 2 && ggml_type == 14) dense_gemm_b2_fused_kernel<block_q6_k_g, dot_q6_k_coop8_b2><<<grid, 128, 0, st>>>((const block_q6_k_g*)W, xq, xs, y, rows, nb);
    else if (B == 2 && ggml_type == 13) dense_gemm_b2_fused_kernel<block_q5_k_g, dot_q5_k_coop8_b2><<<grid, 128, 0, st>>>((const block_q5_k_g*)W, xq, xs, y, rows, nb);
    else if (ggml_type == 14)           dense_gemm_small_batch_kernel<block_q6_k_g,   dot_q6_k_block>       <<<grid, 128, 0, st>>>((const block_q6_k_g*)W,   xq, xs, y, rows, nb, B);
    else if (ggml_type == 12)           dense_gemm_small_batch_kernel<block_q4_k_g,   dot_q4_k_dense_block> <<<grid, 128, 0, st>>>((const block_q4_k_g*)W,   xq, xs, y, rows, nb, B);
    else if (ggml_type == 13)           dense_gemm_small_batch_kernel<block_q5_k_g,   dot_q5_k_dense_block> <<<grid, 128, 0, st>>>((const block_q5_k_g*)W,   xq, xs, y, rows, nb, B);
    else if (ggml_type == 23)           dense_gemm_small_batch_kernel<block_iq4_xs_g, dot_iq4xs_dense_block><<<grid, 128, 0, st>>>((const block_iq4_xs_g*)W, xq, xs, y, rows, nb, B);
}

extern "C" void dequant_dense_to_fp16_stream(int ggml_type, const void* W, __half* dst, int rows, int cols, cudaStream_t st) {
    int total_blocks = (int)((size_t)rows * (size_t)cols / 256);
    if (ggml_type == 14)      dequant_q6_k_to_fp16_kernel<<<total_blocks, 64, 0, st>>>((const block_q6_k_g*)W, dst, total_blocks);
    else if (ggml_type == 12) dequant_q4_k_to_fp16_kernel<<<total_blocks, 128, 0, st>>>((const block_q4_k_g*)W, dst, total_blocks);
    else if (ggml_type == 13) dequant_q5_k_to_fp16_kernel<<<total_blocks, 128, 0, st>>>((const block_q5_k_g*)W, dst, total_blocks);
    else if (ggml_type == 23) dequant_iq4xs_to_fp16_kernel<<<total_blocks, 128, 0, st>>>((const block_iq4_xs_g*)W, dst, total_blocks);
    else if (ggml_type == 30) {
        size_t n = (size_t)rows * (size_t)cols;
        dequant_bf16_to_fp16_kernel<<<(int)((n + 255) / 256), 256, 0, st>>>((const __nv_bfloat16*)W, dst, n);
    }
}

#define DEFINE_IQ_MOE_EXPORTS(PREFIX, BLOCK_T, DOT_FN, DEQ_FN) \
extern "C" void PREFIX##_gemv_v6_top8_stream(const void* W_base, const int32_t* d_exp_idx, \
    const int32_t* xq, const float* xs, float* y, int rows, int cols, int x_batched, cudaStream_t st) { \
    int nb = cols / 256; \
    int rpb = (nb == 2) ? 64 : 16; \
    dim3 grid((rows + rpb - 1) / rpb, 8); \
    iq_gemv_sm86_top8_kernel<BLOCK_T, DOT_FN><<<grid, 128, 0, st>>>((const BLOCK_T*)W_base, d_exp_idx, xq, xs, y, rows, nb, x_batched); \
} \
extern "C" void PREFIX##_gemv_v6_top8_batch_stream(const void* W_base, const int32_t* d_exp_idx_b, \
    const int32_t* xq, const float* xs, float* y, int rows, int cols, int x_per_tk, int B, cudaStream_t st) { \
    int nb = cols / 256; \
    int rpb = (nb == 2) ? 64 : 16; \
    dim3 grid((rows + rpb - 1) / rpb, B * 8); \
    iq_gemv_sm86_top8_kernel<BLOCK_T, DOT_FN><<<grid, 128, 0, st>>>((const BLOCK_T*)W_base, d_exp_idx_b, xq, xs, y, rows, nb, x_per_tk); \
} \
extern "C" void PREFIX##_wmma_moe_grouped_stream(const void* W_base, \
    const int32_t* exp_count, const int32_t* exp_offset, const int32_t* sorted_tk, \
    const float* x_f32_base, float* y_f32_base, int rows, int cols, int x_per_tk, cudaStream_t st) { \
    int nb = cols / 256; \
    dim3 grid((rows + 63) / 64, 256); \
    iq_wmma_moe_grouped_sm86<BLOCK_T, DEQ_FN><<<grid, 128, 0, st>>>( \
        (const BLOCK_T*)W_base, exp_count, exp_offset, sorted_tk, x_f32_base, y_f32_base, rows, nb, x_per_tk); \
}


static __device__ __forceinline__ float dot_iq3_xxs_coop8(
    const block_iq3_xxs_g* __restrict__ blk, const int32_t* __restrict__ x_q8, const float* __restrict__ x_scales, int ib32)
{
    const float d = __half2float(blk->d);
    uint32_t aux32;
    memcpy(&aux32, blk->qs + 64 + 4 * ib32, 4);
    float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
    const uint8_t* qs = blk->qs + ib32 * 8;
    int32_t dp = 0;
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        uint8_t signs = GLICC_KSIGNS_IQ2XS[(aux32 >> (7 * l)) & 127];
        uint32_t g1 = GLICC_IQ3XXS_GRID[qs[2 * l + 0]];
        uint32_t g2 = GLICC_IQ3XXS_GRID[qs[2 * l + 1]];
        dp = __dp4a(apply_signs4(g1, signs & 0xF), x_q8[ib32 * 8 + 2 * l + 0], dp);
        dp = __dp4a(apply_signs4(g2, signs >>  4), x_q8[ib32 * 8 + 2 * l + 1], dp);
    }
    return db * x_scales[ib32] * (float)dp;
}

static __device__ __forceinline__ float2 dot_iq3_xxs_coop8_b2(
    const block_iq3_xxs_g* __restrict__ blk,
    const int32_t* __restrict__ x_q8_0, const float* __restrict__ x_sc_0,
    const int32_t* __restrict__ x_q8_1, const float* __restrict__ x_sc_1, int ib32)
{
    const float d = __half2float(blk->d);
    uint32_t aux32;
    memcpy(&aux32, blk->qs + 64 + 4 * ib32, 4);
    float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
    const uint8_t* qs = blk->qs + ib32 * 8;
    int32_t dp0 = 0, dp1 = 0;
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        uint8_t signs = GLICC_KSIGNS_IQ2XS[(aux32 >> (7 * l)) & 127];
        uint32_t g1 = GLICC_IQ3XXS_GRID[qs[2 * l + 0]];
        uint32_t g2 = GLICC_IQ3XXS_GRID[qs[2 * l + 1]];
        int32_t w1 = apply_signs4(g1, signs & 0xF);
        int32_t w2 = apply_signs4(g2, signs >>  4);
        dp0 = __dp4a(w1, x_q8_0[ib32 * 8 + 2 * l + 0], dp0);
        dp0 = __dp4a(w2, x_q8_0[ib32 * 8 + 2 * l + 1], dp0);
        dp1 = __dp4a(w1, x_q8_1[ib32 * 8 + 2 * l + 0], dp1);
        dp1 = __dp4a(w2, x_q8_1[ib32 * 8 + 2 * l + 1], dp1);
    }
    return make_float2(db * x_sc_0[ib32] * (float)dp0, db * x_sc_1[ib32] * (float)dp1);
}

static __device__ __forceinline__ float dot_iq2_s_coop8(
    const block_iq2_s_g* __restrict__ blk, const int32_t* __restrict__ x_q8, const float* __restrict__ x_scales, int ib32)
{
    const float d = __half2float(blk->d);
    float db0 = d * (0.5f + (float)(blk->scales[ib32] & 0xF)) * 0.25f;
    float db1 = d * (0.5f + (float)(blk->scales[ib32] >>  4)) * 0.25f;
    uint8_t qh = blk->qh[ib32];
    const uint8_t* qs = blk->qs + ib32 * 4;
    const uint8_t* signs = blk->qs + 32 + ib32 * 4;
    int32_t dp0 = 0, dp1 = 0;
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        uint32_t idx = (uint32_t)qs[l] | (((uint32_t)qh << (8 - 2 * l)) & 0x300u);
        uint64_t g8  = GLICC_IQ2S_GRID[idx];
        uint8_t  sg  = signs[l];
        int32_t w0 = apply_signs4((uint32_t)(g8 & 0xFFFFFFFFu), sg & 0xF);
        int32_t w1 = apply_signs4((uint32_t)(g8 >> 32),         sg >>  4);
        if (l < 2) {
            dp0 = __dp4a(w0, x_q8[ib32 * 8 + 2 * l + 0], dp0);
            dp0 = __dp4a(w1, x_q8[ib32 * 8 + 2 * l + 1], dp0);
        } else {
            dp1 = __dp4a(w0, x_q8[ib32 * 8 + 2 * l + 0], dp1);
            dp1 = __dp4a(w1, x_q8[ib32 * 8 + 2 * l + 1], dp1);
        }
    }
    return x_scales[ib32] * (db0 * (float)dp0 + db1 * (float)dp1);
}

static __device__ __forceinline__ float2 dot_iq2_s_coop8_b2(
    const block_iq2_s_g* __restrict__ blk,
    const int32_t* __restrict__ x_q8_0, const float* __restrict__ x_sc_0,
    const int32_t* __restrict__ x_q8_1, const float* __restrict__ x_sc_1, int ib32)
{
    const float d = __half2float(blk->d);
    float db0 = d * (0.5f + (float)(blk->scales[ib32] & 0xF)) * 0.25f;
    float db1 = d * (0.5f + (float)(blk->scales[ib32] >>  4)) * 0.25f;
    uint8_t qh = blk->qh[ib32];
    const uint8_t* qs = blk->qs + ib32 * 4;
    const uint8_t* signs = blk->qs + 32 + ib32 * 4;
    int32_t dp0a = 0, dp1a = 0, dp0b = 0, dp1b = 0;
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        uint32_t idx = (uint32_t)qs[l] | (((uint32_t)qh << (8 - 2 * l)) & 0x300u);
        uint64_t g8  = GLICC_IQ2S_GRID[idx];
        uint8_t  sg  = signs[l];
        int32_t w0 = apply_signs4((uint32_t)(g8 & 0xFFFFFFFFu), sg & 0xF);
        int32_t w1 = apply_signs4((uint32_t)(g8 >> 32),         sg >>  4);
        if (l < 2) {
            dp0a = __dp4a(w0, x_q8_0[ib32 * 8 + 2 * l + 0], dp0a);
            dp0a = __dp4a(w1, x_q8_0[ib32 * 8 + 2 * l + 1], dp0a);
            dp0b = __dp4a(w0, x_q8_1[ib32 * 8 + 2 * l + 0], dp0b);
            dp0b = __dp4a(w1, x_q8_1[ib32 * 8 + 2 * l + 1], dp0b);
        } else {
            dp1a = __dp4a(w0, x_q8_0[ib32 * 8 + 2 * l + 0], dp1a);
            dp1a = __dp4a(w1, x_q8_0[ib32 * 8 + 2 * l + 1], dp1a);
            dp1b = __dp4a(w0, x_q8_1[ib32 * 8 + 2 * l + 0], dp1b);
            dp1b = __dp4a(w1, x_q8_1[ib32 * 8 + 2 * l + 1], dp1b);
        }
    }
    return make_float2(x_sc_0[ib32] * (db0 * (float)dp0a + db1 * (float)dp1a),
                       x_sc_1[ib32] * (db0 * (float)dp0b + db1 * (float)dp1b));
}

template<typename BlockT,
         float (*Dot1Fn)(const BlockT*, const int32_t*, const float*, int),
         float2 (*Dot2Fn)(const BlockT*, const int32_t*, const float*, const int32_t*, const float*, int)>
__global__ void iq_gemv_sm86_top8_b2_dedup_kernel(
    const BlockT* __restrict__ W_base,
    const int32_t* __restrict__ d_exp_idx,
    const int32_t* __restrict__ x_q8_base,
    const float* __restrict__ x_scales_base,
    float* __restrict__ y_base,
    int rows, int nb_per_row, int x_stride_mode)
{
    int tk = blockIdx.y;
    int exp_id = d_exp_idx[tk];
    int match_tk = -1;
    if (tk >= 8) {
        for (int j = 0; j < 8; ++j) if (d_exp_idx[j] == exp_id) return;
    } else {
        for (int j = 8; j < 16; ++j) if (d_exp_idx[j] == exp_id) { match_tk = j; break; }
    }
    int sub_lane = threadIdx.x & 7;
    int row = blockIdx.x * 16 + (threadIdx.x >> 3);
    if (row >= rows) return;
    const BlockT* r = W_base + ((size_t)exp_id * (size_t)rows + (size_t)row) * (size_t)nb_per_row;
    int x0 = (x_stride_mode == 1) ? tk : (tk >> 3);
    const int32_t* xq0 = x_q8_base     + (size_t)x0 * (size_t)nb_per_row * 64;
    const float*   xs0 = x_scales_base + (size_t)x0 * (size_t)nb_per_row * 8;
    if (match_tk >= 0) {
        int x1 = (x_stride_mode == 1) ? match_tk : (match_tk >> 3);
        const int32_t* xq1 = x_q8_base     + (size_t)x1 * (size_t)nb_per_row * 64;
        const float*   xs1 = x_scales_base + (size_t)x1 * (size_t)nb_per_row * 8;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int b = 0; b < nb_per_row; ++b) {
            float2 v = Dot2Fn(r + b, xq0 + b * 64, xs0 + b * 8, xq1 + b * 64, xs1 + b * 8, sub_lane);
            acc0 += v.x; acc1 += v.y;
        }
        acc0 += __shfl_down_sync(0xffffffff, acc0, 4); acc0 += __shfl_down_sync(0xffffffff, acc0, 2); acc0 += __shfl_down_sync(0xffffffff, acc0, 1);
        acc1 += __shfl_down_sync(0xffffffff, acc1, 4); acc1 += __shfl_down_sync(0xffffffff, acc1, 2); acc1 += __shfl_down_sync(0xffffffff, acc1, 1);
        if (sub_lane == 0) {
            y_base[(size_t)tk * rows + row] = acc0;
            y_base[(size_t)match_tk * rows + row] = acc1;
        }
    } else {
        float acc = 0.0f;
        for (int b = 0; b < nb_per_row; ++b) {
            acc += Dot1Fn(r + b, xq0 + b * 64, xs0 + b * 8, sub_lane);
        }
        acc += __shfl_down_sync(0xffffffff, acc, 4); acc += __shfl_down_sync(0xffffffff, acc, 2); acc += __shfl_down_sync(0xffffffff, acc, 1);
        if (sub_lane == 0) y_base[(size_t)tk * rows + row] = acc;
    }
}

template<typename BlockT, float (*Dot1Fn)(const BlockT*, const int32_t*, const float*, int)> __global__ void iq_gemv_sm86_top8_b4_dedup_kernel(const BlockT* __restrict__, const int32_t* __restrict__, const int32_t* __restrict__, const float* __restrict__, float* __restrict__, int, int, int);
#define DEFINE_IQ_MOE_EXPORTS_DEDUP(PREFIX, BLOCK_T, DOT_FN, DOT1_COOP, DOT2_COOP, DEQ_FN) \
extern "C" void PREFIX##_gemv_v6_top8_stream(const void* W_base, const int32_t* d_exp_idx, \
    const int32_t* xq, const float* xs, float* y, int rows, int cols, int x_batched, cudaStream_t st) { \
    int nb = cols / 256; \
    int rpb = (nb == 2) ? 64 : 16; \
    dim3 grid((rows + rpb - 1) / rpb, 8); \
    iq_gemv_sm86_top8_kernel<BLOCK_T, DOT_FN><<<grid, 128, 0, st>>>((const BLOCK_T*)W_base, d_exp_idx, xq, xs, y, rows, nb, x_batched); \
} \
extern "C" void PREFIX##_gemv_v6_top8_batch_stream(const void* W_base, const int32_t* d_exp_idx_b, \
    const int32_t* xq, const float* xs, float* y, int rows, int cols, int x_per_tk, int B, cudaStream_t st) { \
    int nb = cols / 256; \
    if (B == 2) { \
        dim3 grid((rows + 15) / 16, 16); \
        iq_gemv_sm86_top8_b2_dedup_kernel<BLOCK_T, DOT1_COOP, DOT2_COOP><<<grid, 128, 0, st>>>((const BLOCK_T*)W_base, d_exp_idx_b, xq, xs, y, rows, nb, x_per_tk); \
    } else if (B == 4) { \
        dim3 grid((rows + 15) / 16, 32); \
        iq_gemv_sm86_top8_b4_dedup_kernel<BLOCK_T, DOT1_COOP><<<grid, 128, 0, st>>>((const BLOCK_T*)W_base, d_exp_idx_b, xq, xs, y, rows, nb, x_per_tk); \
    } else { \
        int rpb = (nb == 2) ? 64 : 16; \
        dim3 grid((rows + rpb - 1) / rpb, B * 8); \
        iq_gemv_sm86_top8_kernel<BLOCK_T, DOT_FN><<<grid, 128, 0, st>>>((const BLOCK_T*)W_base, d_exp_idx_b, xq, xs, y, rows, nb, x_per_tk); \
    } \
} \
extern "C" void PREFIX##_wmma_moe_grouped_stream(const void* W_base, \
    const int32_t* exp_count, const int32_t* exp_offset, const int32_t* sorted_tk, \
    const float* x_f32_base, float* y_f32_base, int rows, int cols, int x_per_tk, cudaStream_t st) { \
    int nb = cols / 256; \
    dim3 grid((rows + 63) / 64, 256); \
    iq_wmma_moe_grouped_sm86<BLOCK_T, DEQ_FN><<<grid, 128, 0, st>>>( \
        (const BLOCK_T*)W_base, exp_count, exp_offset, sorted_tk, x_f32_base, y_f32_base, rows, nb, x_per_tk); \
}

DEFINE_IQ_MOE_EXPORTS_DEDUP(iq3_xxs, block_iq3_xxs_g, dot_iq3_xxs_block, dot_iq3_xxs_coop8, dot_iq3_xxs_coop8_b2, dequant_iq3_xxs_sub32)
DEFINE_IQ_MOE_EXPORTS_DEDUP(iq2_s,   block_iq2_s_g,   dot_iq2_s_block,   dot_iq2_s_coop8,   dot_iq2_s_coop8_b2,   dequant_iq2_s_sub32)
DEFINE_IQ_MOE_EXPORTS(iq2_xxs, block_iq2_xxs_g, dot_iq2_xxs_block, dequant_iq2_xxs_sub32)
DEFINE_IQ_MOE_EXPORTS(iq2_xs,  block_iq2_xs_g,  dot_iq2_xs_block,  dequant_iq2_xs_sub32)
DEFINE_IQ_MOE_EXPORTS(iq1_m,   block_iq1_m_g,   dot_iq1_m_block,   dequant_iq1_m_sub32)


// ---- Fused B=2 Expert-Dedup MoE (gate + up + SwiGLU + Q8_1) for IQ2_S & IQ3_XXS ----
static __device__ __forceinline__ void quant32_smem_to_q8_g(const float* s_val, int8_t* xq_dst, float* xs_dst, int lane) {
    float v = s_val[lane];
    float amax = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
    float sc = amax / 127.0f;
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv);
    if (q > 127) q = 127; if (q < -127) q = -127;
    xq_dst[lane] = (int8_t)q;
    if (lane == 0) *xs_dst = sc;
}

template<typename BlockT,
         float (*Dot1Fn)(const BlockT*, const int32_t*, const float*, int),
         float2 (*Dot2Fn)(const BlockT*, const int32_t*, const float*, const int32_t*, const float*, int)>
__global__ void __launch_bounds__(256, 4)
iq_moe_fused_gate_up_swiglu_q8_b2_kernel(
    const BlockT* __restrict__ W_gate_base,
    const BlockT* __restrict__ W_up_base,
    const int32_t* __restrict__ d_exp_idx,
    const int32_t* __restrict__ x_q8_base,
    const float* __restrict__ x_scales_base,
    int8_t* __restrict__ out_xq,
    float* __restrict__ out_xs,
    int rows, int nb_per_row)
{
    int k = blockIdx.y;
    int exp_id = d_exp_idx[k];
    int match_k = -1;
    if (k >= 8) {
        for (int j = 0; j < 8; ++j) if (d_exp_idx[j] == exp_id) return;
    } else {
        for (int j = 8; j < 16; ++j) if (d_exp_idx[j] == exp_id) { match_k = j; break; }
    }
    __shared__ float s_sw0[32], s_sw1[32];

    int sub_lane = threadIdx.x & 7;
    int local_r  = threadIdx.x >> 3;
    int row      = blockIdx.x * 32 + local_r;
    if (row >= rows) return;

    size_t row_off = ((size_t)exp_id * (size_t)rows + (size_t)row) * (size_t)nb_per_row;
    const BlockT* rg = W_gate_base + row_off;
    const BlockT* ru = W_up_base   + row_off;
    int x0 = k >> 3;
    const int32_t* xq0 = x_q8_base     + (size_t)x0 * (size_t)nb_per_row * 64;
    const float*   xs0 = x_scales_base + (size_t)x0 * (size_t)nb_per_row * 8;

    if (match_k >= 0) {
        int x1 = match_k >> 3;
        const int32_t* xq1 = x_q8_base     + (size_t)x1 * (size_t)nb_per_row * 64;
        const float*   xs1 = x_scales_base + (size_t)x1 * (size_t)nb_per_row * 8;
        float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
        for (int b = 0; b < nb_per_row; ++b) {
            float2 vg = Dot2Fn(rg + b, xq0 + b * 64, xs0 + b * 8, xq1 + b * 64, xs1 + b * 8, sub_lane);
            float2 vu = Dot2Fn(ru + b, xq0 + b * 64, xs0 + b * 8, xq1 + b * 64, xs1 + b * 8, sub_lane);
            g0 += vg.x; g1 += vg.y; u0 += vu.x; u1 += vu.y;
        }
        g0 += __shfl_down_sync(0xffffffff, g0, 4); g0 += __shfl_down_sync(0xffffffff, g0, 2); g0 += __shfl_down_sync(0xffffffff, g0, 1);
        g1 += __shfl_down_sync(0xffffffff, g1, 4); g1 += __shfl_down_sync(0xffffffff, g1, 2); g1 += __shfl_down_sync(0xffffffff, g1, 1);
        u0 += __shfl_down_sync(0xffffffff, u0, 4); u0 += __shfl_down_sync(0xffffffff, u0, 2); u0 += __shfl_down_sync(0xffffffff, u0, 1);
        u1 += __shfl_down_sync(0xffffffff, u1, 4); u1 += __shfl_down_sync(0xffffffff, u1, 2); u1 += __shfl_down_sync(0xffffffff, u1, 1);
        if (sub_lane == 0) {
            s_sw0[local_r] = (g0 / (1.0f + expf(-g0))) * u0;
            s_sw1[local_r] = (g1 / (1.0f + expf(-g1))) * u1;
        }
        __syncthreads();
        if (threadIdx.x < 32) {
            int blk_idx = blockIdx.x;
            quant32_smem_to_q8_g(s_sw0, out_xq + ((size_t)k * rows + blk_idx * 32), out_xs + ((size_t)k * (rows / 32) + blk_idx), threadIdx.x);
        } else if (threadIdx.x < 64) {
            int blk_idx = blockIdx.x;
            quant32_smem_to_q8_g(s_sw1, out_xq + ((size_t)match_k * rows + blk_idx * 32), out_xs + ((size_t)match_k * (rows / 32) + blk_idx), threadIdx.x - 32);
        }
    } else {
        float g0 = 0.0f, u0 = 0.0f;
        for (int b = 0; b < nb_per_row; ++b) {
            g0 += Dot1Fn(rg + b, xq0 + b * 64, xs0 + b * 8, sub_lane);
            u0 += Dot1Fn(ru + b, xq0 + b * 64, xs0 + b * 8, sub_lane);
        }
        g0 += __shfl_down_sync(0xffffffff, g0, 4); g0 += __shfl_down_sync(0xffffffff, g0, 2); g0 += __shfl_down_sync(0xffffffff, g0, 1);
        u0 += __shfl_down_sync(0xffffffff, u0, 4); u0 += __shfl_down_sync(0xffffffff, u0, 2); u0 += __shfl_down_sync(0xffffffff, u0, 1);
        if (sub_lane == 0) s_sw0[local_r] = (g0 / (1.0f + expf(-g0))) * u0;
        __syncthreads();
        if (threadIdx.x < 32) {
            int blk_idx = blockIdx.x;
            quant32_smem_to_q8_g(s_sw0, out_xq + ((size_t)k * rows + blk_idx * 32), out_xs + ((size_t)k * (rows / 32) + blk_idx), threadIdx.x);
        }
    }
}

extern "C" void iq2_s_moe_fused_gate_up_swiglu_q8_b2_stream(
    const void* W_gate, const void* W_up, const int32_t* d_exp_idx,
    const int32_t* xq, const float* xs, int8_t* out_xq, float* out_xs,
    int rows, int cols, cudaStream_t st)
{
    dim3 grid((rows + 31) / 32, 16);
    iq_moe_fused_gate_up_swiglu_q8_b2_kernel<block_iq2_s_g, dot_iq2_s_coop8, dot_iq2_s_coop8_b2><<<grid, 256, 0, st>>>(
        (const block_iq2_s_g*)W_gate, (const block_iq2_s_g*)W_up, d_exp_idx, xq, xs, out_xq, out_xs, rows, cols / 256);
}

extern "C" void iq3_xxs_moe_fused_gate_up_swiglu_q8_b2_stream(
    const void* W_gate, const void* W_up, const int32_t* d_exp_idx,
    const int32_t* xq, const float* xs, int8_t* out_xq, float* out_xs,
    int rows, int cols, cudaStream_t st)
{
    dim3 grid((rows + 31) / 32, 16);
    iq_moe_fused_gate_up_swiglu_q8_b2_kernel<block_iq3_xxs_g, dot_iq3_xxs_coop8, dot_iq3_xxs_coop8_b2><<<grid, 256, 0, st>>>(
        (const block_iq3_xxs_g*)W_gate, (const block_iq3_xxs_g*)W_up, d_exp_idx, xq, xs, out_xq, out_xs, rows, cols / 256);
}


template<typename BlockT, float (*Dot1Fn)(const BlockT*, const int32_t*, const float*, int)>
__global__ void __launch_bounds__(256, 4)
iq_moe_fused_gate_up_swiglu_q8_b4_kernel(
    const BlockT* __restrict__ W_gate_base,
    const BlockT* __restrict__ W_up_base,
    const int32_t* __restrict__ d_exp_idx,
    const int32_t* __restrict__ x_q8_base,
    const float* __restrict__ x_scales_base,
    int8_t* __restrict__ out_xq,
    float* __restrict__ out_xs,
    int rows, int nb_per_row)
{
    int k = blockIdx.y;
    int exp_id = d_exp_idx[k];
    for (int j = 0; j < k; ++j) if (d_exp_idx[j] == exp_id) return;
    int slots[4]; int n_m = 0;
    for (int j = k; j < 32; ++j) if (d_exp_idx[j] == exp_id && n_m < 4) slots[n_m++] = j;

    __shared__ float s_sw[4][32];
    int sub_lane = threadIdx.x & 7;
    int local_r  = threadIdx.x >> 3;
    int row      = blockIdx.x * 32 + local_r;
    if (row >= rows) return;

    size_t row_off = ((size_t)exp_id * (size_t)rows + (size_t)row) * (size_t)nb_per_row;
    const BlockT* rg = W_gate_base + row_off;
    const BlockT* ru = W_up_base   + row_off;
    float gv[4] = {0,0,0,0}, uv[4] = {0,0,0,0};
    for (int b = 0; b < nb_per_row; ++b) {
        const BlockT* bg = rg + b;
        const BlockT* bu = ru + b;
        for (int m = 0; m < n_m; ++m) {
            int xm = slots[m] >> 3;
            const int32_t* xqm = x_q8_base     + (size_t)xm * (size_t)nb_per_row * 64 + b * 64;
            const float*   xsm = x_scales_base + (size_t)xm * (size_t)nb_per_row * 8  + b * 8;
            gv[m] += Dot1Fn(bg, xqm, xsm, sub_lane);
            uv[m] += Dot1Fn(bu, xqm, xsm, sub_lane);
        }
    }
    for (int m = 0; m < n_m; ++m) {
        float g = gv[m], u = uv[m];
        g += __shfl_down_sync(0xffffffff, g, 4); g += __shfl_down_sync(0xffffffff, g, 2); g += __shfl_down_sync(0xffffffff, g, 1);
        u += __shfl_down_sync(0xffffffff, u, 4); u += __shfl_down_sync(0xffffffff, u, 2); u += __shfl_down_sync(0xffffffff, u, 1);
        if (sub_lane == 0) s_sw[m][local_r] = (g / (1.0f + expf(-g))) * u;
    }
    __syncthreads();
    int w = threadIdx.x >> 5;
    int l = threadIdx.x & 31;
    if (w < n_m) {
        int sk = slots[w];
        quant32_smem_to_q8_g(s_sw[w], out_xq + ((size_t)sk * rows + blockIdx.x * 32), out_xs + ((size_t)sk * (rows / 32) + blockIdx.x), l);
    }
}

template<typename BlockT, float (*Dot1Fn)(const BlockT*, const int32_t*, const float*, int)>
__global__ void iq_gemv_sm86_top8_b4_dedup_kernel(
    const BlockT* __restrict__ W_base,
    const int32_t* __restrict__ d_exp_idx,
    const int32_t* __restrict__ x_q8_base,
    const float* __restrict__ x_scales_base,
    float* __restrict__ y_base,
    int rows, int nb_per_row, int x_stride_mode)
{
    int k = blockIdx.y;
    int exp_id = d_exp_idx[k];
    for (int j = 0; j < k; ++j) if (d_exp_idx[j] == exp_id) return;
    int slots[4]; int n_m = 0;
    for (int j = k; j < 32; ++j) if (d_exp_idx[j] == exp_id && n_m < 4) slots[n_m++] = j;

    int sub_lane = threadIdx.x & 7;
    int row = blockIdx.x * 16 + (threadIdx.x >> 3);
    if (row >= rows) return;
    const BlockT* r = W_base + ((size_t)exp_id * (size_t)rows + (size_t)row) * (size_t)nb_per_row;
    float acc[4] = {0,0,0,0};
    for (int b = 0; b < nb_per_row; ++b) {
        const BlockT* blk = r + b;
        for (int m = 0; m < n_m; ++m) {
            int xm = (x_stride_mode == 1) ? slots[m] : (slots[m] >> 3);
            const int32_t* xqm = x_q8_base     + (size_t)xm * (size_t)nb_per_row * 64 + b * 64;
            const float*   xsm = x_scales_base + (size_t)xm * (size_t)nb_per_row * 8  + b * 8;
            acc[m] += Dot1Fn(blk, xqm, xsm, sub_lane);
        }
    }
    for (int m = 0; m < n_m; ++m) {
        float a = acc[m];
        a += __shfl_down_sync(0xffffffff, a, 4); a += __shfl_down_sync(0xffffffff, a, 2); a += __shfl_down_sync(0xffffffff, a, 1);
        if (sub_lane == 0) y_base[(size_t)slots[m] * rows + row] = a;
    }
}

extern "C" void iq2_s_moe_fused_gate_up_swiglu_q8_b4_stream(
    const void* W_gate, const void* W_up, const int32_t* d_exp_idx,
    const int32_t* xq, const float* xs, int8_t* out_xq, float* out_xs,
    int rows, int cols, cudaStream_t st)
{
    dim3 grid((rows + 31) / 32, 32);
    iq_moe_fused_gate_up_swiglu_q8_b4_kernel<block_iq2_s_g, dot_iq2_s_coop8><<<grid, 256, 0, st>>>(
        (const block_iq2_s_g*)W_gate, (const block_iq2_s_g*)W_up, d_exp_idx, xq, xs, out_xq, out_xs, rows, cols / 256);
}

extern "C" void iq3_xxs_moe_fused_gate_up_swiglu_q8_b4_stream(
    const void* W_gate, const void* W_up, const int32_t* d_exp_idx,
    const int32_t* xq, const float* xs, int8_t* out_xq, float* out_xs,
    int rows, int cols, cudaStream_t st)
{
    dim3 grid((rows + 31) / 32, 32);
    iq_moe_fused_gate_up_swiglu_q8_b4_kernel<block_iq3_xxs_g, dot_iq3_xxs_coop8><<<grid, 256, 0, st>>>(
        (const block_iq3_xxs_g*)W_gate, (const block_iq3_xxs_g*)W_up, d_exp_idx, xq, xs, out_xq, out_xs, rows, cols / 256);
}
