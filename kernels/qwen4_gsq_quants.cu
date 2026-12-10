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

        // 4 quadrants of 32 weights each; each quadrant has 2 sub-scales of 16 weights
        int32_t dp0_lo = 0, dp0_hi = 0;
        int32_t dp1_lo = 0, dp1_hi = 0;
        int32_t dp2_lo = 0, dp2_hi = 0;
        int32_t dp3_lo = 0, dp3_hi = 0;

        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            int l = g * 4;
            int w0 = 0, w1 = 0, w2 = 0, w3 = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int idx = l + k;
                uint8_t ql0 = ql[idx];
                uint8_t ql1 = ql[idx + 32];
                uint8_t qhv = qh[idx];
                int q1 = (int)((ql0 & 0xF) | (((qhv >> 0) & 3) << 4)) - 32;
                int q2 = (int)((ql1 & 0xF) | (((qhv >> 2) & 3) << 4)) - 32;
                int q3 = (int)((ql0 >>  4) | (((qhv >> 4) & 3) << 4)) - 32;
                int q4 = (int)((ql1 >>  4) | (((qhv >> 6) & 3) << 4)) - 32;
                w0 |= (q1 & 0xFF) << (k * 8);
                w1 |= (q2 & 0xFF) << (k * 8);
                w2 |= (q3 & 0xFF) << (k * 8);
                w3 |= (q4 & 0xFF) << (k * 8);
            }
            if (g < 4) {
                dp0_lo = __dp4a(w0, xq[0  + g], dp0_lo);
                dp1_lo = __dp4a(w1, xq[8  + g], dp1_lo);
                dp2_lo = __dp4a(w2, xq[16 + g], dp2_lo);
                dp3_lo = __dp4a(w3, xq[24 + g], dp3_lo);
            } else {
                dp0_hi = __dp4a(w0, xq[0  + g], dp0_hi);
                dp1_hi = __dp4a(w1, xq[8  + g], dp1_hi);
                dp2_hi = __dp4a(w2, xq[16 + g], dp2_hi);
                dp3_hi = __dp4a(w3, xq[24 + g], dp3_hi);
            }
        }
        sum += xs[0] * (float)(sc[0] * dp0_lo + sc[1] * dp0_hi);
        sum += xs[1] * (float)(sc[2] * dp1_lo + sc[3] * dp1_hi);
        sum += xs[2] * (float)(sc[4] * dp2_lo + sc[5] * dp2_hi);
        sum += xs[3] * (float)(sc[6] * dp3_lo + sc[7] * dp3_hi);
    }
    return d * sum;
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
    for (int b = sub_lane; b < nb_per_row; b += 8) {
        acc += dot_q6_k_block(r + b, x_q8 + b * 64, x_scales + b * 8);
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
        uint8_t u0 = 1u << (2 * j + 0);
        uint8_t u1 = 1u << (2 * j + 1);
        int32_t dp0 = 0, s0 = 0, dp1 = 0, s1 = 0;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            int l = g * 4;
            int32_t lo = 0, hi = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint8_t qv = q[l + k];
                uint8_t hv = blk->qh[l + k];
                int v0 = (qv & 0xF) + ((hv & u0) ? 16 : 0);
                int v1 = (qv >>  4) + ((hv & u1) ? 16 : 0);
                lo |= (v0 & 0xFF) << (k * 8);
                hi |= (v1 & 0xFF) << (k * 8);
            }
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
    for (int b = sub_lane; b < nb; b += 8) acc += dot_q4_k_dense_block(r + b, xq + b * 64, xs + b * 8);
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
    for (int b = sub_lane; b < nb; b += 8) acc += dot_q5_k_dense_block(r + b, xq + b * 64, xs + b * 8);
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
    int x_idx = (x_stride_mode == 1) ? tk : ((x_stride_mode == 0) ? 0 : (tk >> 3));
    const int32_t* x_q8     = x_q8_base     + (size_t)x_idx * (size_t)nb_per_row * 64;
    const float*   x_scales = x_scales_base + (size_t)x_idx * (size_t)nb_per_row * 8;
    float* y = y_base + (size_t)tk * (size_t)rows;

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

extern "C" void dense_gemm_small_batch_stream(int ggml_type, const void* W, const int32_t* xq, const float* xs, float* y, int rows, int cols, int B, cudaStream_t st) {
    int nb = cols / 256;
    int grid = (rows + 15) / 16;
    if (ggml_type == 14)      dense_gemm_small_batch_kernel<block_q6_k_g,   dot_q6_k_block>       <<<grid, 128, 0, st>>>((const block_q6_k_g*)W,   xq, xs, y, rows, nb, B);
    else if (ggml_type == 12) dense_gemm_small_batch_kernel<block_q4_k_g,   dot_q4_k_dense_block> <<<grid, 128, 0, st>>>((const block_q4_k_g*)W,   xq, xs, y, rows, nb, B);
    else if (ggml_type == 13) dense_gemm_small_batch_kernel<block_q5_k_g,   dot_q5_k_dense_block> <<<grid, 128, 0, st>>>((const block_q5_k_g*)W,   xq, xs, y, rows, nb, B);
    else if (ggml_type == 23) dense_gemm_small_batch_kernel<block_iq4_xs_g, dot_iq4xs_dense_block><<<grid, 128, 0, st>>>((const block_iq4_xs_g*)W, xq, xs, y, rows, nb, B);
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
    dim3 grid((rows + 15) / 16, 8); \
    iq_gemv_sm86_top8_kernel<BLOCK_T, DOT_FN><<<grid, 128, 0, st>>>((const BLOCK_T*)W_base, d_exp_idx, xq, xs, y, rows, nb, x_batched); \
} \
extern "C" void PREFIX##_gemv_v6_top8_batch_stream(const void* W_base, const int32_t* d_exp_idx_b, \
    const int32_t* xq, const float* xs, float* y, int rows, int cols, int x_per_tk, int B, cudaStream_t st) { \
    int nb = cols / 256; \
    dim3 grid((rows + 15) / 16, B * 8); \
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

DEFINE_IQ_MOE_EXPORTS(iq3_xxs, block_iq3_xxs_g, dot_iq3_xxs_block, dequant_iq3_xxs_sub32)
DEFINE_IQ_MOE_EXPORTS(iq2_s,   block_iq2_s_g,   dot_iq2_s_block,   dequant_iq2_s_sub32)
DEFINE_IQ_MOE_EXPORTS(iq2_xxs, block_iq2_xxs_g, dot_iq2_xxs_block, dequant_iq2_xxs_sub32)
DEFINE_IQ_MOE_EXPORTS(iq2_xs,  block_iq2_xs_g,  dot_iq2_xs_block,  dequant_iq2_xs_sub32)
DEFINE_IQ_MOE_EXPORTS(iq1_m,   block_iq1_m_g,   dot_iq1_m_block,   dequant_iq1_m_sub32)
