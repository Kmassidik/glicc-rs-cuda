#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <stdint.h>
#include <stdio.h>
#include <math.h>

using namespace nvcuda;

struct __attribute__((packed)) block_iq4_xs_w {
    uint16_t d;
    uint16_t scales_h;
    uint8_t  scales_l[4];
    uint8_t  qs[128];
};

// Single-launch Tensor-Core WMMA Grouped IQ4_XS MoE GEMM!
// Grid: ((rows + 63) / 64, 256), Block: 128 threads (4 warps, 16 rows/warp)
// Dequantizes 64x32 IQ4_XS sub-blocks into __shared__ half -> 2x wmma::mma_sync (16x16x16 FP16->F32)
__global__ void __launch_bounds__(128, 8)
iq4xs_wmma_moe_grouped_sm86(const block_iq4_xs_w* __restrict__ W_base,
                            const int32_t* __restrict__ exp_count,
                            const int32_t* __restrict__ exp_offset,
                            const int32_t* __restrict__ sorted_tk,
                            const float* __restrict__ x_f32_base,
                            float* __restrict__ y_f32_base,
                            int rows, int nb_per_row, int x_per_tk) {
    int e = blockIdx.y; // 0..255
    int cnt = exp_count[e];
    if (cnt == 0) return;
    int off = exp_offset[e];
    int row_base = blockIdx.x * 64;
    if (row_base >= rows) return;

    __shared__ union {
        struct {
            half W[64][40];
            half X[16][40];
        } ab;
        float C[64][16];
    } smem;
    auto& s_W = smem.ab.W;
    auto& s_X = smem.ab.X;
    auto& s_C = smem.C;

    int tid = threadIdx.x;
    int lane = tid & 31;
    // Register LUT via warp shuffle (zero shared-memory traffic!)
    static constexpr int8_t LUT_INIT[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
    float my_lut = (float)LUT_INIT[lane & 15];

    int warp_id = tid >> 5;
    int cols = nb_per_row * 256;
    const block_iq4_xs_w* W_e = W_base + (size_t)e * (size_t)rows * (size_t)nb_per_row;

    // Loop over tokens routed to expert e in tiles of 16
    for (int base_t = 0; base_t < cnt; base_t += 16) {
        int tile_n = cnt - base_t;
        if (tile_n > 16) tile_n = 16;

        __shared__ int s_tk[16];
        __shared__ int s_xi[16];
        if (tid < 16) {
            int tk = (tid < tile_n) ? sorted_tk[off + base_t + tid] : 0;
            s_tk[tid] = tk;
            s_xi[tid] = x_per_tk ? tk : (tk >> 3);
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
        wmma::fill_fragment(c_frag, 0.0f);

        for (int b = 0; b < nb_per_row; b++) {
            for (int ib = 0; ib < 8; ib++) {
                // 1. Dequantize 64 rows x 32 cols: 2 threads/row, vectorized uint2 load + 2x uint4 shared stores!
                int r_loc = tid >> 1; // 0..63
                int half_id = tid & 1; // 0 -> bytes 0..7 (elems 0..7, 16..23), 1 -> bytes 8..15 (elems 8..15, 24..31)
                int r_glob = row_base + r_loc;
                int c0 = half_id * 8;
                half2 lo_h2[4], hi_h2[4];
                if (r_glob < rows) {
                    const block_iq4_xs_w* blk = W_e + (size_t)r_glob * nb_per_row + b;
                    float d_super = __half2float(*reinterpret_cast<const __half*>(&blk->d));
                    int ls = ((blk->scales_l[ib >> 1] >> ((ib & 1) * 4)) & 0x0f) | (((blk->scales_h >> (2 * ib)) & 0x03) << 4);
                    float dl = d_super * (float)(ls - 32);
                    const uint8_t* qs = blk->qs + ib * 16 + half_id * 8;
                    #pragma unroll
                    for (int i = 0; i < 4; i++) {
                        uint8_t q0 = qs[2 * i];
                        uint8_t q1 = qs[2 * i + 1];
                        float l0 = __shfl_sync(0xffffffff, my_lut, q0 & 0x0f) * dl;
                        float l1 = __shfl_sync(0xffffffff, my_lut, q1 & 0x0f) * dl;
                        float h0 = __shfl_sync(0xffffffff, my_lut, q0 >> 4)   * dl;
                        float h1 = __shfl_sync(0xffffffff, my_lut, q1 >> 4)   * dl;
                        lo_h2[i] = __floats2half2_rn(l0, l1);
                        hi_h2[i] = __floats2half2_rn(h0, h1);
                    }
                } else {
                    half2 z = __floats2half2_rn(0.0f, 0.0f);
                    #pragma unroll
                    for (int i = 0; i < 4; i++) { lo_h2[i] = z; hi_h2[i] = z; }
                }
                *reinterpret_cast<uint4*>(&s_W[r_loc][c0])      = *reinterpret_cast<const uint4*>(lo_h2);
                *reinterpret_cast<uint4*>(&s_W[r_loc][c0 + 16]) = *reinterpret_cast<const uint4*>(hi_h2);

                // 2. Load 16 tokens x 32 cols of X into s_X[16][40] (vectorized float4 -> 2x half2 = 128 threads x 1 float4!)
                int col_base = b * 256 + ib * 32;
                int j = tid >> 3;        // 0..15
                int c4 = (tid & 7) * 4;  // 0, 4, 8, ..., 28
                if (j < tile_n) {
                    float4 xv = *reinterpret_cast<const float4*>(x_f32_base + (size_t)s_xi[j] * cols + col_base + c4);
                    *reinterpret_cast<half2*>(&s_X[j][c4])     = __floats2half2_rn(xv.x, xv.y);
                    *reinterpret_cast<half2*>(&s_X[j][c4 + 2]) = __floats2half2_rn(xv.z, xv.w);
                } else {
                    half2 z = __floats2half2_rn(0.0f, 0.0f);
                    *reinterpret_cast<half2*>(&s_X[j][c4])     = z;
                    *reinterpret_cast<half2*>(&s_X[j][c4 + 2]) = z;
                }
                __syncthreads();

                // 3. Tensor-Core WMMA: 2 tiles of k=16 (ld=40!)
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag;
                wmma::load_matrix_sync(a_frag, &s_W[warp_id * 16][0], 40);
                wmma::load_matrix_sync(b_frag, &s_X[0][0], 40);
                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);

                wmma::load_matrix_sync(a_frag, &s_W[warp_id * 16][16], 40);
                wmma::load_matrix_sync(b_frag, &s_X[0][16], 40);
                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
                __syncthreads();
            }
        }

        // 4. Store accumulator to s_C[64][16] and scatter valid columns to y_f32_base
        wmma::store_matrix_sync(&s_C[warp_id * 16][0], c_frag, 16, wmma::mem_row_major);
        __syncthreads();
        for (int idx = tid; idx < 64 * 16; idx += 128) {
            int r_loc = idx >> 4; // 0..63
            int j     = idx & 15; // 0..15
            int r_glob = row_base + r_loc;
            if (j < tile_n && r_glob < rows) {
                y_f32_base[(size_t)s_tk[j] * rows + r_glob] = s_C[r_loc][j];
            }
        }
        __syncthreads();
    }
}

extern "C" void iq4xs_wmma_moe_grouped_stream(const void* W_base,
                                              const int32_t* exp_count, const int32_t* exp_offset, const int32_t* sorted_tk,
                                              const float* x_f32_base, float* y_f32_base,
                                              int rows, int cols, int x_per_tk, cudaStream_t st) {
    int nb = cols / 256;
    dim3 grid((rows + 63) / 64, 256);
    iq4xs_wmma_moe_grouped_sm86<<<grid, 128, 0, st>>>(
        (const block_iq4_xs_w*)W_base, exp_count, exp_offset, sorted_tk, x_f32_base, y_f32_base, rows, nb, x_per_tk
    );
}

struct __attribute__((packed)) block_q4_k_w {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qs[128];
};

struct __attribute__((packed)) block_q5_k_w {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qh[32];
    uint8_t  qs[128];
};

__device__ __forceinline__ void get_scale_min_k4_dev(int j, const uint8_t* __restrict__ q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4)  | ((q[j]     >> 6) << 4);
    }
}

__global__ void __launch_bounds__(128, 8)
q4_k_wmma_moe_grouped_sm86(const block_q4_k_w* __restrict__ W_base,
                           const int32_t* __restrict__ exp_count,
                           const int32_t* __restrict__ exp_offset,
                           const int32_t* __restrict__ sorted_tk,
                           const float* __restrict__ x_f32_base,
                           float* __restrict__ y_f32_base,
                           int rows, int nb_per_row, int x_per_tk) {
    int e = blockIdx.y;
    int cnt = exp_count[e];
    if (cnt == 0) return;
    int off = exp_offset[e];
    int row_base = blockIdx.x * 64;
    if (row_base >= rows) return;

    __shared__ union {
        struct {
            half W[64][40];
            half X[16][40];
        } ab;
        float C[64][16];
    } smem;
    auto& s_W = smem.ab.W;
    auto& s_X = smem.ab.X;
    auto& s_C = smem.C;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int cols = nb_per_row * 256;
    const block_q4_k_w* W_e = W_base + (size_t)e * (size_t)rows * (size_t)nb_per_row;

    for (int base_t = 0; base_t < cnt; base_t += 16) {
        int tile_n = cnt - base_t;
        if (tile_n > 16) tile_n = 16;

        __shared__ int s_tk[16];
        __shared__ int s_xi[16];
        if (tid < 16) {
            int tk = (tid < tile_n) ? sorted_tk[off + base_t + tid] : 0;
            s_tk[tid] = tk;
            s_xi[tid] = x_per_tk ? tk : (tk >> 3);
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
        wmma::fill_fragment(c_frag, 0.0f);

        for (int b = 0; b < nb_per_row; b++) {
            for (int ib = 0; ib < 8; ib++) {
                int r_loc = tid >> 1;
                int half_id = tid & 1;
                int r_glob = row_base + r_loc;
                int c0 = half_id * 16;
                half2 h2a[4], h2b[4];
                if (r_glob < rows) {
                    const block_q4_k_w* blk = W_e + (size_t)r_glob * nb_per_row + b;
                    float d_sup = __half2float(*reinterpret_cast<const __half*>(&blk->d));
                    float m_sup = __half2float(*reinterpret_cast<const __half*>(&blk->dmin));
                    uint8_t sc, mn;
                    get_scale_min_k4_dev(ib, blk->scales, &sc, &mn);
                    float dl = d_sup * (float)sc;
                    float ml = m_sup * (float)mn;
                    const uint8_t* qs = blk->qs + (ib >> 1) * 32 + c0;
                    int is_hi = ib & 1;
                    #pragma unroll
                    for (int i = 0; i < 4; i++) {
                        uint8_t q0 = qs[2 * i], q1 = qs[2 * i + 1];
                        int v0 = is_hi ? (q0 >> 4) : (q0 & 0x0f);
                        int v1 = is_hi ? (q1 >> 4) : (q1 & 0x0f);
                        h2a[i] = __floats2half2_rn(dl * (float)v0 - ml, dl * (float)v1 - ml);
                    }
                    #pragma unroll
                    for (int i = 0; i < 4; i++) {
                        uint8_t q0 = qs[8 + 2 * i], q1 = qs[8 + 2 * i + 1];
                        int v0 = is_hi ? (q0 >> 4) : (q0 & 0x0f);
                        int v1 = is_hi ? (q1 >> 4) : (q1 & 0x0f);
                        h2b[i] = __floats2half2_rn(dl * (float)v0 - ml, dl * (float)v1 - ml);
                    }
                } else {
                    half2 z = __floats2half2_rn(0.0f, 0.0f);
                    #pragma unroll
                    for (int i = 0; i < 4; i++) { h2a[i] = z; h2b[i] = z; }
                }
                *reinterpret_cast<uint4*>(&s_W[r_loc][c0])     = *reinterpret_cast<const uint4*>(h2a);
                *reinterpret_cast<uint4*>(&s_W[r_loc][c0 + 8]) = *reinterpret_cast<const uint4*>(h2b);

                int col_base = b * 256 + ib * 32;
                int j = tid >> 3;
                int c4 = (tid & 7) * 4;
                if (j < tile_n) {
                    float4 xv = *reinterpret_cast<const float4*>(x_f32_base + (size_t)s_xi[j] * cols + col_base + c4);
                    *reinterpret_cast<half2*>(&s_X[j][c4])     = __floats2half2_rn(xv.x, xv.y);
                    *reinterpret_cast<half2*>(&s_X[j][c4 + 2]) = __floats2half2_rn(xv.z, xv.w);
                } else {
                    half2 z = __floats2half2_rn(0.0f, 0.0f);
                    *reinterpret_cast<half2*>(&s_X[j][c4])     = z;
                    *reinterpret_cast<half2*>(&s_X[j][c4 + 2]) = z;
                }
                __syncthreads();

                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag;
                wmma::load_matrix_sync(a_frag, &s_W[warp_id * 16][0], 40);
                wmma::load_matrix_sync(b_frag, &s_X[0][0], 40);
                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);

                wmma::load_matrix_sync(a_frag, &s_W[warp_id * 16][16], 40);
                wmma::load_matrix_sync(b_frag, &s_X[0][16], 40);
                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
                __syncthreads();
            }
        }

        wmma::store_matrix_sync(&s_C[warp_id * 16][0], c_frag, 16, wmma::mem_row_major);
        __syncthreads();
        for (int idx = tid; idx < 64 * 16; idx += 128) {
            int r_loc = idx >> 4;
            int j     = idx & 15;
            int r_glob = row_base + r_loc;
            if (j < tile_n && r_glob < rows) {
                y_f32_base[(size_t)s_tk[j] * rows + r_glob] = s_C[r_loc][j];
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(128, 8)
q5_k_wmma_moe_grouped_sm86(const block_q5_k_w* __restrict__ W_base,
                           const int32_t* __restrict__ exp_count,
                           const int32_t* __restrict__ exp_offset,
                           const int32_t* __restrict__ sorted_tk,
                           const float* __restrict__ x_f32_base,
                           float* __restrict__ y_f32_base,
                           int rows, int nb_per_row, int x_per_tk) {
    int e = blockIdx.y;
    int cnt = exp_count[e];
    if (cnt == 0) return;
    int off = exp_offset[e];
    int row_base = blockIdx.x * 64;
    if (row_base >= rows) return;

    __shared__ union {
        struct {
            half W[64][40];
            half X[16][40];
        } ab;
        float C[64][16];
    } smem;
    auto& s_W = smem.ab.W;
    auto& s_X = smem.ab.X;
    auto& s_C = smem.C;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int cols = nb_per_row * 256;
    const block_q5_k_w* W_e = W_base + (size_t)e * (size_t)rows * (size_t)nb_per_row;

    for (int base_t = 0; base_t < cnt; base_t += 16) {
        int tile_n = cnt - base_t;
        if (tile_n > 16) tile_n = 16;

        __shared__ int s_tk[16];
        __shared__ int s_xi[16];
        if (tid < 16) {
            int tk = (tid < tile_n) ? sorted_tk[off + base_t + tid] : 0;
            s_tk[tid] = tk;
            s_xi[tid] = x_per_tk ? tk : (tk >> 3);
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
        wmma::fill_fragment(c_frag, 0.0f);

        for (int b = 0; b < nb_per_row; b++) {
            for (int ib = 0; ib < 8; ib++) {
                int r_loc = tid >> 1;
                int half_id = tid & 1;
                int r_glob = row_base + r_loc;
                int c0 = half_id * 16;
                half2 h2a[4], h2b[4];
                if (r_glob < rows) {
                    const block_q5_k_w* blk = W_e + (size_t)r_glob * nb_per_row + b;
                    float d_sup = __half2float(*reinterpret_cast<const __half*>(&blk->d));
                    float m_sup = __half2float(*reinterpret_cast<const __half*>(&blk->dmin));
                    uint8_t sc, mn;
                    get_scale_min_k4_dev(ib, blk->scales, &sc, &mn);
                    float dl = d_sup * (float)sc;
                    float ml = m_sup * (float)mn;
                    const uint8_t* qs = blk->qs + (ib >> 1) * 32 + c0;
                    const uint8_t* qh = blk->qh + c0;
                    int is_hi = ib & 1;
                    uint8_t hm = (uint8_t)(1u << ib);
                    #pragma unroll
                    for (int i = 0; i < 4; i++) {
                        uint8_t q0 = qs[2 * i], q1 = qs[2 * i + 1];
                        int v0 = (is_hi ? (q0 >> 4) : (q0 & 0x0f)) + ((qh[2 * i] & hm) ? 16 : 0);
                        int v1 = (is_hi ? (q1 >> 4) : (q1 & 0x0f)) + ((qh[2 * i + 1] & hm) ? 16 : 0);
                        h2a[i] = __floats2half2_rn(dl * (float)v0 - ml, dl * (float)v1 - ml);
                    }
                    #pragma unroll
                    for (int i = 0; i < 4; i++) {
                        uint8_t q0 = qs[8 + 2 * i], q1 = qs[8 + 2 * i + 1];
                        int v0 = (is_hi ? (q0 >> 4) : (q0 & 0x0f)) + ((qh[8 + 2 * i] & hm) ? 16 : 0);
                        int v1 = (is_hi ? (q1 >> 4) : (q1 & 0x0f)) + ((qh[8 + 2 * i + 1] & hm) ? 16 : 0);
                        h2b[i] = __floats2half2_rn(dl * (float)v0 - ml, dl * (float)v1 - ml);
                    }
                } else {
                    half2 z = __floats2half2_rn(0.0f, 0.0f);
                    #pragma unroll
                    for (int i = 0; i < 4; i++) { h2a[i] = z; h2b[i] = z; }
                }
                *reinterpret_cast<uint4*>(&s_W[r_loc][c0])     = *reinterpret_cast<const uint4*>(h2a);
                *reinterpret_cast<uint4*>(&s_W[r_loc][c0 + 8]) = *reinterpret_cast<const uint4*>(h2b);

                int col_base = b * 256 + ib * 32;
                int j = tid >> 3;
                int c4 = (tid & 7) * 4;
                if (j < tile_n) {
                    float4 xv = *reinterpret_cast<const float4*>(x_f32_base + (size_t)s_xi[j] * cols + col_base + c4);
                    *reinterpret_cast<half2*>(&s_X[j][c4])     = __floats2half2_rn(xv.x, xv.y);
                    *reinterpret_cast<half2*>(&s_X[j][c4 + 2]) = __floats2half2_rn(xv.z, xv.w);
                } else {
                    half2 z = __floats2half2_rn(0.0f, 0.0f);
                    *reinterpret_cast<half2*>(&s_X[j][c4])     = z;
                    *reinterpret_cast<half2*>(&s_X[j][c4 + 2]) = z;
                }
                __syncthreads();

                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag;
                wmma::load_matrix_sync(a_frag, &s_W[warp_id * 16][0], 40);
                wmma::load_matrix_sync(b_frag, &s_X[0][0], 40);
                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);

                wmma::load_matrix_sync(a_frag, &s_W[warp_id * 16][16], 40);
                wmma::load_matrix_sync(b_frag, &s_X[0][16], 40);
                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
                __syncthreads();
            }
        }

        wmma::store_matrix_sync(&s_C[warp_id * 16][0], c_frag, 16, wmma::mem_row_major);
        __syncthreads();
        for (int idx = tid; idx < 64 * 16; idx += 128) {
            int r_loc = idx >> 4;
            int j     = idx & 15;
            int r_glob = row_base + r_loc;
            if (j < tile_n && r_glob < rows) {
                y_f32_base[(size_t)s_tk[j] * rows + r_glob] = s_C[r_loc][j];
            }
        }
        __syncthreads();
    }
}

extern "C" void q4_k_wmma_moe_grouped_stream(const void* W_base,
                                             const int32_t* exp_count, const int32_t* exp_offset, const int32_t* sorted_tk,
                                             const float* x_f32_base, float* y_f32_base,
                                             int rows, int cols, int x_per_tk, cudaStream_t st) {
    int nb = cols / 256;
    dim3 grid((rows + 63) / 64, 256);
    q4_k_wmma_moe_grouped_sm86<<<grid, 128, 0, st>>>(
        (const block_q4_k_w*)W_base, exp_count, exp_offset, sorted_tk, x_f32_base, y_f32_base, rows, nb, x_per_tk
    );
}

extern "C" void q5_k_wmma_moe_grouped_stream(const void* W_base,
                                             const int32_t* exp_count, const int32_t* exp_offset, const int32_t* sorted_tk,
                                             const float* x_f32_base, float* y_f32_base,
                                             int rows, int cols, int x_per_tk, cudaStream_t st) {
    int nb = cols / 256;
    dim3 grid((rows + 63) / 64, 256);
    q5_k_wmma_moe_grouped_sm86<<<grid, 128, 0, st>>>(
        (const block_q5_k_w*)W_base, exp_count, exp_offset, sorted_tk, x_f32_base, y_f32_base, rows, nb, x_per_tk
    );
}

#include "iq3s_grid.cuh"

struct __attribute__((packed)) block_iq3_s_w {
    uint16_t d;
    uint8_t  qs[64];
    uint8_t  qh[8];
    uint8_t  signs[32];
    uint8_t  scales[4];
};

__global__ void __launch_bounds__(128, 8)
iq3_s_wmma_moe_grouped_sm86(const block_iq3_s_w* __restrict__ W_base,
                            const int32_t* __restrict__ exp_count,
                            const int32_t* __restrict__ exp_offset,
                            const int32_t* __restrict__ sorted_tk,
                            const float* __restrict__ x_f32_base,
                            float* __restrict__ y_f32_base,
                            int rows, int nb_per_row, int x_per_tk) {
    int e = blockIdx.y;
    int cnt = exp_count[e];
    if (cnt == 0) return;
    int off = exp_offset[e];
    int row_base = blockIdx.x * 64;
    if (row_base >= rows) return;

    __shared__ union {
        struct {
            half W[64][40];
            half X[16][40];
        } ab;
        float C[64][16];
    } smem;
    auto& s_W = smem.ab.W;
    auto& s_X = smem.ab.X;
    auto& s_C = smem.C;

    __shared__ uint32_t s_grid[512];
    for (int i = threadIdx.x; i < 512; i += 128) s_grid[i] = IQ3S_GRID[i];
    __syncthreads();

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int cols = nb_per_row * 256;
    const block_iq3_s_w* W_e = W_base + (size_t)e * (size_t)rows * (size_t)nb_per_row;

    for (int base_t = 0; base_t < cnt; base_t += 16) {
        int tile_n = cnt - base_t;
        if (tile_n > 16) tile_n = 16;

        __shared__ int s_tk[16];
        __shared__ int s_xi[16];
        if (tid < 16) {
            int tk = (tid < tile_n) ? sorted_tk[off + base_t + tid] : 0;
            s_tk[tid] = tk;
            s_xi[tid] = x_per_tk ? tk : (tk >> 3);
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
        wmma::fill_fragment(c_frag, 0.0f);

        for (int b = 0; b < nb_per_row; b++) {
            for (int ib = 0; ib < 8; ib++) {
                int r_loc = tid >> 1;
                int half_id = tid & 1; // 0 -> l=0..3 (cols 0..15), 1 -> l=4..7 (cols 16..31)
                int r_glob = row_base + r_loc;
                int c0 = half_id * 16;
                half2 h2a[4], h2b[4];
                if (r_glob < rows) {
                    const block_iq3_s_w* blk = W_e + (size_t)r_glob * nb_per_row + b;
                    float d_sup = __half2float(*reinterpret_cast<const __half*>(&blk->d));
                    int sc = (blk->scales[ib >> 1] >> ((ib & 1) * 4)) & 0x0f;
                    float dl = d_sup * (1.0f + 2.0f * (float)sc);
                    uint8_t qh_b = blk->qh[ib];
                    int l_base = half_id * 4;
                    #pragma unroll
                    for (int li = 0; li < 2; li++) {
                        int l = l_base + li;
                        int gidx = (int)blk->qs[ib * 8 + l] | (((int)(qh_b >> l) & 1) << 8);
                        uint32_t g = s_grid[gidx];
                        uint8_t sb = blk->signs[ib * 4 + (l >> 1)] >> ((l & 1) * 4);
                        float w0 = dl * ((sb & 1) ? -(float)(g & 0xff)         : (float)(g & 0xff));
                        float w1 = dl * ((sb & 2) ? -(float)((g >> 8) & 0xff)  : (float)((g >> 8) & 0xff));
                        float w2 = dl * ((sb & 4) ? -(float)((g >> 16) & 0xff) : (float)((g >> 16) & 0xff));
                        float w3 = dl * ((sb & 8) ? -(float)((g >> 24) & 0xff) : (float)((g >> 24) & 0xff));
                        h2a[li * 2]     = __floats2half2_rn(w0, w1);
                        h2a[li * 2 + 1] = __floats2half2_rn(w2, w3);
                    }
                    #pragma unroll
                    for (int li = 0; li < 2; li++) {
                        int l = l_base + 2 + li;
                        int gidx = (int)blk->qs[ib * 8 + l] | (((int)(qh_b >> l) & 1) << 8);
                        uint32_t g = s_grid[gidx];
                        uint8_t sb = blk->signs[ib * 4 + (l >> 1)] >> ((l & 1) * 4);
                        float w0 = dl * ((sb & 1) ? -(float)(g & 0xff)         : (float)(g & 0xff));
                        float w1 = dl * ((sb & 2) ? -(float)((g >> 8) & 0xff)  : (float)((g >> 8) & 0xff));
                        float w2 = dl * ((sb & 4) ? -(float)((g >> 16) & 0xff) : (float)((g >> 16) & 0xff));
                        float w3 = dl * ((sb & 8) ? -(float)((g >> 24) & 0xff) : (float)((g >> 24) & 0xff));
                        h2b[li * 2]     = __floats2half2_rn(w0, w1);
                        h2b[li * 2 + 1] = __floats2half2_rn(w2, w3);
                    }
                } else {
                    half2 z = __floats2half2_rn(0.0f, 0.0f);
                    #pragma unroll
                    for (int i = 0; i < 4; i++) { h2a[i] = z; h2b[i] = z; }
                }
                *reinterpret_cast<uint4*>(&s_W[r_loc][c0])     = *reinterpret_cast<const uint4*>(h2a);
                *reinterpret_cast<uint4*>(&s_W[r_loc][c0 + 8]) = *reinterpret_cast<const uint4*>(h2b);

                int col_base = b * 256 + ib * 32;
                int j = tid >> 3;
                int c4 = (tid & 7) * 4;
                if (j < tile_n) {
                    float4 xv = *reinterpret_cast<const float4*>(x_f32_base + (size_t)s_xi[j] * cols + col_base + c4);
                    *reinterpret_cast<half2*>(&s_X[j][c4])     = __floats2half2_rn(xv.x, xv.y);
                    *reinterpret_cast<half2*>(&s_X[j][c4 + 2]) = __floats2half2_rn(xv.z, xv.w);
                } else {
                    half2 z = __floats2half2_rn(0.0f, 0.0f);
                    *reinterpret_cast<half2*>(&s_X[j][c4])     = z;
                    *reinterpret_cast<half2*>(&s_X[j][c4 + 2]) = z;
                }
                __syncthreads();

                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag;
                wmma::load_matrix_sync(a_frag, &s_W[warp_id * 16][0], 40);
                wmma::load_matrix_sync(b_frag, &s_X[0][0], 40);
                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);

                wmma::load_matrix_sync(a_frag, &s_W[warp_id * 16][16], 40);
                wmma::load_matrix_sync(b_frag, &s_X[0][16], 40);
                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
                __syncthreads();
            }
        }

        wmma::store_matrix_sync(&s_C[warp_id * 16][0], c_frag, 16, wmma::mem_row_major);
        __syncthreads();
        for (int idx = tid; idx < 64 * 16; idx += 128) {
            int r_loc = idx >> 4;
            int j     = idx & 15;
            int r_glob = row_base + r_loc;
            if (j < tile_n && r_glob < rows) {
                y_f32_base[(size_t)s_tk[j] * rows + r_glob] = s_C[r_loc][j];
            }
        }
        __syncthreads();
    }
}

extern "C" void iq3_s_wmma_moe_grouped_stream(const void* W_base,
                                              const int32_t* exp_count, const int32_t* exp_offset, const int32_t* sorted_tk,
                                              const float* x_f32_base, float* y_f32_base,
                                              int rows, int cols, int x_per_tk, cudaStream_t st) {
    int nb = cols / 256;
    dim3 grid((rows + 63) / 64, 256);
    iq3_s_wmma_moe_grouped_sm86<<<grid, 128, 0, st>>>(
        (const block_iq3_s_w*)W_base, exp_count, exp_offset, sorted_tk, x_f32_base, y_f32_base, rows, nb, x_per_tk
    );
}
