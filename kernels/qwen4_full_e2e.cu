#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <time.h>

extern "C" void token_embd_lookup_stream(const void* embd_w, int tok_id, float* out, int embd, cudaStream_t st);
extern "C" void q8_1_quant_stream(const float* x, int8_t* xq, float* xs, int n, cudaStream_t st);
extern "C" void q8_0_gemv_stream(const void* W, const int32_t* xq, const float* xs, float* y, int rows, int cols, cudaStream_t st);
extern "C" void iq4xs_gemv_v6_indirect_stream(const void* W_base, const int32_t* d_exp_idx, int k_slot,
                                              const int32_t* xq, const float* xs, float* y, int rows, int cols, cudaStream_t st);
extern "C" void iq4xs_gemv_v6_top8_stream(const void* W_base, const int32_t* d_exp_idx,
                                          const int32_t* xq, const float* xs, float* y,
                                          int rows, int cols, int x_batched, cudaStream_t st);
__global__ void q4_top8_reduce_kernel(float* __restrict__ facc, const float* __restrict__ ed8, const float* __restrict__ d_tw) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 2048) {
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; k++) acc += d_tw[k] * ed8[k * 2048 + i];
        facc[i] = acc;
    }
}

extern "C" void q8_0_gemm_batch_stream(const void* W, const int32_t* xq_batch, const float* xs_batch, float* y_batch, int rows, int cols, int B, cudaStream_t st);
extern "C" void iq4xs_gemv_v6_top8_batch_stream(const void* W_base, const int32_t* d_exp_idx_b, const int32_t* xq, const float* xs, float* y, int rows, int cols, int x_per_tk, int B, cudaStream_t st);
extern "C" void glicc_cublas_init(int dev);
extern "C" void q8_0_gemm_cublas_stream(int dev, const void* W_q8, const float* x_f32, float* y_f32, int rows, int cols, int B, cudaStream_t st);
extern "C" void moe_group_by_expert_stream(const int32_t* d_exp_idx_b, int B, int32_t* exp_count, int32_t* exp_offset, int32_t* sorted_tk, cudaStream_t st);
extern "C" void iq4xs_gemm_grouped_stream(const void* W_base, const int32_t* exp_count, const int32_t* exp_offset, const int32_t* sorted_tk, const int32_t* xq, const float* xs, float* y, int rows, int cols, int x_per_tk, cudaStream_t st);
extern "C" void iq4xs_gemm_grouped_cublas_stream(int dev, const void* W_base, const int32_t* h_ecnt, const int32_t* h_eoff, const int32_t* d_sorted_tk, const float* x_f32_base, float* y_f32_base, int rows, int cols, int x_per_tk, cudaStream_t st);
extern "C" void iq4xs_wmma_moe_grouped_stream(const void* W_base, const int32_t* exp_count, const int32_t* exp_offset, const int32_t* sorted_tk, const float* x_f32_base, float* y_f32_base, int rows, int cols, int x_per_tk, cudaStream_t st);
extern "C" void iq4xs_int8_tc_moe_grouped_stream(const void* W_base, const int32_t* exp_count, const int32_t* exp_offset, const int32_t* sorted_tk, const float* x_f32_base, float* y_f32_base, int rows, int cols, int x_per_tk, cudaStream_t st);
extern "C" void q4_k_wmma_moe_grouped_stream(const void* W_base, const int32_t* exp_count, const int32_t* exp_offset, const int32_t* sorted_tk, const float* x_f32_base, float* y_f32_base, int rows, int cols, int x_per_tk, cudaStream_t st);
extern "C" void q5_k_wmma_moe_grouped_stream(const void* W_base, const int32_t* exp_count, const int32_t* exp_offset, const int32_t* sorted_tk, const float* x_f32_base, float* y_f32_base, int rows, int cols, int x_per_tk, cudaStream_t st);
extern "C" void q4_k_gemv_v6_top8_stream(const void* W_base, const int32_t* d_exp_idx, const int32_t* xq, const float* xs, float* y, int rows, int cols, int x_batched, cudaStream_t st);
extern "C" void q4_k_gemv_v6_top8_batch_stream(const void* W_base, const int32_t* d_exp_idx_b, const int32_t* xq, const float* xs, float* y, int rows, int cols, int x_per_tk, int B, cudaStream_t st);
extern "C" void q5_k_gemv_v6_top8_stream(const void* W_base, const int32_t* d_exp_idx, const int32_t* xq, const float* xs, float* y, int rows, int cols, int x_batched, cudaStream_t st);
extern "C" void q5_k_gemv_v6_top8_batch_stream(const void* W_base, const int32_t* d_exp_idx_b, const int32_t* xq, const float* xs, float* y, int rows, int cols, int x_per_tk, int B, cudaStream_t st);
extern "C" void iq3_s_wmma_moe_grouped_stream(const void* W_base, const int32_t* exp_count, const int32_t* exp_offset, const int32_t* sorted_tk, const float* x_f32_base, float* y_f32_base, int rows, int cols, int x_per_tk, cudaStream_t st);
extern "C" void iq3_s_gemv_v6_top8_stream(const void* W_base, const int32_t* d_exp_idx, const int32_t* xq, const float* xs, float* y, int rows, int cols, int x_batched, cudaStream_t st);
extern "C" void iq3_s_gemv_v6_top8_batch_stream(const void* W_base, const int32_t* d_exp_idx_b, const int32_t* xq, const float* xs, float* y, int rows, int cols, int x_per_tk, int B, cudaStream_t st);
extern "C" void iq3_xxs_wmma_moe_grouped_stream(const void* W_base, const int32_t* exp_count, const int32_t* exp_offset, const int32_t* sorted_tk, const float* x_f32_base, float* y_f32_base, int rows, int cols, int x_per_tk, cudaStream_t st);
extern "C" void iq3_xxs_gemv_v6_top8_stream(const void* W_base, const int32_t* d_exp_idx, const int32_t* xq, const float* xs, float* y, int rows, int cols, int x_batched, cudaStream_t st);
extern "C" void iq3_xxs_gemv_v6_top8_batch_stream(const void* W_base, const int32_t* d_exp_idx_b, const int32_t* xq, const float* xs, float* y, int rows, int cols, int x_per_tk, int B, cudaStream_t st);
extern "C" void iq2_s_wmma_moe_grouped_stream(const void* W_base, const int32_t* exp_count, const int32_t* exp_offset, const int32_t* sorted_tk, const float* x_f32_base, float* y_f32_base, int rows, int cols, int x_per_tk, cudaStream_t st);
extern "C" void iq2_s_gemv_v6_top8_stream(const void* W_base, const int32_t* d_exp_idx, const int32_t* xq, const float* xs, float* y, int rows, int cols, int x_batched, cudaStream_t st);
extern "C" void iq2_s_gemv_v6_top8_batch_stream(const void* W_base, const int32_t* d_exp_idx_b, const int32_t* xq, const float* xs, float* y, int rows, int cols, int x_per_tk, int B, cudaStream_t st);
extern "C" void iq2_xxs_wmma_moe_grouped_stream(const void* W_base, const int32_t* exp_count, const int32_t* exp_offset, const int32_t* sorted_tk, const float* x_f32_base, float* y_f32_base, int rows, int cols, int x_per_tk, cudaStream_t st);
extern "C" void iq2_xxs_gemv_v6_top8_stream(const void* W_base, const int32_t* d_exp_idx, const int32_t* xq, const float* xs, float* y, int rows, int cols, int x_batched, cudaStream_t st);
extern "C" void iq2_xxs_gemv_v6_top8_batch_stream(const void* W_base, const int32_t* d_exp_idx_b, const int32_t* xq, const float* xs, float* y, int rows, int cols, int x_per_tk, int B, cudaStream_t st);
extern "C" void iq2_xs_wmma_moe_grouped_stream(const void* W_base, const int32_t* exp_count, const int32_t* exp_offset, const int32_t* sorted_tk, const float* x_f32_base, float* y_f32_base, int rows, int cols, int x_per_tk, cudaStream_t st);
extern "C" void iq2_xs_gemv_v6_top8_stream(const void* W_base, const int32_t* d_exp_idx, const int32_t* xq, const float* xs, float* y, int rows, int cols, int x_batched, cudaStream_t st);
extern "C" void iq2_xs_gemv_v6_top8_batch_stream(const void* W_base, const int32_t* d_exp_idx_b, const int32_t* xq, const float* xs, float* y, int rows, int cols, int x_per_tk, int B, cudaStream_t st);
extern "C" void iq1_m_wmma_moe_grouped_stream(const void* W_base, const int32_t* exp_count, const int32_t* exp_offset, const int32_t* sorted_tk, const float* x_f32_base, float* y_f32_base, int rows, int cols, int x_per_tk, cudaStream_t st);
extern "C" void iq1_m_gemv_v6_top8_stream(const void* W_base, const int32_t* d_exp_idx, const int32_t* xq, const float* xs, float* y, int rows, int cols, int x_batched, cudaStream_t st);
extern "C" void iq1_m_gemv_v6_top8_batch_stream(const void* W_base, const int32_t* d_exp_idx_b, const int32_t* xq, const float* xs, float* y, int rows, int cols, int x_per_tk, int B, cudaStream_t st);
extern "C" void q8_0_gemv_top8_stream(const void* W_base, const int32_t* d_exp_idx, const int32_t* xq, const float* xs, float* y, int rows, int cols, int x_batched, cudaStream_t st);
extern "C" void q6_k_gemv_dense_stream(const void* W, const int32_t* xq, const float* xs, float* y, int rows, int cols, cudaStream_t st);
extern "C" void q4_k_gemv_dense_stream(const void* W, const int32_t* xq, const float* xs, float* y, int rows, int cols, cudaStream_t st);
extern "C" void q5_k_gemv_dense_stream(const void* W, const int32_t* xq, const float* xs, float* y, int rows, int cols, cudaStream_t st);
extern "C" void iq4xs_gemv_dense_stream(const void* W, const int32_t* xq, const float* xs, float* y, int rows, int cols, cudaStream_t st);
extern "C" void dense_gemm_cublas_stream(int dev, int ggml_type, const void* W, const float* x_f32, float* y_f32, int rows, int cols, int B, cudaStream_t st);
extern "C" void dense_gemm_small_batch_stream(int ggml_type, const void* W, const int32_t* xq, const float* xs, float* y, int rows, int cols, int B, cudaStream_t st);
__global__ void q4_bf16_gemv_kernel(const __nv_bfloat16* __restrict__ W, const float* __restrict__ x, float* __restrict__ y, int rows, int cols);

extern "C" void iq3_s_moe_fused_gate_up_swiglu_q8_b2_stream(const void* W_gate, const void* W_up, const int32_t* d_exp_idx, const int32_t* xq, const float* xs, int8_t* out_xq, float* out_xs, int rows, int cols, cudaStream_t st);
extern "C" void iq2_s_moe_fused_gate_up_swiglu_q8_b2_stream(const void* W_gate, const void* W_up, const int32_t* d_exp_idx, const int32_t* xq, const float* xs, int8_t* out_xq, float* out_xs, int rows, int cols, cudaStream_t st);
extern "C" void iq3_xxs_moe_fused_gate_up_swiglu_q8_b2_stream(const void* W_gate, const void* W_up, const int32_t* d_exp_idx, const int32_t* xq, const float* xs, int8_t* out_xq, float* out_xs, int rows, int cols, cudaStream_t st);

__global__ void q4_f32_gemv_router_b2_kernel(const float* __restrict__ W, const float* __restrict__ x, float* __restrict__ y) {
    int r = blockIdx.x; // 0..255
    const float* wr = W + (size_t)r * 2048;
    const float* x0 = x;
    const float* x1 = x + 2048;
    float s0 = 0.0f, s1 = 0.0f;
    for (int i = threadIdx.x; i < 512; i += 128) {
        float4 wv = reinterpret_cast<const float4*>(wr)[i];
        float4 a0 = reinterpret_cast<const float4*>(x0)[i];
        float4 a1 = reinterpret_cast<const float4*>(x1)[i];
        s0 += wv.x*a0.x + wv.y*a0.y + wv.z*a0.z + wv.w*a0.w;
        s1 += wv.x*a1.x + wv.y*a1.y + wv.z*a1.z + wv.w*a1.w;
    }
    for (int off = 16; off > 0; off >>= 1) {
        s0 += __shfl_down_sync(0xffffffff, s0, off);
        s1 += __shfl_down_sync(0xffffffff, s1, off);
    }
    __shared__ float sm0[4], sm1[4];
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) { sm0[wid] = s0; sm1[wid] = s1; }
    __syncthreads();
    if (threadIdx.x == 0) {
        y[r]       = sm0[0] + sm0[1] + sm0[2] + sm0[3];
        y[256 + r] = sm1[0] + sm1[1] + sm1[2] + sm1[3];
    }
}

extern "C" void iq3_s_moe_fused_gate_up_swiglu_q8_b4_stream(const void* W_gate, const void* W_up, const int32_t* d_exp_idx, const int32_t* xq, const float* xs, int8_t* out_xq, float* out_xs, int rows, int cols, cudaStream_t st);
extern "C" void iq2_s_moe_fused_gate_up_swiglu_q8_b4_stream(const void* W_gate, const void* W_up, const int32_t* d_exp_idx, const int32_t* xq, const float* xs, int8_t* out_xq, float* out_xs, int rows, int cols, cudaStream_t st);
extern "C" void iq3_xxs_moe_fused_gate_up_swiglu_q8_b4_stream(const void* W_gate, const void* W_up, const int32_t* d_exp_idx, const int32_t* xq, const float* xs, int8_t* out_xq, float* out_xs, int rows, int cols, cudaStream_t st);

extern "C" void iq3_s_moe_fused_down_combine_b2_stream(const void*, const int32_t*, const float*, const int32_t*, const float*, const float*, const float*, const float*, float*, cudaStream_t);
extern "C" void iq2_s_moe_fused_down_combine_b2_stream(const void*, const int32_t*, const float*, const int32_t*, const float*, const float*, const float*, const float*, float*, cudaStream_t);
extern "C" void iq3_xxs_moe_fused_down_combine_b2_stream(const void*, const int32_t*, const float*, const int32_t*, const float*, const float*, const float*, const float*, float*, cudaStream_t);

// Launch A: Single-kernel fused router GEMV (2048x256) + softmax + top-8 (B=2, 1 block per token)
__global__ void q4_router_softmax_top8_b2_kernel(
    const float* __restrict__ W,        // [256, 2048]
    const float* __restrict__ x_b,      // [2, 2048]
    int32_t* __restrict__ ti_b,         // [2, 8]
    float* __restrict__ tw_b)           // [2, 8]
{
    __shared__ float sx[2048];
    __shared__ float sm[256];
    int t = blockIdx.x; // 0 or 1
    int e = threadIdx.x; // 0..255
    const float4* x4 = reinterpret_cast<const float4*>(x_b + (size_t)t * 2048);
    float4* sx4 = reinterpret_cast<float4*>(sx);
    sx4[e]       = x4[e];
    sx4[e + 256] = x4[e + 256];
    __syncthreads();

    const float4* w4 = reinterpret_cast<const float4*>(W + (size_t)e * 2048);
    float acc = 0.0f;
    #pragma unroll 4
    for (int i = 0; i < 512; ++i) {
        float4 wv = w4[i];
        float4 xv = sx4[i];
        acc += wv.x*xv.x + wv.y*xv.y + wv.z*xv.z + wv.w*xv.w;
    }
    sm[e] = acc;
    __syncthreads();

    if (e == 0) {
        float mx = sm[0];
        for (int i = 1; i < 256; ++i) if (sm[i] > mx) mx = sm[i];
        float sum = 0.0f;
        for (int i = 0; i < 256; ++i) { sm[i] = expf(sm[i] - mx); sum += sm[i]; }
        float inv = 1.0f / sum;
        for (int i = 0; i < 256; ++i) sm[i] *= inv;
        int32_t* ti = ti_b + t * 8;
        float*   tw = tw_b + t * 8;
        float wsum = 0.0f;
        for (int k = 0; k < 8; ++k) {
            int best = 0; float bv = -1.0f;
            for (int i = 0; i < 256; ++i) { if (sm[i] > bv) { bv = sm[i]; best = i; } }
            ti[k] = best; tw[k] = bv; wsum += bv; sm[best] = -1.0f;
        }
        float winv = 1.0f / wsum;
        for (int k = 0; k < 8; ++k) tw[k] *= winv;
    }
}

static inline void dense_gemv_dispatch(int ggml_type, const void* W, const float* x_f32,
                                       const int32_t* xq, const float* xs, float* y,
                                       int rows, int cols, cudaStream_t st) {
    if (ggml_type == 8)       q8_0_gemv_stream(W, xq, xs, y, rows, cols, st);
    else if (ggml_type == 14) q6_k_gemv_dense_stream(W, xq, xs, y, rows, cols, st);
    else if (ggml_type == 12) q4_k_gemv_dense_stream(W, xq, xs, y, rows, cols, st);
    else if (ggml_type == 13) q5_k_gemv_dense_stream(W, xq, xs, y, rows, cols, st);
    else if (ggml_type == 23) iq4xs_gemv_dense_stream(W, xq, xs, y, rows, cols, st);
    else if (ggml_type == 30) q4_bf16_gemv_kernel<<<rows, 256, 0, st>>>((const __nv_bfloat16*)W, x_f32, y, rows, cols);
    else                      q8_0_gemv_stream(W, xq, xs, y, rows, cols, st);
}

static inline void dense_gemm_dispatch(int dev, int ggml_type, const void* W,
                                       const float* x_f32, const int32_t* xq, const float* xs,
                                       float* y_f32, int rows, int cols, int B, cudaStream_t st) {
    if (B >= 8) {
        dense_gemm_cublas_stream(dev, ggml_type, W, x_f32, y_f32, rows, cols, B, st);
    } else if (ggml_type == 8) {
        q8_0_gemm_batch_stream(W, xq, xs, y_f32, rows, cols, B, st);
    } else if (ggml_type == 14 || ggml_type == 12 || ggml_type == 13 || ggml_type == 23) {
        dense_gemm_small_batch_stream(ggml_type, W, xq, xs, y_f32, rows, cols, B, st);
    } else {
        for (int t = 0; t < B; ++t) {
            dense_gemv_dispatch(ggml_type, W, x_f32 + (size_t)t * cols,
                                xq + (size_t)t * (cols / 4), xs + (size_t)t * (cols / 32),
                                y_f32 + (size_t)t * rows, rows, cols, st);
        }
    }
}

__global__ void q4_bf16_embed_lookup_kernel(const __nv_bfloat16* __restrict__ W, int tok, float* __restrict__ out, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < cols) out[i] = __bfloat162float(W[(size_t)tok * cols + i]);
}

static inline void token_embd_lookup_dispatch(int ggml_type, const void* W, int tok, float* out, int cols, cudaStream_t st) {
    if (ggml_type == 30) q4_bf16_embed_lookup_kernel<<<(cols + 255) / 256, 256, 0, st>>>((const __nv_bfloat16*)W, tok, out, cols);
    else                 token_embd_lookup_stream(W, tok, out, cols, st);
}

static inline void moe_gemv_top8_dispatch(int ggml_type, const void* W_base, const int32_t* d_exp_idx,
                                          const int32_t* xq, const float* xs, float* y,
                                          int rows, int cols, int x_batched, cudaStream_t st) {
    if (ggml_type == 12)      q4_k_gemv_v6_top8_stream(W_base, d_exp_idx, xq, xs, y, rows, cols, x_batched, st);
    else if (ggml_type == 13) q5_k_gemv_v6_top8_stream(W_base, d_exp_idx, xq, xs, y, rows, cols, x_batched, st);
    else if (ggml_type == 21) iq3_s_gemv_v6_top8_stream(W_base, d_exp_idx, xq, xs, y, rows, cols, x_batched, st);
    else if (ggml_type == 18) iq3_xxs_gemv_v6_top8_stream(W_base, d_exp_idx, xq, xs, y, rows, cols, x_batched, st);
    else if (ggml_type == 22) iq2_s_gemv_v6_top8_stream(W_base, d_exp_idx, xq, xs, y, rows, cols, x_batched, st);
    else if (ggml_type == 16) iq2_xxs_gemv_v6_top8_stream(W_base, d_exp_idx, xq, xs, y, rows, cols, x_batched, st);
    else if (ggml_type == 17) iq2_xs_gemv_v6_top8_stream(W_base, d_exp_idx, xq, xs, y, rows, cols, x_batched, st);
    else if (ggml_type == 29) iq1_m_gemv_v6_top8_stream(W_base, d_exp_idx, xq, xs, y, rows, cols, x_batched, st);
    else                      iq4xs_gemv_v6_top8_stream(W_base, d_exp_idx, xq, xs, y, rows, cols, x_batched, st);
}

static inline void moe_gemv_top8_batch_dispatch(int ggml_type, const void* W_base, const int32_t* d_exp_idx_b,
                                                const int32_t* xq, const float* xs, float* y,
                                                int rows, int cols, int x_per_tk, int B, cudaStream_t st) {
    if (ggml_type == 12)      q4_k_gemv_v6_top8_batch_stream(W_base, d_exp_idx_b, xq, xs, y, rows, cols, x_per_tk, B, st);
    else if (ggml_type == 13) q5_k_gemv_v6_top8_batch_stream(W_base, d_exp_idx_b, xq, xs, y, rows, cols, x_per_tk, B, st);
    else if (ggml_type == 21) iq3_s_gemv_v6_top8_batch_stream(W_base, d_exp_idx_b, xq, xs, y, rows, cols, x_per_tk, B, st);
    else if (ggml_type == 18) iq3_xxs_gemv_v6_top8_batch_stream(W_base, d_exp_idx_b, xq, xs, y, rows, cols, x_per_tk, B, st);
    else if (ggml_type == 22) iq2_s_gemv_v6_top8_batch_stream(W_base, d_exp_idx_b, xq, xs, y, rows, cols, x_per_tk, B, st);
    else if (ggml_type == 16) iq2_xxs_gemv_v6_top8_batch_stream(W_base, d_exp_idx_b, xq, xs, y, rows, cols, x_per_tk, B, st);
    else if (ggml_type == 17) iq2_xs_gemv_v6_top8_batch_stream(W_base, d_exp_idx_b, xq, xs, y, rows, cols, x_per_tk, B, st);
    else if (ggml_type == 29) iq1_m_gemv_v6_top8_batch_stream(W_base, d_exp_idx_b, xq, xs, y, rows, cols, x_per_tk, B, st);
    else                      iq4xs_gemv_v6_top8_batch_stream(W_base, d_exp_idx_b, xq, xs, y, rows, cols, x_per_tk, B, st);
}

static inline void moe_wmma_grouped_dispatch(int ggml_type, const void* W_base,
                                             const int32_t* exp_count, const int32_t* exp_offset, const int32_t* sorted_tk,
                                             const float* x_f32_base, float* y_f32_base,
                                             int rows, int cols, int x_per_tk, cudaStream_t st) {
    if (ggml_type == 12)      q4_k_wmma_moe_grouped_stream(W_base, exp_count, exp_offset, sorted_tk, x_f32_base, y_f32_base, rows, cols, x_per_tk, st);
    else if (ggml_type == 13) q5_k_wmma_moe_grouped_stream(W_base, exp_count, exp_offset, sorted_tk, x_f32_base, y_f32_base, rows, cols, x_per_tk, st);
    else if (ggml_type == 21) iq3_s_wmma_moe_grouped_stream(W_base, exp_count, exp_offset, sorted_tk, x_f32_base, y_f32_base, rows, cols, x_per_tk, st);
    else if (ggml_type == 18) iq3_xxs_wmma_moe_grouped_stream(W_base, exp_count, exp_offset, sorted_tk, x_f32_base, y_f32_base, rows, cols, x_per_tk, st);
    else if (ggml_type == 22) iq2_s_wmma_moe_grouped_stream(W_base, exp_count, exp_offset, sorted_tk, x_f32_base, y_f32_base, rows, cols, x_per_tk, st);
    else if (ggml_type == 16) iq2_xxs_wmma_moe_grouped_stream(W_base, exp_count, exp_offset, sorted_tk, x_f32_base, y_f32_base, rows, cols, x_per_tk, st);
    else if (ggml_type == 17) iq2_xs_wmma_moe_grouped_stream(W_base, exp_count, exp_offset, sorted_tk, x_f32_base, y_f32_base, rows, cols, x_per_tk, st);
    else if (ggml_type == 29) iq1_m_wmma_moe_grouped_stream(W_base, exp_count, exp_offset, sorted_tk, x_f32_base, y_f32_base, rows, cols, x_per_tk, st);
    else                      iq4xs_int8_tc_moe_grouped_stream(W_base, exp_count, exp_offset, sorted_tk, x_f32_base, y_f32_base, rows, cols, x_per_tk, st);
}
extern "C" void argmax_248k_stream(const float* logits, int n, int32_t* out_id, cudaStream_t st);

// ---- Helper kernels ----
__global__ void q4_hc_init_kernel(const float* __restrict__ embd, float* __restrict__ res_hc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 2048) {
        float v = embd[i];
        res_hc[i]        = v;
        res_hc[2048 + i] = v;
        res_hc[4096 + i] = v;
        res_hc[6144 + i] = v;
    }
}

// Grouped RMSNorm: 4 blocks (one per stream c=0..3), 256 threads each, n=2048
__global__ void q4_hc_rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out, float eps) {
    int c = blockIdx.x; // 0..3
    const float* xc = x + c * 2048;
    const float* wc = w + c * 2048;
    float* oc = out + c * 2048;
    __shared__ float wsum[32];
    float local = 0.0f;
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) { float v = xc[i]; local += v * v; }
    for (int off = 16; off > 0; off >>= 1) local += __shfl_down_sync(0xffffffff, local, off);
    if ((threadIdx.x & 31) == 0) wsum[threadIdx.x >> 5] = local;
    __syncthreads();
    if (threadIdx.x == 0) {
        int nwarps = (blockDim.x + 31) >> 5;
        float s = 0.0f;
        for (int w = 0; w < nwarps; w++) s += wsum[w];
        wsum[0] = s;
    }
    __syncthreads();
    float inv = rsqrtf(wsum[0] / 2048.0f + eps);
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) oc[i] = xc[i] * inv * wc[i];
}

__global__ void q4_hc_scale_silu_kernel(float* __restrict__ lo_inject, int n_lo, int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        float v = lo_inject[i] * 0.25f;
        if (i < n_lo) v = v / (1.0f + expf(-v));
        lo_inject[i] = v;
    }
}

__global__ void q4_hc_gate_mean_kernel(const float* __restrict__ xn, const float* __restrict__ gate, float* __restrict__ mixed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 2048) {
        float acc = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; c++) {
            float g = gate[c * 2048 + i];
            acc += xn[c * 2048 + i] * (1.0f / (1.0f + expf(-g)));
        }
        mixed[i] = acc * 0.25f;
    }
}

__global__ void q4_hc_combine_kernel(float* __restrict__ res_hc, const float* __restrict__ block_out, const float* __restrict__ inject) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 2048) {
        float b = block_out[i];
        #pragma unroll
        for (int c = 0; c < 4; c++) {
            float w = 2.0f / (1.0f + expf(-inject[c]));
            res_hc[c * 2048 + i] += w * b;
        }
    }
}

// BF16 GEMV (for output_hc_down [256, 8192] and output_hc_up [8192, 256])
__global__ void q4_bf16_gemv_kernel(const __nv_bfloat16* __restrict__ W, const float* __restrict__ x, float* __restrict__ y, int rows, int cols) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const __nv_bfloat16* wr = W + (size_t)r * cols;
    float acc = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) acc += __bfloat162float(wr[c]) * x[c];
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
    __shared__ float sm[8];
    int wid = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) sm[wid] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f; int nw = blockDim.x >> 5;
        for (int i = 0; i < nw; i++) s += sm[i];
        y[r] = s;
    }
}

// F32 GEMV (for ssm_beta_alpha [64, 2048] and ffn_gate_inp [256, 2048])
__global__ void q4_f32_gemv_kernel(const float* __restrict__ W, const float* __restrict__ x, float* __restrict__ y, int rows, int cols) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float4* wr4 = reinterpret_cast<const float4*>(W + (size_t)r * cols);
    const float4* x4  = reinterpret_cast<const float4*>(x);
    int n4 = cols >> 2;
    float acc = 0.0f;
    for (int c = threadIdx.x; c < n4; c += blockDim.x) {
        float4 wv = wr4[c], xv = x4[c];
        acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
    __shared__ float sm[8];
    int wid = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) sm[wid] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f; int nw = blockDim.x >> 5;
        for (int i = 0; i < nw; i++) s += sm[i];
        y[r] = s;
    }
}

// ---- DeltaNet kernels ----
__global__ void q4_ssm_beta_gate_kernel(const float* __restrict__ ba, const float* __restrict__ ssm_dt,
                                        const float* __restrict__ ssm_a, float* __restrict__ beta, float* __restrict__ gate) {
    int h = threadIdx.x;
    if (h < 32) {
        beta[h] = 1.0f / (1.0f + expf(-ba[h]));
        float ab = ba[32 + h] + ssm_dt[h];
        float sp = (ab > 20.0f) ? ab : log1pf(expf(ab));
        gate[h] = sp * ssm_a[h];
    }
}

// Conv1d (kernel=4, channels=8192) + SiLU + shift history
__global__ void q4_ssm_conv1d_silu_kernel(const float* __restrict__ qkv_in, float* __restrict__ hist,
                                          const float* __restrict__ conv_w, float* __restrict__ conv_out) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 8192) return;
    float h0 = hist[c];
    float h1 = hist[8192 + c];
    float h2 = hist[16384 + c];
    float x  = qkv_in[c];
    // conv_w is [4, 8192] in GGUF (ne0=4 contiguous per channel c)
    const float* wc = conv_w + c * 4;
    float v = h0 * wc[0] + h1 * wc[1] + h2 * wc[2] + x * wc[3];
    conv_out[c] = v / (1.0f + expf(-v));
    hist[c]         = h1;
    hist[8192 + c]  = h2;
    hist[16384 + c] = x;
}

// L2-norm per head for Q [16, 128] and K [16, 128]
__global__ void q4_l2_norm_heads_kernel(float* __restrict__ qk, int n_heads, int head_dim, float eps) {
    int h = blockIdx.x;
    if (h >= n_heads) return;
    float* p = qk + h * head_dim;
    float local = 0.0f;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) { float v = p[i]; local += v * v; }
    for (int off = 16; off > 0; off >>= 1) local += __shfl_down_sync(0xffffffff, local, off);
    __shared__ float sm[4];
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = local;
    __syncthreads();
    __shared__ float inv;
    if (threadIdx.x == 0) {
        float s = 0.0f; int nw = blockDim.x >> 5;
        for (int i = 0; i < nw; i++) s += sm[i];
        inv = rsqrtf(s + eps);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) p[i] *= inv;
}

// Exact DeltaNet recurrence: 32 blocks (one per V head h=0..31), 128 threads (one per col j=0..127 of S[i, j])
// S layout: S[h, i, j] where i=0..127 (K dim), j=0..127 (V dim)

// ---- Phase 2: Fused B=2 Conv1D+SiLU+Snap & Fused B=2 DeltaNet+Snap+GatedRMSNorm ----
__global__ void q4_ssm_conv1d_silu_b2_snap_kernel(
    const float* __restrict__ qkv_b,      // [2, 12288]
    float* __restrict__ hist,             // [3, 8192]
    float* __restrict__ hist_snap,        // [3, 8192] (optional, may be null)
    const float* __restrict__ w,          // [8192, 4]
    float* __restrict__ out_b)            // [2, 8192]
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 8192) return;
    float w0 = w[c * 4 + 0], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    float h0 = hist[0 * 8192 + c];
    float h1 = hist[1 * 8192 + c];
    float h2 = hist[2 * 8192 + c];

    // t = 0
    float x0 = qkv_b[0 * 12288 + c];
    float s0 = h0 * w0 + h1 * w1 + h2 * w2 + x0 * w3;
    out_b[0 * 8192 + c] = s0 / (1.0f + expf(-s0));
    h0 = h1; h1 = h2; h2 = x0;
    if (hist_snap) {
        hist_snap[0 * 8192 + c] = h0;
        hist_snap[1 * 8192 + c] = h1;
        hist_snap[2 * 8192 + c] = h2;
    }

    // t = 1
    float x1 = qkv_b[1 * 12288 + c];
    float s1 = h0 * w0 + h1 * w1 + h2 * w2 + x1 * w3;
    out_b[1 * 8192 + c] = s1 / (1.0f + expf(-s1));
    hist[0 * 8192 + c] = h1;
    hist[1 * 8192 + c] = h2;
    hist[2 * 8192 + c] = x1;
}

__global__ void q4_deltanet_b2_fused_snap_kernel(
    float* __restrict__ S_all,            // [32, 128, 128]
    float* __restrict__ S_snap_all,       // [32, 128, 128] (optional, may be null)
    const float* __restrict__ conv_b,     // [2, 8192]
    const float* __restrict__ gate_b,     // [2, 32]
    const float* __restrict__ beta_b,     // [2, 32]
    const float* __restrict__ ssm_norm_w, // [128]
    const float* __restrict__ qkv_b,      // [2, 12288] (z is at +8192)
    float* __restrict__ out_b)            // [2, 4096]
{
    extern __shared__ float s_S[];        // 128 * 128 floats = 65536 bytes
    __shared__ float sq[128], sk[128], s_red[4];
    int h  = blockIdx.x;                  // 0..31
    int j  = threadIdx.x;                 // 0..127
    int hk = h & 15;
    float* S      = S_all      + (size_t)h * 128 * 128;
    float* S_snap = S_snap_all ? (S_snap_all + (size_t)h * 128 * 128) : nullptr;

    // 1. Load S ONCE into 64KB shared memory
    #pragma unroll 4
    for (int i = 0; i < 128; ++i) s_S[i * 128 + j] = S[i * 128 + j];
    __syncthreads();

    float nw = ssm_norm_w[j];
    const float r128 = rsqrtf(128.0f);

    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        const float* ct = conv_b + t * 8192;
        sq[j] = ct[hk * 128 + j] * r128;
        sk[j] = ct[2048 + hk * 128 + j];
        __syncthreads();

        float g = expf(gate_b[t * 32 + h]);
        float b = beta_b[t * 32 + h];
        float v_pred = 0.0f;
        #pragma unroll 4
        for (int i = 0; i < 128; ++i) {
            float sij = s_S[i * 128 + j] * g;
            s_S[i * 128 + j] = sij;
            v_pred += sij * sk[i];
        }
        float delta = b * (ct[4096 + h * 128 + j] - v_pred);
        float out_j = 0.0f;
        #pragma unroll 4
        for (int i = 0; i < 128; ++i) {
            float sij = s_S[i * 128 + j] + sk[i] * delta;
            s_S[i * 128 + j] = sij;
            if (t == 0 && S_snap) S_snap[i * 128 + j] = sij;
            if (t == 1)           S[i * 128 + j]      = sij;
            out_j += sij * sq[i];
        }
        // Fused Gated RMSNorm per head
        float ss = out_j * out_j;
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffff, ss, off);
        if ((j & 31) == 0) s_red[j >> 5] = ss;
        __syncthreads();
        float rms = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f) + 1e-6f);
        float zv  = qkv_b[t * 12288 + 8192 + h * 128 + j];
        float sig_z = 1.0f / (1.0f + expf(-zv));
        out_b[t * 4096 + h * 128 + j] = out_j * rms * nw * sig_z;
        __syncthreads();
    }
}


// ---- Phase 3: Fused B=4 Conv1D+SiLU+Snap[0..2] & Fused B=4 DeltaNet+Snap[0..2]+GatedRMSNorm ----
__global__ void q4_ssm_conv1d_silu_b4_snap_kernel(
    const float* __restrict__ qkv_b,
    float* __restrict__ hist,
    float* __restrict__ hist_s0, float* __restrict__ hist_s1, float* __restrict__ hist_s2,
    const float* __restrict__ w,
    float* __restrict__ out_b)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 8192) return;
    float w0 = w[c * 4 + 0], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    float h0 = hist[0 * 8192 + c], h1 = hist[1 * 8192 + c], h2 = hist[2 * 8192 + c];
    float* snaps[3] = { hist_s0, hist_s1, hist_s2 };
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        float x = qkv_b[t * 12288 + c];
        float v = h0 * w0 + h1 * w1 + h2 * w2 + x * w3;
        out_b[t * 8192 + c] = v / (1.0f + expf(-v));
        h0 = h1; h1 = h2; h2 = x;
        if (t < 3 && snaps[t]) {
            snaps[t][0 * 8192 + c] = h0;
            snaps[t][1 * 8192 + c] = h1;
            snaps[t][2 * 8192 + c] = h2;
        }
    }
    hist[0 * 8192 + c] = h0;
    hist[1 * 8192 + c] = h1;
    hist[2 * 8192 + c] = h2;
}

__global__ void q4_deltanet_b4_fused_snap_kernel(
    float* __restrict__ S_all,
    float* __restrict__ S_s0, float* __restrict__ S_s1, float* __restrict__ S_s2,
    const float* __restrict__ conv_b,
    const float* __restrict__ gate_b,
    const float* __restrict__ beta_b,
    const float* __restrict__ ssm_norm_w,
    const float* __restrict__ qkv_b,
    float* __restrict__ out_b)
{
    extern __shared__ float s_S[];
    __shared__ float sq[128], sk[128], s_red[4];
    int h  = blockIdx.x;
    int j  = threadIdx.x;
    int hk = h & 15;
    size_t hoff = (size_t)h * 128 * 128;
    float* S = S_all + hoff;
    float* snaps[3] = { S_s0 ? S_s0 + hoff : nullptr, S_s1 ? S_s1 + hoff : nullptr, S_s2 ? S_s2 + hoff : nullptr };

    #pragma unroll 4
    for (int i = 0; i < 128; ++i) s_S[i * 128 + j] = S[i * 128 + j];
    __syncthreads();

    float nw = ssm_norm_w[j];
    const float r128 = rsqrtf(128.0f);

    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const float* ct = conv_b + t * 8192;
        sq[j] = ct[hk * 128 + j] * r128;
        sk[j] = ct[2048 + hk * 128 + j];
        __syncthreads();

        float g = expf(gate_b[t * 32 + h]);
        float b = beta_b[t * 32 + h];
        float v_pred = 0.0f;
        #pragma unroll 4
        for (int i = 0; i < 128; ++i) {
            float sij = s_S[i * 128 + j] * g;
            s_S[i * 128 + j] = sij;
            v_pred += sij * sk[i];
        }
        float delta = b * (ct[4096 + h * 128 + j] - v_pred);
        float out_j = 0.0f;
        #pragma unroll 4
        for (int i = 0; i < 128; ++i) {
            float sij = s_S[i * 128 + j] + sk[i] * delta;
            s_S[i * 128 + j] = sij;
            if (t < 3 && snaps[t]) snaps[t][i * 128 + j] = sij;
            if (t == 3)            S[i * 128 + j]        = sij;
            out_j += sij * sq[i];
        }
        float ss = out_j * out_j;
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffff, ss, off);
        if ((j & 31) == 0) s_red[j >> 5] = ss;
        __syncthreads();
        float rms = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f) + 1e-6f);
        float zv  = qkv_b[t * 12288 + 8192 + h * 128 + j];
        float sig_z = 1.0f / (1.0f + expf(-zv));
        out_b[t * 4096 + h * 128 + j] = out_j * rms * nw * sig_z;
        __syncthreads();
    }
}

__global__ void q4_deltanet_step_kernel(float* __restrict__ S_all,
                                        const float* __restrict__ q_all, // [16, 128]
                                        const float* __restrict__ k_all, // [16, 128]
                                        const float* __restrict__ v_all, // [32, 128]
                                        const float* __restrict__ gate,  // [32]
                                        const float* __restrict__ beta,  // [32]
                                        float* __restrict__ out_all) {   // [32, 128]
    int h = blockIdx.x; // 0..31
    int j = threadIdx.x; // 0..127
    int hk = h % 16;
    __shared__ float sq[128], sk[128];
    sq[j] = q_all[hk * 128 + j] * rsqrtf(128.0f);
    sk[j] = k_all[hk * 128 + j];
    __syncthreads();

    float* S = S_all + (size_t)h * 128 * 128;
    float g = expf(gate[h]);
    float b = beta[h];

    // Pass 1: decay S in-place (stays hot in 4 MB L2) + compute v_pred
    float v_pred = 0.0f;
    #pragma unroll 4
    for (int i = 0; i < 128; i++) {
        float sij = S[i * 128 + j] * g;
        S[i * 128 + j] = sij;
        v_pred += sij * sk[i];
    }
    float delta = b * (v_all[h * 128 + j] - v_pred);

    // Pass 2: rank-1 update + output from L2-hot S
    float out_j = 0.0f;
    #pragma unroll 4
    for (int i = 0; i < 128; i++) {
        float sij = S[i * 128 + j] + sk[i] * delta;
        S[i * 128 + j] = sij;
        out_j += sij * sq[i];
    }
    out_all[h * 128 + j] = out_j;
}

// Gated RMSNorm per head (32 heads, dim=128): rmsnorm(out[h], ssm_norm) * silu(z[h])
__global__ void q4_ssm_norm_gated_kernel(float* __restrict__ out, const float* __restrict__ w,
                                         const float* __restrict__ z, float eps) {
    int h = blockIdx.x; // 0..31
    int j = threadIdx.x; // 0..127
    float* oh = out + h * 128;
    const float* zh = z + h * 128;
    float v = oh[j];
    float sq = v * v;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffff, sq, off);
    __shared__ float sm[4];
    if ((j & 31) == 0) sm[j >> 5] = sq;
    __syncthreads();
    __shared__ float inv;
    if (j == 0) inv = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / 128.0f + eps);
    __syncthreads();
    float zv = zh[j];
    float sig_z = 1.0f / (1.0f + expf(-zv));
    oh[j] = v * inv * w[j] * sig_z;
}

// === BUG-4 BATCHED PREFILL KERNELS (64 KB SRAM Fused DeltaNet + Batched HC) ===

// ---- Fused HC RMSNorm + Q8_1 Quant & Fused HC Scale+SiLU + Q8_1 Quant (-320 launches/step) ----
__global__ void q4_hc_rmsnorm_q8_batch_kernel(
    const float* __restrict__ x, const float* __restrict__ w,
    float* __restrict__ out, int8_t* __restrict__ xq, float* __restrict__ xs,
    float eps, int B)
{
    int c = blockIdx.x; // 0..3
    int t = blockIdx.y; // 0..B-1
    if (t >= B) return;
    size_t base = (size_t)t * 8192 + (size_t)c * 2048;
    const float* xc = x + base;
    const float* wc = w + c * 2048;
    float* oc = out + base;
    int8_t* xqc = xq + base;
    float*  xsc = xs + (base >> 5);

    __shared__ float wsum[8];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    float local = 0.0f;
    for (int i = threadIdx.x; i < 2048; i += 256) { float v = xc[i]; local += v * v; }
    for (int off = 16; off > 0; off >>= 1) local += __shfl_down_sync(0xffffffff, local, off);
    if (lane == 0) wsum[wid] = local;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += wsum[i];
        wsum[0] = rsqrtf(tot / 2048.0f + eps);
    }
    __syncthreads();
    float inv = wsum[0];

    for (int blk = wid; blk < 64; blk += 8) {
        int i = blk * 32 + lane;
        float y = xc[i] * inv * wc[i];
        oc[i] = y;
        float amax = fabsf(y);
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
        float sc = amax / 127.0f;
        float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(y * qinv);
        if (q > 127) q = 127; if (q < -127) q = -127;
        xqc[i] = (int8_t)q;
        if (lane == 0) xsc[blk] = sc;
    }
}

__global__ void q4_hc_scale_silu_q8_batch_kernel(
    float* __restrict__ b_lo, int8_t* __restrict__ b_xq512, float* __restrict__ b_xs512, int B)
{
    int t = blockIdx.x;
    if (t >= B) return;
    int i = threadIdx.x; // 0..255
    float* lo = b_lo + (size_t)t * 260;
    float v = lo[i] * 0.25f;
    v = v / (1.0f + expf(-v));
    lo[i] = v;
    if (i < 4) lo[256 + i] *= 0.25f;

    float amax = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
    float sc = amax / 127.0f;
    float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * qinv);
    if (q > 127) q = 127; if (q < -127) q = -127;
    b_xq512[(size_t)t * 256 + i] = (int8_t)q;
    if ((i & 31) == 0) b_xs512[(size_t)t * 8 + (i >> 5)] = sc;
}

__global__ void q4_hc_rmsnorm_batch_kernel(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out, float eps, int B) {
    int c = blockIdx.x; // 0..3
    int t = blockIdx.y; // 0..B-1
    if (t >= B) return;
    const float* xc = x + (size_t)t * 8192 + c * 2048;
    const float* wc = w + c * 2048;
    float* oc = out + (size_t)t * 8192 + c * 2048;
    __shared__ float wsum[32];
    float local = 0.0f;
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) { float v = xc[i]; local += v * v; }
    for (int off = 16; off > 0; off >>= 1) local += __shfl_down_sync(0xffffffff, local, off);
    if ((threadIdx.x & 31) == 0) wsum[threadIdx.x >> 5] = local;
    __syncthreads();
    if (threadIdx.x == 0) {
        int nwarps = (blockDim.x + 31) >> 5;
        float s = 0.0f;
        for (int wi = 0; wi < nwarps; wi++) s += wsum[wi];
        wsum[0] = s;
    }
    __syncthreads();
    float inv = rsqrtf(wsum[0] / 2048.0f + eps);
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) oc[i] = xc[i] * inv * wc[i];
}

__global__ void q4_hc_gate_mean_batch_kernel(const float* __restrict__ xn, const float* __restrict__ gate, float* __restrict__ mixed, int B) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (t >= B || i >= 2048) return;
    const float* xnt = xn + (size_t)t * 8192;
    const float* gt = gate + (size_t)t * 8192;
    float acc = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; c++) {
        float g = gt[c * 2048 + i];
        acc += xnt[c * 2048 + i] * (1.0f / (1.0f + __expf(-g)));
    }
    mixed[(size_t)t * 2048 + i] = acc * 0.25f;
}

__global__ void q4_hc_combine_batch_kernel(float* __restrict__ res_hc, const float* __restrict__ block_out, const float* __restrict__ b_lo, int B) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (t >= B || i >= 2048) return;
    float b = block_out[(size_t)t * 2048 + i];
    const float* inject = b_lo + (size_t)t * 260 + 256;
    float* rt = res_hc + (size_t)t * 8192;
    #pragma unroll
    for (int c = 0; c < 4; c++) {
        float w = 2.0f / (1.0f + __expf(-inject[c]));
        rt[c * 2048 + i] += w * b;
    }
}

__global__ void q4_f32_gemm_router_batch_kernel(const float* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int B) {
    int row = blockIdx.x; // 0..255
    int t = blockIdx.y;   // 0..B-1
    if (t >= B) return;
    const float4* wr4 = reinterpret_cast<const float4*>(W + (size_t)row * 2048);
    const float4* x4  = reinterpret_cast<const float4*>(X + (size_t)t * 2048);
    float acc = 0.0f;
    for (int c = threadIdx.x; c < 512; c += blockDim.x) {
        float4 wv = wr4[c], xv = x4[c];
        acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
    __shared__ float sm[8];
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f; for (int i = 0; i < 8; i++) s += sm[i];
        Y[(size_t)t * 256 + row] = s;
    }
}

__global__ void q4_top8_batch_kernel(const float* __restrict__ logits_b, int32_t* __restrict__ idx_b, float* __restrict__ w_b, int B) {
    int t = blockIdx.x;
    if (t >= B) return;
    __shared__ float p[256];
    int tid = threadIdx.x;
    p[tid] = logits_b[(size_t)t * 256 + tid];
    __syncthreads();
    if (tid == 0) {
        float mx = p[0]; for (int i = 1; i < 256; i++) if (p[i] > mx) mx = p[i];
        float s = 0.0f; for (int i = 0; i < 256; i++) { p[i] = __expf(p[i] - mx); s += p[i]; }
        float inv_s = 1.0f / s;
        for (int i = 0; i < 256; i++) p[i] *= inv_s;
        float ws = 0.0f;
        int32_t* idx = idx_b + t * 8;
        float* w = w_b + t * 8;
        for (int k = 0; k < 8; k++) {
            int bi = 0; float bv = -1.0f;
            for (int i = 0; i < 256; i++) if (p[i] > bv) { bv = p[i]; bi = i; }
            idx[k] = bi; w[k] = bv; ws += bv; p[bi] = -2.0f;
        }
        float inv_ws = 1.0f / ws;
        for (int k = 0; k < 8; k++) w[k] *= inv_ws;
    }
}

__global__ void q4_shexp_gate_batch_kernel(const float* __restrict__ w_shexp, const float* __restrict__ b_mixed, float* __restrict__ b_sgate, int B) {
    int t = blockIdx.x;
    if (t >= B) return;
    const float* x = b_mixed + (size_t)t * 2048;
    float local = 0.0f;
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) local += w_shexp[i] * x[i];
    for (int off = 16; off > 0; off >>= 1) local += __shfl_down_sync(0xffffffff, local, off);
    __shared__ float sm[8];
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = local;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f; for (int i = 0; i < 8; i++) s += sm[i];
        b_sgate[t] = 1.0f / (1.0f + __expf(-s));
    }
}

__global__ void q4_moe_shexp_hc_combine_batch_kernel(float* __restrict__ b_res, const float* __restrict__ b_med,
                                                     const float* __restrict__ b_tw, const float* __restrict__ b_ed,
                                                     const float* __restrict__ b_sgate, const float* __restrict__ b_lo, int B) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (t >= B || i >= 2048) return;
    const float* ed8 = b_med + (size_t)t * 8 * 2048;
    const float* tw = b_tw + (size_t)t * 8;
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; k++) acc += tw[k] * ed8[k * 2048 + i];
    acc += b_sgate[t] * b_ed[(size_t)t * 2048 + i];
    const float* inject = b_lo + (size_t)t * 260 + 256;
    float* rt = b_res + (size_t)t * 8192;
    #pragma unroll
    for (int c = 0; c < 4; c++) {
        float w = 2.0f / (1.0f + __expf(-inject[c]));
        rt[c * 2048 + i] += w * acc;
    }
}

__global__ void q4_hc_scale_silu_pack_kernel(float* __restrict__ lo_inject, float* __restrict__ packed_lo, int B) {
    int t = blockIdx.x;
    int i = threadIdx.x;
    if (t >= B) return;
    float* p = lo_inject + t * 260;
    float v = p[i] * 0.25f;
    v = v / (1.0f + expf(-v));
    p[i] = v;
    packed_lo[t * 256 + i] = v;
    if (i < 4) p[256 + i] *= 0.25f;
}

__global__ void q4_f32_gemm_ba_batch_kernel(const float* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int B) {
    int row = blockIdx.x; // 0..63
    int t = blockIdx.y;   // 0..B-1
    if (t >= B) return;
    const float* wr = W + (size_t)row * 2048;
    const float* xt = X + (size_t)t * 2048;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) acc += wr[i] * xt[i];
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
    __shared__ float sm[8];
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int i = 0; i < 8; i++) s += sm[i];
        Y[t * 64 + row] = s;
    }
}

__global__ void q4_ssm_beta_gate_batch_kernel(const float* __restrict__ ba, const float* __restrict__ ssm_dt,
                                              const float* __restrict__ ssm_a, float* __restrict__ beta, float* __restrict__ gate, int B) {
    int t = blockIdx.x;
    int h = threadIdx.x;
    if (t < B && h < 32) {
        const float* bat = ba + t * 64;
        beta[t * 32 + h] = 1.0f / (1.0f + expf(-bat[h]));
        float ab = bat[32 + h] + ssm_dt[h];
        float sp = (ab > 20.0f) ? ab : log1pf(expf(ab));
        gate[t * 32 + h] = sp * ssm_a[h];
    }
}

__global__ void q4_ssm_conv1d_silu_batch_kernel(const float* __restrict__ b_qkv, float* __restrict__ hist,
                                                const float* __restrict__ conv_w, float* __restrict__ b_conv, int B) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 8192) return;
    float h0 = hist[c];
    float h1 = hist[8192 + c];
    float h2 = hist[16384 + c];
    const float* wc = conv_w + c * 4;
    float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    for (int t = 0; t < B; t++) {
        float x = b_qkv[(size_t)t * 12288 + c];
        float v = h0 * w0 + h1 * w1 + h2 * w2 + x * w3;
        b_conv[(size_t)t * 8192 + c] = v / (1.0f + expf(-v));
        h0 = h1; h1 = h2; h2 = x;
    }
    hist[c] = h0;
    hist[8192 + c] = h1;
    hist[16384 + c] = h2;
}

__global__ void q4_l2_norm_qk_batch_kernel(float* __restrict__ b_conv, int B, float eps) {
    int h = blockIdx.x; // 0..31 (0..15 = Q, 16..31 = K)
    int t = blockIdx.y;
    if (t >= B) return;
    float* p = b_conv + (size_t)t * 8192 + h * 128;
    float v = p[threadIdx.x];
    float sq = v * v;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffff, sq, off);
    __shared__ float sm[4];
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = sq;
    __syncthreads();
    __shared__ float inv;
    if (threadIdx.x == 0) inv = rsqrtf(sm[0] + sm[1] + sm[2] + sm[3] + eps);
    __syncthreads();
    p[threadIdx.x] = v * inv;
}

// 64 KB SRAM Fused DeltaNet Batch Kernel: loads S[h] ONCE, runs all B tokens in on-chip SRAM, stores S[h] ONCE!
__global__ void q4_deltanet_batch_kernel(float* __restrict__ S_all,
                                         const float* __restrict__ b_conv, // [B, 8192]
                                         const float* __restrict__ b_gate, // [B, 32]
                                         const float* __restrict__ b_beta, // [B, 32]
                                         float* __restrict__ b_out,        // [B, 4096]
                                         int B) {
    extern __shared__ float S_smem[]; // 128 * 128 floats = 65536 bytes (64 KB)
    __shared__ float sq[128], sk[128];
    int h = blockIdx.x; // 0..31
    int j = threadIdx.x; // 0..127
    int hk = h % 16;
    float* S_glb = S_all + (size_t)h * 128 * 128;

    #pragma unroll 4
    for (int i = 0; i < 128; i++) S_smem[i * 128 + j] = S_glb[i * 128 + j];
    __syncthreads();

    for (int t = 0; t < B; t++) {
        const float* ct = b_conv + (size_t)t * 8192;
        sq[j] = ct[hk * 128 + j] * rsqrtf(128.0f);
        sk[j] = ct[2048 + hk * 128 + j];
        __syncthreads();

        float g = expf(b_gate[t * 32 + h]);
        float b = b_beta[t * 32 + h];
        float v_t = ct[4096 + h * 128 + j];

        float v_pred = 0.0f;
        #pragma unroll 4
        for (int i = 0; i < 128; i++) {
            float sij = S_smem[i * 128 + j] * g;
            S_smem[i * 128 + j] = sij;
            v_pred += sij * sk[i];
        }
        float delta = b * (v_t - v_pred);

        float out_j = 0.0f;
        #pragma unroll 4
        for (int i = 0; i < 128; i++) {
            float sij = S_smem[i * 128 + j] + sk[i] * delta;
            S_smem[i * 128 + j] = sij;
            out_j += sij * sq[i];
        }
        b_out[(size_t)t * 4096 + h * 128 + j] = out_j;
        __syncthreads();
    }

    #pragma unroll 4
    for (int i = 0; i < 128; i++) S_glb[i * 128 + j] = S_smem[i * 128 + j];
}

__global__ void q4_ssm_norm_gated_batch_kernel(float* __restrict__ b_out, const float* __restrict__ w,
                                               const float* __restrict__ b_qkv, int B, float eps) {
    int h = blockIdx.x; // 0..31
    int t = blockIdx.y;
    int j = threadIdx.x; // 0..127
    if (t >= B) return;
    float* oh = b_out + (size_t)t * 4096 + h * 128;
    const float* zh = b_qkv + (size_t)t * 12288 + 8192 + h * 128;
    float v = oh[j];
    float sq = v * v;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffff, sq, off);
    __shared__ float sm[4];
    if ((j & 31) == 0) sm[j >> 5] = sq;
    __syncthreads();
    __shared__ float inv;
    if (j == 0) inv = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / 128.0f + eps);
    __syncthreads();
    float zv = zh[j];
    float sig_z = 1.0f / (1.0f + expf(-zv));
    oh[j] = v * inv * w[j] * sig_z;
}

// ---- Full Attention kernels (16 Q heads, 2 KV heads, head_dim=256, Partial RoPE dim=64, theta=10M) ----
__global__ void q4_split_q_gate_rmsnorm_rope_kernel(const float* __restrict__ q_full, const float* __restrict__ q_norm,
                                                    float* __restrict__ q_out, float* __restrict__ gate_out,
                                                    const int32_t* d_pos, float eps) {
    int pos = *d_pos;
    int h = blockIdx.x; // 0..15
    int j = threadIdx.x; // 0..255
    // Interleaved per head: [Q(256), gate(256)]
    float v = q_full[h * 512 + j];
    gate_out[h * 256 + j] = q_full[h * 512 + 256 + j];
    float sq = v * v;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffff, sq, off);
    __shared__ float sm[8];
    if ((j & 31) == 0) sm[j >> 5] = sq;
    __syncthreads();
    __shared__ float inv;
    if (j == 0) {
        float s = 0.0f; for (int i = 0; i < 8; i++) s += sm[i];
        inv = rsqrtf(s / 256.0f + eps);
    }
    __syncthreads();
    float qn = v * inv * q_norm[j];
    __shared__ float s_q[256];
    s_q[j] = qn;
    __syncthreads();
    // Partial NeoX RoPE on first 64 dims (pairs (j, j+32) for j<32)
    if (j < 32) {
        float freq = powf(10000000.0f, -2.0f * (float)j / 64.0f);
        float ang = (float)pos * freq;
        float c = cosf(ang), s = sinf(ang);
        float x0 = s_q[j], x1 = s_q[j + 32];
        q_out[h * 256 + j]      = x0 * c - x1 * s;
        q_out[h * 256 + j + 32] = x0 * s + x1 * c;
    } else if (j >= 64) {
        q_out[h * 256 + j] = s_q[j];
    }
}

// Q4_0 KV cache head: 256 dims = 8 blocks of (1 FP16 scale + 16 packed nibble bytes) = 144 bytes (16-byte aligned)
#define FLASH_SPLIT_K 64
struct KvQ8Head {
    half d[8];
    uint8_t qs[128];
};

__global__ void q4_k_rmsnorm_rope_cache_kernel(const float* __restrict__ k_in, const float* __restrict__ v_in,
                                               const float* __restrict__ k_norm,
                                               KvQ8Head* __restrict__ k_cache, KvQ8Head* __restrict__ v_cache,
                                               const int32_t* d_pos, float eps) {
    int pos = *d_pos;
    int h = blockIdx.x; // 0..1
    int j = threadIdx.x; // 0..255
    float v = k_in[h * 256 + j];
    float sq = v * v;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffff, sq, off);
    __shared__ float sm[8];
    if ((j & 31) == 0) sm[j >> 5] = sq;
    __syncthreads();
    __shared__ float inv;
    if (j == 0) {
        float s = 0.0f; for (int i = 0; i < 8; i++) s += sm[i];
        inv = rsqrtf(s / 256.0f + eps);
    }
    __syncthreads();
    __shared__ float s_k[256];
    s_k[j] = v * inv * k_norm[j];
    __syncthreads();
    float k_rot = s_k[j];
    if (j < 32) {
        float freq = powf(10000000.0f, -2.0f * (float)j / 64.0f);
        float ang = (float)pos * freq;
        float c = cosf(ang), s = sinf(ang);
        k_rot = s_k[j] * c - s_k[j + 32] * s;
    } else if (j < 64) {
        int jj = j - 32;
        float freq = powf(10000000.0f, -2.0f * (float)jj / 64.0f);
        float ang = (float)pos * freq;
        float c = cosf(ang), s = sinf(ang);
        k_rot = s_k[jj] * s + s_k[jj + 32] * c;
    }
    float v_val = v_in[h * 256 + j];

    // Quantize K and V to Q8_0 per 32-element warp
    int wid = j >> 5;
    int lane = j & 31;
    float amax_k = fabsf(k_rot);
    float amax_v = fabsf(v_val);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax_k = fmaxf(amax_k, __shfl_xor_sync(0xffffffff, amax_k, off));
        amax_v = fmaxf(amax_v, __shfl_xor_sync(0xffffffff, amax_v, off));
    }
    float dk = amax_k * (1.0f / 7.0f);
    float dv = amax_v * (1.0f / 7.0f);
    float inv_dk = (amax_k > 0.0f) ? (7.0f / amax_k) : 0.0f;
    float inv_dv = (amax_v > 0.0f) ? (7.0f / amax_v) : 0.0f;

    int qk = max(0, min(15, __float2int_rn(k_rot * inv_dk) + 8));
    int qv = max(0, min(15, __float2int_rn(v_val * inv_dv) + 8));
    int qk_hi = __shfl_down_sync(0xffffffff, qk, 16);
    int qv_hi = __shfl_down_sync(0xffffffff, qv, 16);

    size_t slot = (size_t)pos * 2 + h;
    if (lane < 16) {
        k_cache[slot].qs[wid * 16 + lane] = (uint8_t)((qk & 0x0f) | ((qk_hi & 0x0f) << 4));
        v_cache[slot].qs[wid * 16 + lane] = (uint8_t)((qv & 0x0f) | ((qv_hi & 0x0f) << 4));
    }
    if (lane == 0) {
        k_cache[slot].d[wid] = __float2half(dk);
        v_cache[slot].d[wid] = __float2half(dv);
    }
}

static constexpr int KV_PAGE_SIZE = 256;
static constexpr int KV_MAX_PAGES = 1024; // 262,144 max ctx

__global__ void q4_k_rmsnorm_rope_cache_paged_kernel(const float* __restrict__ k_in, const float* __restrict__ v_in,
                                                     const float* __restrict__ k_norm,
                                                     KvQ8Head* const* __restrict__ k_pages,
                                                     KvQ8Head* const* __restrict__ v_pages,
                                                     const int32_t* d_pos, float eps) {
    int pos = *d_pos;
    int h = blockIdx.x;
    int j = threadIdx.x;
    float v = k_in[h * 256 + j];
    float sq = v * v;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffff, sq, off);
    __shared__ float sm[8];
    if ((j & 31) == 0) sm[j >> 5] = sq;
    __syncthreads();
    __shared__ float inv;
    if (j == 0) {
        float s = 0.0f; for (int i = 0; i < 8; i++) s += sm[i];
        inv = rsqrtf(s / 256.0f + eps);
    }
    __syncthreads();
    __shared__ float s_k[256];
    s_k[j] = v * inv * k_norm[j];
    __syncthreads();
    float k_rot = s_k[j];
    if (j < 32) {
        float freq = powf(10000000.0f, -2.0f * (float)j / 64.0f);
        float ang = (float)pos * freq;
        float c = cosf(ang), s = sinf(ang);
        k_rot = s_k[j] * c - s_k[j + 32] * s;
    } else if (j < 64) {
        int jj = j - 32;
        float freq = powf(10000000.0f, -2.0f * (float)jj / 64.0f);
        float ang = (float)pos * freq;
        float c = cosf(ang), s = sinf(ang);
        k_rot = s_k[jj] * s + s_k[jj + 32] * c;
    }
    float v_val = v_in[h * 256 + j];
    int wid = j >> 5;
    int lane = j & 31;
    float amax_k = fabsf(k_rot);
    float amax_v = fabsf(v_val);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax_k = fmaxf(amax_k, __shfl_xor_sync(0xffffffff, amax_k, off));
        amax_v = fmaxf(amax_v, __shfl_xor_sync(0xffffffff, amax_v, off));
    }
    float dk = amax_k * (1.0f / 7.0f);
    float dv = amax_v * (1.0f / 7.0f);
    float inv_dk = (amax_k > 0.0f) ? (7.0f / amax_k) : 0.0f;
    float inv_dv = (amax_v > 0.0f) ? (7.0f / amax_v) : 0.0f;

    int qk = max(0, min(15, __float2int_rn(k_rot * inv_dk) + 8));
    int qv = max(0, min(15, __float2int_rn(v_val * inv_dv) + 8));
    int qk_hi = __shfl_down_sync(0xffffffff, qk, 16);
    int qv_hi = __shfl_down_sync(0xffffffff, qv, 16);

    int page = pos >> 8;
    int off_in_page = (pos & 255) * 2 + h;
    KvQ8Head* kp = k_pages[page];
    KvQ8Head* vp = v_pages[page];
    if (lane < 16) {
        kp[off_in_page].qs[wid * 16 + lane] = (uint8_t)((qk & 0x0f) | ((qk_hi & 0x0f) << 4));
        vp[off_in_page].qs[wid * 16 + lane] = (uint8_t)((qv & 0x0f) | ((qv_hi & 0x0f) << 4));
    }
    if (lane == 0) {
        kp[off_in_page].d[wid] = __float2half(dk);
        vp[off_in_page].d[wid] = __float2half(dv);
    }
}

// Exact GQA attention (16 Q heads, 2 KV heads, head_dim=256, Q8_0 KV) + sigmoid(gate)

__global__ void q4_gqa_prefill_batch_kernel(const float* __restrict__ q_b,     // [B, 16, 256]
                                            const float* __restrict__ gate_b,  // [B, 16, 256]
                                            const KvQ8Head* __restrict__ k_cache,
                                            const KvQ8Head* __restrict__ v_cache,
                                            float* __restrict__ out_b,         // [B, 16, 256]
                                            const int32_t* __restrict__ d_pos_b,
                                            int B) {
    int h  = blockIdx.x;                       // 0..15
    int bi = blockIdx.y * 4 + (threadIdx.x >> 5); // 4 warps/block -> 4 query tokens/block
    if (bi >= B) return;
    int lane = threadIdx.x & 31;               // 0..31 -> covers 8 consecutive elems [lane*8 .. lane*8+7]
    int blk = lane >> 2;                       // Q8_0 block 0..7
    int hkv = h >> 3;                          // 16 Q heads -> 2 KV heads
    int n_kv_len = d_pos_b[bi] + 1;

    const float4* q4 = reinterpret_cast<const float4*>(q_b + (size_t)bi * 4096 + h * 256 + lane * 8);
    float4 qa = q4[0], qb = q4[1];
    float qv[8] = { qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w };
    float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    float m = -1e30f, l = 0.0f;
    const float scale = rsqrtf(256.0f);
    int q4_off = blk * 16 + (lane & 1) * 8;
    int q4_shift = ((lane >> 1) & 1) << 2;

    for (int t = 0; t < n_kv_len; t++) {
        size_t slot = (size_t)t * 2 + hkv;
        const KvQ8Head& kh = k_cache[slot];
        float dk = __half2float(kh.d[blk]);
        uint2 kw = *reinterpret_cast<const uint2*>(&kh.qs[q4_off]);
        uint32_t k0 = (kw.x >> q4_shift) & 0x0f0f0f0fu;
        uint32_t k1 = (kw.y >> q4_shift) & 0x0f0f0f0fu;
        const uint8_t* kb0 = reinterpret_cast<const uint8_t*>(&k0);
        const uint8_t* kb1 = reinterpret_cast<const uint8_t*>(&k1);

        float prod = dk * (qv[0]*(float)((int)kb0[0] - 8) + qv[1]*(float)((int)kb0[1] - 8) + qv[2]*(float)((int)kb0[2] - 8) + qv[3]*(float)((int)kb0[3] - 8)
                         + qv[4]*(float)((int)kb1[0] - 8) + qv[5]*(float)((int)kb1[1] - 8) + qv[6]*(float)((int)kb1[2] - 8) + qv[7]*(float)((int)kb1[3] - 8));
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) prod += __shfl_down_sync(0xffffffff, prod, s);
        float score = __shfl_sync(0xffffffff, prod, 0) * scale;

        float m_new = fmaxf(m, score);
        float exp_old = __expf(m - m_new);
        float exp_new = __expf(score - m_new);

        const KvQ8Head& vh = v_cache[slot];
        float dv = __half2float(vh.d[blk]) * exp_new;
        uint2 vw = *reinterpret_cast<const uint2*>(&vh.qs[q4_off]);
        uint32_t v0 = (vw.x >> q4_shift) & 0x0f0f0f0fu;
        uint32_t v1 = (vw.y >> q4_shift) & 0x0f0f0f0fu;
        const uint8_t* vb0 = reinterpret_cast<const uint8_t*>(&v0);
        const uint8_t* vb1 = reinterpret_cast<const uint8_t*>(&v1);

        acc[0] = acc[0] * exp_old + dv * (float)((int)vb0[0] - 8);
        acc[1] = acc[1] * exp_old + dv * (float)((int)vb0[1] - 8);
        acc[2] = acc[2] * exp_old + dv * (float)((int)vb0[2] - 8);
        acc[3] = acc[3] * exp_old + dv * (float)((int)vb0[3] - 8);
        acc[4] = acc[4] * exp_old + dv * (float)((int)vb1[0] - 8);
        acc[5] = acc[5] * exp_old + dv * (float)((int)vb1[1] - 8);
        acc[6] = acc[6] * exp_old + dv * (float)((int)vb1[2] - 8);
        acc[7] = acc[7] * exp_old + dv * (float)((int)vb1[3] - 8);
        l = l * exp_old + exp_new;
        m = m_new;
    }
    float inv_l = 1.0f / l;
    const float* gate = gate_b + (size_t)bi * 4096 + h * 256 + lane * 8;
    float* out = out_b + (size_t)bi * 4096 + h * 256 + lane * 8;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        float g = gate[i];
        out[i] = (acc[i] * inv_l) * (1.0f / (1.0f + expf(-g)));
    }
}

__global__ void q4_gqa_prefill_batch_paged_kernel(const float* __restrict__ q_b,
                                                  const float* __restrict__ gate_b,
                                                  KvQ8Head* const* __restrict__ k_pages,
                                                  KvQ8Head* const* __restrict__ v_pages,
                                                  float* __restrict__ out_b,
                                                  const int32_t* __restrict__ d_pos_b,
                                                  int B) {
    int h  = blockIdx.x;
    int bi = blockIdx.y * 4 + (threadIdx.x >> 5);
    if (bi >= B) return;
    int lane = threadIdx.x & 31;
    int blk = lane >> 2;
    int hkv = h >> 3;
    int n_kv_len = d_pos_b[bi] + 1;

    const float4* q4 = reinterpret_cast<const float4*>(q_b + (size_t)bi * 4096 + h * 256 + lane * 8);
    float4 qa = q4[0], qb = q4[1];
    float qv[8] = { qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w };
    float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    float m = -1e30f, l = 0.0f;
    const float scale = rsqrtf(256.0f);

    int cur_page = -1;
    const KvQ8Head* kp = nullptr;
    const KvQ8Head* vp = nullptr;
    int q4_off = blk * 16 + (lane & 1) * 8;
    int q4_shift = ((lane >> 1) & 1) << 2;
    for (int t = 0; t < n_kv_len; t++) {
        int pg = t >> 8;
        if (pg != cur_page) { cur_page = pg; kp = k_pages[pg]; vp = v_pages[pg]; }
        const KvQ8Head& kh = kp[(t & 255) * 2 + hkv];
        float dk = __half2float(kh.d[blk]);
        uint2 kw = *reinterpret_cast<const uint2*>(&kh.qs[q4_off]);
        uint32_t k0 = (kw.x >> q4_shift) & 0x0f0f0f0fu;
        uint32_t k1 = (kw.y >> q4_shift) & 0x0f0f0f0fu;
        const uint8_t* kb0 = reinterpret_cast<const uint8_t*>(&k0);
        const uint8_t* kb1 = reinterpret_cast<const uint8_t*>(&k1);
        float prod = dk * (qv[0]*(float)((int)kb0[0] - 8) + qv[1]*(float)((int)kb0[1] - 8) + qv[2]*(float)((int)kb0[2] - 8) + qv[3]*(float)((int)kb0[3] - 8)
                         + qv[4]*(float)((int)kb1[0] - 8) + qv[5]*(float)((int)kb1[1] - 8) + qv[6]*(float)((int)kb1[2] - 8) + qv[7]*(float)((int)kb1[3] - 8));
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) prod += __shfl_down_sync(0xffffffff, prod, s);
        float score = __shfl_sync(0xffffffff, prod, 0) * scale;
        float m_new = fmaxf(m, score);
        float exp_old = __expf(m - m_new);
        float exp_new = __expf(score - m_new);
        const KvQ8Head& vh = vp[(t & 255) * 2 + hkv];
        float dv = __half2float(vh.d[blk]) * exp_new;
        uint2 vw = *reinterpret_cast<const uint2*>(&vh.qs[q4_off]);
        uint32_t v0 = (vw.x >> q4_shift) & 0x0f0f0f0fu;
        uint32_t v1 = (vw.y >> q4_shift) & 0x0f0f0f0fu;
        const uint8_t* vb0 = reinterpret_cast<const uint8_t*>(&v0);
        const uint8_t* vb1 = reinterpret_cast<const uint8_t*>(&v1);
        acc[0] = acc[0] * exp_old + dv * (float)((int)vb0[0] - 8); acc[1] = acc[1] * exp_old + dv * (float)((int)vb0[1] - 8);
        acc[2] = acc[2] * exp_old + dv * (float)((int)vb0[2] - 8); acc[3] = acc[3] * exp_old + dv * (float)((int)vb0[3] - 8);
        acc[4] = acc[4] * exp_old + dv * (float)((int)vb1[0] - 8); acc[5] = acc[5] * exp_old + dv * (float)((int)vb1[1] - 8);
        acc[6] = acc[6] * exp_old + dv * (float)((int)vb1[2] - 8); acc[7] = acc[7] * exp_old + dv * (float)((int)vb1[3] - 8);
        l = l * exp_old + exp_new;
        m = m_new;
    }
    float inv_l = 1.0f / l;
    const float* gate = gate_b + (size_t)bi * 4096 + h * 256 + lane * 8;
    float* out = out_b + (size_t)bi * 4096 + h * 256 + lane * 8;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        float g = gate[i];
        out[i] = (acc[i] * inv_l) * (1.0f / (1.0f + expf(-g)));
    }
}

__global__ void q4_gqa_flashdecode_splitk_paged_kernel(const float* __restrict__ q,
                                                       KvQ8Head* const* __restrict__ k_pages,
                                                       KvQ8Head* const* __restrict__ v_pages,
                                                       float* __restrict__ fd_out,
                                                       float* __restrict__ fd_ml,
                                                       const int32_t* d_pos) {
    int n_kv_len = (*d_pos) + 1;
    int h = blockIdx.x;
    int s = blockIdx.y;
    int lane = threadIdx.x;
    int blk = lane >> 2;
    int hkv = h >> 3;
    int chunk = (n_kv_len + FLASH_SPLIT_K - 1) / FLASH_SPLIT_K;
    int t0 = s * chunk;
    int t1 = t0 + chunk;
    if (t1 > n_kv_len) t1 = n_kv_len;
    int hs = h * FLASH_SPLIT_K + s;
    if (t0 >= t1) {
        if (lane == 0) { fd_ml[hs * 2 + 0] = -1e30f; fd_ml[hs * 2 + 1] = 0.0f; }
        return;
    }
    const float4* q4 = reinterpret_cast<const float4*>(q + h * 256 + lane * 8);
    float4 qa = q4[0], qb = q4[1];
    float qv[8] = { qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w };
    float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    float m = -1e30f, l = 0.0f;
    const float scale = rsqrtf(256.0f);
    int cur_page = -1;
    const KvQ8Head* kp = nullptr;
    const KvQ8Head* vp = nullptr;
    int q4_off = blk * 16 + (lane & 1) * 8;
    int q4_shift = ((lane >> 1) & 1) << 2;
    for (int t = t0; t < t1; t++) {
        int pg = t >> 8;
        if (pg != cur_page) { cur_page = pg; kp = k_pages[pg]; vp = v_pages[pg]; }
        const KvQ8Head& kh = kp[(t & 255) * 2 + hkv];
        float dk = __half2float(kh.d[blk]);
        uint2 kw = *reinterpret_cast<const uint2*>(&kh.qs[q4_off]);
        uint32_t k0 = (kw.x >> q4_shift) & 0x0f0f0f0fu;
        uint32_t k1 = (kw.y >> q4_shift) & 0x0f0f0f0fu;
        const uint8_t* kb0 = reinterpret_cast<const uint8_t*>(&k0);
        const uint8_t* kb1 = reinterpret_cast<const uint8_t*>(&k1);
        float prod = dk * (qv[0]*(float)((int)kb0[0] - 8) + qv[1]*(float)((int)kb0[1] - 8) + qv[2]*(float)((int)kb0[2] - 8) + qv[3]*(float)((int)kb0[3] - 8)
                         + qv[4]*(float)((int)kb1[0] - 8) + qv[5]*(float)((int)kb1[1] - 8) + qv[6]*(float)((int)kb1[2] - 8) + qv[7]*(float)((int)kb1[3] - 8));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_down_sync(0xffffffff, prod, off);
        float score = __shfl_sync(0xffffffff, prod, 0) * scale;
        float m_new = fmaxf(m, score);
        float exp_old = __expf(m - m_new);
        float exp_new = __expf(score - m_new);
        const KvQ8Head& vh = vp[(t & 255) * 2 + hkv];
        float dv = __half2float(vh.d[blk]) * exp_new;
        uint2 vw = *reinterpret_cast<const uint2*>(&vh.qs[q4_off]);
        uint32_t v0 = (vw.x >> q4_shift) & 0x0f0f0f0fu;
        uint32_t v1 = (vw.y >> q4_shift) & 0x0f0f0f0fu;
        const uint8_t* vb0 = reinterpret_cast<const uint8_t*>(&v0);
        const uint8_t* vb1 = reinterpret_cast<const uint8_t*>(&v1);
        acc[0] = acc[0] * exp_old + dv * (float)((int)vb0[0] - 8); acc[1] = acc[1] * exp_old + dv * (float)((int)vb0[1] - 8);
        acc[2] = acc[2] * exp_old + dv * (float)((int)vb0[2] - 8); acc[3] = acc[3] * exp_old + dv * (float)((int)vb0[3] - 8);
        acc[4] = acc[4] * exp_old + dv * (float)((int)vb1[0] - 8); acc[5] = acc[5] * exp_old + dv * (float)((int)vb1[1] - 8);
        acc[6] = acc[6] * exp_old + dv * (float)((int)vb1[2] - 8); acc[7] = acc[7] * exp_old + dv * (float)((int)vb1[3] - 8);
        l = l * exp_old + exp_new;
        m = m_new;
    }
    float* out = fd_out + (size_t)hs * 256 + lane * 8;
    #pragma unroll
    for (int i = 0; i < 8; i++) out[i] = acc[i];
    if (lane == 0) { fd_ml[hs * 2 + 0] = m; fd_ml[hs * 2 + 1] = l; }
}

// FlashDecoding Split-K GQA (16 Q heads x FLASH_SPLIT_K splits, 1 warp/block, Q8_0 KV)
__global__ void q4_gqa_flashdecode_splitk_kernel(const float* __restrict__ q,
                                                 const KvQ8Head* __restrict__ k_cache,
                                                 const KvQ8Head* __restrict__ v_cache,
                                                 float* __restrict__ fd_out, // [16, FLASH_SPLIT_K, 256]
                                                 float* __restrict__ fd_ml,  // [16, FLASH_SPLIT_K, 2]
                                                 const int32_t* d_pos) {
    int n_kv_len = (*d_pos) + 1;
    int h = blockIdx.x;  // 0..15
    int s = blockIdx.y;  // 0..FLASH_SPLIT_K-1
    int lane = threadIdx.x; // 0..31
    int blk = lane >> 2;
    int hkv = h >> 3;

    int chunk = (n_kv_len + FLASH_SPLIT_K - 1) / FLASH_SPLIT_K;
    int t0 = s * chunk;
    int t1 = t0 + chunk;
    if (t1 > n_kv_len) t1 = n_kv_len;

    int hs = h * FLASH_SPLIT_K + s;
    if (t0 >= t1) {
        if (lane == 0) {
            fd_ml[hs * 2 + 0] = -1e30f;
            fd_ml[hs * 2 + 1] = 0.0f;
        }
        return;
    }

    const float4* q4 = reinterpret_cast<const float4*>(q + h * 256 + lane * 8);
    float4 qa = q4[0], qb = q4[1];
    float qv[8] = { qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w };
    float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    float m = -1e30f, l = 0.0f;
    const float scale = rsqrtf(256.0f);
    int q4_off = blk * 16 + (lane & 1) * 8;
    int q4_shift = ((lane >> 1) & 1) << 2;

    for (int t = t0; t < t1; t++) {
        size_t slot = (size_t)t * 2 + hkv;
        const KvQ8Head& kh = k_cache[slot];
        float dk = __half2float(kh.d[blk]);
        uint2 kw = *reinterpret_cast<const uint2*>(&kh.qs[q4_off]);
        uint32_t k0 = (kw.x >> q4_shift) & 0x0f0f0f0fu;
        uint32_t k1 = (kw.y >> q4_shift) & 0x0f0f0f0fu;
        const uint8_t* kb0 = reinterpret_cast<const uint8_t*>(&k0);
        const uint8_t* kb1 = reinterpret_cast<const uint8_t*>(&k1);

        float prod = dk * (qv[0]*(float)((int)kb0[0] - 8) + qv[1]*(float)((int)kb0[1] - 8) + qv[2]*(float)((int)kb0[2] - 8) + qv[3]*(float)((int)kb0[3] - 8)
                         + qv[4]*(float)((int)kb1[0] - 8) + qv[5]*(float)((int)kb1[1] - 8) + qv[6]*(float)((int)kb1[2] - 8) + qv[7]*(float)((int)kb1[3] - 8));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_down_sync(0xffffffff, prod, off);
        float score = __shfl_sync(0xffffffff, prod, 0) * scale;

        float m_new = fmaxf(m, score);
        float exp_old = __expf(m - m_new);
        float exp_new = __expf(score - m_new);

        const KvQ8Head& vh = v_cache[slot];
        float dv = __half2float(vh.d[blk]) * exp_new;
        uint2 vw = *reinterpret_cast<const uint2*>(&vh.qs[q4_off]);
        uint32_t v0 = (vw.x >> q4_shift) & 0x0f0f0f0fu;
        uint32_t v1 = (vw.y >> q4_shift) & 0x0f0f0f0fu;
        const uint8_t* vb0 = reinterpret_cast<const uint8_t*>(&v0);
        const uint8_t* vb1 = reinterpret_cast<const uint8_t*>(&v1);

        acc[0] = acc[0] * exp_old + dv * (float)((int)vb0[0] - 8);
        acc[1] = acc[1] * exp_old + dv * (float)((int)vb0[1] - 8);
        acc[2] = acc[2] * exp_old + dv * (float)((int)vb0[2] - 8);
        acc[3] = acc[3] * exp_old + dv * (float)((int)vb0[3] - 8);
        acc[4] = acc[4] * exp_old + dv * (float)((int)vb1[0] - 8);
        acc[5] = acc[5] * exp_old + dv * (float)((int)vb1[1] - 8);
        acc[6] = acc[6] * exp_old + dv * (float)((int)vb1[2] - 8);
        acc[7] = acc[7] * exp_old + dv * (float)((int)vb1[3] - 8);
        l = l * exp_old + exp_new;
        m = m_new;
    }

    float* out_hs = fd_out + (size_t)hs * 256 + lane * 8;
    #pragma unroll
    for (int i = 0; i < 8; i++) out_hs[i] = acc[i];
    if (lane == 0) {
        fd_ml[hs * 2 + 0] = m;
        fd_ml[hs * 2 + 1] = l;
    }
}

__global__ void q4_gqa_flashdecode_reduce_kernel(const float* __restrict__ fd_out,
                                                 const float* __restrict__ fd_ml,
                                                 const float* __restrict__ gate,
                                                 float* __restrict__ out) {
    int h = blockIdx.x;  // 0..15
    int j = threadIdx.x; // 0..255
    float m_max = -1e30f;
    #pragma unroll
    for (int s = 0; s < FLASH_SPLIT_K; s++) {
        float ms = fd_ml[(h * FLASH_SPLIT_K + s) * 2 + 0];
        if (ms > m_max) m_max = ms;
    }
    float l_tot = 0.0f;
    float acc_tot = 0.0f;
    #pragma unroll
    for (int s = 0; s < FLASH_SPLIT_K; s++) {
        int hs = h * FLASH_SPLIT_K + s;
        float ls = fd_ml[hs * 2 + 1];
        if (ls > 0.0f) {
            float ms = fd_ml[hs * 2 + 0];
            float w = __expf(ms - m_max);
            l_tot += ls * w;
            acc_tot += fd_out[(size_t)hs * 256 + j] * w;
        }
    }
    float g = gate[h * 256 + j];
    out[h * 256 + j] = (acc_tot / (l_tot + 1e-12f)) * (1.0f / (1.0f + expf(-g)));
}

__global__ void q4_gqa_attn_gated_kernel(const float* __restrict__ q, const float* __restrict__ gate,
                                         const KvQ8Head* __restrict__ k_cache, const KvQ8Head* __restrict__ v_cache,
                                         float* __restrict__ out, const int32_t* d_pos) {
    int n_kv_len = (*d_pos) + 1;
    int h = blockIdx.x; // 0..15
    int j = threadIdx.x; // 0..255
    int wid = j >> 5;
    int hkv = h / 8; // 16 Q heads -> 2 KV heads
    float qj = q[h * 256 + j];
    float scale = rsqrtf(256.0f);

    float m = -1e30f;
    float l = 0.0f;
    float acc = 0.0f;
    __shared__ float sm[8];
    __shared__ float dot_val;

    for (int t = 0; t < n_kv_len; t++) {
        size_t slot = (size_t)t * 2 + hkv;
        float k_val = __half2float(k_cache[slot].d[wid]) * (float)k_cache[slot].qs[j];
        float prod = qj * k_val;
        for (int s = 16; s > 0; s >>= 1) prod += __shfl_down_sync(0xffffffff, prod, s);
        if ((j & 31) == 0) sm[j >> 5] = prod;
        __syncthreads();
        if (j == 0) {
            float d = 0.0f; for (int i = 0; i < 8; i++) d += sm[i];
            dot_val = d * scale;
        }
        __syncthreads();
        float score = dot_val;
        float m_new = fmaxf(m, score);
        float exp_old = __expf(m - m_new);
        float exp_new = __expf(score - m_new);
        float v_val = __half2float(v_cache[slot].d[wid]) * (float)v_cache[slot].qs[j];
        acc = acc * exp_old + exp_new * v_val;
        l = l * exp_old + exp_new;
        m = m_new;
    }
    float g = gate[h * 256 + j];
    out[h * 256 + j] = (acc / l) * (1.0f / (1.0f + expf(-g)));
}

// ---- MoE + Gated Shared Expert helpers ----
__global__ void q4_top8_kernel(const float* __restrict__ logits, int32_t* __restrict__ idx, float* __restrict__ w) {
    __shared__ float p[256];
    int tid = threadIdx.x;
    p[tid] = logits[tid];
    __syncthreads();
    if (tid == 0) {
        float mx = p[0]; for (int i = 1; i < 256; i++) if (p[i] > mx) mx = p[i];
        float s = 0.0f; for (int i = 0; i < 256; i++) { p[i] = expf(p[i] - mx); s += p[i]; }
        for (int i = 0; i < 256; i++) p[i] /= s;
        float ws = 0.0f;
        for (int k = 0; k < 8; k++) {
            int bi = 0; float bv = -1.0f;
            for (int i = 0; i < 256; i++) if (p[i] > bv) { bv = p[i]; bi = i; }
            idx[k] = bi; w[k] = bv; ws += bv; p[bi] = -2.0f;
        }
        for (int k = 0; k < 8; k++) w[k] /= ws;
    }
}

__global__ void q4_swiglu_kernel(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ o, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float v = g[i]; o[i] = (v / (1.0f + expf(-v))) * u[i]; }
}

__global__ void q4_axpy_indirect_kernel(float* __restrict__ dst, const float* __restrict__ src, const float* __restrict__ d_tw, int k, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += d_tw[k] * src[i];
}

// Shared expert gate: dst[i] += sigmoid(dot(w_shexp, x)) * src[i]
__global__ void q4_shexp_gated_add_kernel(float* __restrict__ dst, const float* __restrict__ src,
                                          const float* __restrict__ w_shexp, const float* __restrict__ x) {
    __shared__ float sm[8];
    __shared__ float g_sig;
    float local = 0.0f;
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) local += w_shexp[i] * x[i];
    for (int off = 16; off > 0; off >>= 1) local += __shfl_down_sync(0xffffffff, local, off);
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = local;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f; for (int i = 0; i < 8; i++) s += sm[i];
        g_sig = 1.0f / (1.0f + expf(-s));
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) dst[i] += g_sig * src[i];
}

__global__ void q4_moe_shexp_hc_combine_fused_kernel(
    float* __restrict__ res_hc,
    const float* __restrict__ ed8,
    const float* __restrict__ d_tw,
    const float* __restrict__ shexp_ed,
    const float* __restrict__ w_shexp,
    const float* __restrict__ x_mixed,
    const float* __restrict__ inject4)
{
    __shared__ float sm[8];
    __shared__ float g_sig;
    __shared__ float s_tw[8];
    __shared__ float s_inj[4];
    if (threadIdx.x < 8) s_tw[threadIdx.x] = d_tw[threadIdx.x];
    if (threadIdx.x < 4) s_inj[threadIdx.x] = inject4[threadIdx.x];
    float local = 0.0f;
    for (int i = threadIdx.x; i < 2048; i += 256) local += w_shexp[i] * x_mixed[i];
    for (int off = 16; off > 0; off >>= 1) local += __shfl_down_sync(0xffffffff, local, off);
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = local;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f; for (int i = 0; i < 8; i++) s += sm[i];
        g_sig = 1.0f / (1.0f + expf(-s));
    }
    __syncthreads();
    float gs = g_sig;
    float w0 = s_tw[0], w1 = s_tw[1], w2 = s_tw[2], w3 = s_tw[3];
    float w4 = s_tw[4], w5 = s_tw[5], w6 = s_tw[6], w7 = s_tw[7];
    float inj0 = s_inj[0], inj1 = s_inj[1], inj2 = s_inj[2], inj3 = s_inj[3];
    for (int i = threadIdx.x; i < 2048; i += 256) {
        float v = ed8[0*2048 + i]*w0 + ed8[1*2048 + i]*w1 + ed8[2*2048 + i]*w2 + ed8[3*2048 + i]*w3
                + ed8[4*2048 + i]*w4 + ed8[5*2048 + i]*w5 + ed8[6*2048 + i]*w6 + ed8[7*2048 + i]*w7
                + gs * shexp_ed[i];
        res_hc[0*2048 + i] += inj0 * v;
        res_hc[1*2048 + i] += inj1 * v;
        res_hc[2*2048 + i] += inj2 * v;
        res_hc[3*2048 + i] += inj3 * v;
    }
}


// ---- Layer 1 RAM Engram (PLE) ----
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>

static const int8_t IQ4_NL_KVALUES[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};
static inline float fp16_to_f32_host(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x3ff;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else { exp = 127 - 14; while ((mant & 0x400) == 0) { mant <<= 1; exp--; } mant &= 0x3ff; bits = sign | (exp << 23) | (mant << 13); }
    } else if (exp == 31) {
        bits = sign | 0x7f800000 | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f; memcpy(&f, &bits, 4); return f;
}

static void ple_lookup_host(int fd, uint64_t base_off, int ple_type, int32_t tok0, int32_t tok1, int32_t tok2, float* out_2048) {
    static const uint64_t mult[3] = { 23703573157769ULL, 20109073645365ULL, 8052911324071ULL };
    static const uint64_t hoff[16] = {
        0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
        80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747
    };
    static const uint64_t hvsz[16] = {
        10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
        10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339
    };
    int32_t ctx[3] = { tok0, tok1, tok2 };
    uint8_t row_buf[144]; // IQ4_NL=72B, Q4_1=80B, Q8_0=136B
    uint64_t row_bytes = (ple_type == 8) ? 136ULL : ((ple_type == 3) ? 80ULL : 72ULL);
    for (int n = 2; n <= 3; n++) {
        uint64_t mixed = (uint64_t)(uint32_t)ctx[0] * mult[0];
        for (int j = 1; j < n; j++) mixed ^= (uint64_t)(uint32_t)ctx[j] * mult[j];
        int base_h = (n - 2) * 8;
        for (int g = 0; g < 8; g++) {
            int hi = base_h + g;
            uint64_t row = (mixed % hvsz[hi]) + hoff[hi];
            ssize_t r = pread(fd, row_buf, row_bytes, (off_t)(base_off + row * row_bytes));
            (void)r;
            float* dst = out_2048 + hi * 128;
            if (ple_type == 8) {
                for (int b = 0; b < 4; b++) {
                    const uint8_t* blk = row_buf + b * 34;
                    uint16_t dh = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
                    float d = fp16_to_f32_host(dh);
                    const int8_t* qs = (const int8_t*)(blk + 2);
                    for (int i = 0; i < 32; i++) dst[b * 32 + i] = d * (float)qs[i];
                }
            } else if (ple_type == 3) {
                for (int b = 0; b < 4; b++) {
                    const uint8_t* blk = row_buf + b * 20;
                    uint16_t dh = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
                    uint16_t mh = (uint16_t)blk[2] | ((uint16_t)blk[3] << 8);
                    float d = fp16_to_f32_host(dh);
                    float m = fp16_to_f32_host(mh);
                    for (int i = 0; i < 16; i++) {
                        uint8_t q = blk[4 + i];
                        dst[b * 32 + i]      = d * (float)(q & 0x0f) + m;
                        dst[b * 32 + 16 + i] = d * (float)(q >> 4)   + m;
                    }
                }
            } else {
                for (int b = 0; b < 4; b++) {
                    const uint8_t* blk = row_buf + b * 18;
                    uint16_t dh = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
                    float d = fp16_to_f32_host(dh);
                    for (int i = 0; i < 16; i++) {
                        uint8_t q = blk[2 + i];
                        dst[b * 32 + i]      = d * (float)IQ4_NL_KVALUES[q & 0x0f];
                        dst[b * 32 + 16 + i] = d * (float)IQ4_NL_KVALUES[q >> 4];
                    }
                }
            }
        }
    }
}


static void ple_lookup_mmap(const uint8_t* base_ptr, int ple_type, int32_t tok0, int32_t tok1, int32_t tok2, float* out_2048) {
    static const uint64_t mult[3] = { 23703573157769ULL, 20109073645365ULL, 8052911324071ULL };
    static const uint64_t hoff[16] = {
        0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
        80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747
    };
    static const uint64_t hvsz[16] = {
        10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
        10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339
    };
    int32_t ctx[3] = { tok0, tok1, tok2 };
    uint64_t row_bytes = (ple_type == 8) ? 136ULL : ((ple_type == 3) ? 80ULL : 72ULL);
    for (int n = 2; n <= 3; n++) {
        uint64_t mixed = (uint64_t)(uint32_t)ctx[0] * mult[0];
        for (int j = 1; j < n; j++) mixed ^= (uint64_t)(uint32_t)ctx[j] * mult[j];
        int base_h = (n - 2) * 8;
        for (int g = 0; g < 8; g++) {
            int hi = base_h + g;
            uint64_t row = (mixed % hvsz[hi]) + hoff[hi];
            const uint8_t* row_buf = base_ptr + row * row_bytes;
            float* dst = out_2048 + hi * 128;
            if (ple_type == 8) {
                for (int b = 0; b < 4; b++) {
                    const uint8_t* blk = row_buf + b * 34;
                    uint16_t dh = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
                    float d = fp16_to_f32_host(dh);
                    const int8_t* qs = (const int8_t*)(blk + 2);
                    for (int i = 0; i < 32; i++) dst[b * 32 + i] = d * (float)qs[i];
                }
            } else if (ple_type == 3) {
                for (int b = 0; b < 4; b++) {
                    const uint8_t* blk = row_buf + b * 20;
                    uint16_t dh = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
                    uint16_t mh = (uint16_t)blk[2] | ((uint16_t)blk[3] << 8);
                    float d = fp16_to_f32_host(dh);
                    float m = fp16_to_f32_host(mh);
                    for (int i = 0; i < 16; i++) {
                        uint8_t q = blk[4 + i];
                        dst[b * 32 + i]      = d * (float)(q & 0x0f) + m;
                        dst[b * 32 + 16 + i] = d * (float)(q >> 4)   + m;
                    }
                }
            } else {
                for (int b = 0; b < 4; b++) {
                    const uint8_t* blk = row_buf + b * 18;
                    uint16_t dh = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
                    float d = fp16_to_f32_host(dh);
                    for (int i = 0; i < 16; i++) {
                        uint8_t q = blk[2 + i];
                        dst[b * 32 + i]      = d * (float)IQ4_NL_KVALUES[q & 0x0f];
                        dst[b * 32 + 16 + i] = d * (float)IQ4_NL_KVALUES[q >> 4];
                    }
                }
            }
        }
    }
}

__global__ void q4_ple_gate_value_kernel(const float* __restrict__ key_n, const float* __restrict__ qry_n,
                                         const float* __restrict__ val, float* __restrict__ gated) {
    int c = blockIdx.x; // 0..3
    const float* kc = key_n + c * 2048;
    const float* qc = qry_n + c * 2048;
    float* gc = gated + c * 2048;
    float local = 0.0f;
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) local += kc[i] * qc[i];
    for (int off = 16; off > 0; off >>= 1) local += __shfl_down_sync(0xffffffff, local, off);
    __shared__ float sm[8];
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = local;
    __syncthreads();
    __shared__ float g_val;
    if (threadIdx.x == 0) {
        float s = 0.0f; for (int i = 0; i < 8; i++) s += sm[i];
        s *= rsqrtf(2048.0f);
        float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
        float signed_mag = (s >= 0.0f) ? mag : -mag;
        g_val = 1.0f / (1.0f + expf(-signed_mag));
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) gc[i] = val[i] * g_val;
}

// Dilated causal conv1d (kern=4, dil=3 -> hist=9) + SiLU + res_hc += gated + conv_out
__global__ void q4_ple_conv_add_kernel(const float* __restrict__ norm_in, const float* __restrict__ gated,
                                       float* __restrict__ hist9, const void* __restrict__ conv_w,
                                       int is_bf16, float* __restrict__ res_hc) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 8192) return;
    // hist9[0..8] holds t-9 .. t-1; taps are at t-9 (hist[0]), t-6 (hist[3]), t-3 (hist[6]), t (norm_in)
    float x0 = hist9[0 * 8192 + c];
    float x1 = hist9[3 * 8192 + c];
    float x2 = hist9[6 * 8192 + c];
    float x3 = norm_in[c];
    float w0, w1, w2, w3;
    if (is_bf16) {
        const __nv_bfloat16* wc = (const __nv_bfloat16*)conv_w + c * 4;
        w0 = __bfloat162float(wc[0]); w1 = __bfloat162float(wc[1]);
        w2 = __bfloat162float(wc[2]); w3 = __bfloat162float(wc[3]);
    } else {
        const half* wc = (const half*)conv_w + c * 4;
        w0 = __half2float(wc[0]); w1 = __half2float(wc[1]);
        w2 = __half2float(wc[2]); w3 = __half2float(wc[3]);
    }
    float y = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
    float silu_y = y / (1.0f + expf(-y));
    res_hc[c] += gated[c] + silu_y;
    // Shift hist9 left by 1
    for (int t = 0; t < 8; t++) hist9[t * 8192 + c] = hist9[(t + 1) * 8192 + c];
    hist9[8 * 8192 + c] = x3;
}

struct PlePtrs {
    const char* gguf_path;
    uint64_t    ple_table_file_offset;
    const void* ple_key;        // Q8_0 [2048, 8192]
    const void* ple_value;      // Q8_0 [2048, 2048]
    const void* ple_norm_key;   // F32 [8192]
    const void* ple_norm_query; // F32 [8192]
    const void* ple_norm_conv;  // F32 [8192]
    const void* ple_conv1d;     // F16/BF16 [4, 8192]
    int         ple_table_type; // 20=IQ4_NL, 3=Q4_1
    int         ple_conv1d_is_bf16; // 0=F16, 1=BF16
    int         ple_key_type;       // 8=Q8_0, 30=BF16
    int         ple_value_type;     // 8=Q8_0, 30=BF16
};

struct TrueLayerPtrs {
    int dev;
    int is_full_attn;
    // Hyper-Connection Attn
    const void* hc_attn_norm;         // F32 [8192]
    const void* hc_attn_down_inject;  // Q8_0 [8192, 260]
    const void* hc_attn_up;           // Q8_0 [256, 8192]
    // DeltaNet (if !is_full_attn)
    const void* attn_qkv_gate;        // Q8_0 [2048, 12288]
    const void* ssm_beta_alpha;       // F32 [2048, 64]
    const void* ssm_conv1d;           // F32 [4, 8192]
    const void* ssm_dt;               // F32 [32]
    const void* ssm_a;                // F32 [32]
    const void* ssm_norm;             // F32 [128]
    const void* ssm_out;              // Q8_0 [4096, 2048]
    // Full Attention (if is_full_attn)
    const void* attn_q;               // Q8_0 [2048, 8192]
    const void* attn_k;               // Q8_0 [2048, 512]
    const void* attn_v;               // Q8_0 [2048, 512]
    const void* attn_q_norm;          // F32 [256]
    const void* attn_k_norm;          // F32 [256]
    const void* attn_output;          // Q8_0 [4096, 2048]
    // Hyper-Connection FFN
    const void* hc_ffn_norm;          // F32 [8192]
    const void* hc_ffn_down_inject;   // Q8_0 [8192, 260]
    const void* hc_ffn_up;            // Q8_0 [256, 8192]
    // MoE + Shared Expert
    const void* ffn_gate_inp;         // F32 [2048, 256]
    const void* ffn_gate_inp_shexp;   // F32 [2048]
    const void* ffn_gate_exps;        // IQ4_XS [2048, 512, 256]
    const void* ffn_up_exps;          // IQ4_XS [2048, 512, 256]
    const void* ffn_down_exps;        // IQ4_XS [512, 2048, 256]
    const void* ffn_gate_shexp;       // Q8_0 [2048, 512]
    const void* ffn_up_shexp;         // Q8_0 [2048, 512]
    const void* ffn_down_shexp;       // Q8_0 [512, 2048]
    int         ffn_gate_exps_type;   // 23=IQ4_XS, 12=Q4_K, 13=Q5_K, 21=IQ3_S, 18/22/16/17/29
    int         ffn_up_exps_type;
    int         ffn_down_exps_type;
    int         ssm_beta_alpha_is_q8; // 0=F32, 1=Q8_0, 30=BF16
    int         attn_qkv_gate_type;
    int         ssm_out_type;
    int         attn_q_type;
    int         attn_k_type;
    int         attn_v_type;
    int         attn_output_type;
    int         ffn_gate_shexp_type;
    int         ffn_up_shexp_type;
    int         ffn_down_shexp_type;
};

extern "C" int glicc_run_true_qwen4_e2e(const TrueLayerPtrs* layers, int n_layers,
                                        const PlePtrs* ple,
                                        const void* token_embd_q8,
                                        const void* output_hc_norm_f32,
                                        const void* output_hc_down_bf16,
                                        const void* output_hc_up_bf16,
                                        const void* output_weight_q8,
                                        const int32_t* prompt_tokens, int n_prompt,
                                        int n_gen,
                                        int32_t* out_tokens, int32_t* out_n_gen, double* out_tps) {
    const int MAX_CTX = 8192;
    cudaStream_t st[3];
    float *d_embd[3], *d_res[3], *d_xn[3], *d_lo[3], *d_gate[3], *d_mixed[3];
    float *d_qkv[3], *d_conv[3], *d_ba[3], *d_beta[3], *d_sgate[3], *d_s_out[3], *d_ao[3];
    float *d_q[3], *d_agate[3], *d_k[3], *d_v[3];
    float *d_facc[3], *d_eg[3], *d_eu[3], *d_ed[3], *d_rlog[3], *d_tw[3];
    int8_t *d_xq8k[3], *d_xq2k[3], *d_xq512[3];
    float  *d_xs8k[3], *d_xs2k[3], *d_xs512[3];
    int32_t *d_ti[3];
    float *d_logits = nullptr; int32_t *d_arg = nullptr; int32_t *d_pos[3];

    for (int d = 0; d < 3; d++) {
        cudaSetDevice(d);
        cudaStreamCreate(&st[d]);
        cudaMalloc(&d_embd[d],  2048*4);
        cudaMalloc(&d_res[d],   8192*4);
        cudaMalloc(&d_xn[d],    8192*4);
        cudaMalloc(&d_lo[d],    260*4);
        cudaMalloc(&d_gate[d],  8192*4);
        cudaMalloc(&d_mixed[d], 2048*4);
        cudaMalloc(&d_qkv[d],   12288*4);
        cudaMalloc(&d_conv[d],  8192*4);
        cudaMalloc(&d_ba[d],    64*4);
        cudaMalloc(&d_beta[d],  32*4);
        cudaMalloc(&d_sgate[d], 32*4);
        cudaMalloc(&d_s_out[d], 4096*4);
        cudaMalloc(&d_ao[d],    2048*4);
        cudaMalloc(&d_q[d],     4096*4);
        cudaMalloc(&d_agate[d], 4096*4);
        cudaMalloc(&d_k[d],     512*4);
        cudaMalloc(&d_v[d],     512*4);
        cudaMalloc(&d_facc[d],  2048*4);
        cudaMalloc(&d_eg[d],    512*4);
        cudaMalloc(&d_eu[d],    512*4);
        cudaMalloc(&d_ed[d],    2048*4);
        cudaMalloc(&d_rlog[d],  256*4);
        cudaMalloc(&d_ti[d],    32);
        cudaMalloc(&d_tw[d],    32);
        cudaMalloc(&d_xq8k[d],  8192);   cudaMalloc(&d_xs8k[d],  256*4);
        cudaMalloc(&d_xq2k[d],  4096);   cudaMalloc(&d_xs2k[d],  128*4);
        cudaMalloc(&d_xq512[d], 1024);   cudaMalloc(&d_xs512[d], 32*4); cudaMalloc(&d_pos[d], 4);
        if (d == 2) { cudaMalloc(&d_logits, 248320*4); cudaMalloc(&d_arg, 4); }
    }

    // Per-layer recurrent state (DeltaNet S + conv_hist) and KV cache (Full Attn)
    float* d_ssm_S[40] = {};
    float* d_conv_hist[40] = {};
    KvQ8Head* d_k_cache[40] = {};
    KvQ8Head* d_v_cache[40] = {};
    for (int l = 0; l < n_layers; l++) {
        cudaSetDevice(layers[l].dev);
        if (!layers[l].is_full_attn) {
            cudaMalloc(&d_ssm_S[l],     (size_t)32 * 128 * 128 * 4);
            cudaMemset(d_ssm_S[l], 0,   (size_t)32 * 128 * 128 * 4);
            cudaMalloc(&d_conv_hist[l], (size_t)3 * 8192 * 4);
            cudaMemset(d_conv_hist[l], 0, (size_t)3 * 8192 * 4);
        } else {
            cudaMalloc(&d_k_cache[l], (size_t)MAX_CTX * 2 * sizeof(KvQ8Head));
            cudaMalloc(&d_v_cache[l], (size_t)MAX_CTX * 2 * sizeof(KvQ8Head));
        }
    }

    // PLE host + GPU 0 buffers
    int ple_fd = (ple && ple->gguf_path) ? open(ple->gguf_path, O_RDONLY) : -1;
    float *h_ple_emb = nullptr, *d_ple_emb = nullptr, *d_ple_key = nullptr, *d_ple_val = nullptr;
    float *d_ple_kn = nullptr, *d_ple_qn = nullptr, *d_ple_gated = nullptr, *d_ple_hist9 = nullptr;
    if (ple_fd >= 0) {
        cudaSetDevice(0);
        cudaMallocHost(&h_ple_emb, 2048 * 4);
        cudaMalloc(&d_ple_emb,   2048 * 4);
        cudaMalloc(&d_ple_key,   8192 * 4);
        cudaMalloc(&d_ple_val,   2048 * 4);
        cudaMalloc(&d_ple_kn,    8192 * 4);
        cudaMalloc(&d_ple_qn,    8192 * 4);
        cudaMalloc(&d_ple_gated, 8192 * 4);
        cudaMalloc(&d_ple_hist9, (size_t)9 * 8192 * 4);
        cudaMemset(d_ple_hist9, 0, (size_t)9 * 8192 * 4);
    }
    int32_t tok_hist[3] = { 248044, 248044, 248044 };

    int total_steps = n_prompt + n_gen;
    int cur_tok = prompt_tokens[0];
    struct timespec ts0, ts1, ta, tb, tc, td, te;
    double sum_ple = 0, sum_g0 = 0, sum_g1 = 0, sum_g2 = 0;
    int gen_started = 0;

    for (int pos = 0; pos < total_steps; pos++) {
        if (pos == n_prompt + 1) { clock_gettime(CLOCK_MONOTONIC, &ts0); gen_started = 1; }
        if (pos < n_prompt) cur_tok = prompt_tokens[pos];

        tok_hist[2] = tok_hist[1]; tok_hist[1] = tok_hist[0]; tok_hist[0] = cur_tok;
        for (int d = 0; d < 3; d++) {
            cudaSetDevice(d);
            cudaMemcpyAsync(d_pos[d], &pos, 4, cudaMemcpyHostToDevice, st[d]);
        }
        cudaSetDevice(0);
        if (ple_fd >= 0) {
            ple_lookup_host(ple_fd, ple->ple_table_file_offset, ple->ple_table_type, tok_hist[0], tok_hist[1], tok_hist[2], h_ple_emb);
            cudaMemcpyAsync(d_ple_emb, h_ple_emb, 2048 * 4, cudaMemcpyHostToDevice, st[0]);
        }
        token_embd_lookup_stream(token_embd_q8, cur_tok, d_embd[0], 2048, st[0]);
        q4_hc_init_kernel<<<8, 256, 0, st[0]>>>(d_embd[0], d_res[0]);

        static cudaGraphExec_t g_exec[3] = { nullptr, nullptr, nullptr };
        if (pos == 0) {
            for (int d = 0; d < 3; d++) {
                if (g_exec[d]) { cudaSetDevice(d); cudaGraphExecDestroy(g_exec[d]); g_exec[d] = nullptr; }
            }
        }
        bool use_graph = (pos >= n_prompt);
        if (use_graph && g_exec[0] != nullptr) {
            cudaSetDevice(0); cudaGraphLaunch(g_exec[0], st[0]); cudaStreamSynchronize(st[0]);
            cudaMemcpyPeer(d_res[1], 1, d_res[0], 0, 8192 * 4);
            cudaSetDevice(1); cudaGraphLaunch(g_exec[1], st[1]); cudaStreamSynchronize(st[1]);
            cudaMemcpyPeer(d_res[2], 2, d_res[1], 1, 8192 * 4);
            cudaSetDevice(2); cudaGraphLaunch(g_exec[2], st[2]);
            cudaMemcpyAsync(&cur_tok, d_arg, 4, cudaMemcpyDeviceToHost, st[2]);
            cudaStreamSynchronize(st[2]);
            int gi = pos - (n_prompt - 1);
            if (gi < n_gen) { out_tokens[gi] = cur_tok; *out_n_gen = gi + 1; }
            if (cur_tok == 248044 || cur_tok == 248046) break;
            continue;
        }
        bool capture_now = (pos == n_prompt && g_exec[0] == nullptr);
        int cur_dev = 0;
        if (capture_now) { cudaSetDevice(0); cudaStreamBeginCapture(st[0], cudaStreamCaptureModeGlobal); }

        for (int l = 0; l < n_layers; l++) {
            const TrueLayerPtrs& L = layers[l];
            if (L.dev != cur_dev) {
                cudaSetDevice(cur_dev);
                if (capture_now) {
                    cudaGraph_t gr; cudaStreamEndCapture(st[cur_dev], &gr);
                    cudaGraphInstantiate(&g_exec[cur_dev], gr, nullptr, nullptr, 0);
                    cudaGraphDestroy(gr);
                    cudaGraphLaunch(g_exec[cur_dev], st[cur_dev]);
                }
                cudaStreamSynchronize(st[cur_dev]);
                cudaMemcpyPeer(d_res[L.dev], L.dev, d_res[cur_dev], cur_dev, 8192 * 4);
                cur_dev = L.dev;
                if (capture_now) { cudaSetDevice(cur_dev); cudaStreamBeginCapture(st[cur_dev], cudaStreamCaptureModeGlobal); }
            }
            cudaSetDevice(cur_dev);
            int d = cur_dev;

            // --- 0. Layer 1 RAM Engram (PLE) ---
            if (l == 1 && ple_fd >= 0) {
                q8_1_quant_stream(d_ple_emb, d_xq2k[0], d_xs2k[0], 2048, st[0]);
                q8_0_gemv_stream(ple->ple_key,   (const int32_t*)d_xq2k[0], d_xs2k[0], d_ple_key, 8192, 2048, st[0]);
                q8_0_gemv_stream(ple->ple_value, (const int32_t*)d_xq2k[0], d_xs2k[0], d_ple_val, 2048, 2048, st[0]);
                q4_hc_rmsnorm_kernel<<<4, 256, 0, st[0]>>>(d_ple_key, (const float*)ple->ple_norm_key,   d_ple_kn, 1e-6f);
                q4_hc_rmsnorm_kernel<<<4, 256, 0, st[0]>>>(d_res[0],  (const float*)ple->ple_norm_query, d_ple_qn, 1e-6f);
                q4_ple_gate_value_kernel<<<4, 256, 0, st[0]>>>(d_ple_kn, d_ple_qn, d_ple_val, d_ple_gated);
                q4_hc_rmsnorm_kernel<<<4, 256, 0, st[0]>>>(d_ple_gated, (const float*)ple->ple_norm_conv, d_xn[0], 1e-6f);
                q4_ple_conv_add_kernel<<<32, 256, 0, st[0]>>>(d_xn[0], d_ple_gated, d_ple_hist9, ple->ple_conv1d, ple->ple_conv1d_is_bf16, d_res[0]);
            }

            // --- A. Hyper-Connection Pre-Attn Mix ---
            q4_hc_rmsnorm_kernel<<<4, 256, 0, st[d]>>>(d_res[d], (const float*)L.hc_attn_norm, d_xn[d], 1e-6f);
            q8_1_quant_stream(d_xn[d], d_xq8k[d], d_xs8k[d], 8192, st[d]);
            q8_0_gemv_stream(L.hc_attn_down_inject, (const int32_t*)d_xq8k[d], d_xs8k[d], d_lo[d], 260, 8192, st[d]);
            q4_hc_scale_silu_kernel<<<2, 256, 0, st[d]>>>(d_lo[d], 256, 260);
            q8_1_quant_stream(d_lo[d], d_xq512[d], d_xs512[d], 256, st[d]);
            q8_0_gemv_stream(L.hc_attn_up, (const int32_t*)d_xq512[d], d_xs512[d], d_gate[d], 8192, 256, st[d]);
            q4_hc_gate_mean_kernel<<<8, 256, 0, st[d]>>>(d_xn[d], d_gate[d], d_mixed[d]);

            // --- B. DeltaNet OR Full GQA Attention ---
            q8_1_quant_stream(d_mixed[d], d_xq2k[d], d_xs2k[d], 2048, st[d]);
            if (!L.is_full_attn) {
                q8_0_gemv_stream(L.attn_qkv_gate, (const int32_t*)d_xq2k[d], d_xs2k[d], d_qkv[d], 12288, 2048, st[d]);
                q4_f32_gemv_kernel<<<64, 256, 0, st[d]>>>((const float*)L.ssm_beta_alpha, d_mixed[d], d_ba[d], 64, 2048);
                q4_ssm_beta_gate_kernel<<<1, 32, 0, st[d]>>>(d_ba[d], (const float*)L.ssm_dt, (const float*)L.ssm_a, d_beta[d], d_sgate[d]);
                q4_ssm_conv1d_silu_kernel<<<32, 256, 0, st[d]>>>(d_qkv[d], d_conv_hist[l], (const float*)L.ssm_conv1d, d_conv[d]);
                q4_l2_norm_heads_kernel<<<16, 128, 0, st[d]>>>(d_conv[d], 16, 128, 1e-6f);
                q4_l2_norm_heads_kernel<<<16, 128, 0, st[d]>>>(d_conv[d] + 2048, 16, 128, 1e-6f);
                q4_deltanet_step_kernel<<<32, 128, 0, st[d]>>>(d_ssm_S[l], d_conv[d], d_conv[d] + 2048, d_conv[d] + 4096,
                                                               d_sgate[d], d_beta[d], d_s_out[d]);
                q4_ssm_norm_gated_kernel<<<32, 128, 0, st[d]>>>(d_s_out[d], (const float*)L.ssm_norm, d_qkv[d] + 8192, 1e-6f);
                q8_1_quant_stream(d_s_out[d], d_xq2k[d], d_xs2k[d], 4096, st[d]);
                q8_0_gemv_stream(L.ssm_out, (const int32_t*)d_xq2k[d], d_xs2k[d], d_ao[d], 2048, 4096, st[d]);
            } else {
                q8_0_gemv_stream(L.attn_q, (const int32_t*)d_xq2k[d], d_xs2k[d], d_qkv[d], 8192, 2048, st[d]);
                q8_0_gemv_stream(L.attn_k, (const int32_t*)d_xq2k[d], d_xs2k[d], d_k[d], 512, 2048, st[d]);
                q8_0_gemv_stream(L.attn_v, (const int32_t*)d_xq2k[d], d_xs2k[d], d_v[d], 512, 2048, st[d]);
                q4_split_q_gate_rmsnorm_rope_kernel<<<16, 256, 0, st[d]>>>(d_qkv[d], (const float*)L.attn_q_norm, d_q[d], d_agate[d], d_pos[d], 1e-6f);
                q4_k_rmsnorm_rope_cache_kernel<<<2, 256, 0, st[d]>>>(d_k[d], d_v[d], (const float*)L.attn_k_norm, d_k_cache[l], d_v_cache[l], d_pos[d], 1e-6f);
                q4_gqa_attn_gated_kernel<<<16, 256, 0, st[d]>>>(d_q[d], d_agate[d], d_k_cache[l], d_v_cache[l], d_s_out[d], d_pos[d]);
                q8_1_quant_stream(d_s_out[d], d_xq2k[d], d_xs2k[d], 4096, st[d]);
                q8_0_gemv_stream(L.attn_output, (const int32_t*)d_xq2k[d], d_xs2k[d], d_ao[d], 2048, 4096, st[d]);
            }
            q4_hc_combine_kernel<<<8, 256, 0, st[d]>>>(d_res[d], d_ao[d], d_lo[d] + 256);

            // --- C. Hyper-Connection Pre-FFN Mix ---
            q4_hc_rmsnorm_kernel<<<4, 256, 0, st[d]>>>(d_res[d], (const float*)L.hc_ffn_norm, d_xn[d], 1e-6f);
            q8_1_quant_stream(d_xn[d], d_xq8k[d], d_xs8k[d], 8192, st[d]);
            q8_0_gemv_stream(L.hc_ffn_down_inject, (const int32_t*)d_xq8k[d], d_xs8k[d], d_lo[d], 260, 8192, st[d]);
            q4_hc_scale_silu_kernel<<<2, 256, 0, st[d]>>>(d_lo[d], 256, 260);
            q8_1_quant_stream(d_lo[d], d_xq512[d], d_xs512[d], 256, st[d]);
            q8_0_gemv_stream(L.hc_ffn_up, (const int32_t*)d_xq512[d], d_xs512[d], d_gate[d], 8192, 256, st[d]);
            q4_hc_gate_mean_kernel<<<8, 256, 0, st[d]>>>(d_xn[d], d_gate[d], d_mixed[d]);

            // --- D. MoE Top-8 (IQ4_XS) + Gated Shared Expert (Q8_0) ---
            q4_f32_gemv_kernel<<<256, 256, 0, st[d]>>>((const float*)L.ffn_gate_inp, d_mixed[d], d_rlog[d], 256, 2048);
            q4_top8_kernel<<<1, 256, 0, st[d]>>>(d_rlog[d], d_ti[d], d_tw[d]);
            cudaMemsetAsync(d_facc[d], 0, 2048 * 4, st[d]);
            q8_1_quant_stream(d_mixed[d], d_xq2k[d], d_xs2k[d], 2048, st[d]);
            for (int k = 0; k < 8; k++) {
                iq4xs_gemv_v6_indirect_stream(L.ffn_gate_exps, d_ti[d], k, (const int32_t*)d_xq2k[d], d_xs2k[d], d_eg[d], 512, 2048, st[d]);
                iq4xs_gemv_v6_indirect_stream(L.ffn_up_exps,   d_ti[d], k, (const int32_t*)d_xq2k[d], d_xs2k[d], d_eu[d], 512, 2048, st[d]);
                q4_swiglu_kernel<<<2, 256, 0, st[d]>>>(d_eg[d], d_eu[d], d_eg[d], 512);
                q8_1_quant_stream(d_eg[d], d_xq512[d], d_xs512[d], 512, st[d]);
                iq4xs_gemv_v6_indirect_stream(L.ffn_down_exps, d_ti[d], k, (const int32_t*)d_xq512[d], d_xs512[d], d_ed[d], 2048, 512, st[d]);
                q4_axpy_indirect_kernel<<<8, 256, 0, st[d]>>>(d_facc[d], d_ed[d], d_tw[d], k, 2048);
            }
            dense_gemv_dispatch(L.ffn_gate_shexp_type, L.ffn_gate_shexp, d_mixed[d], (const int32_t*)d_xq2k[d], d_xs2k[d], d_eg[d], 512, 2048, st[d]);
            dense_gemv_dispatch(L.ffn_up_shexp_type,   L.ffn_up_shexp,   d_mixed[d], (const int32_t*)d_xq2k[d], d_xs2k[d], d_eu[d], 512, 2048, st[d]);
            q4_swiglu_kernel<<<2, 256, 0, st[d]>>>(d_eg[d], d_eu[d], d_eg[d], 512);
            q8_1_quant_stream(d_eg[d], d_xq512[d], d_xs512[d], 512, st[d]);
            dense_gemv_dispatch(L.ffn_down_shexp_type, L.ffn_down_shexp, d_eg[d], (const int32_t*)d_xq512[d], d_xs512[d], d_ed[d], 2048, 512, st[d]);
            q4_shexp_gated_add_kernel<<<1, 256, 0, st[d]>>>(d_facc[d], d_ed[d], (const float*)L.ffn_gate_inp_shexp, d_mixed[d]);

            q4_hc_combine_kernel<<<8, 256, 0, st[d]>>>(d_res[d], d_facc[d], d_lo[d] + 256);
        }

        // --- E. Output HC Collapse (BF16) -> 248K Q8_0 LM Head -> GPU Argmax ---
        clock_gettime(CLOCK_MONOTONIC, &te);
        if (gen_started) {
            sum_ple += (tb.tv_sec-ta.tv_sec)*1e3 + (tb.tv_nsec-ta.tv_nsec)*1e-6;
            sum_g0  += (tc.tv_sec-tb.tv_sec)*1e3 + (tc.tv_nsec-tb.tv_nsec)*1e-6;
            sum_g1  += (td.tv_sec-tc.tv_sec)*1e3 + (td.tv_nsec-tc.tv_nsec)*1e-6;
            sum_g2  += (te.tv_sec-td.tv_sec)*1e3 + (te.tv_nsec-td.tv_nsec)*1e-6;
        }
        if (pos >= n_prompt - 1) {
            cudaSetDevice(2);
            q4_hc_rmsnorm_kernel<<<4, 256, 0, st[2]>>>(d_res[2], (const float*)output_hc_norm_f32, d_xn[2], 1e-6f);
            q4_bf16_gemv_kernel<<<256, 256, 0, st[2]>>>((const __nv_bfloat16*)output_hc_down_bf16, d_xn[2], d_lo[2], 256, 8192);
            q4_hc_scale_silu_kernel<<<1, 256, 0, st[2]>>>(d_lo[2], 256, 256);
            q4_bf16_gemv_kernel<<<8192, 256, 0, st[2]>>>((const __nv_bfloat16*)output_hc_up_bf16, d_lo[2], d_gate[2], 8192, 256);
            q4_hc_gate_mean_kernel<<<8, 256, 0, st[2]>>>(d_xn[2], d_gate[2], d_mixed[2]);
            q8_1_quant_stream(d_mixed[2], d_xq2k[2], d_xs2k[2], 2048, st[2]);
            q8_0_gemv_stream(output_weight_q8, (const int32_t*)d_xq2k[2], d_xs2k[2], d_logits, 248320, 2048, st[2]);
            argmax_248k_stream(d_logits, 248320, d_arg, st[2]);
            if (capture_now) {
                cudaGraph_t gr; cudaStreamEndCapture(st[2], &gr);
                cudaGraphInstantiate(&g_exec[2], gr, nullptr, nullptr, 0);
                cudaGraphDestroy(gr);
                cudaGraphLaunch(g_exec[2], st[2]);
            }
            cudaMemcpyAsync(&cur_tok, d_arg, 4, cudaMemcpyDeviceToHost, st[2]);
            cudaStreamSynchronize(st[2]);
            int gi = pos - (n_prompt - 1);
            if (gi >= 0 && gi < n_gen) { out_tokens[gi] = cur_tok; *out_n_gen = gi + 1; }
            if (cur_tok == 248044 || cur_tok == 248046) break;
        }
    }

    clock_gettime(CLOCK_MONOTONIC, &ts1);
    double sec = gen_started ? ((ts1.tv_sec - ts0.tv_sec) + (ts1.tv_nsec - ts0.tv_nsec) * 1e-9) : 1.0;
    int counted = (*out_n_gen > 2) ? (*out_n_gen - 2) : *out_n_gen;
    *out_tps = (sec > 1e-6 && counted > 0) ? ((double)counted / sec) : 0.0;

    for (int l = 0; l < n_layers; l++) {
        cudaSetDevice(layers[l].dev);
        if (d_ssm_S[l]) cudaFree(d_ssm_S[l]);
        if (d_conv_hist[l]) cudaFree(d_conv_hist[l]);
        if (d_k_cache[l]) cudaFree(d_k_cache[l]);
        if (d_v_cache[l]) cudaFree(d_v_cache[l]);
    }
    for (int d = 0; d < 3; d++) {
        cudaSetDevice(d); cudaStreamDestroy(st[d]);
        cudaFree(d_embd[d]); cudaFree(d_res[d]); cudaFree(d_xn[d]); cudaFree(d_lo[d]); cudaFree(d_gate[d]); cudaFree(d_mixed[d]);
        cudaFree(d_qkv[d]); cudaFree(d_conv[d]); cudaFree(d_ba[d]); cudaFree(d_beta[d]); cudaFree(d_sgate[d]); cudaFree(d_s_out[d]); cudaFree(d_ao[d]);
        cudaFree(d_q[d]); cudaFree(d_agate[d]); cudaFree(d_k[d]); cudaFree(d_v[d]);
        cudaFree(d_facc[d]); cudaFree(d_eg[d]); cudaFree(d_eu[d]); cudaFree(d_ed[d]); cudaFree(d_rlog[d]); cudaFree(d_ti[d]); cudaFree(d_tw[d]);
        cudaFree(d_xq8k[d]); cudaFree(d_xs8k[d]); cudaFree(d_xq2k[d]); cudaFree(d_xs2k[d]); cudaFree(d_xq512[d]); cudaFree(d_xs512[d]); cudaFree(d_pos[d]);
        if (d == 2) { cudaFree(d_logits); cudaFree(d_arg); }
    }
    if (ple_fd >= 0) {
        close(ple_fd);
        cudaSetDevice(0);
        cudaFreeHost(h_ple_emb); cudaFree(d_ple_emb); cudaFree(d_ple_key); cudaFree(d_ple_val);
        cudaFree(d_ple_kn); cudaFree(d_ple_qn); cudaFree(d_ple_gated); cudaFree(d_ple_hist9);
    }
    return 0;
}

// ============================================================================
// Persistent GliccEngine (zero per-request cudaMalloc, live token callback,
// 3-GPU CUDA Graphs, exact-prefix continuation, MAX_CTX=32768)
// ============================================================================
typedef int (*glicc_token_cb)(int32_t tok_id, void* user);


extern "C" void q4_0_gemv_stream(const void* W, const int32_t* xq, const float* xs, float* y, int rows, int cols, cudaStream_t st);
extern "C" void q4_0_gemv_top8_stream(const void* W_base, const int32_t* d_exp_idx,
                                      const int32_t* xq, const float* xs, float* y,
                                      int rows, int cols, int x_batched, cudaStream_t st);

__global__ void q4_rmsnorm_2048_kernel(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out, float eps) {
    __shared__ float wsum[32];
    float local = 0.0f;
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) { float v = x[i]; local += v * v; }
    for (int off = 16; off > 0; off >>= 1) local += __shfl_down_sync(0xffffffff, local, off);
    if ((threadIdx.x & 31) == 0) wsum[threadIdx.x >> 5] = local;
    __syncthreads();
    if (threadIdx.x == 0) {
        int nwarps = (blockDim.x + 31) >> 5;
        float s = 0.0f;
        for (int w = 0; w < nwarps; w++) s += wsum[w];
        wsum[0] = s;
    }
    __syncthreads();
    float inv = rsqrtf(wsum[0] / 2048.0f + eps);
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) out[i] = x[i] * inv * w[i];
}

__global__ void q4_concat_eh_kernel(const float* __restrict__ en, const float* __restrict__ hn_c, float* __restrict__ out4096) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 2048) {
        out4096[i]        = en[i];
        out4096[2048 + i] = hn_c[i];
    }
}

struct MtpPtrs {
    const void* enorm;               // F32 [2048]
    const void* hnorm;               // F32 [8192]
    const void* eh_proj;             // Q4_0 [4096, 2048]
    const void* hc_attn_norm;        // F32 [8192]
    const void* hc_attn_down_inject; // Q4_0 [8192, 260]
    const void* hc_attn_up;          // Q4_0 [256, 8192]
    const void* attn_q;              // Q4_0 [2048, 8192]
    const void* attn_k;              // Q4_0 [2048, 512]
    const void* attn_v;              // Q4_0 [2048, 512]
    const void* attn_q_norm;         // F32 [256]
    const void* attn_k_norm;         // F32 [256]
    const void* attn_output;         // Q4_0 [4096, 2048]
    const void* hc_ffn_norm;         // F32 [8192]
    const void* hc_ffn_down_inject;  // Q4_0 [8192, 260]
    const void* hc_ffn_up;           // Q4_0 [256, 8192]
    const void* ffn_gate_inp;        // F32 [2048, 256]
    const void* ffn_gate_inp_shexp;  // F32 [2048]
    const void* ffn_gate_exps;       // Q4_0 [2048, 512, 256]
    const void* ffn_up_exps;         // Q4_0 [2048, 512, 256]
    const void* ffn_down_exps;       // Q4_0 [512, 2048, 256]
    const void* ffn_gate_shexp;      // Q4_0 [2048, 512]
    const void* ffn_up_shexp;        // Q4_0 [2048, 512]
    const void* ffn_down_shexp;      // Q4_0 [512, 2048]
    const void* hc_head_norm;        // F32 [8192]
    const void* hc_head_down;        // Q4_0/Q8_0 [8192, 256]
    const void* hc_head_up;          // Q4_0/Q8_0 [256, 8192]
    int         mtp_is_q8;           // 0=Q4_0, 1=Q8_0
};

#define NUM_RAM_CKPT_SLOTS 8
struct RamCkptSlot {
    float *S[40], *conv[40], *ple9;
    KvQ8Head *k[40], *v[40];
    int32_t *tokens;
    int32_t len;
    int32_t tok_hist[3];
    uint64_t last_used_tick;
};

struct GliccEngine {
    TrueLayerPtrs layers[40];
    int n_layers;
    PlePtrs ple;
    int has_ple;
    const void* token_embd_q8;
    const void* output_hc_norm_f32;
    const void* output_hc_down_bf16;
    const void* output_hc_up_bf16;
    const void* output_weight_q8;
    int max_ctx;
    int output_hc_is_q8;
    int token_embd_type;
    int output_weight_type;

    cudaStream_t st[3];
    cudaGraphExec_t g_exec[3];
    cudaGraphExec_t g_exec_prefill2;
    cudaGraphExec_t g_exec_b16[3];
    cudaGraphExec_t g_exec_b2[3];
    cudaGraphExec_t g_exec_b4[3];
    cudaGraphExec_t g_exec_mtp;
    float *d_logits2; int32_t *d_arg2;
    float *d_logits4; int32_t *d_arg4;
    float *d_ssm_S_snap4[40][3], *d_conv_hist_snap4[40][3], *d_ple_hist9_snap4[3];
    int32_t tok_hist_snap4[3][3];
    uint8_t *d_seen;
    uint8_t *d_recent_cnt;
    int32_t *d_recent64;
    int recent_pos;
    int32_t h_dry_hist[512];
    int h_dry_len;
    int32_t *d_dry_toks;
    float *d_dry_pens;
    const float *h_vis_embd;
    int vis_start_pos;
    int vis_n_tokens;
    float s_temp, s_top_p, s_pres_pen;
    int s_top_k;
    uint64_t s_rng;
    int32_t *d_pos_b[3];
    float *d_embd[3], *d_res[3], *d_xn[3], *d_lo[3], *d_gate[3], *d_mixed[3];
    float *d_qkv[3], *d_conv[3], *d_ba[3], *d_beta[3], *d_sgate[3], *d_s_out[3], *d_ao[3];
    float *d_q[3], *d_agate[3], *d_k[3], *d_v[3];
    float *d_facc[3], *d_eg[3], *d_eu[3], *d_ed[3], *d_rlog[3], *d_tw[3];
    int8_t *d_xq8k[3], *d_xq2k[3], *d_xq512[3];
    float  *d_xs8k[3], *d_xs2k[3], *d_xs512[3];
    int32_t *d_ti[3], *d_pos[3];
    float *d_logits;
    int32_t *d_arg;

    float* d_ssm_S[40];
    float* d_conv_hist[40];
    KvQ8Head* d_k_cache[40];
    KvQ8Head* d_v_cache[40];
    KvQ8Head** d_k_pages[40];
    KvQ8Head** d_v_pages[40];
    KvQ8Head* h_k_pages[40][KV_MAX_PAGES];
    KvQ8Head* h_v_pages[40][KV_MAX_PAGES];
    KvQ8Head** d_mtp_k_pages;
    KvQ8Head** d_mtp_v_pages;
    KvQ8Head* h_mtp_k_pages[KV_MAX_PAGES];
    KvQ8Head* h_mtp_v_pages[KV_MAX_PAGES];
    int kv_alloc_pages;
    int mtp_kv_alloc_pages;
    float *d_fd_out[3], *d_fd_ml[3];

    int ple_fd;
    const uint8_t* ple_mmap;
    size_t ple_mmap_len;
    float *h_ple_emb, *d_ple_emb, *d_ple_key, *d_ple_val;
    float *d_ple_kn, *d_ple_qn, *d_ple_gated, *d_ple_hist9;
    int32_t tok_hist[3];

    // Exact-prefix cache tracking (avoids re-prefilling unchanged conversation history!)
    int32_t* cached_tokens;
    int cached_len;
    // Batched prefill (B=16) scratch buffers (~2 MB/GPU)
    float *b_res[3], *b_xn[3], *b_lo[3], *b_gate[3], *b_mixed[3];
    float *b_qkv[3], *b_s_out[3], *b_ao[3], *b_k[3], *b_v[3], *b_q[3], *b_agate[3];
    float *b_lo_pack[3], *b_ba[3], *b_beta[3], *b_sgate[3], *b_conv[3];
    float *b_eg[3], *b_eu[3], *b_ed[3], *b_facc[3];
    int8_t *b_xq8k[3], *b_xq2k[3], *b_xq512[3];
    float  *b_xs8k[3], *b_xs2k[3], *b_xs512[3];
    float  *b_ple_emb, *b_ple_key, *b_ple_val;
    int32_t *b_ti[3]; float *b_tw[3];
    int32_t *b_ecnt[3], *b_eoff[3], *b_stk[3];
    MtpPtrs mtp; int has_mtp;
    float *d_mtp_embd, *d_mtp_en, *d_mtp_hn, *d_mtp_eh, *d_mtp_res;
    KvQ8Head *d_mtp_k_cache, *d_mtp_v_cache;
    float *d_ssm_S_snap[40], *d_conv_hist_snap[40], *d_ple_hist9_snap;
    int32_t tok_hist_snap[3];
    RamCkptSlot ram_ckpts[NUM_RAM_CKPT_SLOTS];
    uint64_t ram_ckpt_tick;
    float *b_meg[3], *b_meu[3], *b_med[3];
    int8_t *b_mxq512[3]; float *b_mxs512[3];
    // 3-GPU async prefill pipeline (double-buffered b_res + d_pos_b + xfer streams/events)
    float *b_res_alt[3];
    int32_t *d_pos_b_alt[3];
    int32_t *h_pos_b_pinned;
    cudaStream_t st_xfer[2];
    cudaEvent_t ev_done[3][2];
    cudaEvent_t ev_xfer[2][2];
};

extern "C" GliccEngine* glicc_engine_create(const TrueLayerPtrs* layers, int n_layers,
                                            const PlePtrs* ple,
                                            const void* token_embd_q8,
                                            const void* output_hc_norm_f32,
                                            const void* output_hc_down_bf16,
                                            const void* output_hc_up_bf16,
                                            const void* output_weight_q8,
                                            int max_ctx,
                                            int output_hc_is_q8,
                                            int token_embd_type,
                                            int output_weight_type) {
    GliccEngine* E = (GliccEngine*)calloc(1, sizeof(GliccEngine));
    E->n_layers = n_layers;
    memcpy(E->layers, layers, sizeof(TrueLayerPtrs) * n_layers);
    if (ple && ple->gguf_path) { E->ple = *ple; E->has_ple = 1; }
    E->token_embd_q8 = token_embd_q8;
    E->output_hc_norm_f32 = output_hc_norm_f32;
    E->output_hc_down_bf16 = output_hc_down_bf16;
    E->output_hc_up_bf16 = output_hc_up_bf16;
    E->output_weight_q8 = output_weight_q8;
    E->output_hc_is_q8 = output_hc_is_q8;
    E->token_embd_type = token_embd_type;
    E->output_weight_type = output_weight_type;
    if (max_ctx > 262144) max_ctx = 262144;
    E->max_ctx = max_ctx;
    E->cached_tokens = (int32_t*)malloc(sizeof(int32_t) * max_ctx);
    E->cached_len = 0;
    E->ram_ckpt_tick = 0;
    for (int s = 0; s < NUM_RAM_CKPT_SLOTS; s++) {
        RamCkptSlot* ck = &E->ram_ckpts[s];
        ck->tokens = (int32_t*)malloc(sizeof(int32_t) * max_ctx);
        ck->len = 0;
        ck->last_used_tick = 0;
        for (int l = 0; l < n_layers; l++) {
            if (!layers[l].is_full_attn) {
                ck->S[l]    = (float*)malloc((size_t)32 * 128 * 128 * 4);
                ck->conv[l] = (float*)malloc((size_t)3 * 8192 * 4);
            } else {
                ck->k[l] = (KvQ8Head*)malloc((size_t)max_ctx * 2 * sizeof(KvQ8Head));
                ck->v[l] = (KvQ8Head*)malloc((size_t)max_ctx * 2 * sizeof(KvQ8Head));
            }
        }
        ck->ple9 = (float*)malloc((size_t)9 * 8192 * 4);
    }

    for (int d = 0; d < 3; d++) {
        cudaSetDevice(d);
        glicc_cublas_init(d);
        cudaStreamCreate(&E->st[d]);
        cudaMalloc(&E->d_embd[d],  2048*4);
        cudaMalloc(&E->d_res[d],   8192*4);
        cudaMalloc(&E->d_xn[d],    8192*4);
        cudaMalloc(&E->d_lo[d],    260*4);
        cudaMalloc(&E->d_gate[d],  8192*4);
        cudaMalloc(&E->d_mixed[d], 2048*4);
        cudaMalloc(&E->d_qkv[d],   12288*4);
        cudaMalloc(&E->d_conv[d],  8192*4);
        cudaMalloc(&E->d_ba[d],    64*4);
        cudaMalloc(&E->d_beta[d],  32*4);
        cudaMalloc(&E->d_sgate[d], 32*4);
        cudaMalloc(&E->d_s_out[d], 4096*4);
        cudaMalloc(&E->d_ao[d],    2048*4);
        cudaMalloc(&E->d_q[d],     4096*4);
        cudaMalloc(&E->d_agate[d], 4096*4);
        cudaMalloc(&E->d_k[d],     512*4);
        cudaMalloc(&E->d_v[d],     512*4);
        cudaMalloc(&E->d_facc[d],  2048*4);
        cudaMalloc(&E->d_eg[d],    8*512*4);
        cudaMalloc(&E->d_eu[d],    8*512*4);
        cudaMalloc(&E->d_ed[d],    8*2048*4);
        cudaMalloc(&E->d_rlog[d],  256*4);
        cudaMalloc(&E->d_ti[d],    32);
        cudaMalloc(&E->d_tw[d],    32);
        cudaMalloc(&E->d_xq8k[d],  8192);   cudaMalloc(&E->d_xs8k[d],  256*4);
        cudaMalloc(&E->d_xq2k[d],  4096);   cudaMalloc(&E->d_xs2k[d],  128*4);
        cudaMalloc(&E->d_xq512[d], 8*512);  cudaMalloc(&E->d_xs512[d], 8*16*4);
        cudaMalloc(&E->d_pos[d],   4);
        cudaMalloc(&E->d_pos_b[d], 256*4);
        cudaMalloc(&E->b_res[d],   256*8192*4);
        cudaMalloc(&E->b_xn[d],    256*8192*4);
        cudaMalloc(&E->b_lo[d],    256*260*4);
        cudaMalloc(&E->b_gate[d],  256*8192*4);
        cudaMalloc(&E->b_mixed[d], 256*2048*4);
        cudaMalloc(&E->b_qkv[d],   256*12288*4);
        cudaMalloc(&E->b_lo_pack[d], 256*256*4);
        cudaMalloc(&E->b_ba[d],      256*64*4);
        cudaMalloc(&E->b_beta[d],    256*32*4);
        cudaMalloc(&E->b_sgate[d],   256*32*4);
        cudaMalloc(&E->b_conv[d],    256*8192*4);
        cudaFuncSetAttribute(q4_deltanet_batch_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
        cudaFuncSetAttribute(q4_deltanet_b2_fused_snap_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
        cudaFuncSetAttribute(q4_deltanet_b4_fused_snap_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
        cudaMalloc(&E->b_s_out[d], 256*4096*4);
        cudaMalloc(&E->b_ao[d],    256*2048*4);
        cudaMalloc(&E->b_k[d],     256*512*4);
        cudaMalloc(&E->b_v[d],     256*512*4);
        cudaMalloc(&E->b_q[d],     256*4096*4);
        cudaMalloc(&E->b_agate[d], 256*4096*4);
        cudaMalloc(&E->b_eg[d],    256*512*4);
        cudaMalloc(&E->b_eu[d],    256*512*4);
        cudaMalloc(&E->b_ed[d],    256*2048*4);
        cudaMalloc(&E->b_facc[d],  256*2048*4);
        cudaMalloc(&E->b_xq8k[d],  8*8192);   cudaMalloc(&E->b_xs8k[d],  8*256*4);
        cudaMalloc(&E->b_xq2k[d],  8*4096);   cudaMalloc(&E->b_xs2k[d],  8*128*4);
        cudaMalloc(&E->b_xq512[d], 8*512);    cudaMalloc(&E->b_xs512[d], 8*16*4);
        cudaMalloc(&E->b_ti[d], 256*8*4); cudaMalloc(&E->b_tw[d], 256*8*4);
        cudaMalloc(&E->b_ecnt[d], 256*4); cudaMalloc(&E->b_eoff[d], 257*4); cudaMalloc(&E->b_stk[d], 256*8*4);
        cudaMalloc(&E->b_meg[d], 256*8*512*4); cudaMalloc(&E->b_meu[d], 256*8*512*4); cudaMalloc(&E->b_med[d], 256*8*2048*4);
        if (d == 2) {
            cudaMalloc(&E->d_seen, 248320);
            cudaMemset(E->d_seen, 0, 248320);
            cudaMalloc(&E->d_recent_cnt, 248320);
            cudaMemset(E->d_recent_cnt, 0, 248320);
            cudaMalloc(&E->d_recent64, 128 * 4);
            cudaMemset(E->d_recent64, 0xff, 128 * 4);
            E->recent_pos = 0;
            E->h_dry_len = 0;
            cudaMalloc(&E->d_dry_toks, 64 * sizeof(int32_t));
            cudaMalloc(&E->d_dry_pens, 64 * sizeof(float));
            E->h_vis_embd = NULL;
            E->vis_start_pos = -1;
            E->vis_n_tokens = 0;
            E->s_temp = 0.0f; E->s_top_p = 0.8f; E->s_top_k = 40; E->s_pres_pen = 0.0f; E->s_rng = 0x9e3779b97f4a7c15ULL;
        }
        cudaMalloc(&E->b_mxq512[d], 8*8*512); cudaMalloc(&E->b_mxs512[d], 8*8*16*4);
        cudaMalloc(&E->b_res_alt[d], 256*8192*4);
        cudaMalloc(&E->d_pos_b_alt[d], 256*4);
        if (d == 0) cudaMallocHost(&E->h_pos_b_pinned, 2 * 256 * 4);
        cudaEventCreateWithFlags(&E->ev_done[d][0], cudaEventDisableTiming);
        cudaEventCreateWithFlags(&E->ev_done[d][1], cudaEventDisableTiming);
        if (d < 2) {
            cudaStreamCreate(&E->st_xfer[d]);
            cudaEventCreateWithFlags(&E->ev_xfer[d][0], cudaEventDisableTiming);
            cudaEventCreateWithFlags(&E->ev_xfer[d][1], cudaEventDisableTiming);
        }
        cudaMalloc(&E->d_fd_out[d], (size_t)16 * FLASH_SPLIT_K * 256 * 4);
        cudaMalloc(&E->d_fd_ml[d],  (size_t)16 * FLASH_SPLIT_K * 2 * 4);
        if (d == 2) { cudaMalloc(&E->d_logits, 248320*4); cudaMalloc(&E->d_arg, 4); }
    }
    for (int l = 0; l < n_layers; l++) {
        cudaSetDevice(layers[l].dev);
        if (!layers[l].is_full_attn) {
            cudaMalloc(&E->d_ssm_S[l],     (size_t)32 * 128 * 128 * 4);
            cudaMalloc(&E->d_conv_hist[l], (size_t)3 * 8192 * 4);
        } else {
            cudaMalloc(&E->d_k_pages[l], (size_t)KV_MAX_PAGES * sizeof(KvQ8Head*));
            cudaMalloc(&E->d_v_pages[l], (size_t)KV_MAX_PAGES * sizeof(KvQ8Head*));
            cudaMemset(E->d_k_pages[l], 0, (size_t)KV_MAX_PAGES * sizeof(KvQ8Head*));
            cudaMemset(E->d_v_pages[l], 0, (size_t)KV_MAX_PAGES * sizeof(KvQ8Head*));
        }
    }
    // Allocate initial 4 pages (1024 tokens = ~11 MiB total across all full-attn layers)
    E->kv_alloc_pages = 0;
    for (int p = 0; p < 4; p++) {
        for (int l = 0; l < n_layers; l++) {
            if (!layers[l].is_full_attn) continue;
            cudaSetDevice(layers[l].dev);
            size_t pb = (size_t)KV_PAGE_SIZE * 2 * sizeof(KvQ8Head);
            cudaMalloc(&E->h_k_pages[l][p], pb);
            cudaMalloc(&E->h_v_pages[l][p], pb);
            cudaMemcpy(&E->d_k_pages[l][p], &E->h_k_pages[l][p], sizeof(KvQ8Head*), cudaMemcpyHostToDevice);
            cudaMemcpy(&E->d_v_pages[l][p], &E->h_v_pages[l][p], sizeof(KvQ8Head*), cudaMemcpyHostToDevice);
        }
        E->kv_alloc_pages = p + 1;
    }
    E->ple_fd = E->has_ple ? open(E->ple.gguf_path, O_RDONLY) : -1;
    if (E->ple_fd >= 0) {
        struct stat st_buf; fstat(E->ple_fd, &st_buf);
        E->ple_mmap_len = (size_t)st_buf.st_size;
        void* mp = mmap(nullptr, E->ple_mmap_len, PROT_READ, MAP_PRIVATE, E->ple_fd, 0);
        if (mp != MAP_FAILED) {
            E->ple_mmap = (const uint8_t*)mp + E->ple.ple_table_file_offset;
            size_t ple_bytes = E->ple_mmap_len - E->ple.ple_table_file_offset;
            madvise((void*)E->ple_mmap, ple_bytes, MADV_WILLNEED);
            volatile uint8_t sink = 0;
            for (size_t off = 0; off < ple_bytes; off += 4096) sink ^= E->ple_mmap[off];
            (void)sink;
        }
        cudaSetDevice(0);
        cudaMallocHost(&E->h_ple_emb, 512 * 2048 * 4);
        cudaMalloc(&E->d_ple_emb,   2048 * 4);
        cudaMalloc(&E->d_ple_key,   8192 * 4);
        cudaMalloc(&E->d_ple_val,   2048 * 4);
        cudaMalloc(&E->d_ple_kn,    8192 * 4);
        cudaMalloc(&E->d_ple_qn,    8192 * 4);
        cudaMalloc(&E->d_ple_gated, 8192 * 4);
        cudaMalloc(&E->d_ple_hist9, (size_t)9 * 8192 * 4);
        cudaMalloc(&E->b_ple_emb, 256*2048*4);
        cudaMalloc(&E->b_ple_key, 256*8192*4);
        cudaMalloc(&E->b_ple_val, 256*2048*4);
    }
    return E;
}

static void glicc_engine_reset_state(GliccEngine* E) {
    for (int l = 0; l < E->n_layers; l++) {
        cudaSetDevice(E->layers[l].dev);
        if (!E->layers[l].is_full_attn) {
            cudaMemsetAsync(E->d_ssm_S[l],     0, (size_t)32 * 128 * 128 * 4, E->st[E->layers[l].dev]);
            cudaMemsetAsync(E->d_conv_hist[l], 0, (size_t)3 * 8192 * 4,       E->st[E->layers[l].dev]);
        }
    }
    if (E->ple_fd >= 0) {
        cudaSetDevice(0);
        cudaMemsetAsync(E->d_ple_hist9, 0, (size_t)9 * 8192 * 4, E->st[0]);
    }
    E->tok_hist[0] = E->tok_hist[1] = E->tok_hist[2] = 248044;
    E->cached_len = 0;
}

static cudaError_t glicc_kv_alloc_page(int dev, size_t pb, KvQ8Head** out_dev_ptr, int page, int layer) {
    cudaSetDevice(dev);
    size_t free_mem = 0, total_mem = 0;
    cudaMemGetInfo(&free_mem, &total_mem);
    if (free_mem > (64ULL << 20)) {
        cudaError_t e = cudaMalloc(out_dev_ptr, pb);
        if (e == cudaSuccess) return cudaSuccess;
        cudaGetLastError(); // clear sticky cudaErrorMemoryAllocation
    }
    void* host_ptr = nullptr;
    cudaError_t e = cudaHostAlloc(&host_ptr, pb, cudaHostAllocMapped | cudaHostAllocPortable);
    if (e != cudaSuccess) return e;
    void* dev_ptr = nullptr;
    e = cudaHostGetDevicePointer(&dev_ptr, host_ptr, 0);
    if (e != cudaSuccess) { cudaFreeHost(host_ptr); return e; }
    *out_dev_ptr = (KvQ8Head*)dev_ptr;
    static int spill_logged = 0;
    if (spill_logged < 8 || (page % 32 == 0 && (layer == 31 || layer == 40))) {
        fprintf(stderr, "[KV-SPILL] page=%d layer=%d dev=%d -> pinned host RAM\n", page, layer, dev);
        fflush(stderr);
        spill_logged++;
    }
    return cudaSuccess;
}

static int glicc_kv_ensure_pages(GliccEngine* E, int needed_pos) {
    if (needed_pos < 0) return 0;
    int need = (needed_pos / KV_PAGE_SIZE) + 1;
    if (need > KV_MAX_PAGES) need = KV_MAX_PAGES;
    if (need > E->kv_alloc_pages) {
        size_t pb = (size_t)KV_PAGE_SIZE * 2 * sizeof(KvQ8Head);
        for (int p = E->kv_alloc_pages; p < need; p++) {
            for (int l = 0; l < E->n_layers; l++) {
                if (!E->layers[l].is_full_attn) continue;
                cudaError_t ek = glicc_kv_alloc_page(E->layers[l].dev, pb, &E->h_k_pages[l][p], p, l);
                cudaError_t ev = glicc_kv_alloc_page(E->layers[l].dev, pb, &E->h_v_pages[l][p], p, l);
                if (ek != cudaSuccess || ev != cudaSuccess) {
                    fprintf(stderr, "[KV-OOM] page=%d layer=%d dev=%d ek=%s ev=%s\n",
                            p, l, E->layers[l].dev, cudaGetErrorString(ek), cudaGetErrorString(ev));
                    fflush(stderr);
                    return -1;
                }
                cudaSetDevice(E->layers[l].dev);
                cudaMemcpy(&E->d_k_pages[l][p], &E->h_k_pages[l][p], sizeof(KvQ8Head*), cudaMemcpyHostToDevice);
                cudaMemcpy(&E->d_v_pages[l][p], &E->h_v_pages[l][p], sizeof(KvQ8Head*), cudaMemcpyHostToDevice);
            }
            E->kv_alloc_pages = p + 1;
        }
    }
    if (E->has_mtp && need > E->mtp_kv_alloc_pages) {
        size_t pb = (size_t)KV_PAGE_SIZE * 2 * sizeof(KvQ8Head);
        for (int p = E->mtp_kv_alloc_pages; p < need; p++) {
            cudaError_t ek = glicc_kv_alloc_page(2, pb, &E->h_mtp_k_pages[p], p, 40);
            cudaError_t ev = glicc_kv_alloc_page(2, pb, &E->h_mtp_v_pages[p], p, 40);
            if (ek != cudaSuccess || ev != cudaSuccess) {
                fprintf(stderr, "[KV-OOM-MTP] page=%d ek=%s ev=%s\n",
                        p, cudaGetErrorString(ek), cudaGetErrorString(ev));
                fflush(stderr);
                return -1;
            }
            cudaSetDevice(2);
            cudaMemcpy(&E->d_mtp_k_pages[p], &E->h_mtp_k_pages[p], sizeof(KvQ8Head*), cudaMemcpyHostToDevice);
            cudaMemcpy(&E->d_mtp_v_pages[p], &E->h_mtp_v_pages[p], sizeof(KvQ8Head*), cudaMemcpyHostToDevice);
            E->mtp_kv_alloc_pages = p + 1;
        }
    }
    return 0;
}

static void glicc_engine_capture_graphs(GliccEngine* E) {
    if (E->g_exec[0] != nullptr) return;
    int cur_dev = 0;
    cudaSetDevice(0);
    cudaStreamBeginCapture(E->st[0], cudaStreamCaptureModeGlobal);
    for (int l = 0; l < E->n_layers; l++) {
        const TrueLayerPtrs& L = E->layers[l];
        if (L.dev != cur_dev) {
            cudaSetDevice(cur_dev);
            cudaGraph_t gr; cudaStreamEndCapture(E->st[cur_dev], &gr);
            cudaGraphInstantiate(&E->g_exec[cur_dev], gr, nullptr, nullptr, 0);
            cudaGraphDestroy(gr);
            cur_dev = L.dev;
            cudaSetDevice(cur_dev);
            cudaStreamBeginCapture(E->st[cur_dev], cudaStreamCaptureModeGlobal);
        }
        int d = cur_dev;
        if (l == 1 && E->ple_fd >= 0) {
            q8_1_quant_stream(E->d_ple_emb, E->d_xq2k[0], E->d_xs2k[0], 2048, E->st[0]);
            dense_gemv_dispatch(E->ple.ple_key_type,   E->ple.ple_key,   E->d_ple_emb, (const int32_t*)E->d_xq2k[0], E->d_xs2k[0], E->d_ple_key, 8192, 2048, E->st[0]);
            dense_gemv_dispatch(E->ple.ple_value_type, E->ple.ple_value, E->d_ple_emb, (const int32_t*)E->d_xq2k[0], E->d_xs2k[0], E->d_ple_val, 2048, 2048, E->st[0]);
            q4_hc_rmsnorm_kernel<<<4, 256, 0, E->st[0]>>>(E->d_ple_key, (const float*)E->ple.ple_norm_key,   E->d_ple_kn, 1e-6f);
            q4_hc_rmsnorm_kernel<<<4, 256, 0, E->st[0]>>>(E->d_res[0],  (const float*)E->ple.ple_norm_query, E->d_ple_qn, 1e-6f);
            q4_ple_gate_value_kernel<<<4, 256, 0, E->st[0]>>>(E->d_ple_kn, E->d_ple_qn, E->d_ple_val, E->d_ple_gated);
            q4_hc_rmsnorm_kernel<<<4, 256, 0, E->st[0]>>>(E->d_ple_gated, (const float*)E->ple.ple_norm_conv, E->d_xn[0], 1e-6f);
            q4_ple_conv_add_kernel<<<32, 256, 0, E->st[0]>>>(E->d_xn[0], E->d_ple_gated, E->d_ple_hist9, E->ple.ple_conv1d, E->ple.ple_conv1d_is_bf16, E->d_res[0]);
        }
        q4_hc_rmsnorm_kernel<<<4, 256, 0, E->st[d]>>>(E->d_res[d], (const float*)L.hc_attn_norm, E->d_xn[d], 1e-6f);
        q8_1_quant_stream(E->d_xn[d], E->d_xq8k[d], E->d_xs8k[d], 8192, E->st[d]);
        q8_0_gemv_stream(L.hc_attn_down_inject, (const int32_t*)E->d_xq8k[d], E->d_xs8k[d], E->d_lo[d], 260, 8192, E->st[d]);
        q4_hc_scale_silu_kernel<<<2, 256, 0, E->st[d]>>>(E->d_lo[d], 256, 260);
        q8_1_quant_stream(E->d_lo[d], E->d_xq512[d], E->d_xs512[d], 256, E->st[d]);
        q8_0_gemv_stream(L.hc_attn_up, (const int32_t*)E->d_xq512[d], E->d_xs512[d], E->d_gate[d], 8192, 256, E->st[d]);
        q4_hc_gate_mean_kernel<<<8, 256, 0, E->st[d]>>>(E->d_xn[d], E->d_gate[d], E->d_mixed[d]);

        q8_1_quant_stream(E->d_mixed[d], E->d_xq2k[d], E->d_xs2k[d], 2048, E->st[d]);
        if (!L.is_full_attn) {
            dense_gemv_dispatch(L.attn_qkv_gate_type, L.attn_qkv_gate, E->d_mixed[d], (const int32_t*)E->d_xq2k[d], E->d_xs2k[d], E->d_qkv[d], 12288, 2048, E->st[d]);
            if (L.ssm_beta_alpha_is_q8 == 30) q4_bf16_gemv_kernel<<<64, 256, 0, E->st[d]>>>((const __nv_bfloat16*)L.ssm_beta_alpha, E->d_mixed[d], E->d_ba[d], 64, 2048);
            else if (L.ssm_beta_alpha_is_q8) q8_0_gemv_stream(L.ssm_beta_alpha, (const int32_t*)E->d_xq2k[d], E->d_xs2k[d], E->d_ba[d], 64, 2048, E->st[d]);
            else q4_f32_gemv_kernel<<<64, 256, 0, E->st[d]>>>((const float*)L.ssm_beta_alpha, E->d_mixed[d], E->d_ba[d], 64, 2048);
            q4_ssm_beta_gate_kernel<<<1, 32, 0, E->st[d]>>>(E->d_ba[d], (const float*)L.ssm_dt, (const float*)L.ssm_a, E->d_beta[d], E->d_sgate[d]);
            q4_ssm_conv1d_silu_kernel<<<32, 256, 0, E->st[d]>>>(E->d_qkv[d], E->d_conv_hist[l], (const float*)L.ssm_conv1d, E->d_conv[d]);
            q4_l2_norm_heads_kernel<<<16, 128, 0, E->st[d]>>>(E->d_conv[d], 16, 128, 1e-6f);
            q4_l2_norm_heads_kernel<<<16, 128, 0, E->st[d]>>>(E->d_conv[d] + 2048, 16, 128, 1e-6f);
            q4_deltanet_step_kernel<<<32, 128, 0, E->st[d]>>>(E->d_ssm_S[l], E->d_conv[d], E->d_conv[d] + 2048, E->d_conv[d] + 4096,
                                                              E->d_sgate[d], E->d_beta[d], E->d_s_out[d]);
            q4_ssm_norm_gated_kernel<<<32, 128, 0, E->st[d]>>>(E->d_s_out[d], (const float*)L.ssm_norm, E->d_qkv[d] + 8192, 1e-6f);
            q8_1_quant_stream(E->d_s_out[d], E->d_xq2k[d], E->d_xs2k[d], 4096, E->st[d]);
            dense_gemv_dispatch(L.ssm_out_type, L.ssm_out, E->d_s_out[d], (const int32_t*)E->d_xq2k[d], E->d_xs2k[d], E->d_ao[d], 2048, 4096, E->st[d]);
        } else {
            dense_gemv_dispatch(L.attn_q_type, L.attn_q, E->d_mixed[d], (const int32_t*)E->d_xq2k[d], E->d_xs2k[d], E->d_qkv[d], 8192, 2048, E->st[d]);
            dense_gemv_dispatch(L.attn_k_type, L.attn_k, E->d_mixed[d], (const int32_t*)E->d_xq2k[d], E->d_xs2k[d], E->d_k[d], 512, 2048, E->st[d]);
            dense_gemv_dispatch(L.attn_v_type, L.attn_v, E->d_mixed[d], (const int32_t*)E->d_xq2k[d], E->d_xs2k[d], E->d_v[d], 512, 2048, E->st[d]);
            q4_split_q_gate_rmsnorm_rope_kernel<<<16, 256, 0, E->st[d]>>>(E->d_qkv[d], (const float*)L.attn_q_norm, E->d_q[d], E->d_agate[d], E->d_pos[d], 1e-6f);
            q4_k_rmsnorm_rope_cache_paged_kernel<<<2, 256, 0, E->st[d]>>>(E->d_k[d], E->d_v[d], (const float*)L.attn_k_norm, E->d_k_pages[l], E->d_v_pages[l], E->d_pos[d], 1e-6f);
            q4_gqa_flashdecode_splitk_paged_kernel<<<dim3(16, FLASH_SPLIT_K), 32, 0, E->st[d]>>>(E->d_q[d], E->d_k_pages[l], E->d_v_pages[l], E->d_fd_out[d], E->d_fd_ml[d], E->d_pos[d]);
            q4_gqa_flashdecode_reduce_kernel<<<16, 256, 0, E->st[d]>>>(E->d_fd_out[d], E->d_fd_ml[d], E->d_agate[d], E->d_s_out[d]);
            q8_1_quant_stream(E->d_s_out[d], E->d_xq2k[d], E->d_xs2k[d], 4096, E->st[d]);
            dense_gemv_dispatch(L.attn_output_type, L.attn_output, E->d_s_out[d], (const int32_t*)E->d_xq2k[d], E->d_xs2k[d], E->d_ao[d], 2048, 4096, E->st[d]);
        }
        q4_hc_combine_kernel<<<8, 256, 0, E->st[d]>>>(E->d_res[d], E->d_ao[d], E->d_lo[d] + 256);

        q4_hc_rmsnorm_kernel<<<4, 256, 0, E->st[d]>>>(E->d_res[d], (const float*)L.hc_ffn_norm, E->d_xn[d], 1e-6f);
        q8_1_quant_stream(E->d_xn[d], E->d_xq8k[d], E->d_xs8k[d], 8192, E->st[d]);
        q8_0_gemv_stream(L.hc_ffn_down_inject, (const int32_t*)E->d_xq8k[d], E->d_xs8k[d], E->d_lo[d], 260, 8192, E->st[d]);
        q4_hc_scale_silu_kernel<<<2, 256, 0, E->st[d]>>>(E->d_lo[d], 256, 260);
        q8_1_quant_stream(E->d_lo[d], E->d_xq512[d], E->d_xs512[d], 256, E->st[d]);
        q8_0_gemv_stream(L.hc_ffn_up, (const int32_t*)E->d_xq512[d], E->d_xs512[d], E->d_gate[d], 8192, 256, E->st[d]);
        q4_hc_gate_mean_kernel<<<8, 256, 0, E->st[d]>>>(E->d_xn[d], E->d_gate[d], E->d_mixed[d]);

        q4_f32_gemv_kernel<<<256, 256, 0, E->st[d]>>>((const float*)L.ffn_gate_inp, E->d_mixed[d], E->d_rlog[d], 256, 2048);
        q4_top8_kernel<<<1, 256, 0, E->st[d]>>>(E->d_rlog[d], E->d_ti[d], E->d_tw[d]);
        q8_1_quant_stream(E->d_mixed[d], E->d_xq2k[d], E->d_xs2k[d], 2048, E->st[d]);
        moe_gemv_top8_dispatch(L.ffn_gate_exps_type, L.ffn_gate_exps, E->d_ti[d], (const int32_t*)E->d_xq2k[d], E->d_xs2k[d], E->d_eg[d], 512, 2048, 0, E->st[d]);
        moe_gemv_top8_dispatch(L.ffn_up_exps_type,   L.ffn_up_exps,   E->d_ti[d], (const int32_t*)E->d_xq2k[d], E->d_xs2k[d], E->d_eu[d], 512, 2048, 0, E->st[d]);
        q4_swiglu_kernel<<<16, 256, 0, E->st[d]>>>(E->d_eg[d], E->d_eu[d], E->d_eg[d], 4096);
        q8_1_quant_stream(E->d_eg[d], E->d_xq512[d], E->d_xs512[d], 4096, E->st[d]);
        moe_gemv_top8_dispatch(L.ffn_down_exps_type, L.ffn_down_exps, E->d_ti[d], (const int32_t*)E->d_xq512[d], E->d_xs512[d], E->d_ed[d], 2048, 512, 1, E->st[d]);
        q4_top8_reduce_kernel<<<8, 256, 0, E->st[d]>>>(E->d_facc[d], E->d_ed[d], E->d_tw[d]);
        dense_gemv_dispatch(L.ffn_gate_shexp_type, L.ffn_gate_shexp, E->d_mixed[d], (const int32_t*)E->d_xq2k[d], E->d_xs2k[d], E->d_eg[d], 512, 2048, E->st[d]);
        dense_gemv_dispatch(L.ffn_up_shexp_type,   L.ffn_up_shexp,   E->d_mixed[d], (const int32_t*)E->d_xq2k[d], E->d_xs2k[d], E->d_eu[d], 512, 2048, E->st[d]);
        q4_swiglu_kernel<<<2, 256, 0, E->st[d]>>>(E->d_eg[d], E->d_eu[d], E->d_eg[d], 512);
        q8_1_quant_stream(E->d_eg[d], E->d_xq512[d], E->d_xs512[d], 512, E->st[d]);
        dense_gemv_dispatch(L.ffn_down_shexp_type, L.ffn_down_shexp, E->d_eg[d], (const int32_t*)E->d_xq512[d], E->d_xs512[d], E->d_ed[d], 2048, 512, E->st[d]);
        q4_shexp_gated_add_kernel<<<1, 256, 0, E->st[d]>>>(E->d_facc[d], E->d_ed[d], (const float*)L.ffn_gate_inp_shexp, E->d_mixed[d]);
        q4_hc_combine_kernel<<<8, 256, 0, E->st[d]>>>(E->d_res[d], E->d_facc[d], E->d_lo[d] + 256);
    }
    cudaSetDevice(2);
    q4_hc_rmsnorm_kernel<<<4, 256, 0, E->st[2]>>>(E->d_res[2], (const float*)E->output_hc_norm_f32, E->d_xn[2], 1e-6f);
    if (E->output_hc_is_q8) {
        q8_1_quant_stream(E->d_xn[2], E->d_xq8k[2], E->d_xs8k[2], 8192, E->st[2]);
        q8_0_gemv_stream(E->output_hc_down_bf16, (const int32_t*)E->d_xq8k[2], E->d_xs8k[2], E->d_lo[2], 256, 8192, E->st[2]);
        q4_hc_scale_silu_kernel<<<1, 256, 0, E->st[2]>>>(E->d_lo[2], 256, 256);
        q8_1_quant_stream(E->d_lo[2], E->d_xq512[2], E->d_xs512[2], 256, E->st[2]);
        q8_0_gemv_stream(E->output_hc_up_bf16, (const int32_t*)E->d_xq512[2], E->d_xs512[2], E->d_gate[2], 8192, 256, E->st[2]);
    } else {
        q4_bf16_gemv_kernel<<<256, 256, 0, E->st[2]>>>((const __nv_bfloat16*)E->output_hc_down_bf16, E->d_xn[2], E->d_lo[2], 256, 8192);
        q4_hc_scale_silu_kernel<<<1, 256, 0, E->st[2]>>>(E->d_lo[2], 256, 256);
        q4_bf16_gemv_kernel<<<8192, 256, 0, E->st[2]>>>((const __nv_bfloat16*)E->output_hc_up_bf16, E->d_lo[2], E->d_gate[2], 8192, 256);
    }
    q4_hc_gate_mean_kernel<<<8, 256, 0, E->st[2]>>>(E->d_xn[2], E->d_gate[2], E->d_mixed[2]);
    q8_1_quant_stream(E->d_mixed[2], E->d_xq2k[2], E->d_xs2k[2], 2048, E->st[2]);
    dense_gemv_dispatch(E->output_weight_type, E->output_weight_q8, E->d_mixed[2], (const int32_t*)E->d_xq2k[2], E->d_xs2k[2], E->d_logits, 248320, 2048, E->st[2]);
    argmax_248k_stream(E->d_logits, 248320, E->d_arg, E->st[2]);
    cudaGraph_t gr; cudaStreamEndCapture(E->st[2], &gr);
    cudaGraphInstantiate(&E->g_exec[2], gr, nullptr, nullptr, 0);
    cudaGraphDestroy(gr);

    // Capture GPU 2 prefill-only graph (blk.27..39, NO 540 MB 248K LM head!)
    cudaSetDevice(2);
    cudaStreamBeginCapture(E->st[2], cudaStreamCaptureModeGlobal);
    for (int l = 0; l < E->n_layers; l++) {
        const TrueLayerPtrs& L = E->layers[l];
        if (L.dev != 2) continue;
        int d = 2;
        q4_hc_rmsnorm_kernel<<<4, 256, 0, E->st[d]>>>(E->d_res[d], (const float*)L.hc_attn_norm, E->d_xn[d], 1e-6f);
        q8_1_quant_stream(E->d_xn[d], E->d_xq8k[d], E->d_xs8k[d], 8192, E->st[d]);
        q8_0_gemv_stream(L.hc_attn_down_inject, (const int32_t*)E->d_xq8k[d], E->d_xs8k[d], E->d_lo[d], 260, 8192, E->st[d]);
        q4_hc_scale_silu_kernel<<<2, 256, 0, E->st[d]>>>(E->d_lo[d], 256, 260);
        q8_1_quant_stream(E->d_lo[d], E->d_xq512[d], E->d_xs512[d], 256, E->st[d]);
        q8_0_gemv_stream(L.hc_attn_up, (const int32_t*)E->d_xq512[d], E->d_xs512[d], E->d_gate[d], 8192, 256, E->st[d]);
        q4_hc_gate_mean_kernel<<<8, 256, 0, E->st[d]>>>(E->d_xn[d], E->d_gate[d], E->d_mixed[d]);
        q8_1_quant_stream(E->d_mixed[d], E->d_xq2k[d], E->d_xs2k[d], 2048, E->st[d]);
        if (!L.is_full_attn) {
            dense_gemv_dispatch(L.attn_qkv_gate_type, L.attn_qkv_gate, E->d_mixed[d], (const int32_t*)E->d_xq2k[d], E->d_xs2k[d], E->d_qkv[d], 12288, 2048, E->st[d]);
            if (L.ssm_beta_alpha_is_q8 == 30) q4_bf16_gemv_kernel<<<64, 256, 0, E->st[d]>>>((const __nv_bfloat16*)L.ssm_beta_alpha, E->d_mixed[d], E->d_ba[d], 64, 2048);
            else if (L.ssm_beta_alpha_is_q8) q8_0_gemv_stream(L.ssm_beta_alpha, (const int32_t*)E->d_xq2k[d], E->d_xs2k[d], E->d_ba[d], 64, 2048, E->st[d]);
            else q4_f32_gemv_kernel<<<64, 256, 0, E->st[d]>>>((const float*)L.ssm_beta_alpha, E->d_mixed[d], E->d_ba[d], 64, 2048);
            q4_ssm_beta_gate_kernel<<<1, 32, 0, E->st[d]>>>(E->d_ba[d], (const float*)L.ssm_dt, (const float*)L.ssm_a, E->d_beta[d], E->d_sgate[d]);
            q4_ssm_conv1d_silu_kernel<<<32, 256, 0, E->st[d]>>>(E->d_qkv[d], E->d_conv_hist[l], (const float*)L.ssm_conv1d, E->d_conv[d]);
            q4_l2_norm_heads_kernel<<<16, 128, 0, E->st[d]>>>(E->d_conv[d], 16, 128, 1e-6f);
            q4_l2_norm_heads_kernel<<<16, 128, 0, E->st[d]>>>(E->d_conv[d] + 2048, 16, 128, 1e-6f);
            q4_deltanet_step_kernel<<<32, 128, 0, E->st[d]>>>(E->d_ssm_S[l], E->d_conv[d], E->d_conv[d] + 2048, E->d_conv[d] + 4096,
                                                              E->d_sgate[d], E->d_beta[d], E->d_s_out[d]);
            q4_ssm_norm_gated_kernel<<<32, 128, 0, E->st[d]>>>(E->d_s_out[d], (const float*)L.ssm_norm, E->d_qkv[d] + 8192, 1e-6f);
            q8_1_quant_stream(E->d_s_out[d], E->d_xq2k[d], E->d_xs2k[d], 4096, E->st[d]);
            dense_gemv_dispatch(L.ssm_out_type, L.ssm_out, E->d_s_out[d], (const int32_t*)E->d_xq2k[d], E->d_xs2k[d], E->d_ao[d], 2048, 4096, E->st[d]);
        } else {
            dense_gemv_dispatch(L.attn_q_type, L.attn_q, E->d_mixed[d], (const int32_t*)E->d_xq2k[d], E->d_xs2k[d], E->d_qkv[d], 8192, 2048, E->st[d]);
            dense_gemv_dispatch(L.attn_k_type, L.attn_k, E->d_mixed[d], (const int32_t*)E->d_xq2k[d], E->d_xs2k[d], E->d_k[d], 512, 2048, E->st[d]);
            dense_gemv_dispatch(L.attn_v_type, L.attn_v, E->d_mixed[d], (const int32_t*)E->d_xq2k[d], E->d_xs2k[d], E->d_v[d], 512, 2048, E->st[d]);
            q4_split_q_gate_rmsnorm_rope_kernel<<<16, 256, 0, E->st[d]>>>(E->d_qkv[d], (const float*)L.attn_q_norm, E->d_q[d], E->d_agate[d], E->d_pos[d], 1e-6f);
            q4_k_rmsnorm_rope_cache_paged_kernel<<<2, 256, 0, E->st[d]>>>(E->d_k[d], E->d_v[d], (const float*)L.attn_k_norm, E->d_k_pages[l], E->d_v_pages[l], E->d_pos[d], 1e-6f);
            q4_gqa_flashdecode_splitk_paged_kernel<<<dim3(16, FLASH_SPLIT_K), 32, 0, E->st[d]>>>(E->d_q[d], E->d_k_pages[l], E->d_v_pages[l], E->d_fd_out[d], E->d_fd_ml[d], E->d_pos[d]);
            q4_gqa_flashdecode_reduce_kernel<<<16, 256, 0, E->st[d]>>>(E->d_fd_out[d], E->d_fd_ml[d], E->d_agate[d], E->d_s_out[d]);
            q8_1_quant_stream(E->d_s_out[d], E->d_xq2k[d], E->d_xs2k[d], 4096, E->st[d]);
            dense_gemv_dispatch(L.attn_output_type, L.attn_output, E->d_s_out[d], (const int32_t*)E->d_xq2k[d], E->d_xs2k[d], E->d_ao[d], 2048, 4096, E->st[d]);
        }
        q4_hc_combine_kernel<<<8, 256, 0, E->st[d]>>>(E->d_res[d], E->d_ao[d], E->d_lo[d] + 256);
        q4_hc_rmsnorm_kernel<<<4, 256, 0, E->st[d]>>>(E->d_res[d], (const float*)L.hc_ffn_norm, E->d_xn[d], 1e-6f);
        q8_1_quant_stream(E->d_xn[d], E->d_xq8k[d], E->d_xs8k[d], 8192, E->st[d]);
        q8_0_gemv_stream(L.hc_ffn_down_inject, (const int32_t*)E->d_xq8k[d], E->d_xs8k[d], E->d_lo[d], 260, 8192, E->st[d]);
        q4_hc_scale_silu_kernel<<<2, 256, 0, E->st[d]>>>(E->d_lo[d], 256, 260);
        q8_1_quant_stream(E->d_lo[d], E->d_xq512[d], E->d_xs512[d], 256, E->st[d]);
        q8_0_gemv_stream(L.hc_ffn_up, (const int32_t*)E->d_xq512[d], E->d_xs512[d], E->d_gate[d], 8192, 256, E->st[d]);
        q4_hc_gate_mean_kernel<<<8, 256, 0, E->st[d]>>>(E->d_xn[d], E->d_gate[d], E->d_mixed[d]);
        q4_f32_gemv_kernel<<<256, 256, 0, E->st[d]>>>((const float*)L.ffn_gate_inp, E->d_mixed[d], E->d_rlog[d], 256, 2048);
        q4_top8_kernel<<<1, 256, 0, E->st[d]>>>(E->d_rlog[d], E->d_ti[d], E->d_tw[d]);
        q8_1_quant_stream(E->d_mixed[d], E->d_xq2k[d], E->d_xs2k[d], 2048, E->st[d]);
        moe_gemv_top8_dispatch(L.ffn_gate_exps_type, L.ffn_gate_exps, E->d_ti[d], (const int32_t*)E->d_xq2k[d], E->d_xs2k[d], E->d_eg[d], 512, 2048, 0, E->st[d]);
        moe_gemv_top8_dispatch(L.ffn_up_exps_type,   L.ffn_up_exps,   E->d_ti[d], (const int32_t*)E->d_xq2k[d], E->d_xs2k[d], E->d_eu[d], 512, 2048, 0, E->st[d]);
        q4_swiglu_kernel<<<16, 256, 0, E->st[d]>>>(E->d_eg[d], E->d_eu[d], E->d_eg[d], 4096);
        q8_1_quant_stream(E->d_eg[d], E->d_xq512[d], E->d_xs512[d], 4096, E->st[d]);
        moe_gemv_top8_dispatch(L.ffn_down_exps_type, L.ffn_down_exps, E->d_ti[d], (const int32_t*)E->d_xq512[d], E->d_xs512[d], E->d_ed[d], 2048, 512, 1, E->st[d]);
        q4_top8_reduce_kernel<<<8, 256, 0, E->st[d]>>>(E->d_facc[d], E->d_ed[d], E->d_tw[d]);
        dense_gemv_dispatch(L.ffn_gate_shexp_type, L.ffn_gate_shexp, E->d_mixed[d], (const int32_t*)E->d_xq2k[d], E->d_xs2k[d], E->d_eg[d], 512, 2048, E->st[d]);
        dense_gemv_dispatch(L.ffn_up_shexp_type,   L.ffn_up_shexp,   E->d_mixed[d], (const int32_t*)E->d_xq2k[d], E->d_xs2k[d], E->d_eu[d], 512, 2048, E->st[d]);
        q4_swiglu_kernel<<<2, 256, 0, E->st[d]>>>(E->d_eg[d], E->d_eu[d], E->d_eg[d], 512);
        q8_1_quant_stream(E->d_eg[d], E->d_xq512[d], E->d_xs512[d], 512, E->st[d]);
        dense_gemv_dispatch(L.ffn_down_shexp_type, L.ffn_down_shexp, E->d_eg[d], (const int32_t*)E->d_xq512[d], E->d_xs512[d], E->d_ed[d], 2048, 512, E->st[d]);
        q4_shexp_gated_add_kernel<<<1, 256, 0, E->st[d]>>>(E->d_facc[d], E->d_ed[d], (const float*)L.ffn_gate_inp_shexp, E->d_mixed[d]);
        q4_hc_combine_kernel<<<8, 256, 0, E->st[d]>>>(E->d_res[d], E->d_facc[d], E->d_lo[d] + 256);
    }
    cudaGraph_t gr_pf; cudaStreamEndCapture(E->st[2], &gr_pf);
    cudaGraphInstantiate(&E->g_exec_prefill2, gr_pf, nullptr, nullptr, 0);
    cudaGraphDestroy(gr_pf);
}


static void glicc_engine_prefill_chunk(GliccEngine* E, const int32_t* tokens, int start_pos, int B) {
    static int prof_b2 = -1;
    if (prof_b2 < 0) { const char* ev = getenv("GLICC_PROF_B2"); prof_b2 = ev ? atoi(ev) : 0; }
    struct timespec pt0, pt1, pt2, pt3, pt4, pt5, pt6;
    if (B == 2 && prof_b2 > 0) clock_gettime(CLOCK_MONOTONIC, &pt0);
    glicc_kv_ensure_pages(E, start_pos + B);
    // 1. Token embeddings + PLE embeddings for B tokens on GPU 0
    cudaSetDevice(0);
    for (int t = 0; t < B; t++) {
        int32_t tok = tokens[start_pos + t];
        E->cached_tokens[start_pos + t] = tok;
        E->tok_hist[2] = E->tok_hist[1]; E->tok_hist[1] = E->tok_hist[0]; E->tok_hist[0] = tok;
        if (B == 2 && t == 0) memcpy(E->tok_hist_snap, E->tok_hist, sizeof(E->tok_hist));
        if (B == 4 && t < 3) memcpy(E->tok_hist_snap4[t], E->tok_hist, sizeof(E->tok_hist));
        if (E->ple_fd >= 0) {
            if (E->ple_mmap) ple_lookup_mmap(E->ple_mmap, E->ple.ple_table_type, E->tok_hist[0], E->tok_hist[1], E->tok_hist[2], E->h_ple_emb + t * 2048);
            else ple_lookup_host(E->ple_fd, E->ple.ple_table_file_offset, E->ple.ple_table_type, E->tok_hist[0], E->tok_hist[1], E->tok_hist[2], E->h_ple_emb + t * 2048);
        }
        int pos_t = start_pos + t;
        if (E->vis_n_tokens > 0 && E->h_vis_embd && pos_t >= E->vis_start_pos && pos_t < E->vis_start_pos + E->vis_n_tokens) {
            cudaMemcpyAsync(E->d_embd[0], E->h_vis_embd + (size_t)(pos_t - E->vis_start_pos) * 2048, 2048 * sizeof(float), cudaMemcpyHostToDevice, E->st[0]);
        } else {
            token_embd_lookup_dispatch(E->token_embd_type, E->token_embd_q8, tok, E->d_embd[0], 2048, E->st[0]);
        }
        q4_hc_init_kernel<<<8, 256, 0, E->st[0]>>>(E->d_embd[0], E->b_res[0] + t * 8192);
    }
    if (E->ple_fd >= 0) {
        cudaMemcpyAsync(E->b_ple_emb, E->h_ple_emb, (size_t)B * 2048 * 4, cudaMemcpyHostToDevice, E->st[0]);
    }
    E->cached_len = start_pos + B;

    int32_t h_pos_b[256];
    for (int t = 0; t < B; t++) h_pos_b[t] = start_pos + t;
    for (int d = 0; d < 3; d++) {
        cudaSetDevice(d);
        cudaMemcpyAsync(E->d_pos_b[d], h_pos_b, (size_t)B * 4, cudaMemcpyHostToDevice, E->st[d]);
    }
    cudaGraphExec_t* g_target = (B == 2 && prof_b2 != 2) ? E->g_exec_b2 : (B == 4 ? E->g_exec_b4 : nullptr);
    if (g_target && g_target[0] != nullptr) {
        if (prof_b2 == 1) {
            auto ms_diff = [](struct timespec a, struct timespec b) { return (b.tv_sec - a.tv_sec)*1e3 + (b.tv_nsec - a.tv_nsec)*1e-6; };
            clock_gettime(CLOCK_MONOTONIC, &pt1);
            cudaSetDevice(0); cudaGraphLaunch(g_target[0], E->st[0]); cudaStreamSynchronize(E->st[0]);
            clock_gettime(CLOCK_MONOTONIC, &pt2);
            cudaMemcpyPeer(E->b_res[1], 1, E->b_res[0], 0, (size_t)B * 8192 * 4);
            clock_gettime(CLOCK_MONOTONIC, &pt3);
            cudaSetDevice(1); cudaGraphLaunch(g_target[1], E->st[1]); cudaStreamSynchronize(E->st[1]);
            clock_gettime(CLOCK_MONOTONIC, &pt4);
            cudaMemcpyPeer(E->b_res[2], 2, E->b_res[1], 1, (size_t)B * 8192 * 4);
            clock_gettime(CLOCK_MONOTONIC, &pt5);
            cudaSetDevice(2); cudaGraphLaunch(g_target[2], E->st[2]); cudaStreamSynchronize(E->st[2]);
            clock_gettime(CLOCK_MONOTONIC, &pt6);
            static double s_ple=0, s_g0=0, s_p01=0, s_g1=0, s_p12=0, s_g2=0; static int s_n=0;
            s_ple += ms_diff(pt0, pt1); s_g0 += ms_diff(pt1, pt2); s_p01 += ms_diff(pt2, pt3);
            s_g1  += ms_diff(pt3, pt4); s_p12 += ms_diff(pt4, pt5); s_g2 += ms_diff(pt5, pt6);
            if (++s_n == 15) {
                printf("  [B2-PROF avg/%d] ple+prep=%.2fms | gpu0=%.2fms | peer01=%.2fms | gpu1=%.2fms | peer12=%.2fms | gpu2=%.2fms | sum=%.2fms\n",
                       s_n, s_ple/s_n, s_g0/s_n, s_p01/s_n, s_g1/s_n, s_p12/s_n, s_g2/s_n,
                       (s_ple+s_g0+s_p01+s_g1+s_p12+s_g2)/s_n);
                fflush(stdout);
            }
            return;
        }
        cudaSetDevice(0); cudaGraphLaunch(g_target[0], E->st[0]); cudaStreamSynchronize(E->st[0]);
        cudaMemcpyPeer(E->b_res[1], 1, E->b_res[0], 0, (size_t)B * 8192 * 4);
        cudaSetDevice(1); cudaGraphLaunch(g_target[1], E->st[1]); cudaStreamSynchronize(E->st[1]);
        cudaMemcpyPeer(E->b_res[2], 2, E->b_res[1], 1, (size_t)B * 8192 * 4);
        cudaSetDevice(2); cudaGraphLaunch(g_target[2], E->st[2]); cudaStreamSynchronize(E->st[2]);
        return;
    }
    bool cap_b16 = (g_target != nullptr && g_target[0] == nullptr);
    int cur_dev = 0;
    if (cap_b16) { cudaSetDevice(0); cudaStreamBeginCapture(E->st[0], cudaStreamCaptureModeGlobal); }
    for (int l = 0; l < E->n_layers; l++) {
        const TrueLayerPtrs& L = E->layers[l];
        if (L.dev != cur_dev) {
            cudaSetDevice(cur_dev);
            if (cap_b16) {
                cudaGraph_t gr; cudaStreamEndCapture(E->st[cur_dev], &gr);
                cudaGraphInstantiate(&g_target[cur_dev], gr, nullptr, nullptr, 0);
                cudaGraphDestroy(gr);
                cudaGraphLaunch(g_target[cur_dev], E->st[cur_dev]);
            }
            cudaStreamSynchronize(E->st[cur_dev]);
            cudaMemcpyPeer(E->b_res[L.dev], L.dev, E->b_res[cur_dev], cur_dev, (size_t)B * 8192 * 4);
            cur_dev = L.dev;
            if (cap_b16) { cudaSetDevice(cur_dev); cudaStreamBeginCapture(E->st[cur_dev], cudaStreamCaptureModeGlobal); }
        }
        cudaSetDevice(cur_dev);
        int d = cur_dev;

        // Layer 1 PLE (batched Q8_0 key/val + sequential conv)
        if (l == 1 && E->ple_fd >= 0) {
            if (B < 8) q8_1_quant_stream(E->b_ple_emb, E->b_xq2k[0], E->b_xs2k[0], B * 2048, E->st[0]);
            dense_gemm_dispatch(0, E->ple.ple_key_type,   E->ple.ple_key,   E->b_ple_emb, (const int32_t*)E->b_xq2k[0], E->b_xs2k[0], E->b_ple_key, 8192, 2048, B, E->st[0]);
            dense_gemm_dispatch(0, E->ple.ple_value_type, E->ple.ple_value, E->b_ple_emb, (const int32_t*)E->b_xq2k[0], E->b_xs2k[0], E->b_ple_val, 2048, 2048, B, E->st[0]);
            for (int t = 0; t < B; t++) {
                q4_hc_rmsnorm_kernel<<<4, 256, 0, E->st[0]>>>(E->b_ple_key + t*8192, (const float*)E->ple.ple_norm_key,   E->d_ple_kn, 1e-6f);
                q4_hc_rmsnorm_kernel<<<4, 256, 0, E->st[0]>>>(E->b_res[0]  + t*8192, (const float*)E->ple.ple_norm_query, E->d_ple_qn, 1e-6f);
                q4_ple_gate_value_kernel<<<4, 256, 0, E->st[0]>>>(E->d_ple_kn, E->d_ple_qn, E->b_ple_val + t*2048, E->d_ple_gated);
                q4_hc_rmsnorm_kernel<<<4, 256, 0, E->st[0]>>>(E->d_ple_gated, (const float*)E->ple.ple_norm_conv, E->d_xn[0], 1e-6f);
                q4_ple_conv_add_kernel<<<32, 256, 0, E->st[0]>>>(E->d_xn[0], E->d_ple_gated, E->d_ple_hist9, E->ple.ple_conv1d, E->ple.ple_conv1d_is_bf16, E->b_res[0] + t*8192);
                if (B == 2 && t == 0 && E->has_mtp) cudaMemcpyAsync(E->d_ple_hist9_snap, E->d_ple_hist9, (size_t)9 * 8192 * 4, cudaMemcpyDeviceToDevice, E->st[0]);
                if (B == 4 && t < 3 && E->has_mtp) cudaMemcpyAsync(E->d_ple_hist9_snap4[t], E->d_ple_hist9, (size_t)9 * 8192 * 4, cudaMemcpyDeviceToDevice, E->st[0]);
            }
        }

        bool p2 = (B == 2 && prof_b2 == 2 && (l == 0 || l == 3));
        cudaEvent_t pe[8];
        if (p2) { for (int i = 0; i < 8; ++i) cudaEventCreate(&pe[i]); cudaEventRecord(pe[0], E->st[d]); }
        // A. HC Pre-Attn (fused RMSNorm+Q8_1 & fused Scale+SiLU+Q8_1!)
        if (B >= 8) {
            q4_hc_rmsnorm_batch_kernel<<<dim3(4, B), 256, 0, E->st[d]>>>(E->b_res[d], (const float*)L.hc_attn_norm, E->b_xn[d], 1e-6f, B);
            q8_0_gemm_cublas_stream(d, L.hc_attn_down_inject, E->b_xn[d], E->b_lo[d], 260, 8192, B, E->st[d]);
            q4_hc_scale_silu_pack_kernel<<<B, 256, 0, E->st[d]>>>(E->b_lo[d], E->b_eg[d], B);
            q8_0_gemm_cublas_stream(d, L.hc_attn_up, E->b_eg[d], E->b_gate[d], 8192, 256, B, E->st[d]);
        } else {
            q4_hc_rmsnorm_q8_batch_kernel<<<dim3(4, B), 256, 0, E->st[d]>>>(E->b_res[d], (const float*)L.hc_attn_norm, E->b_xn[d], E->b_xq8k[d], E->b_xs8k[d], 1e-6f, B);
            q8_0_gemm_batch_stream(L.hc_attn_down_inject, (const int32_t*)E->b_xq8k[d], E->b_xs8k[d], E->b_lo[d], 260, 8192, B, E->st[d]);
            q4_hc_scale_silu_q8_batch_kernel<<<B, 256, 0, E->st[d]>>>(E->b_lo[d], E->b_xq512[d], E->b_xs512[d], B);
            q8_0_gemm_batch_stream(L.hc_attn_up, (const int32_t*)E->b_xq512[d], E->b_xs512[d], E->b_gate[d], 8192, 256, B, E->st[d]);
        }
        q4_hc_gate_mean_batch_kernel<<<dim3(8, B), 256, 0, E->st[d]>>>(E->b_xn[d], E->b_gate[d], E->b_mixed[d], B);

        if (p2) cudaEventRecord(pe[1], E->st[d]);
        // B. DeltaNet OR Full GQA Attention (batched Q8_0 projections!)
        if (B < 8) q8_1_quant_stream(E->b_mixed[d], E->b_xq2k[d], E->b_xs2k[d], B * 2048, E->st[d]);
        if (!L.is_full_attn) {
            dense_gemm_dispatch(d, L.attn_qkv_gate_type, L.attn_qkv_gate, E->b_mixed[d], (const int32_t*)E->b_xq2k[d], E->b_xs2k[d], E->b_qkv[d], 12288, 2048, B, E->st[d]);
            if (B >= 8) {
                if (L.ssm_beta_alpha_is_q8 == 30) dense_gemm_cublas_stream(d, 30, L.ssm_beta_alpha, E->b_mixed[d], E->b_ba[d], 64, 2048, B, E->st[d]);
                else if (L.ssm_beta_alpha_is_q8) q8_0_gemm_cublas_stream(d, L.ssm_beta_alpha, E->b_mixed[d], E->b_ba[d], 64, 2048, B, E->st[d]);
                else q4_f32_gemm_ba_batch_kernel<<<dim3(64, B), 256, 0, E->st[d]>>>((const float*)L.ssm_beta_alpha, E->b_mixed[d], E->b_ba[d], B);
                q4_ssm_beta_gate_batch_kernel<<<B, 32, 0, E->st[d]>>>(E->b_ba[d], (const float*)L.ssm_dt, (const float*)L.ssm_a, E->b_beta[d], E->b_sgate[d], B);
                q4_ssm_conv1d_silu_batch_kernel<<<32, 256, 0, E->st[d]>>>(E->b_qkv[d], E->d_conv_hist[l], (const float*)L.ssm_conv1d, E->b_conv[d], B);
                q4_l2_norm_qk_batch_kernel<<<dim3(32, B), 128, 0, E->st[d]>>>(E->b_conv[d], B, 1e-6f);
                q4_deltanet_batch_kernel<<<32, 128, 65536, E->st[d]>>>(E->d_ssm_S[l], E->b_conv[d], E->b_sgate[d], E->b_beta[d], E->b_s_out[d], B);
                q4_ssm_norm_gated_batch_kernel<<<dim3(32, B), 128, 0, E->st[d]>>>(E->b_s_out[d], (const float*)L.ssm_norm, E->b_qkv[d], B, 1e-6f);
            } else if (B == 2) {
                if (L.ssm_beta_alpha_is_q8 == 30) {
                    q4_bf16_gemv_kernel<<<64, 256, 0, E->st[d]>>>((const __nv_bfloat16*)L.ssm_beta_alpha, E->b_mixed[d],        E->b_ba[d],      64, 2048);
                    q4_bf16_gemv_kernel<<<64, 256, 0, E->st[d]>>>((const __nv_bfloat16*)L.ssm_beta_alpha, E->b_mixed[d] + 2048, E->b_ba[d] + 64, 64, 2048);
                } else if (L.ssm_beta_alpha_is_q8) {
                    q8_0_gemm_batch_stream(L.ssm_beta_alpha, (const int32_t*)E->b_xq2k[d], E->b_xs2k[d], E->b_ba[d], 64, 2048, 2, E->st[d]);
                } else {
                    q4_f32_gemm_ba_batch_kernel<<<dim3(64, 2), 256, 0, E->st[d]>>>((const float*)L.ssm_beta_alpha, E->b_mixed[d], E->b_ba[d], 2);
                }
                q4_ssm_beta_gate_batch_kernel<<<2, 32, 0, E->st[d]>>>(E->b_ba[d], (const float*)L.ssm_dt, (const float*)L.ssm_a, E->b_beta[d], E->b_sgate[d], 2);
                q4_ssm_conv1d_silu_b2_snap_kernel<<<32, 256, 0, E->st[d]>>>(E->b_qkv[d], E->d_conv_hist[l], E->has_mtp ? E->d_conv_hist_snap[l] : nullptr, (const float*)L.ssm_conv1d, E->b_conv[d]);
                q4_l2_norm_qk_batch_kernel<<<dim3(32, 2), 128, 0, E->st[d]>>>(E->b_conv[d], 2, 1e-6f);
                q4_deltanet_b2_fused_snap_kernel<<<32, 128, 65536, E->st[d]>>>(
                    E->d_ssm_S[l], E->has_mtp ? E->d_ssm_S_snap[l] : nullptr,
                    E->b_conv[d], E->b_sgate[d], E->b_beta[d], (const float*)L.ssm_norm, E->b_qkv[d], E->b_s_out[d]);
            } else if (B == 4) {
                if (L.ssm_beta_alpha_is_q8 == 30) {
                    for (int t = 0; t < 4; ++t) q4_bf16_gemv_kernel<<<64, 256, 0, E->st[d]>>>((const __nv_bfloat16*)L.ssm_beta_alpha, E->b_mixed[d] + t*2048, E->b_ba[d] + t*64, 64, 2048);
                } else if (L.ssm_beta_alpha_is_q8) {
                    q8_0_gemm_batch_stream(L.ssm_beta_alpha, (const int32_t*)E->b_xq2k[d], E->b_xs2k[d], E->b_ba[d], 64, 2048, 4, E->st[d]);
                } else {
                    q4_f32_gemm_ba_batch_kernel<<<dim3(64, 4), 256, 0, E->st[d]>>>((const float*)L.ssm_beta_alpha, E->b_mixed[d], E->b_ba[d], 4);
                }
                q4_ssm_beta_gate_batch_kernel<<<4, 32, 0, E->st[d]>>>(E->b_ba[d], (const float*)L.ssm_dt, (const float*)L.ssm_a, E->b_beta[d], E->b_sgate[d], 4);
                q4_ssm_conv1d_silu_b4_snap_kernel<<<32, 256, 0, E->st[d]>>>(
                    E->b_qkv[d], E->d_conv_hist[l],
                    E->has_mtp ? E->d_conv_hist_snap4[l][0] : nullptr,
                    E->has_mtp ? E->d_conv_hist_snap4[l][1] : nullptr,
                    E->has_mtp ? E->d_conv_hist_snap4[l][2] : nullptr,
                    (const float*)L.ssm_conv1d, E->b_conv[d]);
                q4_l2_norm_qk_batch_kernel<<<dim3(32, 4), 128, 0, E->st[d]>>>(E->b_conv[d], 4, 1e-6f);
                q4_deltanet_b4_fused_snap_kernel<<<32, 128, 65536, E->st[d]>>>(
                    E->d_ssm_S[l],
                    E->has_mtp ? E->d_ssm_S_snap4[l][0] : nullptr,
                    E->has_mtp ? E->d_ssm_S_snap4[l][1] : nullptr,
                    E->has_mtp ? E->d_ssm_S_snap4[l][2] : nullptr,
                    E->b_conv[d], E->b_sgate[d], E->b_beta[d], (const float*)L.ssm_norm, E->b_qkv[d], E->b_s_out[d]);
            } else {
                for (int t = 0; t < B; t++) {
                    if (L.ssm_beta_alpha_is_q8 == 30) q4_bf16_gemv_kernel<<<64, 256, 0, E->st[d]>>>((const __nv_bfloat16*)L.ssm_beta_alpha, E->b_mixed[d] + t*2048, E->d_ba[d], 64, 2048);
                    else if (L.ssm_beta_alpha_is_q8) q8_0_gemv_stream(L.ssm_beta_alpha, (const int32_t*)(E->b_xq2k[d] + t*2048), E->b_xs2k[d] + t*64, E->d_ba[d], 64, 2048, E->st[d]);
                    else q4_f32_gemv_kernel<<<64, 256, 0, E->st[d]>>>((const float*)L.ssm_beta_alpha, E->b_mixed[d] + t*2048, E->d_ba[d], 64, 2048);
                    q4_ssm_beta_gate_kernel<<<1, 32, 0, E->st[d]>>>(E->d_ba[d], (const float*)L.ssm_dt, (const float*)L.ssm_a, E->d_beta[d], E->d_sgate[d]);
                    q4_ssm_conv1d_silu_kernel<<<32, 256, 0, E->st[d]>>>(E->b_qkv[d] + t*12288, E->d_conv_hist[l], (const float*)L.ssm_conv1d, E->d_conv[d]);
                    q4_l2_norm_heads_kernel<<<16, 128, 0, E->st[d]>>>(E->d_conv[d], 16, 128, 1e-6f);
                    q4_l2_norm_heads_kernel<<<16, 128, 0, E->st[d]>>>(E->d_conv[d] + 2048, 16, 128, 1e-6f);
                    q4_deltanet_step_kernel<<<32, 128, 0, E->st[d]>>>(E->d_ssm_S[l], E->d_conv[d], E->d_conv[d] + 2048, E->d_conv[d] + 4096,
                                                                      E->d_sgate[d], E->d_beta[d], E->b_s_out[d] + t*4096);
                    q4_ssm_norm_gated_kernel<<<32, 128, 0, E->st[d]>>>(E->b_s_out[d] + t*4096, (const float*)L.ssm_norm, E->b_qkv[d] + t*12288 + 8192, 1e-6f);
                }
            }
            if (B < 8) q8_1_quant_stream(E->b_s_out[d], E->b_xq2k[d], E->b_xs2k[d], B * 4096, E->st[d]);
            dense_gemm_dispatch(d, L.ssm_out_type, L.ssm_out, E->b_s_out[d], (const int32_t*)E->b_xq2k[d], E->b_xs2k[d], E->b_ao[d], 2048, 4096, B, E->st[d]);
        } else {
            dense_gemm_dispatch(d, L.attn_q_type, L.attn_q, E->b_mixed[d], (const int32_t*)E->b_xq2k[d], E->b_xs2k[d], E->b_qkv[d], 8192, 2048, B, E->st[d]);
            dense_gemm_dispatch(d, L.attn_k_type, L.attn_k, E->b_mixed[d], (const int32_t*)E->b_xq2k[d], E->b_xs2k[d], E->b_k[d], 512, 2048, B, E->st[d]);
            dense_gemm_dispatch(d, L.attn_v_type, L.attn_v, E->b_mixed[d], (const int32_t*)E->b_xq2k[d], E->b_xs2k[d], E->b_v[d], 512, 2048, B, E->st[d]);
            for (int t = 0; t < B; t++) {
                q4_split_q_gate_rmsnorm_rope_kernel<<<16, 256, 0, E->st[d]>>>(E->b_qkv[d] + t*8192, (const float*)L.attn_q_norm, E->b_q[d] + t*4096, E->b_agate[d] + t*4096, E->d_pos_b[d] + t, 1e-6f);
                q4_k_rmsnorm_rope_cache_paged_kernel<<<2, 256, 0, E->st[d]>>>(E->b_k[d] + t*512, E->b_v[d] + t*512, (const float*)L.attn_k_norm, E->d_k_pages[l], E->d_v_pages[l], E->d_pos_b[d] + t, 1e-6f);
            }
            if (B <= 4) {
                for (int t = 0; t < B; t++) {
                    q4_gqa_flashdecode_splitk_paged_kernel<<<dim3(16, FLASH_SPLIT_K), 32, 0, E->st[d]>>>(E->b_q[d] + t*4096, E->d_k_pages[l], E->d_v_pages[l], E->d_fd_out[d], E->d_fd_ml[d], E->d_pos_b[d] + t);
                    q4_gqa_flashdecode_reduce_kernel<<<16, 256, 0, E->st[d]>>>(E->d_fd_out[d], E->d_fd_ml[d], E->b_agate[d] + t*4096, E->b_s_out[d] + t*4096);
                }
            } else {
                q4_gqa_prefill_batch_paged_kernel<<<dim3(16, (B + 3) / 4), 128, 0, E->st[d]>>>(E->b_q[d], E->b_agate[d], E->d_k_pages[l], E->d_v_pages[l], E->b_s_out[d], E->d_pos_b[d], B);
            }
            if (B < 8) q8_1_quant_stream(E->b_s_out[d], E->b_xq2k[d], E->b_xs2k[d], B * 4096, E->st[d]);
            dense_gemm_dispatch(d, L.attn_output_type, L.attn_output, E->b_s_out[d], (const int32_t*)E->b_xq2k[d], E->b_xs2k[d], E->b_ao[d], 2048, 4096, B, E->st[d]);
        }
        q4_hc_combine_batch_kernel<<<dim3(8, B), 256, 0, E->st[d]>>>(E->b_res[d], E->b_ao[d], E->b_lo[d], B);

        if (p2) cudaEventRecord(pe[2], E->st[d]);
        // C. HC Pre-FFN (fused RMSNorm+Q8_1 & fused Scale+SiLU+Q8_1!)
        if (B >= 8) {
            q4_hc_rmsnorm_batch_kernel<<<dim3(4, B), 256, 0, E->st[d]>>>(E->b_res[d], (const float*)L.hc_ffn_norm, E->b_xn[d], 1e-6f, B);
            q8_0_gemm_cublas_stream(d, L.hc_ffn_down_inject, E->b_xn[d], E->b_lo[d], 260, 8192, B, E->st[d]);
            q4_hc_scale_silu_pack_kernel<<<B, 256, 0, E->st[d]>>>(E->b_lo[d], E->b_eg[d], B);
            q8_0_gemm_cublas_stream(d, L.hc_ffn_up, E->b_eg[d], E->b_gate[d], 8192, 256, B, E->st[d]);
        } else {
            q4_hc_rmsnorm_q8_batch_kernel<<<dim3(4, B), 256, 0, E->st[d]>>>(E->b_res[d], (const float*)L.hc_ffn_norm, E->b_xn[d], E->b_xq8k[d], E->b_xs8k[d], 1e-6f, B);
            q8_0_gemm_batch_stream(L.hc_ffn_down_inject, (const int32_t*)E->b_xq8k[d], E->b_xs8k[d], E->b_lo[d], 260, 8192, B, E->st[d]);
            q4_hc_scale_silu_q8_batch_kernel<<<B, 256, 0, E->st[d]>>>(E->b_lo[d], E->b_xq512[d], E->b_xs512[d], B);
            q8_0_gemm_batch_stream(L.hc_ffn_up, (const int32_t*)E->b_xq512[d], E->b_xs512[d], E->b_gate[d], 8192, 256, B, E->st[d]);
        }
        q4_hc_gate_mean_batch_kernel<<<dim3(8, B), 256, 0, E->st[d]>>>(E->b_xn[d], E->b_gate[d], E->b_mixed[d], B);

        if (p2) cudaEventRecord(pe[3], E->st[d]);
        // D. MoE (Top-8 per token) + Batched Shared Expert (Q8_0!)
        if (B >= 8) {
            dense_gemm_cublas_stream(d, L.ffn_gate_shexp_type, L.ffn_gate_shexp, E->b_mixed[d], E->b_eg[d], 512, 2048, B, E->st[d]);
            dense_gemm_cublas_stream(d, L.ffn_up_shexp_type,   L.ffn_up_shexp,   E->b_mixed[d], E->b_eu[d], 512, 2048, B, E->st[d]);
            q4_swiglu_kernel<<<(B*512 + 255)/256, 256, 0, E->st[d]>>>(E->b_eg[d], E->b_eu[d], E->b_eg[d], B * 512);
            dense_gemm_cublas_stream(d, L.ffn_down_shexp_type, L.ffn_down_shexp, E->b_eg[d], E->b_ed[d], 2048, 512, B, E->st[d]);

            q4_f32_gemm_router_batch_kernel<<<dim3(256, B), 256, 0, E->st[d]>>>((const float*)L.ffn_gate_inp, E->b_mixed[d], E->b_lo_pack[d], B);
            q4_top8_batch_kernel<<<B, 256, 0, E->st[d]>>>(E->b_lo_pack[d], E->b_ti[d], E->b_tw[d], B);
            moe_group_by_expert_stream(E->b_ti[d], B, E->b_ecnt[d], E->b_eoff[d], E->b_stk[d], E->st[d]);
            moe_wmma_grouped_dispatch(L.ffn_gate_exps_type, L.ffn_gate_exps, E->b_ecnt[d], E->b_eoff[d], E->b_stk[d], E->b_mixed[d], E->b_meg[d], 512, 2048, 0, E->st[d]);
            moe_wmma_grouped_dispatch(L.ffn_up_exps_type,   L.ffn_up_exps,   E->b_ecnt[d], E->b_eoff[d], E->b_stk[d], E->b_mixed[d], E->b_meu[d], 512, 2048, 0, E->st[d]);
            q4_swiglu_kernel<<<(B*4096 + 255)/256, 256, 0, E->st[d]>>>(E->b_meg[d], E->b_meu[d], E->b_meg[d], B * 4096);
            moe_wmma_grouped_dispatch(L.ffn_down_exps_type, L.ffn_down_exps, E->b_ecnt[d], E->b_eoff[d], E->b_stk[d], E->b_meg[d],   E->b_med[d], 2048, 512, 1, E->st[d]);
            q4_shexp_gate_batch_kernel<<<B, 256, 0, E->st[d]>>>((const float*)L.ffn_gate_inp_shexp, E->b_mixed[d], E->b_sgate[d], B);
            q4_moe_shexp_hc_combine_batch_kernel<<<dim3(8, B), 256, 0, E->st[d]>>>(E->b_res[d], E->b_med[d], E->b_tw[d], E->b_ed[d], E->b_sgate[d], E->b_lo[d], B);
        } else {
            q8_1_quant_stream(E->b_mixed[d], E->b_xq2k[d], E->b_xs2k[d], B * 2048, E->st[d]);
            dense_gemm_dispatch(d, L.ffn_gate_shexp_type, L.ffn_gate_shexp, E->b_mixed[d], (const int32_t*)E->b_xq2k[d], E->b_xs2k[d], E->b_eg[d], 512, 2048, B, E->st[d]);
            dense_gemm_dispatch(d, L.ffn_up_shexp_type,   L.ffn_up_shexp,   E->b_mixed[d], (const int32_t*)E->b_xq2k[d], E->b_xs2k[d], E->b_eu[d], 512, 2048, B, E->st[d]);
            q4_swiglu_kernel<<<(B*512 + 255)/256, 256, 0, E->st[d]>>>(E->b_eg[d], E->b_eu[d], E->b_eg[d], B * 512);
            q8_1_quant_stream(E->b_eg[d], E->b_xq512[d], E->b_xs512[d], B * 512, E->st[d]);
            dense_gemm_dispatch(d, L.ffn_down_shexp_type, L.ffn_down_shexp, E->b_eg[d], (const int32_t*)E->b_xq512[d], E->b_xs512[d], E->b_ed[d], 2048, 512, B, E->st[d]);
            if (p2) cudaEventRecord(pe[4], E->st[d]);
            if (B == 2) {
                q4_f32_gemv_router_b2_kernel<<<256, 128, 0, E->st[d]>>>((const float*)L.ffn_gate_inp, E->b_mixed[d], E->b_lo_pack[d]);
                q4_top8_batch_kernel<<<2, 256, 0, E->st[d]>>>(E->b_lo_pack[d], E->b_ti[d], E->b_tw[d], 2);
            } else if (B == 4) {
                q4_f32_gemv_router_b2_kernel<<<256, 128, 0, E->st[d]>>>((const float*)L.ffn_gate_inp, E->b_mixed[d],        E->b_lo_pack[d]);
                q4_f32_gemv_router_b2_kernel<<<256, 128, 0, E->st[d]>>>((const float*)L.ffn_gate_inp, E->b_mixed[d] + 4096, E->b_lo_pack[d] + 512);
                q4_top8_batch_kernel<<<4, 256, 0, E->st[d]>>>(E->b_lo_pack[d], E->b_ti[d], E->b_tw[d], 4);
            } else {
                for (int t = 0; t < B; t++) {
                    q4_f32_gemv_kernel<<<256, 256, 0, E->st[d]>>>((const float*)L.ffn_gate_inp, E->b_mixed[d] + t*2048, E->d_rlog[d], 256, 2048);
                    q4_top8_kernel<<<1, 256, 0, E->st[d]>>>(E->d_rlog[d], E->b_ti[d] + t*8, E->b_tw[d] + t*8);
                }
            }
            if (p2) cudaEventRecord(pe[5], E->st[d]);
            if (B == 2 && L.ffn_gate_exps_type == L.ffn_up_exps_type && (L.ffn_gate_exps_type == 21 || L.ffn_gate_exps_type == 22 || L.ffn_gate_exps_type == 18)) {
                if (L.ffn_gate_exps_type == 21) iq3_s_moe_fused_gate_up_swiglu_q8_b2_stream(L.ffn_gate_exps, L.ffn_up_exps, E->b_ti[d], (const int32_t*)E->b_xq2k[d], E->b_xs2k[d], E->b_mxq512[d], E->b_mxs512[d], 512, 2048, E->st[d]);
                else if (L.ffn_gate_exps_type == 22) iq2_s_moe_fused_gate_up_swiglu_q8_b2_stream(L.ffn_gate_exps, L.ffn_up_exps, E->b_ti[d], (const int32_t*)E->b_xq2k[d], E->b_xs2k[d], E->b_mxq512[d], E->b_mxs512[d], 512, 2048, E->st[d]);
                else iq3_xxs_moe_fused_gate_up_swiglu_q8_b2_stream(L.ffn_gate_exps, L.ffn_up_exps, E->b_ti[d], (const int32_t*)E->b_xq2k[d], E->b_xs2k[d], E->b_mxq512[d], E->b_mxs512[d], 512, 2048, E->st[d]);
            } else if (B == 4 && L.ffn_gate_exps_type == L.ffn_up_exps_type && (L.ffn_gate_exps_type == 21 || L.ffn_gate_exps_type == 22 || L.ffn_gate_exps_type == 18)) {
                if (L.ffn_gate_exps_type == 21) iq3_s_moe_fused_gate_up_swiglu_q8_b4_stream(L.ffn_gate_exps, L.ffn_up_exps, E->b_ti[d], (const int32_t*)E->b_xq2k[d], E->b_xs2k[d], E->b_mxq512[d], E->b_mxs512[d], 512, 2048, E->st[d]);
                else if (L.ffn_gate_exps_type == 22) iq2_s_moe_fused_gate_up_swiglu_q8_b4_stream(L.ffn_gate_exps, L.ffn_up_exps, E->b_ti[d], (const int32_t*)E->b_xq2k[d], E->b_xs2k[d], E->b_mxq512[d], E->b_mxs512[d], 512, 2048, E->st[d]);
                else iq3_xxs_moe_fused_gate_up_swiglu_q8_b4_stream(L.ffn_gate_exps, L.ffn_up_exps, E->b_ti[d], (const int32_t*)E->b_xq2k[d], E->b_xs2k[d], E->b_mxq512[d], E->b_mxs512[d], 512, 2048, E->st[d]);
            } else {
                moe_gemv_top8_batch_dispatch(L.ffn_gate_exps_type, L.ffn_gate_exps, E->b_ti[d], (const int32_t*)E->b_xq2k[d], E->b_xs2k[d], E->b_meg[d], 512, 2048, 0, B, E->st[d]);
                moe_gemv_top8_batch_dispatch(L.ffn_up_exps_type,   L.ffn_up_exps,   E->b_ti[d], (const int32_t*)E->b_xq2k[d], E->b_xs2k[d], E->b_meu[d], 512, 2048, 0, B, E->st[d]);
                q4_swiglu_kernel<<<(B*4096 + 255)/256, 256, 0, E->st[d]>>>(E->b_meg[d], E->b_meu[d], E->b_meg[d], B * 4096);
                q8_1_quant_stream(E->b_meg[d], E->b_mxq512[d], E->b_mxs512[d], B * 4096, E->st[d]);
            }
            moe_gemv_top8_batch_dispatch(L.ffn_down_exps_type, L.ffn_down_exps, E->b_ti[d], (const int32_t*)E->b_mxq512[d], E->b_mxs512[d], E->b_med[d], 2048, 512, 1, B, E->st[d]);
            q4_shexp_gate_batch_kernel<<<B, 256, 0, E->st[d]>>>((const float*)L.ffn_gate_inp_shexp, E->b_mixed[d], E->b_sgate[d], B);
            q4_moe_shexp_hc_combine_batch_kernel<<<dim3(8, B), 256, 0, E->st[d]>>>(E->b_res[d], E->b_med[d], E->b_tw[d], E->b_ed[d], E->b_sgate[d], E->b_lo[d], B);
        }
        if (p2) {
            cudaEventRecord(pe[6], E->st[d]);
            cudaEventSynchronize(pe[6]);
            float t_hca=0, t_attn=0, t_hcf=0, t_sh=0, t_rtr=0, t_moe=0, t_tot=0;
            cudaEventElapsedTime(&t_hca,  pe[0], pe[1]);
            cudaEventElapsedTime(&t_attn, pe[1], pe[2]);
            cudaEventElapsedTime(&t_hcf,  pe[2], pe[3]);
            cudaEventElapsedTime(&t_sh,   pe[3], pe[4]);
            cudaEventElapsedTime(&t_rtr,  pe[4], pe[5]);
            cudaEventElapsedTime(&t_moe,  pe[5], pe[6]);
            cudaEventElapsedTime(&t_tot,  pe[0], pe[6]);
            static int p2_cnt[4] = {0,0,0,0};
            if (++p2_cnt[l] == 5) {
                printf("  [L%d-B2-OP %s] hc_attn=%.3fms | attn/ssm=%.3fms | hc_ffn=%.3fms | shexp=%.3fms | router=%.3fms | moe_exps+comb=%.3fms | tot=%.3fms\n",
                       l, L.is_full_attn ? "FULL_ATTN" : "DELTANET ", t_hca, t_attn, t_hcf, t_sh, t_rtr, t_moe, t_tot);
                fflush(stdout);
            }
            for (int i = 0; i < 8; ++i) cudaEventDestroy(pe[i]);
        }
    }
    cudaSetDevice(2);
    if (cap_b16) {
        cudaGraph_t gr; cudaStreamEndCapture(E->st[2], &gr);
        cudaGraphInstantiate(&g_target[2], gr, nullptr, nullptr, 0);
        cudaGraphDestroy(gr);
        cudaGraphLaunch(g_target[2], E->st[2]);
    }
    cudaStreamSynchronize(E->st[2]);
}


static void glicc_engine_prefill_stage_dev(GliccEngine* E, int d, int B, float* res_buf, int32_t* pos_buf) {
    cudaSetDevice(d);
    for (int l = 0; l < E->n_layers; l++) {
        const TrueLayerPtrs& L = E->layers[l];
        if (L.dev != d) continue;

        // Layer 1 PLE (batched Q8_0 key/val + sequential conv)
        if (l == 1 && E->ple_fd >= 0) {
            if (B < 8) q8_1_quant_stream(E->b_ple_emb, E->b_xq2k[0], E->b_xs2k[0], B * 2048, E->st[0]);
            dense_gemm_dispatch(0, E->ple.ple_key_type,   E->ple.ple_key,   E->b_ple_emb, (const int32_t*)E->b_xq2k[0], E->b_xs2k[0], E->b_ple_key, 8192, 2048, B, E->st[0]);
            dense_gemm_dispatch(0, E->ple.ple_value_type, E->ple.ple_value, E->b_ple_emb, (const int32_t*)E->b_xq2k[0], E->b_xs2k[0], E->b_ple_val, 2048, 2048, B, E->st[0]);
            for (int t = 0; t < B; t++) {
                q4_hc_rmsnorm_kernel<<<4, 256, 0, E->st[0]>>>(E->b_ple_key + t*8192, (const float*)E->ple.ple_norm_key,   E->d_ple_kn, 1e-6f);
                q4_hc_rmsnorm_kernel<<<4, 256, 0, E->st[0]>>>(res_buf      + t*8192, (const float*)E->ple.ple_norm_query, E->d_ple_qn, 1e-6f);
                q4_ple_gate_value_kernel<<<4, 256, 0, E->st[0]>>>(E->d_ple_kn, E->d_ple_qn, E->b_ple_val + t*2048, E->d_ple_gated);
                q4_hc_rmsnorm_kernel<<<4, 256, 0, E->st[0]>>>(E->d_ple_gated, (const float*)E->ple.ple_norm_conv, E->d_xn[0], 1e-6f);
                q4_ple_conv_add_kernel<<<32, 256, 0, E->st[0]>>>(E->d_xn[0], E->d_ple_gated, E->d_ple_hist9, E->ple.ple_conv1d, E->ple.ple_conv1d_is_bf16, res_buf + t*8192);
                if (B == 2 && t == 0 && E->has_mtp) cudaMemcpyAsync(E->d_ple_hist9_snap, E->d_ple_hist9, (size_t)9 * 8192 * 4, cudaMemcpyDeviceToDevice, E->st[0]);
            }
        }

        // A. HC Pre-Attn
        q4_hc_rmsnorm_batch_kernel<<<dim3(4, B), 256, 0, E->st[d]>>>(res_buf, (const float*)L.hc_attn_norm, E->b_xn[d], 1e-6f, B);
        if (B >= 8) {
            q8_0_gemm_cublas_stream(d, L.hc_attn_down_inject, E->b_xn[d], E->b_lo[d], 260, 8192, B, E->st[d]);
            q4_hc_scale_silu_pack_kernel<<<B, 256, 0, E->st[d]>>>(E->b_lo[d], E->b_eg[d], B);
            q8_0_gemm_cublas_stream(d, L.hc_attn_up, E->b_eg[d], E->b_gate[d], 8192, 256, B, E->st[d]);
        } else {
            q8_1_quant_stream(E->b_xn[d], E->b_xq8k[d], E->b_xs8k[d], B * 8192, E->st[d]);
            q8_0_gemm_batch_stream(L.hc_attn_down_inject, (const int32_t*)E->b_xq8k[d], E->b_xs8k[d], E->b_lo[d], 260, 8192, B, E->st[d]);
            for (int t = 0; t < B; t++) {
                q4_hc_scale_silu_kernel<<<2, 256, 0, E->st[d]>>>(E->b_lo[d] + t*260, 256, 260);
                q8_1_quant_stream(E->b_lo[d] + t*260, E->b_xq512[d] + t*256, E->b_xs512[d] + t*8, 256, E->st[d]);
            }
            q8_0_gemm_batch_stream(L.hc_attn_up, (const int32_t*)E->b_xq512[d], E->b_xs512[d], E->b_gate[d], 8192, 256, B, E->st[d]);
        }
        q4_hc_gate_mean_batch_kernel<<<dim3(8, B), 256, 0, E->st[d]>>>(E->b_xn[d], E->b_gate[d], E->b_mixed[d], B);

        // B. DeltaNet OR Full GQA Attention
        if (B < 8) q8_1_quant_stream(E->b_mixed[d], E->b_xq2k[d], E->b_xs2k[d], B * 2048, E->st[d]);
        if (!L.is_full_attn) {
            dense_gemm_dispatch(d, L.attn_qkv_gate_type, L.attn_qkv_gate, E->b_mixed[d], (const int32_t*)E->b_xq2k[d], E->b_xs2k[d], E->b_qkv[d], 12288, 2048, B, E->st[d]);
            if (B >= 8) {
                if (L.ssm_beta_alpha_is_q8 == 30) dense_gemm_cublas_stream(d, 30, L.ssm_beta_alpha, E->b_mixed[d], E->b_ba[d], 64, 2048, B, E->st[d]);
                else if (L.ssm_beta_alpha_is_q8) q8_0_gemm_cublas_stream(d, L.ssm_beta_alpha, E->b_mixed[d], E->b_ba[d], 64, 2048, B, E->st[d]);
                else q4_f32_gemm_ba_batch_kernel<<<dim3(64, B), 256, 0, E->st[d]>>>((const float*)L.ssm_beta_alpha, E->b_mixed[d], E->b_ba[d], B);
                q4_ssm_beta_gate_batch_kernel<<<B, 32, 0, E->st[d]>>>(E->b_ba[d], (const float*)L.ssm_dt, (const float*)L.ssm_a, E->b_beta[d], E->b_sgate[d], B);
                q4_ssm_conv1d_silu_batch_kernel<<<32, 256, 0, E->st[d]>>>(E->b_qkv[d], E->d_conv_hist[l], (const float*)L.ssm_conv1d, E->b_conv[d], B);
                q4_l2_norm_qk_batch_kernel<<<dim3(32, B), 128, 0, E->st[d]>>>(E->b_conv[d], B, 1e-6f);
                q4_deltanet_batch_kernel<<<32, 128, 65536, E->st[d]>>>(E->d_ssm_S[l], E->b_conv[d], E->b_sgate[d], E->b_beta[d], E->b_s_out[d], B);
                q4_ssm_norm_gated_batch_kernel<<<dim3(32, B), 128, 0, E->st[d]>>>(E->b_s_out[d], (const float*)L.ssm_norm, E->b_qkv[d], B, 1e-6f);
            } else {
                for (int t = 0; t < B; t++) {
                    if (L.ssm_beta_alpha_is_q8 == 30) q4_bf16_gemv_kernel<<<64, 256, 0, E->st[d]>>>((const __nv_bfloat16*)L.ssm_beta_alpha, E->b_mixed[d] + t*2048, E->d_ba[d], 64, 2048);
                    else if (L.ssm_beta_alpha_is_q8) q8_0_gemv_stream(L.ssm_beta_alpha, (const int32_t*)(E->b_xq2k[d] + t*2048), E->b_xs2k[d] + t*64, E->d_ba[d], 64, 2048, E->st[d]);
                    else q4_f32_gemv_kernel<<<64, 256, 0, E->st[d]>>>((const float*)L.ssm_beta_alpha, E->b_mixed[d] + t*2048, E->d_ba[d], 64, 2048);
                    q4_ssm_beta_gate_kernel<<<1, 32, 0, E->st[d]>>>(E->d_ba[d], (const float*)L.ssm_dt, (const float*)L.ssm_a, E->d_beta[d], E->d_sgate[d]);
                    q4_ssm_conv1d_silu_kernel<<<32, 256, 0, E->st[d]>>>(E->b_qkv[d] + t*12288, E->d_conv_hist[l], (const float*)L.ssm_conv1d, E->d_conv[d]);
                    q4_l2_norm_heads_kernel<<<16, 128, 0, E->st[d]>>>(E->d_conv[d], 16, 128, 1e-6f);
                    q4_l2_norm_heads_kernel<<<16, 128, 0, E->st[d]>>>(E->d_conv[d] + 2048, 16, 128, 1e-6f);
                    q4_deltanet_step_kernel<<<32, 128, 0, E->st[d]>>>(E->d_ssm_S[l], E->d_conv[d], E->d_conv[d] + 2048, E->d_conv[d] + 4096,
                                                                      E->d_sgate[d], E->d_beta[d], E->b_s_out[d] + t*4096);
                    q4_ssm_norm_gated_kernel<<<32, 128, 0, E->st[d]>>>(E->b_s_out[d] + t*4096, (const float*)L.ssm_norm, E->b_qkv[d] + t*12288 + 8192, 1e-6f);
                    if (B == 2 && t == 0 && E->has_mtp) {
                        cudaMemcpyAsync(E->d_ssm_S_snap[l], E->d_ssm_S[l], (size_t)32 * 128 * 128 * 4, cudaMemcpyDeviceToDevice, E->st[d]);
                        cudaMemcpyAsync(E->d_conv_hist_snap[l], E->d_conv_hist[l], (size_t)3 * 8192 * 4, cudaMemcpyDeviceToDevice, E->st[d]);
                    }
                }
            }
            if (B < 8) q8_1_quant_stream(E->b_s_out[d], E->b_xq2k[d], E->b_xs2k[d], B * 4096, E->st[d]);
            dense_gemm_dispatch(d, L.ssm_out_type, L.ssm_out, E->b_s_out[d], (const int32_t*)E->b_xq2k[d], E->b_xs2k[d], E->b_ao[d], 2048, 4096, B, E->st[d]);
        } else {
            dense_gemm_dispatch(d, L.attn_q_type, L.attn_q, E->b_mixed[d], (const int32_t*)E->b_xq2k[d], E->b_xs2k[d], E->b_qkv[d], 8192, 2048, B, E->st[d]);
            dense_gemm_dispatch(d, L.attn_k_type, L.attn_k, E->b_mixed[d], (const int32_t*)E->b_xq2k[d], E->b_xs2k[d], E->b_k[d], 512, 2048, B, E->st[d]);
            dense_gemm_dispatch(d, L.attn_v_type, L.attn_v, E->b_mixed[d], (const int32_t*)E->b_xq2k[d], E->b_xs2k[d], E->b_v[d], 512, 2048, B, E->st[d]);
            for (int t = 0; t < B; t++) {
                q4_split_q_gate_rmsnorm_rope_kernel<<<16, 256, 0, E->st[d]>>>(E->b_qkv[d] + t*8192, (const float*)L.attn_q_norm, E->b_q[d] + t*4096, E->b_agate[d] + t*4096, pos_buf + t, 1e-6f);
                q4_k_rmsnorm_rope_cache_paged_kernel<<<2, 256, 0, E->st[d]>>>(E->b_k[d] + t*512, E->b_v[d] + t*512, (const float*)L.attn_k_norm, E->d_k_pages[l], E->d_v_pages[l], pos_buf + t, 1e-6f);
            }
            if (B <= 4) {
                for (int t = 0; t < B; t++) {
                    q4_gqa_flashdecode_splitk_paged_kernel<<<dim3(16, FLASH_SPLIT_K), 32, 0, E->st[d]>>>(E->b_q[d] + t*4096, E->d_k_pages[l], E->d_v_pages[l], E->d_fd_out[d], E->d_fd_ml[d], pos_buf + t);
                    q4_gqa_flashdecode_reduce_kernel<<<16, 256, 0, E->st[d]>>>(E->d_fd_out[d], E->d_fd_ml[d], E->b_agate[d] + t*4096, E->b_s_out[d] + t*4096);
                }
            } else {
                q4_gqa_prefill_batch_paged_kernel<<<dim3(16, (B + 3) / 4), 128, 0, E->st[d]>>>(E->b_q[d], E->b_agate[d], E->d_k_pages[l], E->d_v_pages[l], E->b_s_out[d], pos_buf, B);
            }
            if (B < 8) q8_1_quant_stream(E->b_s_out[d], E->b_xq2k[d], E->b_xs2k[d], B * 4096, E->st[d]);
            dense_gemm_dispatch(d, L.attn_output_type, L.attn_output, E->b_s_out[d], (const int32_t*)E->b_xq2k[d], E->b_xs2k[d], E->b_ao[d], 2048, 4096, B, E->st[d]);
        }
        q4_hc_combine_batch_kernel<<<dim3(8, B), 256, 0, E->st[d]>>>(res_buf, E->b_ao[d], E->b_lo[d], B);

        // C. HC Pre-FFN
        q4_hc_rmsnorm_batch_kernel<<<dim3(4, B), 256, 0, E->st[d]>>>(res_buf, (const float*)L.hc_ffn_norm, E->b_xn[d], 1e-6f, B);
        if (B >= 8) {
            q8_0_gemm_cublas_stream(d, L.hc_ffn_down_inject, E->b_xn[d], E->b_lo[d], 260, 8192, B, E->st[d]);
            q4_hc_scale_silu_pack_kernel<<<B, 256, 0, E->st[d]>>>(E->b_lo[d], E->b_eg[d], B);
            q8_0_gemm_cublas_stream(d, L.hc_ffn_up, E->b_eg[d], E->b_gate[d], 8192, 256, B, E->st[d]);
        } else {
            q8_1_quant_stream(E->b_xn[d], E->b_xq8k[d], E->b_xs8k[d], B * 8192, E->st[d]);
            q8_0_gemm_batch_stream(L.hc_ffn_down_inject, (const int32_t*)E->b_xq8k[d], E->b_xs8k[d], E->b_lo[d], 260, 8192, B, E->st[d]);
            for (int t = 0; t < B; t++) {
                q4_hc_scale_silu_kernel<<<2, 256, 0, E->st[d]>>>(E->b_lo[d] + t*260, 256, 260);
                q8_1_quant_stream(E->b_lo[d] + t*260, E->b_xq512[d] + t*256, E->b_xs512[d] + t*8, 256, E->st[d]);
            }
            q8_0_gemm_batch_stream(L.hc_ffn_up, (const int32_t*)E->b_xq512[d], E->b_xs512[d], E->b_gate[d], 8192, 256, B, E->st[d]);
        }
        q4_hc_gate_mean_batch_kernel<<<dim3(8, B), 256, 0, E->st[d]>>>(E->b_xn[d], E->b_gate[d], E->b_mixed[d], B);

        // D. MoE + Shared Expert
        if (B >= 8) {
            dense_gemm_cublas_stream(d, L.ffn_gate_shexp_type, L.ffn_gate_shexp, E->b_mixed[d], E->b_eg[d], 512, 2048, B, E->st[d]);
            dense_gemm_cublas_stream(d, L.ffn_up_shexp_type,   L.ffn_up_shexp,   E->b_mixed[d], E->b_eu[d], 512, 2048, B, E->st[d]);
            q4_swiglu_kernel<<<(B*512 + 255)/256, 256, 0, E->st[d]>>>(E->b_eg[d], E->b_eu[d], E->b_eg[d], B * 512);
            dense_gemm_cublas_stream(d, L.ffn_down_shexp_type, L.ffn_down_shexp, E->b_eg[d], E->b_ed[d], 2048, 512, B, E->st[d]);
            q4_f32_gemm_router_batch_kernel<<<dim3(256, B), 256, 0, E->st[d]>>>((const float*)L.ffn_gate_inp, E->b_mixed[d], E->b_lo_pack[d], B);
            q4_top8_batch_kernel<<<B, 256, 0, E->st[d]>>>(E->b_lo_pack[d], E->b_ti[d], E->b_tw[d], B);
            moe_group_by_expert_stream(E->b_ti[d], B, E->b_ecnt[d], E->b_eoff[d], E->b_stk[d], E->st[d]);
            moe_wmma_grouped_dispatch(L.ffn_gate_exps_type, L.ffn_gate_exps, E->b_ecnt[d], E->b_eoff[d], E->b_stk[d], E->b_mixed[d], E->b_meg[d], 512, 2048, 0, E->st[d]);
            moe_wmma_grouped_dispatch(L.ffn_up_exps_type,   L.ffn_up_exps,   E->b_ecnt[d], E->b_eoff[d], E->b_stk[d], E->b_mixed[d], E->b_meu[d], 512, 2048, 0, E->st[d]);
            q4_swiglu_kernel<<<(B*4096 + 255)/256, 256, 0, E->st[d]>>>(E->b_meg[d], E->b_meu[d], E->b_meg[d], B * 4096);
            moe_wmma_grouped_dispatch(L.ffn_down_exps_type, L.ffn_down_exps, E->b_ecnt[d], E->b_eoff[d], E->b_stk[d], E->b_meg[d],   E->b_med[d], 2048, 512, 1, E->st[d]);
            q4_shexp_gate_batch_kernel<<<B, 256, 0, E->st[d]>>>((const float*)L.ffn_gate_inp_shexp, E->b_mixed[d], E->b_sgate[d], B);
            q4_moe_shexp_hc_combine_batch_kernel<<<dim3(8, B), 256, 0, E->st[d]>>>(res_buf, E->b_med[d], E->b_tw[d], E->b_ed[d], E->b_sgate[d], E->b_lo[d], B);
        } else {
            q8_1_quant_stream(E->b_mixed[d], E->b_xq2k[d], E->b_xs2k[d], B * 2048, E->st[d]);
            dense_gemm_dispatch(d, L.ffn_gate_shexp_type, L.ffn_gate_shexp, E->b_mixed[d], (const int32_t*)E->b_xq2k[d], E->b_xs2k[d], E->b_eg[d], 512, 2048, B, E->st[d]);
            dense_gemm_dispatch(d, L.ffn_up_shexp_type,   L.ffn_up_shexp,   E->b_mixed[d], (const int32_t*)E->b_xq2k[d], E->b_xs2k[d], E->b_eu[d], 512, 2048, B, E->st[d]);
            q4_swiglu_kernel<<<(B*512 + 255)/256, 256, 0, E->st[d]>>>(E->b_eg[d], E->b_eu[d], E->b_eg[d], B * 512);
            q8_1_quant_stream(E->b_eg[d], E->b_xq512[d], E->b_xs512[d], B * 512, E->st[d]);
            dense_gemm_dispatch(d, L.ffn_down_shexp_type, L.ffn_down_shexp, E->b_eg[d], (const int32_t*)E->b_xq512[d], E->b_xs512[d], E->b_ed[d], 2048, 512, B, E->st[d]);
            for (int t = 0; t < B; t++) {
                q4_f32_gemv_kernel<<<256, 256, 0, E->st[d]>>>((const float*)L.ffn_gate_inp, E->b_mixed[d] + t*2048, E->d_rlog[d], 256, 2048);
                q4_top8_kernel<<<1, 256, 0, E->st[d]>>>(E->d_rlog[d], E->b_ti[d] + t*8, E->b_tw[d] + t*8);
            }
            moe_gemv_top8_batch_dispatch(L.ffn_gate_exps_type, L.ffn_gate_exps, E->b_ti[d], (const int32_t*)E->b_xq2k[d], E->b_xs2k[d], E->b_meg[d], 512, 2048, 0, B, E->st[d]);
            moe_gemv_top8_batch_dispatch(L.ffn_up_exps_type,   L.ffn_up_exps,   E->b_ti[d], (const int32_t*)E->b_xq2k[d], E->b_xs2k[d], E->b_meu[d], 512, 2048, 0, B, E->st[d]);
            q4_swiglu_kernel<<<(B*4096 + 255)/256, 256, 0, E->st[d]>>>(E->b_meg[d], E->b_meu[d], E->b_meg[d], B * 4096);
            q8_1_quant_stream(E->b_meg[d], E->b_mxq512[d], E->b_mxs512[d], B * 4096, E->st[d]);
            moe_gemv_top8_batch_dispatch(L.ffn_down_exps_type, L.ffn_down_exps, E->b_ti[d], (const int32_t*)E->b_mxq512[d], E->b_mxs512[d], E->b_med[d], 2048, 512, 1, B, E->st[d]);
            q4_shexp_gate_batch_kernel<<<B, 256, 0, E->st[d]>>>((const float*)L.ffn_gate_inp_shexp, E->b_mixed[d], E->b_sgate[d], B);
            q4_moe_shexp_hc_combine_batch_kernel<<<dim3(8, B), 256, 0, E->st[d]>>>(res_buf, E->b_med[d], E->b_tw[d], E->b_ed[d], E->b_sgate[d], E->b_lo[d], B);
        }
    }
}

// 3-GPU Async Pipelined Prefill: overlaps GPU 0 (0..13), GPU 1 (14..28), GPU 2 (29..39) across chunks!
static int glicc_engine_prefill_pipelined(GliccEngine* E, const int32_t* tokens, int start_pos, int end_pos,
                                          int max_B, glicc_token_cb cb, void* cb_user) {
    int c_start[512], c_B[512];
    int N = 0;
    int cur = start_pos;
    while (cur < end_pos && N < 512) {
        int B = end_pos - cur;
        if (B > max_B) B = max_B;
        c_start[N] = cur;
        c_B[N] = B;
        cur += B;
        N++;
    }
    if (N <= 1) {
        for (int k = 0; k < N; k++) glicc_engine_prefill_chunk(E, tokens, c_start[k], c_B[k]);
        return cur;
    }

    float* res_p[3][2] = {
        { E->b_res[0], E->b_res_alt[0] },
        { E->b_res[1], E->b_res_alt[1] },
        { E->b_res[2], E->b_res_alt[2] }
    };
    int32_t* pos_p[3][2] = {
        { E->d_pos_b[0], E->d_pos_b_alt[0] },
        { E->d_pos_b[1], E->d_pos_b_alt[1] },
        { E->d_pos_b[2], E->d_pos_b_alt[2] }
    };

    for (int s = 0; s < N + 2; s++) {
        // Stage 2: GPU 2 runs chunk k2 = s - 2
        int k2 = s - 2;
        if (k2 >= 0 && k2 < N) {
            int sl = k2 & 1;
            cudaSetDevice(2);
            cudaStreamWaitEvent(E->st[2], E->ev_xfer[1][sl], 0);
            glicc_engine_prefill_stage_dev(E, 2, c_B[k2], res_p[2][sl], pos_p[2][sl]);
            cudaEventRecord(E->ev_done[2][sl], E->st[2]);
        }
        // Stage 1: GPU 1 runs chunk k1 = s - 1, then async peer copy 1->2
        int k1 = s - 1;
        if (k1 >= 0 && k1 < N) {
            int sl = k1 & 1;
            cudaSetDevice(1);
            cudaStreamWaitEvent(E->st[1], E->ev_xfer[0][sl], 0);
            if (k1 >= 2) cudaStreamWaitEvent(E->st[1], E->ev_xfer[1][sl], 0);
            glicc_engine_prefill_stage_dev(E, 1, c_B[k1], res_p[1][sl], pos_p[1][sl]);
            cudaEventRecord(E->ev_done[1][sl], E->st[1]);

            cudaStreamWaitEvent(E->st_xfer[1], E->ev_done[1][sl], 0);
            if (k1 >= 2) cudaStreamWaitEvent(E->st_xfer[1], E->ev_done[2][sl], 0);
            cudaMemcpyPeerAsync(res_p[2][sl], 2, res_p[1][sl], 1, (size_t)c_B[k1] * 8192 * 4, E->st_xfer[1]);
            cudaEventRecord(E->ev_xfer[1][sl], E->st_xfer[1]);
        }
        // Stage 0: GPU 0 embeds + runs chunk k0 = s, then async peer copy 0->1
        int k0 = s;
        if (k0 >= 0 && k0 < N) {
            int sl = k0 & 1;
            int B = c_B[k0], sp = c_start[k0];
            cudaSetDevice(0);
            if (k0 >= 2) cudaStreamWaitEvent(E->st[0], E->ev_xfer[0][sl], 0);
            for (int t = 0; t < B; t++) {
                int32_t tok = tokens[sp + t];
                E->cached_tokens[sp + t] = tok;
                E->tok_hist[2] = E->tok_hist[1]; E->tok_hist[1] = E->tok_hist[0]; E->tok_hist[0] = tok;
                if (E->ple_fd >= 0) {
                    float* ple_dst = E->h_ple_emb + (size_t)sl * 256 * 2048 + t * 2048;
                    if (E->ple_mmap) ple_lookup_mmap(E->ple_mmap, E->ple.ple_table_type, E->tok_hist[0], E->tok_hist[1], E->tok_hist[2], ple_dst);
                    else ple_lookup_host(E->ple_fd, E->ple.ple_table_file_offset, E->ple.ple_table_type, E->tok_hist[0], E->tok_hist[1], E->tok_hist[2], ple_dst);
                }
                int pos_t = sp + t;
                if (E->vis_n_tokens > 0 && E->h_vis_embd && pos_t >= E->vis_start_pos && pos_t < E->vis_start_pos + E->vis_n_tokens) {
                    cudaMemcpyAsync(E->d_embd[0], E->h_vis_embd + (size_t)(pos_t - E->vis_start_pos) * 2048, 2048 * sizeof(float), cudaMemcpyHostToDevice, E->st[0]);
                } else {
                    token_embd_lookup_dispatch(E->token_embd_type, E->token_embd_q8, tok, E->d_embd[0], 2048, E->st[0]);
                }
                q4_hc_init_kernel<<<8, 256, 0, E->st[0]>>>(E->d_embd[0], res_p[0][sl] + t * 8192);
            }
            if (E->ple_fd >= 0) {
                cudaMemcpyAsync(E->b_ple_emb, E->h_ple_emb + (size_t)sl * 256 * 2048, (size_t)B * 2048 * 4, cudaMemcpyHostToDevice, E->st[0]);
            }
            int32_t* h_pos_b = E->h_pos_b_pinned + sl * 256;
            for (int t = 0; t < B; t++) h_pos_b[t] = sp + t;
            for (int d = 0; d < 3; d++) {
                cudaSetDevice(d);
                cudaMemcpyAsync(pos_p[d][sl], h_pos_b, (size_t)B * 4, cudaMemcpyHostToDevice, E->st[d]);
            }
            glicc_engine_prefill_stage_dev(E, 0, B, res_p[0][sl], pos_p[0][sl]);
            cudaEventRecord(E->ev_done[0][sl], E->st[0]);

            cudaStreamWaitEvent(E->st_xfer[0], E->ev_done[0][sl], 0);
            if (k0 >= 2) cudaStreamWaitEvent(E->st_xfer[0], E->ev_done[1][sl], 0);
            cudaMemcpyPeerAsync(res_p[1][sl], 1, res_p[0][sl], 0, (size_t)B * 8192 * 4, E->st_xfer[0]);
            cudaEventRecord(E->ev_xfer[0][sl], E->st_xfer[0]);
        }
        if (cb && !cb(-1, cb_user)) {
            for (int d = 0; d < 3; d++) { cudaSetDevice(d); cudaStreamSynchronize(E->st[d]); }
            return -1;
        }
    }
    for (int d = 0; d < 3; d++) { cudaSetDevice(d); cudaStreamSynchronize(E->st[d]); }
    E->cached_len = cur;
    return cur;
}

extern "C" void glicc_engine_attach_mtp(GliccEngine* E, const MtpPtrs* mtp) {
    if (!mtp) return;
    E->mtp = *mtp;
    E->has_mtp = 1;
    cudaSetDevice(2);
    cudaMalloc(&E->d_mtp_embd, 2048*4);
    cudaMalloc(&E->d_mtp_en,   2048*4);
    cudaMalloc(&E->d_mtp_hn,   8192*4);
    cudaMalloc(&E->d_mtp_eh,   4096*4);
    cudaMalloc(&E->d_mtp_res,  8192*4);
    cudaMalloc(&E->d_logits2, (size_t)2 * 248320 * 4);
    cudaMalloc(&E->d_arg2, 8);
    cudaMalloc(&E->d_logits4, (size_t)4 * 248320 * 4);
    cudaMalloc(&E->d_arg4, 16);
    cudaMalloc(&E->d_mtp_k_pages, (size_t)KV_MAX_PAGES * sizeof(KvQ8Head*));
    cudaMalloc(&E->d_mtp_v_pages, (size_t)KV_MAX_PAGES * sizeof(KvQ8Head*));
    cudaMemset(E->d_mtp_k_pages, 0, (size_t)KV_MAX_PAGES * sizeof(KvQ8Head*));
    cudaMemset(E->d_mtp_v_pages, 0, (size_t)KV_MAX_PAGES * sizeof(KvQ8Head*));
    E->mtp_kv_alloc_pages = 0;
    glicc_kv_ensure_pages(E, 4 * KV_PAGE_SIZE - 1);
    for (int l = 0; l < E->n_layers; l++) {
        cudaSetDevice(E->layers[l].dev);
        if (!E->layers[l].is_full_attn) {
            cudaMalloc(&E->d_ssm_S_snap[l], (size_t)32 * 128 * 128 * 4);
            cudaMalloc(&E->d_conv_hist_snap[l], (size_t)3 * 8192 * 4);
            E->d_ssm_S_snap4[l][0] = E->d_ssm_S_snap[l];
            E->d_conv_hist_snap4[l][0] = E->d_conv_hist_snap[l];
            for (int sl = 1; sl < 3; ++sl) {
                cudaMalloc(&E->d_ssm_S_snap4[l][sl], (size_t)32 * 128 * 128 * 4);
                cudaMalloc(&E->d_conv_hist_snap4[l][sl], (size_t)3 * 8192 * 4);
            }
        }
    }
    if (E->ple_fd >= 0) {
        cudaSetDevice(0);
        cudaMalloc(&E->d_ple_hist9_snap, (size_t)9 * 8192 * 4);
        E->d_ple_hist9_snap4[0] = E->d_ple_hist9_snap;
        for (int sl = 1; sl < 3; ++sl) cudaMalloc(&E->d_ple_hist9_snap4[sl], (size_t)9 * 8192 * 4);
    }
}

static int32_t glicc_engine_mtp_draft(GliccEngine* E, int32_t tok0, const float* d_h_gpu2, int pos) {
    // 1. Lookup tok0 embedding on GPU 0 -> peer copy 8 KB to GPU 2
    cudaSetDevice(0);
    token_embd_lookup_dispatch(E->token_embd_type, E->token_embd_q8, tok0, E->d_embd[0], 2048, E->st[0]);
    cudaStreamSynchronize(E->st[0]);
    cudaMemcpyPeer(E->d_mtp_embd, 2, E->d_embd[0], 0, 2048 * 4);

    cudaSetDevice(2);
    cudaStream_t st = E->st[2];
    const MtpPtrs& M = E->mtp;
    cudaMemcpyAsync(E->d_pos[2], &pos, 4, cudaMemcpyHostToDevice, st);

    // Copy d_h_gpu2 into fixed E->d_res[2] if needed so g_exec_mtp has static pointers!
    if (d_h_gpu2 != E->d_res[2]) cudaMemcpyAsync(E->d_res[2], d_h_gpu2, 8192 * 4, cudaMemcpyDeviceToDevice, st);
    if (E->g_exec_mtp != nullptr) {
        cudaGraphLaunch(E->g_exec_mtp, st);
        int32_t draft_tok = 0;
        cudaMemcpyAsync(&draft_tok, E->d_arg, 4, cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);
        return draft_tok;
    }
    cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal);
    auto mtp_gemv = [&](const void* W, const int32_t* xq, const float* xs, float* y, int rows, int cols) {
        if (M.mtp_is_q8 == 12) q4_k_gemv_dense_stream(W, xq, xs, y, rows, cols, st);
        else if (M.mtp_is_q8) q8_0_gemv_stream(W, xq, xs, y, rows, cols, st);
        else             q4_0_gemv_stream(W, xq, xs, y, rows, cols, st);
    };
    auto mtp_gemv_top8 = [&](const void* W, const int32_t* idx, const int32_t* xq, const float* xs, float* y, int rows, int cols, int xb) {
        if (M.mtp_is_q8 == 12) q4_k_gemv_v6_top8_stream(W, idx, xq, xs, y, rows, cols, xb, st);
        else if (M.mtp_is_q8) q8_0_gemv_top8_stream(W, idx, xq, xs, y, rows, cols, xb, st);
        else             q4_0_gemv_top8_stream(W, idx, xq, xs, y, rows, cols, xb, st);
    };

    // 2. enorm(tok0) + hnorm(h) -> eh_proj per stream c=0..3
    q4_rmsnorm_2048_kernel<<<1, 256, 0, st>>>(E->d_mtp_embd, (const float*)M.enorm, E->d_mtp_en, 1e-6f);
    q4_hc_rmsnorm_kernel<<<4, 256, 0, st>>>(E->d_res[2], (const float*)M.hnorm, E->d_mtp_hn, 1e-6f);
    for (int c = 0; c < 4; c++) {
        q4_concat_eh_kernel<<<8, 256, 0, st>>>(E->d_mtp_en, E->d_mtp_hn + c*2048, E->d_mtp_eh);
        q8_1_quant_stream(E->d_mtp_eh, E->d_xq2k[2], E->d_xs2k[2], 4096, st);
        mtp_gemv(M.eh_proj, (const int32_t*)E->d_xq2k[2], E->d_xs2k[2], E->d_mtp_res + c*2048, 2048, 4096);
    }

    // 3. HC Pre-Attn -> Full Attn -> HC Combine
    q4_hc_rmsnorm_kernel<<<4, 256, 0, st>>>(E->d_mtp_res, (const float*)M.hc_attn_norm, E->d_xn[2], 1e-6f);
    q8_1_quant_stream(E->d_xn[2], E->d_xq8k[2], E->d_xs8k[2], 8192, st);
    mtp_gemv(M.hc_attn_down_inject, (const int32_t*)E->d_xq8k[2], E->d_xs8k[2], E->d_lo[2], 260, 8192);
    q4_hc_scale_silu_kernel<<<2, 256, 0, st>>>(E->d_lo[2], 256, 260);
    q8_1_quant_stream(E->d_lo[2], E->d_xq512[2], E->d_xs512[2], 256, st);
    mtp_gemv(M.hc_attn_up, (const int32_t*)E->d_xq512[2], E->d_xs512[2], E->d_gate[2], 8192, 256);
    q4_hc_gate_mean_kernel<<<8, 256, 0, st>>>(E->d_xn[2], E->d_gate[2], E->d_mixed[2]);

    q8_1_quant_stream(E->d_mixed[2], E->d_xq2k[2], E->d_xs2k[2], 2048, st);
    mtp_gemv(M.attn_q, (const int32_t*)E->d_xq2k[2], E->d_xs2k[2], E->d_qkv[2], 8192, 2048);
    mtp_gemv(M.attn_k, (const int32_t*)E->d_xq2k[2], E->d_xs2k[2], E->d_k[2],   512,  2048);
    mtp_gemv(M.attn_v, (const int32_t*)E->d_xq2k[2], E->d_xs2k[2], E->d_v[2],   512,  2048);
    q4_split_q_gate_rmsnorm_rope_kernel<<<16, 256, 0, st>>>(E->d_qkv[2], (const float*)M.attn_q_norm, E->d_q[2], E->d_agate[2], E->d_pos[2], 1e-6f);
    q4_k_rmsnorm_rope_cache_paged_kernel<<<2, 256, 0, st>>>(E->d_k[2], E->d_v[2], (const float*)M.attn_k_norm, E->d_mtp_k_pages, E->d_mtp_v_pages, E->d_pos[2], 1e-6f);
    q4_gqa_flashdecode_splitk_paged_kernel<<<dim3(16, FLASH_SPLIT_K), 32, 0, st>>>(E->d_q[2], E->d_mtp_k_pages, E->d_mtp_v_pages, E->d_fd_out[2], E->d_fd_ml[2], E->d_pos[2]);
    q4_gqa_flashdecode_reduce_kernel<<<16, 256, 0, st>>>(E->d_fd_out[2], E->d_fd_ml[2], E->d_agate[2], E->d_s_out[2]);
    q8_1_quant_stream(E->d_s_out[2], E->d_xq2k[2], E->d_xs2k[2], 4096, st);
    mtp_gemv(M.attn_output, (const int32_t*)E->d_xq2k[2], E->d_xs2k[2], E->d_ao[2], 2048, 4096);
    q4_hc_combine_kernel<<<8, 256, 0, st>>>(E->d_mtp_res, E->d_ao[2], E->d_lo[2] + 256);

    // 4. HC Pre-FFN -> Top-8 MoE + Shexp -> HC Combine
    q4_hc_rmsnorm_kernel<<<4, 256, 0, st>>>(E->d_mtp_res, (const float*)M.hc_ffn_norm, E->d_xn[2], 1e-6f);
    q8_1_quant_stream(E->d_xn[2], E->d_xq8k[2], E->d_xs8k[2], 8192, st);
    mtp_gemv(M.hc_ffn_down_inject, (const int32_t*)E->d_xq8k[2], E->d_xs8k[2], E->d_lo[2], 260, 8192);
    q4_hc_scale_silu_kernel<<<2, 256, 0, st>>>(E->d_lo[2], 256, 260);
    q8_1_quant_stream(E->d_lo[2], E->d_xq512[2], E->d_xs512[2], 256, st);
    mtp_gemv(M.hc_ffn_up, (const int32_t*)E->d_xq512[2], E->d_xs512[2], E->d_gate[2], 8192, 256);
    q4_hc_gate_mean_kernel<<<8, 256, 0, st>>>(E->d_xn[2], E->d_gate[2], E->d_mixed[2]);

    q4_f32_gemv_kernel<<<256, 256, 0, st>>>((const float*)M.ffn_gate_inp, E->d_mixed[2], E->d_rlog[2], 256, 2048);
    q4_top8_kernel<<<1, 256, 0, st>>>(E->d_rlog[2], E->d_ti[2], E->d_tw[2]);
    q8_1_quant_stream(E->d_mixed[2], E->d_xq2k[2], E->d_xs2k[2], 2048, st);
    mtp_gemv_top8(M.ffn_gate_exps, E->d_ti[2], (const int32_t*)E->d_xq2k[2], E->d_xs2k[2], E->d_eg[2], 512, 2048, 0);
    mtp_gemv_top8(M.ffn_up_exps,   E->d_ti[2], (const int32_t*)E->d_xq2k[2], E->d_xs2k[2], E->d_eu[2], 512, 2048, 0);
    q4_swiglu_kernel<<<16, 256, 0, st>>>(E->d_eg[2], E->d_eu[2], E->d_eg[2], 4096);
    q8_1_quant_stream(E->d_eg[2], E->d_xq512[2], E->d_xs512[2], 4096, st);
    mtp_gemv_top8(M.ffn_down_exps, E->d_ti[2], (const int32_t*)E->d_xq512[2], E->d_xs512[2], E->d_ed[2], 2048, 512, 1);
    q4_top8_reduce_kernel<<<8, 256, 0, st>>>(E->d_facc[2], E->d_ed[2], E->d_tw[2]);

    mtp_gemv(M.ffn_gate_shexp, (const int32_t*)E->d_xq2k[2], E->d_xs2k[2], E->d_eg[2], 512, 2048);
    mtp_gemv(M.ffn_up_shexp,   (const int32_t*)E->d_xq2k[2], E->d_xs2k[2], E->d_eu[2], 512, 2048);
    q4_swiglu_kernel<<<2, 256, 0, st>>>(E->d_eg[2], E->d_eu[2], E->d_eg[2], 512);
    q8_1_quant_stream(E->d_eg[2], E->d_xq512[2], E->d_xs512[2], 512, st);
    mtp_gemv(M.ffn_down_shexp, (const int32_t*)E->d_xq512[2], E->d_xs512[2], E->d_ed[2], 2048, 512);
    q4_shexp_gated_add_kernel<<<1, 256, 0, st>>>(E->d_facc[2], E->d_ed[2], (const float*)M.ffn_gate_inp_shexp, E->d_mixed[2]);
    q4_hc_combine_kernel<<<8, 256, 0, st>>>(E->d_mtp_res, E->d_facc[2], E->d_lo[2] + 256);

    // 5. MTP Output HC Head -> 248K Q8_0 LM Head -> argmax draft token!
    q4_hc_rmsnorm_kernel<<<4, 256, 0, st>>>(E->d_mtp_res, (const float*)M.hc_head_norm, E->d_xn[2], 1e-6f);
    q8_1_quant_stream(E->d_xn[2], E->d_xq8k[2], E->d_xs8k[2], 8192, st);
    mtp_gemv(M.hc_head_down, (const int32_t*)E->d_xq8k[2], E->d_xs8k[2], E->d_lo[2], 256, 8192);
    q4_hc_scale_silu_kernel<<<1, 256, 0, st>>>(E->d_lo[2], 256, 256);
    q8_1_quant_stream(E->d_lo[2], E->d_xq512[2], E->d_xs512[2], 256, st);
    mtp_gemv(M.hc_head_up, (const int32_t*)E->d_xq512[2], E->d_xs512[2], E->d_gate[2], 8192, 256);
    q4_hc_gate_mean_kernel<<<8, 256, 0, st>>>(E->d_xn[2], E->d_gate[2], E->d_mixed[2]);
    q8_1_quant_stream(E->d_mixed[2], E->d_xq2k[2], E->d_xs2k[2], 2048, st);
    dense_gemv_dispatch(E->output_weight_type, E->output_weight_q8, E->d_mixed[2], (const int32_t*)E->d_xq2k[2], E->d_xs2k[2], E->d_logits, 248320, 2048, st);
    argmax_248k_stream(E->d_logits, 248320, E->d_arg, st);
    cudaGraph_t gr_mtp; cudaStreamEndCapture(st, &gr_mtp);
    cudaGraphInstantiate(&E->g_exec_mtp, gr_mtp, nullptr, nullptr, 0);
    cudaGraphDestroy(gr_mtp);
    cudaGraphLaunch(E->g_exec_mtp, st);
    int32_t draft_tok = 0;
    cudaMemcpyAsync(&draft_tok, E->d_arg, 4, cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);
    return draft_tok;
}

static void glicc_engine_snapshot_state(GliccEngine* E) {
    for (int l = 0; l < E->n_layers; l++) {
        int d = E->layers[l].dev;
        if (!E->layers[l].is_full_attn) {
            cudaSetDevice(d);
            cudaMemcpyAsync(E->d_ssm_S_snap[l],     E->d_ssm_S[l],     (size_t)32 * 128 * 128 * 4, cudaMemcpyDeviceToDevice, E->st[d]);
            cudaMemcpyAsync(E->d_conv_hist_snap[l], E->d_conv_hist[l], (size_t)3 * 8192 * 4,       cudaMemcpyDeviceToDevice, E->st[d]);
        }
    }
    if (E->ple_fd >= 0) {
        cudaSetDevice(0);
        cudaMemcpyAsync(E->d_ple_hist9_snap, E->d_ple_hist9, (size_t)9 * 8192 * 4, cudaMemcpyDeviceToDevice, E->st[0]);
    }
    memcpy(E->tok_hist_snap, E->tok_hist, sizeof(E->tok_hist));
}

static void glicc_engine_restore_state_slot(GliccEngine* E, int slot) {
    for (int l = 0; l < E->n_layers; l++) {
        int d = E->layers[l].dev;
        if (!E->layers[l].is_full_attn) {
            cudaSetDevice(d);
            cudaMemcpyAsync(E->d_ssm_S[l],     E->d_ssm_S_snap4[l][slot],     (size_t)32 * 128 * 128 * 4, cudaMemcpyDeviceToDevice, E->st[d]);
            cudaMemcpyAsync(E->d_conv_hist[l], E->d_conv_hist_snap4[l][slot], (size_t)3 * 8192 * 4,       cudaMemcpyDeviceToDevice, E->st[d]);
        }
    }
    if (E->ple_fd >= 0) {
        cudaSetDevice(0);
        cudaMemcpyAsync(E->d_ple_hist9, E->d_ple_hist9_snap4[slot], (size_t)9 * 8192 * 4, cudaMemcpyDeviceToDevice, E->st[0]);
    }
    memcpy(E->tok_hist, E->tok_hist_snap4[slot], sizeof(E->tok_hist));
    for (int d = 0; d < 3; d++) { cudaSetDevice(d); cudaStreamSynchronize(E->st[d]); }
}

static void glicc_engine_restore_state(GliccEngine* E) {
    for (int l = 0; l < E->n_layers; l++) {
        int d = E->layers[l].dev;
        if (!E->layers[l].is_full_attn) {
            cudaSetDevice(d);
            cudaMemcpyAsync(E->d_ssm_S[l],     E->d_ssm_S_snap[l],     (size_t)32 * 128 * 128 * 4, cudaMemcpyDeviceToDevice, E->st[d]);
            cudaMemcpyAsync(E->d_conv_hist[l], E->d_conv_hist_snap[l], (size_t)3 * 8192 * 4,       cudaMemcpyDeviceToDevice, E->st[d]);
        }
    }
    if (E->ple_fd >= 0) {
        cudaSetDevice(0);
        cudaMemcpyAsync(E->d_ple_hist9, E->d_ple_hist9_snap, (size_t)9 * 8192 * 4, cudaMemcpyDeviceToDevice, E->st[0]);
    }
    memcpy(E->tok_hist, E->tok_hist_snap, sizeof(E->tok_hist));
}


__global__ void q4_mark_seen_kernel(uint8_t* seen, uint8_t* recent_cnt, int32_t* recent64, int slot, int32_t tok) {
    int32_t old = recent64[slot];
    if (old >= 0 && old < 248320 && recent_cnt[old] > 0) recent_cnt[old]--;
    recent64[slot] = tok;
    if (tok >= 0 && tok < 248320) {
        seen[tok] = 1;
        if (recent_cnt[tok] < 255) recent_cnt[tok]++;
    }
}

__global__ void q4_sample_248k_kernel(const float* __restrict__ logits, const uint8_t* __restrict__ seen,
                                      const uint8_t* __restrict__ recent_cnt,
                                      int n, float temp, int top_k, float top_p, float pres_pen, float rep_pen,
                                      uint64_t rng, int32_t* __restrict__ out_tok) {
    int tid = threadIdx.x;
    float best_v = -1e30f;
    int best_i = 0;
    for (int i = tid; i < n; i += 256) {
        float v = logits[i];
        if (pres_pen > 0.0f && seen[i]) v -= pres_pen;
        if (rep_pen > 1.0f && recent_cnt[i] > 0) v = (v > 0.0f) ? (v / rep_pen) : (v * rep_pen);
        if (v > best_v) { best_v = v; best_i = i; }
    }
    __shared__ float sv[256];
    __shared__ int si[256];
    sv[tid] = best_v;
    si[tid] = best_i;
    __syncthreads();
    if (tid == 0) {
        if (temp <= 0.0f || top_k == 1) {
            float mv = sv[0]; int mi = si[0];
            for (int i = 1; i < 256; i++) {
                if (sv[i] > mv) { mv = sv[i]; mi = si[i]; }
            }
            *out_tok = mi;
            return;
        }
        int K = (top_k > 0 && top_k < 64) ? top_k : 64;
        for (int k = 0; k < K; k++) {
            int bi = k;
            float bv = sv[k];
            for (int j = k + 1; j < 256; j++) {
                if (sv[j] > bv) { bv = sv[j]; bi = j; }
            }
            if (bi != k) {
                float tv = sv[k]; sv[k] = sv[bi]; sv[bi] = tv;
                int ti = si[k]; si[k] = si[bi]; si[bi] = ti;
            }
        }
        float max_v = sv[0];
        float inv_t = 1.0f / temp;
        float probs[64];
        float sum = 0.0f;
        for (int k = 0; k < K; k++) {
            probs[k] = expf((sv[k] - max_v) * inv_t);
            sum += probs[k];
        }
        float inv_sum = 1.0f / (sum + 1e-12f);
        float cum = 0.0f;
        int cut = K;
        for (int k = 0; k < K; k++) {
            probs[k] *= inv_sum;
            cum += probs[k];
            if (top_p > 0.0f && top_p < 1.0f && cum >= top_p) { cut = k + 1; break; }
        }
        float renorm = 0.0f;
        for (int k = 0; k < cut; k++) renorm += probs[k];
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        float u = (float)((rng * 2685821657736338717ULL) >> 40) * (1.0f / 16777216.0f) * renorm;
        float acc = 0.0f;
        int chosen = si[0];
        for (int k = 0; k < cut; k++) {
            acc += probs[k];
            if (u <= acc) { chosen = si[k]; break; }
        }
        *out_tok = chosen;
    }
}

extern "C" void glicc_engine_set_vision(GliccEngine* E, const float* embd_f32, int start_pos, int n_tokens) {
    if (!E) return;
    E->h_vis_embd = embd_f32;
    E->vis_start_pos = start_pos;
    E->vis_n_tokens = n_tokens;
}

extern "C" void glicc_engine_set_sampling(GliccEngine* E, float temperature, float top_p, int top_k, float presence_penalty, uint64_t seed) {
    if (!E) return;
    E->s_temp = temperature;
    E->s_top_p = top_p;
    E->s_top_k = top_k;
    E->s_pres_pen = presence_penalty;
    if (seed) {
        E->s_rng = seed;
    } else {
        struct timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        E->s_rng ^= ((uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec) ^ 0x9e3779b97f4a7c15ULL;
        if (E->s_rng == 0) E->s_rng = 0x9e3779b97f4a7c15ULL;
    }
}

__global__ void q4_apply_dry_penalty_kernel(float* __restrict__ logits,
                                            const int32_t* __restrict__ toks,
                                            const float* __restrict__ pens,
                                            int n_dry) {
    int k = threadIdx.x;
    if (k < n_dry) {
        int32_t t = toks[k];
        if (t >= 0 && t < 248320) logits[t] -= pens[k];
    }
}

static inline bool glicc_dry_is_breaker(int32_t tok) {
    // Qwen BPE common sequence breakers: \n (198), \n\n (271), : (25), " (1), * (9)
    return tok == 198 || tok == 271 || tok == 25 || tok == 1 || tok == 9;
}

static inline void glicc_dry_push(GliccEngine* E, int32_t tok) {
    if (E->h_dry_len < 512) {
        E->h_dry_hist[E->h_dry_len++] = tok;
    } else {
        memmove(E->h_dry_hist, E->h_dry_hist + 1, 511 * sizeof(int32_t));
        E->h_dry_hist[511] = tok;
    }
}

static void glicc_dry_apply_stream(GliccEngine* E, float* d_logits, cudaStream_t st) {
    if (E->s_temp <= 0.0f || E->h_dry_len < 3) return;
    const float dry_multiplier = 0.8f;
    const float dry_base = 1.75f;
    const int dry_allowed_length = 2;
    int n = E->h_dry_len;
    int32_t last_tok = E->h_dry_hist[n - 1];
    if (glicc_dry_is_breaker(last_tok)) return;

    int32_t h_toks[64];
    float h_pens[64];
    int n_dry = 0;
    for (int i = n - 2; i >= 0; --i) {
        if (E->h_dry_hist[i] != last_tok) continue;
        int L = 1;
        while (L < 32 && (i - L) >= 0 && (n - 1 - L) >= 0 &&
               E->h_dry_hist[i - L] == E->h_dry_hist[n - 1 - L] &&
               !glicc_dry_is_breaker(E->h_dry_hist[i - L])) {
            L++;
        }
        if (L >= dry_allowed_length) {
            int32_t next_tok = E->h_dry_hist[i + 1];
            float pen = dry_multiplier * powf(dry_base, (float)(L - dry_allowed_length));
            if (pen > 20.0f) pen = 20.0f;
            int found = -1;
            for (int k = 0; k < n_dry; ++k) {
                if (h_toks[k] == next_tok) { found = k; break; }
            }
            if (found >= 0) {
                if (pen > h_pens[found]) h_pens[found] = pen;
            } else if (n_dry < 64) {
                h_toks[n_dry] = next_tok;
                h_pens[n_dry] = pen;
                n_dry++;
            }
        }
    }
    if (n_dry > 0) {
        cudaMemcpyAsync(E->d_dry_toks, h_toks, (size_t)n_dry * sizeof(int32_t), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(E->d_dry_pens, h_pens, (size_t)n_dry * sizeof(float), cudaMemcpyHostToDevice, st);
        q4_apply_dry_penalty_kernel<<<1, 64, 0, st>>>(d_logits, E->d_dry_toks, E->d_dry_pens, n_dry);
    }
}

static int32_t glicc_engine_lm_head(GliccEngine* E, const float* d_res_gpu2) {
    cudaSetDevice(2);
    cudaStream_t st = E->st[2];
    q4_hc_rmsnorm_kernel<<<4, 256, 0, st>>>(d_res_gpu2, (const float*)E->output_hc_norm_f32, E->d_xn[2], 1e-6f);
    if (E->output_hc_is_q8) {
        q8_1_quant_stream(E->d_xn[2], E->d_xq8k[2], E->d_xs8k[2], 8192, st);
        q8_0_gemv_stream(E->output_hc_down_bf16, (const int32_t*)E->d_xq8k[2], E->d_xs8k[2], E->d_lo[2], 256, 8192, st);
        q4_hc_scale_silu_kernel<<<1, 256, 0, st>>>(E->d_lo[2], 256, 256);
        q8_1_quant_stream(E->d_lo[2], E->d_xq512[2], E->d_xs512[2], 256, st);
        q8_0_gemv_stream(E->output_hc_up_bf16, (const int32_t*)E->d_xq512[2], E->d_xs512[2], E->d_gate[2], 8192, 256, st);
    } else {
        q4_bf16_gemv_kernel<<<256, 256, 0, st>>>((const __nv_bfloat16*)E->output_hc_down_bf16, E->d_xn[2], E->d_lo[2], 256, 8192);
        q4_hc_scale_silu_kernel<<<1, 256, 0, st>>>(E->d_lo[2], 256, 256);
        q4_bf16_gemv_kernel<<<8192, 256, 0, st>>>((const __nv_bfloat16*)E->output_hc_up_bf16, E->d_lo[2], E->d_gate[2], 8192, 256);
    }
    q4_hc_gate_mean_kernel<<<8, 256, 0, st>>>(E->d_xn[2], E->d_gate[2], E->d_mixed[2]);
    q8_1_quant_stream(E->d_mixed[2], E->d_xq2k[2], E->d_xs2k[2], 2048, st);
    dense_gemv_dispatch(E->output_weight_type, E->output_weight_q8, E->d_mixed[2], (const int32_t*)E->d_xq2k[2], E->d_xs2k[2], E->d_logits, 248320, 2048, st);
    if (E->s_temp > 0.0f || E->s_pres_pen > 0.0f) {
        if (E->s_temp > 0.0f) glicc_dry_apply_stream(E, E->d_logits, st);
        E->s_rng += 0x9e3779b97f4a7c15ULL;
        q4_sample_248k_kernel<<<1, 256, 0, st>>>(E->d_logits, E->d_seen, E->d_recent_cnt, 248320, E->s_temp, E->s_top_k, E->s_top_p, E->s_pres_pen, 1.15f, E->s_rng, E->d_arg);
    } else {
        argmax_248k_stream(E->d_logits, 248320, E->d_arg, st);
    }
    int32_t tok = 0;
    cudaMemcpyAsync(&tok, E->d_arg, 4, cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);
    q4_mark_seen_kernel<<<1, 1, 0, st>>>(E->d_seen, E->d_recent_cnt, E->d_recent64, (E->recent_pos++) & 127, tok);
    glicc_dry_push(E, tok);
    return tok;
}



static void glicc_engine_lm_head_batch4(GliccEngine* E, const float* d_res_b4, int32_t* out_ver4) {
    cudaSetDevice(2);
    cudaStream_t st = E->st[2];
    for (int t = 0; t < 4; t++) {
        q4_hc_rmsnorm_kernel<<<4, 256, 0, st>>>(d_res_b4 + t*8192, (const float*)E->output_hc_norm_f32, E->b_xn[2] + t*8192, 1e-6f);
        if (E->output_hc_is_q8) {
            q8_1_quant_stream(E->b_xn[2] + t*8192, E->d_xq8k[2], E->d_xs8k[2], 8192, st);
            q8_0_gemv_stream(E->output_hc_down_bf16, (const int32_t*)E->d_xq8k[2], E->d_xs8k[2], E->b_lo[2] + t*256, 256, 8192, st);
            q4_hc_scale_silu_kernel<<<1, 256, 0, st>>>(E->b_lo[2] + t*256, 256, 256);
            q8_1_quant_stream(E->b_lo[2] + t*256, E->d_xq512[2], E->d_xs512[2], 256, st);
            q8_0_gemv_stream(E->output_hc_up_bf16, (const int32_t*)E->d_xq512[2], E->d_xs512[2], E->b_gate[2] + t*8192, 8192, 256, st);
        } else {
            q4_bf16_gemv_kernel<<<256, 256, 0, st>>>((const __nv_bfloat16*)E->output_hc_down_bf16, E->b_xn[2] + t*8192, E->b_lo[2] + t*256, 256, 8192);
            q4_hc_scale_silu_kernel<<<1, 256, 0, st>>>(E->b_lo[2] + t*256, 256, 256);
            q4_bf16_gemv_kernel<<<8192, 256, 0, st>>>((const __nv_bfloat16*)E->output_hc_up_bf16, E->b_lo[2] + t*256, E->b_gate[2] + t*8192, 8192, 256);
        }
        q4_hc_gate_mean_kernel<<<8, 256, 0, st>>>(E->b_xn[2] + t*8192, E->b_gate[2] + t*8192, E->b_mixed[2] + t*2048);
    }
    q8_1_quant_stream(E->b_mixed[2], E->b_xq2k[2], E->b_xs2k[2], 4 * 2048, st);
    dense_gemm_dispatch(2, E->output_weight_type, E->output_weight_q8, E->b_mixed[2], (const int32_t*)E->b_xq2k[2], E->b_xs2k[2], E->d_logits4, 248320, 2048, 4, st);
    for (int t = 0; t < 4; t++) {
        float* lg = E->d_logits4 + (size_t)t * 248320;
        if (E->s_temp > 0.0f || E->s_pres_pen > 0.0f) {
            if (E->s_temp > 0.0f) glicc_dry_apply_stream(E, lg, st);
            E->s_rng += 0x9e3779b97f4a7c15ULL;
            q4_sample_248k_kernel<<<1, 256, 0, st>>>(lg, E->d_seen, E->d_recent_cnt, 248320, E->s_temp, E->s_top_k, E->s_top_p, E->s_pres_pen, 1.15f, E->s_rng, E->d_arg4 + t);
        } else {
            argmax_248k_stream(lg, 248320, E->d_arg4 + t, st);
        }
    }
    cudaMemcpyAsync(out_ver4, E->d_arg4, 16, cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);
}

static int glicc_ngram_draft3(const GliccEngine* E, int pos, int32_t cur_tok, int32_t* out3) {
    if (pos < 5) return 0;
    int start = (pos > 16384) ? (pos - 16384) : 3;
    int32_t p1 = E->cached_tokens[pos - 1];
    int32_t p2 = E->cached_tokens[pos - 2];
    int32_t p3 = E->cached_tokens[pos - 3];
    // 4-gram -> 3-gram -> 2-gram
    for (int i = pos - 4; i >= start; --i) {
        if (E->cached_tokens[i] == cur_tok && E->cached_tokens[i - 1] == p1 && E->cached_tokens[i - 2] == p2 && E->cached_tokens[i - 3] == p3) {
            out3[0] = E->cached_tokens[i + 1]; out3[1] = E->cached_tokens[i + 2]; out3[2] = E->cached_tokens[i + 3];
            return 1;
        }
    }
    for (int i = pos - 4; i >= start; --i) {
        if (E->cached_tokens[i] == cur_tok && E->cached_tokens[i - 1] == p1 && E->cached_tokens[i - 2] == p2) {
            out3[0] = E->cached_tokens[i + 1]; out3[1] = E->cached_tokens[i + 2]; out3[2] = E->cached_tokens[i + 3];
            return 1;
        }
    }
    for (int i = pos - 4; i >= start; --i) {
        if (E->cached_tokens[i] == cur_tok && E->cached_tokens[i - 1] == p1) {
            out3[0] = E->cached_tokens[i + 1]; out3[1] = E->cached_tokens[i + 2]; out3[2] = E->cached_tokens[i + 3];
            return 1;
        }
    }
    return 0;
}

static void glicc_engine_lm_head_batch2(GliccEngine* E, const float* d_res_b2, int32_t* out_ver2) {
    cudaSetDevice(2);
    cudaStream_t st = E->st[2];
    for (int t = 0; t < 2; t++) {
        q4_hc_rmsnorm_kernel<<<4, 256, 0, st>>>(d_res_b2 + t*8192, (const float*)E->output_hc_norm_f32, E->b_xn[2] + t*8192, 1e-6f);
        if (E->output_hc_is_q8) {
            q8_1_quant_stream(E->b_xn[2] + t*8192, E->d_xq8k[2], E->d_xs8k[2], 8192, st);
            q8_0_gemv_stream(E->output_hc_down_bf16, (const int32_t*)E->d_xq8k[2], E->d_xs8k[2], E->b_lo[2] + t*256, 256, 8192, st);
            q4_hc_scale_silu_kernel<<<1, 256, 0, st>>>(E->b_lo[2] + t*256, 256, 256);
            q8_1_quant_stream(E->b_lo[2] + t*256, E->d_xq512[2], E->d_xs512[2], 256, st);
            q8_0_gemv_stream(E->output_hc_up_bf16, (const int32_t*)E->d_xq512[2], E->d_xs512[2], E->b_gate[2] + t*8192, 8192, 256, st);
        } else {
            q4_bf16_gemv_kernel<<<256, 256, 0, st>>>((const __nv_bfloat16*)E->output_hc_down_bf16, E->b_xn[2] + t*8192, E->b_lo[2] + t*256, 256, 8192);
            q4_hc_scale_silu_kernel<<<1, 256, 0, st>>>(E->b_lo[2] + t*256, 256, 256);
            q4_bf16_gemv_kernel<<<8192, 256, 0, st>>>((const __nv_bfloat16*)E->output_hc_up_bf16, E->b_lo[2] + t*256, E->b_gate[2] + t*8192, 8192, 256);
        }
        q4_hc_gate_mean_kernel<<<8, 256, 0, st>>>(E->b_xn[2] + t*8192, E->b_gate[2] + t*8192, E->b_mixed[2] + t*2048);
    }
    q8_1_quant_stream(E->b_mixed[2], E->b_xq2k[2], E->b_xs2k[2], 2 * 2048, st);
    dense_gemm_dispatch(2, E->output_weight_type, E->output_weight_q8, E->b_mixed[2], (const int32_t*)E->b_xq2k[2], E->b_xs2k[2], E->d_logits2, 248320, 2048, 2, st);
    if (E->s_temp > 0.0f || E->s_pres_pen > 0.0f) {
        if (E->s_temp > 0.0f) {
            glicc_dry_apply_stream(E, E->d_logits2, st);
            glicc_dry_apply_stream(E, E->d_logits2 + 248320, st);
        }
        E->s_rng += 0x9e3779b97f4a7c15ULL;
        q4_sample_248k_kernel<<<1, 256, 0, st>>>(E->d_logits2,          E->d_seen, E->d_recent_cnt, 248320, E->s_temp, E->s_top_k, E->s_top_p, E->s_pres_pen, 1.15f, E->s_rng, E->d_arg2);
        E->s_rng += 0x9e3779b97f4a7c15ULL;
        q4_sample_248k_kernel<<<1, 256, 0, st>>>(E->d_logits2 + 248320, E->d_seen, E->d_recent_cnt, 248320, E->s_temp, E->s_top_k, E->s_top_p, E->s_pres_pen, 1.15f, E->s_rng, E->d_arg2 + 1);
    } else {
        argmax_248k_stream(E->d_logits2,          248320, E->d_arg2,     st);
        argmax_248k_stream(E->d_logits2 + 248320, 248320, E->d_arg2 + 1, st);
    }
    cudaMemcpyAsync(out_ver2, E->d_arg2, 8, cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);
    q4_mark_seen_kernel<<<1, 1, 0, st>>>(E->d_seen, E->d_recent_cnt, E->d_recent64, (E->recent_pos++) & 127, out_ver2[0]);
    glicc_dry_push(E, out_ver2[0]);
}


static void glicc_engine_save_ram_ckpt(GliccEngine* E, int len) {
    if (len < 256 || len > E->max_ctx) return;
    int slot = -1;
    for (int s = 0; s < NUM_RAM_CKPT_SLOTS; s++) {
        if (E->ram_ckpts[s].len == len && memcmp(E->ram_ckpts[s].tokens, E->cached_tokens, (size_t)len * 4) == 0) {
            E->ram_ckpts[s].last_used_tick = ++E->ram_ckpt_tick;
            return;
        }
    }
    for (int s = 0; s < NUM_RAM_CKPT_SLOTS; s++) {
        if (E->ram_ckpts[s].len == 0) { slot = s; break; }
        if (slot < 0 || E->ram_ckpts[s].last_used_tick < E->ram_ckpts[slot].last_used_tick) slot = s;
    }
    RamCkptSlot* ck = &E->ram_ckpts[slot];
    for (int l = 0; l < E->n_layers; l++) {
        int d = E->layers[l].dev;
        cudaSetDevice(d);
        if (!E->layers[l].is_full_attn) {
            cudaMemcpy(ck->S[l],    E->d_ssm_S[l],     (size_t)32 * 128 * 128 * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(ck->conv[l], E->d_conv_hist[l], (size_t)3 * 8192 * 4,       cudaMemcpyDeviceToHost);
        } else {
            int np = (len + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE;
            for (int p = 0; p < np; p++) {
                int cnt = (len - p * KV_PAGE_SIZE < KV_PAGE_SIZE) ? (len - p * KV_PAGE_SIZE) : KV_PAGE_SIZE;
                size_t pb = (size_t)cnt * 2 * sizeof(KvQ8Head);
                cudaMemcpy(ck->k[l] + (size_t)p * KV_PAGE_SIZE * 2, E->h_k_pages[l][p], pb, cudaMemcpyDeviceToHost);
                cudaMemcpy(ck->v[l] + (size_t)p * KV_PAGE_SIZE * 2, E->h_v_pages[l][p], pb, cudaMemcpyDeviceToHost);
            }
        }
    }
    if (E->ple_fd >= 0) {
        cudaSetDevice(0);
        cudaMemcpy(ck->ple9, E->d_ple_hist9, (size_t)9 * 8192 * 4, cudaMemcpyDeviceToHost);
    }
    memcpy(ck->tokens, E->cached_tokens, (size_t)len * 4);
    memcpy(ck->tok_hist, E->tok_hist, sizeof(E->tok_hist));
    ck->len = len;
    ck->last_used_tick = ++E->ram_ckpt_tick;
}

static void glicc_engine_restore_ram_ckpt(GliccEngine* E, int slot) {
    RamCkptSlot* ck = &E->ram_ckpts[slot];
    int len = ck->len;
    glicc_kv_ensure_pages(E, len);
    for (int l = 0; l < E->n_layers; l++) {
        int d = E->layers[l].dev;
        cudaSetDevice(d);
        if (!E->layers[l].is_full_attn) {
            cudaMemcpy(E->d_ssm_S[l],     ck->S[l],    (size_t)32 * 128 * 128 * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(E->d_conv_hist[l], ck->conv[l], (size_t)3 * 8192 * 4,       cudaMemcpyHostToDevice);
        } else {
            int np = (len + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE;
            for (int p = 0; p < np; p++) {
                int cnt = (len - p * KV_PAGE_SIZE < KV_PAGE_SIZE) ? (len - p * KV_PAGE_SIZE) : KV_PAGE_SIZE;
                size_t pb = (size_t)cnt * 2 * sizeof(KvQ8Head);
                cudaMemcpy(E->h_k_pages[l][p], ck->k[l] + (size_t)p * KV_PAGE_SIZE * 2, pb, cudaMemcpyHostToDevice);
                cudaMemcpy(E->h_v_pages[l][p], ck->v[l] + (size_t)p * KV_PAGE_SIZE * 2, pb, cudaMemcpyHostToDevice);
            }
        }
    }
    if (E->ple_fd >= 0) {
        cudaSetDevice(0);
        cudaMemcpy(E->d_ple_hist9, ck->ple9, (size_t)9 * 8192 * 4, cudaMemcpyHostToDevice);
    }
    memcpy(E->cached_tokens, ck->tokens, (size_t)len * 4);
    memcpy(E->tok_hist, ck->tok_hist, sizeof(E->tok_hist));
    E->cached_len = len;
    ck->last_used_tick = ++E->ram_ckpt_tick;
}

extern "C" int glicc_engine_generate(GliccEngine* E,
                                     const int32_t* prompt_tokens, int n_prompt,
                                     int max_gen,
                                     glicc_token_cb cb, void* cb_user,
                                     int32_t* out_n_gen, double* out_tps) {
    glicc_engine_capture_graphs(E);
    cudaSetDevice(2);
    cudaMemsetAsync(E->d_seen, 0, 248320, E->st[2]);
    cudaMemsetAsync(E->d_recent_cnt, 0, 248320, E->st[2]);
    cudaMemsetAsync(E->d_recent64, 0xff, 128 * 4, E->st[2]);
    E->recent_pos = 0;
    E->h_dry_len = 0;
    if (n_prompt > E->max_ctx - 16) n_prompt = E->max_ctx - 16;
    if (glicc_kv_ensure_pages(E, n_prompt + 16) != 0) return -1;

    // Exact-prefix continuation check (saves 100% of prefill on multi-turn omp!)
    int start_pos = 0;
    if (E->vis_n_tokens == 0 && E->cached_len > 0 && E->cached_len < n_prompt) {
        int match = 1;
        for (int i = 0; i < E->cached_len; i++) {
            if (E->cached_tokens[i] != prompt_tokens[i]) { match = 0; break; }
        }
        if (match) start_pos = E->cached_len;
    }
    if (E->vis_n_tokens == 0 && start_pos == 0) {
        int best_slot = -1;
        int best_len = 0;
        for (int s = 0; s < NUM_RAM_CKPT_SLOTS; s++) {
            int slen = E->ram_ckpts[s].len;
            if (slen > best_len && slen < n_prompt) {
                if (memcmp(E->ram_ckpts[s].tokens, prompt_tokens, (size_t)slen * 4) == 0) {
                    best_slot = s;
                    best_len = slen;
                }
            }
        }
        if (best_slot >= 0) {
            glicc_engine_restore_ram_ckpt(E, best_slot);
            start_pos = best_len;
            printf("  [PREFIX-CACHE HIT] Restored %d tokens from RAM checkpoint slot %d!\n", start_pos, best_slot);
        }
    }
    if (start_pos == 0) glicc_engine_reset_state(E);

    int cur_tok = prompt_tokens[start_pos];
    int gen_count = 0;
    struct timespec ts0, ts1, ta, tb, tc, td, te;
    double sum_ple = 0, sum_g0 = 0, sum_g1 = 0, sum_g2 = 0;
    int gen_started = 0;

    int total_steps = n_prompt + max_gen;
    if (total_steps > E->max_ctx) total_steps = E->max_ctx;

    // 3-GPU Async Pipelined Prefill (B=256) for all prompt tokens except the last one
    int ckpt_target = (n_prompt >= 256) ? (n_prompt - 16) : 0;
    int ckpt_saved = 0;
    if (ckpt_target > start_pos) {
        int pf_b1 = (ckpt_target - start_pos <= 2048) ? 128 : 256;
        int next_pos = glicc_engine_prefill_pipelined(E, prompt_tokens, start_pos, ckpt_target, pf_b1, cb, cb_user);
        if (next_pos < 0) {
            printf("  [PREFILL ABORTED] Client disconnected during pipelined prefill!\n");
            E->cached_len = 0;
            if (out_n_gen) *out_n_gen = 0;
            if (out_tps) *out_tps = 0.0;
            return 0;
        }
        start_pos = next_pos;
        glicc_engine_save_ram_ckpt(E, start_pos);
        ckpt_saved = 1;
    }
    if (start_pos + 1 < n_prompt) {
        int pf_b2 = (n_prompt - 1 - start_pos <= 2048) ? 128 : 256;
        int next_pos = glicc_engine_prefill_pipelined(E, prompt_tokens, start_pos, n_prompt - 1, pf_b2, cb, cb_user);
        if (next_pos < 0) {
            printf("  [PREFILL ABORTED] Client disconnected during pipelined prefill!\n");
            E->cached_len = 0;
            if (out_n_gen) *out_n_gen = 0;
            if (out_tps) *out_tps = 0.0;
            return 0;
        }
        start_pos = next_pos;
    }
    int mtp_accepts = 0, mtp_trials = 0;
    double mtp_draft_ms = 0.0, mtp_b2_ms = 0.0, mtp_lm2_ms = 0.0;
    const float* last_h_gpu2 = E->d_res[2];
    for (int pos = start_pos; pos < total_steps; pos++) {
        if (pos == n_prompt) { clock_gettime(CLOCK_MONOTONIC, &ts0); gen_started = 1; }
        if (pos < n_prompt) cur_tok = prompt_tokens[pos];
        if (glicc_kv_ensure_pages(E, pos + 4) != 0) break;

        // --- Phase 3 Hybrid: Prompt-Lookup N-Gram (0ms draft) -> blk.40 MTP (1.69ms) -> Fast B=2 Verify (18.8ms) ---
        if (E->has_mtp && pos >= n_prompt && pos + 1 < total_steps) {
            struct timespec m0, m1, m2, m3;
            clock_gettime(CLOCK_MONOTONIC, &m0);
            int32_t draft3[3] = { 0, 0, 0 };
            int32_t draft_tok = glicc_ngram_draft3(E, pos, cur_tok, draft3)
                ? draft3[0]
                : glicc_engine_mtp_draft(E, cur_tok, last_h_gpu2, pos - 1);
            clock_gettime(CLOCK_MONOTONIC, &m1);
            int32_t pair[2] = { cur_tok, draft_tok };
            glicc_engine_prefill_chunk(E, pair - pos, pos, 2);
            clock_gettime(CLOCK_MONOTONIC, &m2);
            int32_t ver_pair[2] = { 0, 0 };
            glicc_engine_lm_head_batch2(E, E->b_res[2], ver_pair);
            clock_gettime(CLOCK_MONOTONIC, &m3);
            mtp_draft_ms += (m1.tv_sec - m0.tv_sec)*1e3 + (m1.tv_nsec - m0.tv_nsec)*1e-6;
            mtp_b2_ms    += (m2.tv_sec - m1.tv_sec)*1e3 + (m2.tv_nsec - m1.tv_nsec)*1e-6;
            mtp_lm2_ms   += (m3.tv_sec - m2.tv_sec)*1e3 + (m3.tv_nsec - m2.tv_nsec)*1e-6;
            int32_t ver1 = ver_pair[0], ver2 = ver_pair[1];
            mtp_trials++;
            if (ver1 == draft_tok) {
                mtp_accepts++;
                last_h_gpu2 = E->b_res[2] + 8192;
                gen_count++;
                if (ver1 == 248044 || ver1 == 248046) break;
                if (cb && cb(ver1, cb_user) == 0) break;
                pos++;
                cur_tok = ver2;
                gen_count++;
                if (ver2 == 248044 || ver2 == 248046) break;
                if (cb && cb(ver2, cb_user) == 0) break;
                continue;
            } else {
                glicc_engine_restore_state(E);
                E->cached_len = pos + 1;
                last_h_gpu2 = E->b_res[2];
                cur_tok = ver1;
                gen_count++;
                if (ver1 == 248044 || ver1 == 248046) break;
                if (cb && cb(ver1, cb_user) == 0) break;
                continue;
            }
        }
        E->cached_tokens[pos] = cur_tok;
        E->cached_len = pos + 1;

        E->tok_hist[2] = E->tok_hist[1]; E->tok_hist[1] = E->tok_hist[0]; E->tok_hist[0] = cur_tok;
        for (int d = 0; d < 3; d++) {
            cudaSetDevice(d);
            cudaMemcpyAsync(E->d_pos[d], &pos, 4, cudaMemcpyHostToDevice, E->st[d]);
        }
        clock_gettime(CLOCK_MONOTONIC, &ta);
        cudaSetDevice(0);
        if (E->ple_fd >= 0) {
            if (E->ple_mmap) ple_lookup_mmap(E->ple_mmap, E->ple.ple_table_type, E->tok_hist[0], E->tok_hist[1], E->tok_hist[2], E->h_ple_emb);
            else ple_lookup_host(E->ple_fd, E->ple.ple_table_file_offset, E->ple.ple_table_type, E->tok_hist[0], E->tok_hist[1], E->tok_hist[2], E->h_ple_emb);
            cudaMemcpyAsync(E->d_ple_emb, E->h_ple_emb, 2048 * 4, cudaMemcpyHostToDevice, E->st[0]);
        }
        clock_gettime(CLOCK_MONOTONIC, &tb);
        token_embd_lookup_dispatch(E->token_embd_type, E->token_embd_q8, cur_tok, E->d_embd[0], 2048, E->st[0]);
        q4_hc_init_kernel<<<8, 256, 0, E->st[0]>>>(E->d_embd[0], E->d_res[0]);
        cudaGraphLaunch(E->g_exec[0], E->st[0]);
        cudaStreamSynchronize(E->st[0]);

        clock_gettime(CLOCK_MONOTONIC, &tc);
        cudaMemcpyPeer(E->d_res[1], 1, E->d_res[0], 0, 8192 * 4);
        cudaSetDevice(1);
        cudaGraphLaunch(E->g_exec[1], E->st[1]);
        cudaStreamSynchronize(E->st[1]);

        clock_gettime(CLOCK_MONOTONIC, &td);
        cudaMemcpyPeer(E->d_res[2], 2, E->d_res[1], 1, 8192 * 4);
        cudaSetDevice(2);
        if (pos < n_prompt - 1) {
            cudaGraphLaunch(E->g_exec_prefill2, E->st[2]);
            cudaStreamSynchronize(E->st[2]);
        } else if (E->s_temp > 0.0f || E->s_pres_pen > 0.0f) {
            cudaGraphLaunch(E->g_exec_prefill2, E->st[2]);
            cur_tok = glicc_engine_lm_head(E, E->d_res[2]);
        } else {
            cudaGraphLaunch(E->g_exec[2], E->st[2]);
            cudaMemcpyAsync(&cur_tok, E->d_arg, 4, cudaMemcpyDeviceToHost, E->st[2]);
            cudaStreamSynchronize(E->st[2]);
        }

        last_h_gpu2 = E->d_res[2];
        if (pos >= n_prompt - 1) {
            gen_count++;
            if (cur_tok == 248044 || cur_tok == 248046) break;
            if (cb && cb(cur_tok, cb_user) == 0) break;
        }
    }
    clock_gettime(CLOCK_MONOTONIC, &ts1);
    double sec = gen_started ? ((ts1.tv_sec - ts0.tv_sec) + (ts1.tv_nsec - ts0.tv_nsec) * 1e-9) : 0.0;
    if (gen_count > 1) printf("  [PROFILE/tok] ple=%.2f ms | gpu0=%.2f ms | gpu1=%.2f ms | gpu2=%.2f ms | total=%.2f ms\n", sum_ple/(gen_count-1), sum_g0/(gen_count-1), sum_g1/(gen_count-1), sum_g2/(gen_count-1), (sum_ple+sum_g0+sum_g1+sum_g2)/(gen_count-1));
    *out_n_gen = gen_count;
    if (mtp_trials > 0) { printf("  [MTP blk.40] accept=%d/%d (%.1f%%) | draft=%.2fms b2_layers=%.2fms lm2=%.2fms total=%.2fms\n", mtp_accepts, mtp_trials, 100.0*mtp_accepts/mtp_trials, mtp_draft_ms/mtp_trials, mtp_b2_ms/mtp_trials, mtp_lm2_ms/mtp_trials, (mtp_draft_ms+mtp_b2_ms+mtp_lm2_ms)/mtp_trials); fflush(stdout); }
    *out_tps = (sec > 1e-6 && gen_count > 1) ? ((double)(gen_count - 1) / sec) : 0.0;
    return 0;
}
