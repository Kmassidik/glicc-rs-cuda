#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdio.h>
#include <stdint.h>
#include <math.h>

__global__ void rmsnorm_f32_kernel(const float* __restrict__ x,
                                   const float* __restrict__ w,
                                   float* __restrict__ out,
                                   int n, float eps) {
    __shared__ float ssum;
    float local = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = x[i];
        local += v * v;
    }
    unsigned mask = 0xffffffff;
    for (int offset = 16; offset > 0; offset >>= 1)
        local += __shfl_down_sync(mask, local, offset);
    if (threadIdx.x == 0) ssum = 0.0f;
    __syncthreads();
    if ((threadIdx.x & 31) == 0) atomicAdd(&ssum, local);
    __syncthreads();
    float inv_rms = rsqrtf(ssum / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        out[i] = x[i] * inv_rms * w[i];
    }
}

struct __attribute__((packed)) block_iq4_xs {
    uint16_t d;
    uint16_t scales_h;
    uint8_t  scales_l[4];
    uint8_t  qs[128];
};

__device__ __forceinline__ int32_t unpack4_shfl_lo(uint32_t p, int32_t lut_reg) {
    uint32_t b0 = (uint32_t)(uint8_t)__shfl_sync(0xffffffff, lut_reg, (p >>  0) & 0xFu);
    uint32_t b1 = (uint32_t)(uint8_t)__shfl_sync(0xffffffff, lut_reg, (p >>  8) & 0xFu);
    uint32_t b2 = (uint32_t)(uint8_t)__shfl_sync(0xffffffff, lut_reg, (p >> 16) & 0xFu);
    uint32_t b3 = (uint32_t)(uint8_t)__shfl_sync(0xffffffff, lut_reg, (p >> 24) & 0xFu);
    return (int32_t)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

__device__ __forceinline__ int32_t unpack4_shfl_hi(uint32_t p, int32_t lut_reg) {
    uint32_t b0 = (uint32_t)(uint8_t)__shfl_sync(0xffffffff, lut_reg, (p >>  4) & 0xFu);
    uint32_t b1 = (uint32_t)(uint8_t)__shfl_sync(0xffffffff, lut_reg, (p >> 12) & 0xFu);
    uint32_t b2 = (uint32_t)(uint8_t)__shfl_sync(0xffffffff, lut_reg, (p >> 20) & 0xFu);
    uint32_t b3 = (uint32_t)(uint8_t)__shfl_sync(0xffffffff, lut_reg, (p >> 28) & 0xFu);
    return (int32_t)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

// v6: 4 rows/warp + pre-issued __ldg uint2 loads (ILP latency hiding) + __shfl_sync warp LUT + __dp4a
__global__ void __launch_bounds__(128, 4)
iq4xs_gemv_sm86_v6(const block_iq4_xs* __restrict__ W,
                   const int32_t* __restrict__ x_q8,
                   const float* __restrict__ x_scales,
                   float* __restrict__ y,
                   int rows, int nb_per_row,
                   const int32_t* __restrict__ d_exp_idx = nullptr,
                   int k_slot = 0) {
    if (d_exp_idx) W += (size_t)d_exp_idx[k_slot] * (size_t)rows * (size_t)nb_per_row;
    extern __shared__ int32_t smem[];
    int xq_words = nb_per_row * 64;
    int xs_floats = nb_per_row * 8;
    int32_t* s_xq = smem;
    float*   s_xs = reinterpret_cast<float*>(smem + xq_words);

    for (int i = threadIdx.x; i < xq_words; i += blockDim.x) s_xq[i] = x_q8[i];
    for (int i = threadIdx.x; i < xs_floats; i += blockDim.x) s_xs[i] = x_scales[i];
    __syncthreads();

    int lane = threadIdx.x & 31;
    const int8_t init[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
    int32_t lut_reg = (int32_t)init[lane & 15];

    int base_row = (blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32)) * 4;
    if (base_row >= rows) return;

    int blk_in_warp = lane >> 2;
    int sub_pair    = lane & 3;

    const block_iq4_xs* r[4];
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        int rr = base_row + k;
        r[k] = W + (size_t)(rr < rows ? rr : base_row) * nb_per_row;
    }

    float acc[4] = {0.f, 0.f, 0.f, 0.f};

    for (int b_base = 0; b_base < nb_per_row; b_base += 8) { int b_raw = b_base + blk_in_warp; int b = (b_raw < nb_per_row) ? b_raw : 0;
        float d[4];
        uint16_t sh[4];
        uint8_t  sl[4];
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            const block_iq4_xs* bk = r[k] + b;
            d[k]  = __half2float(*reinterpret_cast<const __half*>(&bk->d));
            sh[k] = __ldg(&bk->scales_h);
            sl[k] = __ldg(&bk->scales_l[sub_pair]);
        }

        #pragma unroll
        for (int s = 0; s < 2; s++) {
            int ib = sub_pair * 2 + s;
            float xs = s_xs[b * 8 + ib];
            const int32_t* xq = s_xq + (b * 8 + ib) * 8;
            int32_t x0 = xq[0], x1 = xq[1], x2 = xq[2], x3 = xq[3];
            int32_t x4 = xq[4], x5 = xq[5], x6 = xq[6], x7 = xq[7];

            // Pre-issue all 4 rows' 128-bit weight loads together (hides GDDR6 latency!)
            uint2 q0[4], q1[4];
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                const uint2* pk = reinterpret_cast<const uint2*>((r[k] + b)->qs + ib * 16);
                q0[k] = __ldg(pk);
                q1[k] = __ldg(pk + 1);
            }

            #pragma unroll
            for (int k = 0; k < 4; k++) {
                int ls = ((sl[k] >> (s * 4)) & 0xF) | (((sh[k] >> (2 * ib)) & 0x3) << 4);
                float dl = d[k] * (float)(ls - 32) * xs;
                int32_t isum = 0;
                isum = __dp4a(unpack4_shfl_lo(q0[k].x, lut_reg), x0, isum);
                isum = __dp4a(unpack4_shfl_hi(q0[k].x, lut_reg), x4, isum);
                isum = __dp4a(unpack4_shfl_lo(q0[k].y, lut_reg), x1, isum);
                isum = __dp4a(unpack4_shfl_hi(q0[k].y, lut_reg), x5, isum);
                isum = __dp4a(unpack4_shfl_lo(q1[k].x, lut_reg), x2, isum);
                isum = __dp4a(unpack4_shfl_hi(q1[k].x, lut_reg), x6, isum);
                isum = __dp4a(unpack4_shfl_lo(q1[k].y, lut_reg), x3, isum);
                isum = __dp4a(unpack4_shfl_hi(q1[k].y, lut_reg), x7, isum);
                if (b_raw < nb_per_row) acc[k] += dl * (float)isum;
            }
        }
    }

    unsigned mask = 0xffffffff;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        #pragma unroll
        for (int k = 0; k < 4; k++) acc[k] += __shfl_down_sync(mask, acc[k], off);
    }
    if (lane == 0) {
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            if (base_row + k < rows) y[base_row + k] = acc[k];
        }
    }
}

extern "C" int glicc_probe_gpus() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) return -1;
    printf("[glicc-rs-cuda] Detected %d CUDA GPU(s):\n", count);
    for (int i = 0; i < count; i++) {
        cudaDeviceProp p;
        cudaGetDeviceProperties(&p, i);
        cudaSetDevice(i);
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        printf("  GPU %d: %s | sm_%d%d | %d SMs | %.2f / %.2f GiB free\n",
               i, p.name, p.major, p.minor, p.multiProcessorCount,
               free_b / 1073741824.0, total_b / 1073741824.0);
    }
    return count;
}

extern "C" float glicc_test_rmsnorm(int dev_id, int hidden) {
    cudaSetDevice(dev_id);
    size_t bytes = hidden * sizeof(float);
    float *h_x = (float*)malloc(bytes), *h_w = (float*)malloc(bytes), *h_o = (float*)malloc(bytes);
    for (int i = 0; i < hidden; i++) { h_x[i] = 1.5f; h_w[i] = 2.0f; }
    float *d_x, *d_w, *d_o;
    cudaMalloc(&d_x, bytes); cudaMalloc(&d_w, bytes); cudaMalloc(&d_o, bytes);
    cudaMemcpy(d_x, h_x, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, h_w, bytes, cudaMemcpyHostToDevice);
    rmsnorm_f32_kernel<<<1, 256>>>(d_x, d_w, d_o, hidden, 1e-6f);
    cudaMemcpy(h_o, d_o, bytes, cudaMemcpyDeviceToHost);
    float out0 = h_o[0];
    cudaFree(d_x); cudaFree(d_w); cudaFree(d_o);
    free(h_x); free(h_w); free(h_o);
    return out0;
}

extern "C" double glicc_bench_iq4xs_gemv(int dev_id, int rows, int cols, int iters) {
    cudaSetDevice(dev_id);
    int nb = cols / 256;
    size_t w_bytes = (size_t)rows * nb * sizeof(block_iq4_xs);
    size_t xq_bytes = (size_t)cols;
    size_t xs_bytes = (size_t)(cols / 32) * sizeof(float);
    size_t y_bytes = (size_t)rows * sizeof(float);
    size_t smem_bytes = xq_bytes + xs_bytes;

    block_iq4_xs* d_w = nullptr;
    int32_t* d_xq = nullptr;
    float *d_xs = nullptr, *d_y = nullptr;
    if (cudaMalloc(&d_w, w_bytes) != cudaSuccess) return -1.0;
    cudaMalloc(&d_xq, xq_bytes);
    cudaMalloc(&d_xs, xs_bytes);
    cudaMalloc(&d_y, y_bytes);
    cudaMemset(d_w, 0x33, w_bytes);
    cudaMemset(d_xq, 0x01, xq_bytes);
    cudaMemset(d_xs, 0x00, xs_bytes);

    int warps_per_blk = 4;
    int threads = warps_per_blk * 32;
    int rows_per_blk = warps_per_blk * 4;
    int blocks = (rows + rows_per_blk - 1) / rows_per_blk;

    iq4xs_gemv_sm86_v6<<<blocks, threads, smem_bytes>>>(d_w, d_xq, d_xs, d_y, rows, nb);
    cudaDeviceSynchronize();

    cudaEvent_t t0, t1;
    cudaEventCreate(&t0); cudaEventCreate(&t1);
    cudaEventRecord(t0);
    for (int i = 0; i < iters; i++) {
        iq4xs_gemv_sm86_v6<<<blocks, threads, smem_bytes>>>(d_w, d_xq, d_xs, d_y, rows, nb);
    }
    cudaEventRecord(t1);
    cudaEventSynchronize(t1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, t0, t1);

    cudaEventDestroy(t0); cudaEventDestroy(t1);
    cudaFree(d_w); cudaFree(d_xq); cudaFree(d_xs); cudaFree(d_y);

    double total_gb = (double)(w_bytes + xq_bytes + xs_bytes + y_bytes) * iters / 1e9;
    return total_gb / (ms / 1e3);
}

// v7: 16-byte-aligned repacked 4-bit (Q4_0 planar) -> LDG.E.128 (uint4) + pure INT32 bitmask + __dp4a (ZERO SHFL, ZERO LUT!)
__global__ void __launch_bounds__(128, 4)
q4_repacked_gemv_sm86_v7(const uint4* __restrict__ W_q4,
                         const float* __restrict__ W_scales,
                         const int32_t* __restrict__ x_q8,
                         const float* __restrict__ x_scales,
                         float* __restrict__ y,
                         int rows, int cols) {
    extern __shared__ int32_t smem[];
    int xq_words = cols / 4;
    int xs_floats = cols / 32;
    int32_t* s_xq = smem;
    float*   s_xs = reinterpret_cast<float*>(smem + xq_words);

    for (int i = threadIdx.x; i < xq_words; i += blockDim.x) s_xq[i] = x_q8[i];
    for (int i = threadIdx.x; i < xs_floats; i += blockDim.x) s_xs[i] = x_scales[i];
    __syncthreads();

    int lane = threadIdx.x & 31;
    int base_row = (blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32)) * 4;
    if (base_row >= rows) return;

    int q4_per_row = cols / 32; // each uint4 = 16 bytes = 32 x 4-bit weights
    const uint4* r[4];
    const float* rs[4];
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        int rr = base_row + k < rows ? base_row + k : base_row;
        r[k]  = W_q4 + (size_t)rr * q4_per_row;
        rs[k] = W_scales + (size_t)rr * q4_per_row;
    }

    float acc[4] = {0.f, 0.f, 0.f, 0.f};

    for (int g = lane; g < q4_per_row; g += 32) {
        float xs = s_xs[g];
        const int32_t* xq = s_xq + g * 8;
        int32_t x0 = xq[0], x1 = xq[1], x2 = xq[2], x3 = xq[3];
        int32_t x4 = xq[4], x5 = xq[5], x6 = xq[6], x7 = xq[7];

        // Pre-issue all 4 rows' 128-bit LDG.E.128 weight loads together!
        uint4 q[4];
        float ws[4];
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            q[k]  = __ldg(r[k] + g);
            ws[k] = __ldg(rs[k] + g);
        }

        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int32_t isum = 0;
            // Pure INT32 pipe: 2 ops per 8 weights -> ZERO SHFL, ZERO LUT!
            isum = __dp4a((int32_t)(q[k].x & 0x0F0F0F0Fu) - 0x08080808, x0, isum);
            isum = __dp4a((int32_t)((q[k].x >> 4) & 0x0F0F0F0Fu) - 0x08080808, x4, isum);
            isum = __dp4a((int32_t)(q[k].y & 0x0F0F0F0Fu) - 0x08080808, x1, isum);
            isum = __dp4a((int32_t)((q[k].y >> 4) & 0x0F0F0F0Fu) - 0x08080808, x5, isum);
            isum = __dp4a((int32_t)(q[k].z & 0x0F0F0F0Fu) - 0x08080808, x2, isum);
            isum = __dp4a((int32_t)((q[k].z >> 4) & 0x0F0F0F0Fu) - 0x08080808, x6, isum);
            isum = __dp4a((int32_t)(q[k].w & 0x0F0F0F0Fu) - 0x08080808, x3, isum);
            isum = __dp4a((int32_t)((q[k].w >> 4) & 0x0F0F0F0Fu) - 0x08080808, x7, isum);
            acc[k] += (ws[k] * xs) * (float)isum;
        }
    }

    unsigned mask = 0xffffffff;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        #pragma unroll
        for (int k = 0; k < 4; k++) acc[k] += __shfl_down_sync(mask, acc[k], off);
    }
    if (lane == 0) {
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            if (base_row + k < rows) y[base_row + k] = acc[k];
        }
    }
}

extern "C" double glicc_bench_q4_v7(int dev_id, int rows, int cols, int iters) {
    cudaSetDevice(dev_id);
    size_t w_bytes  = (size_t)rows * (cols / 2);          // 4-bit packed (16-byte aligned!)
    size_t ws_bytes = (size_t)rows * (cols / 32) * sizeof(float);
    size_t xq_bytes = (size_t)cols;
    size_t xs_bytes = (size_t)(cols / 32) * sizeof(float);
    size_t y_bytes  = (size_t)rows * sizeof(float);
    size_t smem_bytes = xq_bytes + xs_bytes;

    uint4* d_w = nullptr;
    float *d_ws = nullptr, *d_xs = nullptr, *d_y = nullptr;
    int32_t* d_xq = nullptr;
    if (cudaMalloc(&d_w, w_bytes) != cudaSuccess) return -1.0;
    cudaMalloc(&d_ws, ws_bytes);
    cudaMalloc(&d_xq, xq_bytes);
    cudaMalloc(&d_xs, xs_bytes);
    cudaMalloc(&d_y, y_bytes);
    cudaMemset(d_w, 0x55, w_bytes);
    cudaMemset(d_ws, 0x00, ws_bytes);
    cudaMemset(d_xq, 0x01, xq_bytes);
    cudaMemset(d_xs, 0x00, xs_bytes);

    int warps_per_blk = 4;
    int threads = warps_per_blk * 32;
    int rows_per_blk = warps_per_blk * 4;
    int blocks = (rows + rows_per_blk - 1) / rows_per_blk;

    q4_repacked_gemv_sm86_v7<<<blocks, threads, smem_bytes>>>(d_w, d_ws, d_xq, d_xs, d_y, rows, cols);
    cudaDeviceSynchronize();

    cudaEvent_t t0, t1;
    cudaEventCreate(&t0); cudaEventCreate(&t1);
    cudaEventRecord(t0);
    for (int i = 0; i < iters; i++) {
        q4_repacked_gemv_sm86_v7<<<blocks, threads, smem_bytes>>>(d_w, d_ws, d_xq, d_xs, d_y, rows, cols);
    }
    cudaEventRecord(t1);
    cudaEventSynchronize(t1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, t0, t1);

    cudaEventDestroy(t0); cudaEventDestroy(t1);
    cudaFree(d_w); cudaFree(d_ws); cudaFree(d_xq); cudaFree(d_xs); cudaFree(d_y);

    double total_gb = (double)(w_bytes + ws_bytes + xq_bytes + xs_bytes + y_bytes) * iters / 1e9;
    return total_gb / (ms / 1e3);
}

// ============================================================================
// M1 EXIT GATE:
// 1. Real Q8_0 sm_86 GEMV kernel (384 / 912 tensors in Bartowski IQ4_XS GGUF!)
//    GGML block_q8_0: 32 int8 weights + 1 fp16 scale d = 34 bytes
// 2. CPU f32 reference numerical verifiers for v6 (IQ4_XS), v7 (Planar Q4), Q8_0
// ============================================================================
struct __attribute__((packed)) block_q8_0 {
    uint16_t d;
    int8_t   qs[32];
};

__global__ void __launch_bounds__(128, 4)
q8_0_gemv_sm86_kernel(const block_q8_0* __restrict__ W,
                      const int32_t* __restrict__ x_q8,
                      const float* __restrict__ x_scales,
                      float* __restrict__ y,
                      int rows, int nb_per_row) {
    extern __shared__ int32_t smem[];
    int xq_words = nb_per_row * 8;
    int32_t* s_xq = smem;
    float*   s_xs = reinterpret_cast<float*>(smem + xq_words);

    for (int i = threadIdx.x; i < xq_words; i += blockDim.x) s_xq[i] = x_q8[i];
    for (int i = threadIdx.x; i < nb_per_row; i += blockDim.x) s_xs[i] = x_scales[i];
    __syncthreads();

    int lane = threadIdx.x & 31;
    int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    if (row >= rows) return;

    const block_q8_0* r = W + (size_t)row * nb_per_row;
    float acc = 0.0f;
    for (int b = lane; b < nb_per_row; b += 32) {
        const block_q8_0* blk = r + b;
        float d = __half2float(*reinterpret_cast<const __half*>(&blk->d)) * s_xs[b];
        // block_q8_0 is 34 bytes (2-byte aligned) -> load via uint16_t pairs!
        const uint16_t* w16 = reinterpret_cast<const uint16_t*>(blk->qs);
        const int32_t* xq = s_xq + b * 8;
        int32_t isum = 0;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            int32_t w4 = (int32_t)((uint32_t)w16[2*i] | ((uint32_t)w16[2*i + 1] << 16));
            isum = __dp4a(w4, xq[i], isum);
        }
        acc += d * (float)isum;
    }
    unsigned mask = 0xffffffff;
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(mask, acc, off);
    if (lane == 0) y[row] = acc;
}

extern "C" double glicc_verify_v6_iq4xs(int dev_id, int rows, int cols) {
    cudaSetDevice(dev_id);
    int nb = cols / 256;
    size_t w_bytes = (size_t)rows * nb * sizeof(block_iq4_xs);
    size_t xq_bytes = (size_t)cols;
    size_t xs_bytes = (size_t)(cols / 32) * sizeof(float);
    size_t y_bytes = (size_t)rows * sizeof(float);

    block_iq4_xs* h_w = (block_iq4_xs*)malloc(w_bytes);
    int8_t* h_xq = (int8_t*)malloc(xq_bytes);
    float* h_xs = (float*)malloc(xs_bytes);
    float* h_y_gpu = (float*)malloc(y_bytes);
    float* h_y_cpu = (float*)malloc(y_bytes);

    uint32_t rng = 123456789u;
    auto next_u32 = [&]() { rng = rng * 1664525u + 1013904223u; return rng; };
    for (int i = 0; i < cols; i++) h_xq[i] = (int8_t)((int)(next_u32() % 21) - 10);
    for (int i = 0; i < cols / 32; i++) h_xs[i] = 0.01f * (float)((next_u32() % 9) + 1);

    const int8_t lut[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
    for (int r = 0; r < rows; r++) {
        float acc = 0.0f;
        for (int b = 0; b < nb; b++) {
            block_iq4_xs& blk = h_w[(size_t)r * nb + b];
            __half dh = __float2half(0.002f * (float)((next_u32() % 7) + 1));
            blk.d = *reinterpret_cast<uint16_t*>(&dh);
            float d = __half2float(dh);
            blk.scales_h = (uint16_t)(next_u32() & 0xFFFFu);
            for (int k = 0; k < 4; k++) blk.scales_l[k] = (uint8_t)(next_u32() & 0xFFu);
            for (int k = 0; k < 128; k++) blk.qs[k] = (uint8_t)(next_u32() & 0xFFu);

            for (int ib = 0; ib < 8; ib++) {
                int ls = ((blk.scales_l[ib >> 1] >> ((ib & 1) * 4)) & 0xF)
                       | (((blk.scales_h >> (2 * ib)) & 0x3) << 4);
                float dl = d * (float)(ls - 32) * h_xs[b * 8 + ib];
                int32_t isum = 0;
                for (int j = 0; j < 16; j++) {
                    uint8_t byte = blk.qs[ib * 16 + j];
                    isum += (int32_t)lut[byte & 0xF] * (int32_t)h_xq[b * 256 + ib * 32 + j];
                    isum += (int32_t)lut[byte >> 4]  * (int32_t)h_xq[b * 256 + ib * 32 + 16 + j];
                }
                acc += dl * (float)isum;
            }
        }
        h_y_cpu[r] = acc;
    }

    block_iq4_xs* d_w; int32_t* d_xq; float *d_xs, *d_y;
    cudaMalloc(&d_w, w_bytes); cudaMalloc(&d_xq, xq_bytes);
    cudaMalloc(&d_xs, xs_bytes); cudaMalloc(&d_y, y_bytes);
    cudaMemcpy(d_w, h_w, w_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_xq, h_xq, xq_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_xs, h_xs, xs_bytes, cudaMemcpyHostToDevice);

    int blocks = (rows + 15) / 16;
    iq4xs_gemv_sm86_v6<<<blocks, 128, xq_bytes + xs_bytes>>>(d_w, d_xq, d_xs, d_y, rows, nb);
    cudaMemcpy(h_y_gpu, d_y, y_bytes, cudaMemcpyDeviceToHost);

    double max_err = 0.0;
    for (int r = 0; r < rows; r++) {
        double e = fabs((double)h_y_gpu[r] - (double)h_y_cpu[r]);
        if (e > max_err) max_err = e;
    }
    cudaFree(d_w); cudaFree(d_xq); cudaFree(d_xs); cudaFree(d_y);
    free(h_w); free(h_xq); free(h_xs); free(h_y_gpu); free(h_y_cpu);
    return max_err;
}

extern "C" double glicc_bench_and_verify_q8_0(int dev_id, int rows, int cols, int iters, double* out_max_err) {
    cudaSetDevice(dev_id);
    int nb = cols / 32;
    size_t w_bytes = (size_t)rows * nb * sizeof(block_q8_0);
    size_t xq_bytes = (size_t)cols;
    size_t xs_bytes = (size_t)nb * sizeof(float);
    size_t y_bytes = (size_t)rows * sizeof(float);

    block_q8_0* h_w = (block_q8_0*)malloc(w_bytes);
    int8_t* h_xq = (int8_t*)malloc(xq_bytes);
    float* h_xs = (float*)malloc(xs_bytes);
    float* h_y_gpu = (float*)malloc(y_bytes);

    uint32_t rng = 987654321u;
    auto next_u32 = [&]() { rng = rng * 1664525u + 1013904223u; return rng; };
    for (int i = 0; i < cols; i++) h_xq[i] = (int8_t)((int)(next_u32() % 21) - 10);
    for (int i = 0; i < nb; i++) h_xs[i] = 0.01f * (float)((next_u32() % 9) + 1);
    for (size_t i = 0; i < (size_t)rows * nb; i++) {
        __half dh = __float2half(0.005f * (float)((next_u32() % 7) + 1));
        h_w[i].d = *reinterpret_cast<uint16_t*>(&dh);
        for (int j = 0; j < 32; j++) h_w[i].qs[j] = (int8_t)((int)(next_u32() % 21) - 10);
    }

    block_q8_0* d_w; int32_t* d_xq; float *d_xs, *d_y;
    cudaMalloc(&d_w, w_bytes); cudaMalloc(&d_xq, xq_bytes);
    cudaMalloc(&d_xs, xs_bytes); cudaMalloc(&d_y, y_bytes);
    cudaMemcpy(d_w, h_w, w_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_xq, h_xq, xq_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_xs, h_xs, xs_bytes, cudaMemcpyHostToDevice);

    int blocks = (rows + 3) / 4;
    q8_0_gemv_sm86_kernel<<<blocks, 128, xq_bytes + xs_bytes>>>(d_w, d_xq, d_xs, d_y, rows, nb);
    cudaMemcpy(h_y_gpu, d_y, y_bytes, cudaMemcpyDeviceToHost);

    // Verify first 64 rows on CPU
    double max_err = 0.0;
    for (int r = 0; r < (rows < 64 ? rows : 64); r++) {
        float acc = 0.0f;
        for (int b = 0; b < nb; b++) {
            const block_q8_0& blk = h_w[(size_t)r * nb + b];
            float d = __half2float(*reinterpret_cast<const __half*>(&blk.d)) * h_xs[b];
            int32_t isum = 0;
            for (int j = 0; j < 32; j++) isum += (int32_t)blk.qs[j] * (int32_t)h_xq[b * 32 + j];
            acc += d * (float)isum;
        }
        double e = fabs((double)h_y_gpu[r] - (double)acc);
        if (e > max_err) max_err = e;
    }
    *out_max_err = max_err;

    cudaEvent_t t0, t1;
    cudaEventCreate(&t0); cudaEventCreate(&t1);
    cudaEventRecord(t0);
    for (int i = 0; i < iters; i++) {
        q8_0_gemv_sm86_kernel<<<blocks, 128, xq_bytes + xs_bytes>>>(d_w, d_xq, d_xs, d_y, rows, nb);
    }
    cudaEventRecord(t1);
    cudaEventSynchronize(t1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, t0, t1);

    cudaEventDestroy(t0); cudaEventDestroy(t1);
    cudaFree(d_w); cudaFree(d_xq); cudaFree(d_xs); cudaFree(d_y);
    free(h_w); free(h_xq); free(h_xs); free(h_y_gpu);

    double total_gb = (double)(w_bytes + xq_bytes + xs_bytes + y_bytes) * iters / 1e9;
    return total_gb / (ms / 1e3);
}

// ============================================================================
// M2: On-the-fly Q8_1 Activation Quantizer (32 floats -> 32 int8 + 1 f32 scale)
//     + Real GGUF tensor upload & execution gate
// ============================================================================
__global__ void quantize_f32_to_q8_1_kernel(const float* __restrict__ x,
                                            int8_t* __restrict__ x_q8,
                                            float* __restrict__ x_scales,
                                            int n) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    int base = b * 32;
    if (base >= n) return;
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; i++) {
        float v = fabsf(x[base + i]);
        if (v > amax) amax = v;
    }
    float d = amax / 127.0f;
    float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    x_scales[b] = d;
    #pragma unroll
    for (int i = 0; i < 32; i++) {
        int q = __float2int_rn(x[base + i] * id);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        x_q8[base + i] = (int8_t)q;
    }
}

extern "C" double glicc_run_real_q8_0_tensor(int dev_id, const void* host_w, int rows, int cols, float* out0) {
    cudaSetDevice(dev_id);
    int nb = cols / 32;
    size_t w_bytes = (size_t)rows * nb * sizeof(block_q8_0);
    size_t x_bytes = (size_t)cols * sizeof(float);
    size_t xq_bytes = (size_t)cols;
    size_t xs_bytes = (size_t)nb * sizeof(float);
    size_t y_bytes = (size_t)rows * sizeof(float);

    float* h_x = (float*)malloc(x_bytes);
    for (int i = 0; i < cols; i++) h_x[i] = 0.01f * (float)((i % 17) - 8);

    block_q8_0* d_w; float *d_x, *d_xs, *d_y; int8_t* d_xq;
    if (cudaMalloc(&d_w, w_bytes) != cudaSuccess) { free(h_x); return -1.0; }
    cudaMalloc(&d_x, x_bytes); cudaMalloc(&d_xq, xq_bytes);
    cudaMalloc(&d_xs, xs_bytes); cudaMalloc(&d_y, y_bytes);
    cudaMemcpy(d_w, host_w, w_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x, x_bytes, cudaMemcpyHostToDevice);

    quantize_f32_to_q8_1_kernel<<<(nb + 63) / 64, 64>>>(d_x, d_xq, d_xs, cols);
    int blocks = (rows + 3) / 4;
    q8_0_gemv_sm86_kernel<<<blocks, 128, xq_bytes + xs_bytes>>>(d_w, (const int32_t*)d_xq, d_xs, d_y, rows, nb);

    float h_y0 = 0.0f;
    cudaMemcpy(&h_y0, d_y, sizeof(float), cudaMemcpyDeviceToHost);
    *out0 = h_y0;

    // CPU reference for row 0
    const block_q8_0* r0 = (const block_q8_0*)host_w;
    double cpu_y0 = 0.0;
    for (int b = 0; b < nb; b++) {
        float wd = __half2float(*reinterpret_cast<const __half*>(&r0[b].d));
        for (int j = 0; j < 32; j++) {
            cpu_y0 += (double)(wd * (float)r0[b].qs[j]) * (double)h_x[b * 32 + j];
        }
    }

    cudaFree(d_w); cudaFree(d_x); cudaFree(d_xq); cudaFree(d_xs); cudaFree(d_y);
    free(h_x);
    return fabs((double)h_y0 - cpu_y0);
}

// ============================================================================
// M2.2: Real IQ4_XS MoE Expert Verification + Pinned Engram DMA Staging
// ============================================================================
extern "C" double glicc_run_real_iq4xs_expert(int dev_id, const void* host_expert_w, int rows, int cols, float* out0) {
    cudaSetDevice(dev_id);
    int nb = cols / 256;
    size_t w_bytes = (size_t)rows * nb * sizeof(block_iq4_xs);
    size_t x_bytes = (size_t)cols * sizeof(float);
    size_t xq_bytes = (size_t)cols;
    size_t xs_bytes = (size_t)(cols / 32) * sizeof(float);
    size_t y_bytes = (size_t)rows * sizeof(float);

    float* h_x = (float*)malloc(x_bytes);
    for (int i = 0; i < cols; i++) h_x[i] = 0.02f * (float)((i % 13) - 6);

    block_iq4_xs* d_w; float *d_x, *d_xs, *d_y; int8_t* d_xq;
    if (cudaMalloc(&d_w, w_bytes) != cudaSuccess) { free(h_x); return -1.0; }
    cudaMalloc(&d_x, x_bytes); cudaMalloc(&d_xq, xq_bytes);
    cudaMalloc(&d_xs, xs_bytes); cudaMalloc(&d_y, y_bytes);
    cudaMemcpy(d_w, host_expert_w, w_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x, x_bytes, cudaMemcpyHostToDevice);

    int nb_q8 = cols / 32;
    quantize_f32_to_q8_1_kernel<<<(nb_q8 + 63) / 64, 64>>>(d_x, d_xq, d_xs, cols);
    int blocks = (rows + 15) / 16;
    iq4xs_gemv_sm86_v6<<<blocks, 128, xq_bytes + xs_bytes>>>(d_w, (const int32_t*)d_xq, d_xs, d_y, rows, nb);

    float h_y0 = 0.0f;
    cudaMemcpy(&h_y0, d_y, sizeof(float), cudaMemcpyDeviceToHost);
    *out0 = h_y0;

    // CPU f32 reference for row 0
    const int8_t lut[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
    const block_iq4_xs* r0 = (const block_iq4_xs*)host_expert_w;
    double cpu_y0 = 0.0;
    for (int b = 0; b < nb; b++) {
        float d = __half2float(*reinterpret_cast<const __half*>(&r0[b].d));
        for (int ib = 0; ib < 8; ib++) {
            int ls = ((r0[b].scales_l[ib >> 1] >> ((ib & 1) * 4)) & 0xF)
                   | (((r0[b].scales_h >> (2 * ib)) & 0x3) << 4);
            float dl = d * (float)(ls - 32);
            for (int j = 0; j < 16; j++) {
                uint8_t byte = r0[b].qs[ib * 16 + j];
                cpu_y0 += (double)(dl * (float)lut[byte & 0xF]) * (double)h_x[b * 256 + ib * 32 + j];
                cpu_y0 += (double)(dl * (float)lut[byte >> 4])  * (double)h_x[b * 256 + ib * 32 + 16 + j];
            }
        }
    }

    cudaFree(d_w); cudaFree(d_x); cudaFree(d_xq); cudaFree(d_xs); cudaFree(d_y);
    free(h_x);
    return fabs((double)h_y0 - cpu_y0);
}

extern "C" double glicc_bench_engram_dma_us(int dev_id, int rows_per_tok, int row_bytes, int iters) {
    cudaSetDevice(dev_id);
    size_t total = (size_t)rows_per_tok * row_bytes;
    void* h_pinned = nullptr;
    void* d_dst = nullptr;
    cudaMallocHost(&h_pinned, total);
    cudaMalloc(&d_dst, total);
    memset(h_pinned, 0x42, total);
    cudaStream_t st;
    cudaStreamCreate(&st);

    cudaMemcpyAsync(d_dst, h_pinned, total, cudaMemcpyHostToDevice, st);
    cudaStreamSynchronize(st);

    cudaEvent_t t0, t1;
    cudaEventCreate(&t0); cudaEventCreate(&t1);
    cudaEventRecord(t0, st);
    for (int i = 0; i < iters; i++) {
        cudaMemcpyAsync(d_dst, h_pinned, total, cudaMemcpyHostToDevice, st);
    }
    cudaEventRecord(t1, st);
    cudaEventSynchronize(t1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, t0, t1);

    cudaEventDestroy(t0); cudaEventDestroy(t1);
    cudaStreamDestroy(st);
    cudaFree(d_dst); cudaFreeHost(h_pinned);
    return (ms * 1000.0) / iters; // microseconds per token
}

extern "C" void iq4xs_gemv_v6_launch(int dev, const void* W, const int32_t* xq, const float* xs, float* y, int rows, int cols) {
    int nb = cols / 256;
    size_t smem = (size_t)cols + (size_t)(cols / 32) * sizeof(float);
    int blocks = (rows + 15) / 16;
    iq4xs_gemv_sm86_v6<<<blocks, 128, smem>>>((const block_iq4_xs*)W, xq, xs, y, rows, nb);
}

extern "C" void q8_0_gemv_launch(int dev, const void* W, const int32_t* xq, const float* xs, float* y, int rows, int cols) {
    int nb = cols / 32;
    size_t smem = (size_t)cols + (size_t)nb * sizeof(float);
    int blocks = (rows + 3) / 4;
    q8_0_gemv_sm86_kernel<<<blocks, 128, smem>>>((const block_q8_0*)W, xq, xs, y, rows, nb);
}

extern "C" void q8_1_quant_launch(int dev, const float* x, int8_t* xq, float* xs, int n) {
    int nb = n / 32;
    quantize_f32_to_q8_1_kernel<<<(nb + 63) / 64, 64>>>(x, xq, xs, n);
}

extern "C" void iq4xs_gemv_v6_stream(const void* W, const int32_t* xq, const float* xs, float* y, int rows, int cols, cudaStream_t st) {
    int nb = cols / 256;
    size_t smem = (size_t)cols + (size_t)(cols / 32) * sizeof(float);
    int blocks = (rows + 15) / 16;
    iq4xs_gemv_sm86_v6<<<blocks, 128, smem, st>>>((const block_iq4_xs*)W, xq, xs, y, rows, nb);
}

extern "C" void iq4xs_gemv_v6_indirect_stream(const void* W_base, const int32_t* d_exp_idx, int k_slot,
                                              const int32_t* xq, const float* xs, float* y, int rows, int cols, cudaStream_t st) {
    int nb = cols / 256;
    size_t smem = (size_t)cols + (size_t)(cols / 32) * sizeof(float);
    int blocks = (rows + 15) / 16;
    iq4xs_gemv_sm86_v6<<<blocks, 128, smem, st>>>((const block_iq4_xs*)W_base, xq, xs, y, rows, nb, d_exp_idx, k_slot);
}

__global__ void __launch_bounds__(128, 4)
iq4xs_gemv_sm86_v6_top8(const block_iq4_xs* __restrict__ W_base,
                        const int32_t* __restrict__ d_exp_idx,
                        const int32_t* __restrict__ x_q8_base,
                        const float* __restrict__ x_scales_base,
                        float* __restrict__ y_base,
                        int rows, int nb_per_row, int x_batched) {
    int k = blockIdx.y;
    int e = d_exp_idx[k];
    const block_iq4_xs* W = W_base + (size_t)e * (size_t)rows * (size_t)nb_per_row;
    const int32_t* x_q8 = x_batched ? (x_q8_base + (size_t)k * (size_t)nb_per_row * 64) : x_q8_base;
    const float* x_scales = x_batched ? (x_scales_base + (size_t)k * (size_t)nb_per_row * 8) : x_scales_base;
    float* y = y_base + (size_t)k * (size_t)rows;

    extern __shared__ int32_t smem[];
    int xq_words = nb_per_row * 64;
    int xs_floats = nb_per_row * 8;
    int32_t* s_xq = smem;
    float*   s_xs = reinterpret_cast<float*>(smem + xq_words);

    for (int i = threadIdx.x; i < xq_words; i += blockDim.x) s_xq[i] = x_q8[i];
    for (int i = threadIdx.x; i < xs_floats; i += blockDim.x) s_xs[i] = x_scales[i];
    __syncthreads();

    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    int base_row = blockIdx.x * 16 + warp_id * 4;
    if (base_row >= rows) return;

    __shared__ int8_t kvalues_iq4nl[16];
    if (threadIdx.x < 16) {
        const int8_t init_lut[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
        kvalues_iq4nl[threadIdx.x] = init_lut[threadIdx.x];
    }
    __syncthreads();
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int n_iter = (nb_per_row + 31) >> 5;
    for (int it = 0; it < n_iter; it++) {
        int b_raw = it * 32 + lane;
        int b_safe = (b_raw < nb_per_row) ? b_raw : 0;
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            int row = base_row + r;
            if (row < rows) {
                const block_iq4_xs* blk = W + (size_t)row * nb_per_row + b_safe;
                float d_super = __half2float(*reinterpret_cast<const __half*>(&blk->d));
                uint16_t sh = blk->scales_h;
                const uint8_t* sl = blk->scales_l;
                const uint2* qs2 = reinterpret_cast<const uint2*>(blk->qs);
                float row_sum = 0.0f;
                #pragma unroll
                for (int ib = 0; ib < 8; ib++) {
                    int ls = ((sl[ib >> 1] >> ((ib & 1) * 4)) & 0x0f) | (((sh >> (2 * ib)) & 0x03) << 4);
                    float dl = d_super * (float)(ls - 32) * s_xs[b_safe * 8 + ib];
                    uint2 q01 = qs2[ib * 2 + 0];
                    uint2 q23 = qs2[ib * 2 + 1];
                    const int32_t* xq = s_xq + b_safe * 64 + ib * 8;
                    int32_t isum = 0;
                    uint32_t words[4] = { q01.x, q01.y, q23.x, q23.y };
                    #pragma unroll
                    for (int w = 0; w < 4; w++) {
                        uint32_t qv = words[w];
                        int32_t lo = (int32_t)(uint8_t)kvalues_iq4nl[qv & 0x0f]
                                   | ((int32_t)(uint8_t)kvalues_iq4nl[(qv >> 8) & 0x0f] << 8)
                                   | ((int32_t)(uint8_t)kvalues_iq4nl[(qv >> 16) & 0x0f] << 16)
                                   | ((int32_t)(uint8_t)kvalues_iq4nl[(qv >> 24) & 0x0f] << 24);
                        int32_t hi = (int32_t)(uint8_t)kvalues_iq4nl[(qv >> 4) & 0x0f]
                                   | ((int32_t)(uint8_t)kvalues_iq4nl[(qv >> 12) & 0x0f] << 8)
                                   | ((int32_t)(uint8_t)kvalues_iq4nl[(qv >> 20) & 0x0f] << 16)
                                   | ((int32_t)(uint8_t)kvalues_iq4nl[(qv >> 28) & 0x0f] << 24);
                        isum = __dp4a(lo, xq[w], isum);
                        isum = __dp4a(hi, xq[w + 4], isum);
                    }
                    row_sum += dl * (float)isum;
                }
                if (b_raw < nb_per_row) acc[r] += row_sum;
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; r++) {
        float v = acc[r];
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        if (lane == 0 && (base_row + r) < rows) y[base_row + r] = v;
    }
}


__global__ void __launch_bounds__(128, 4)
iq4xs_gemv_sm86_cols512_top8(const block_iq4_xs* __restrict__ W_base,
                             const int32_t* __restrict__ d_exp_idx,
                             const int32_t* __restrict__ x_q8_base,
                             const float* __restrict__ x_scales_base,
                             float* __restrict__ y_base,
                             int rows) {
    int k = blockIdx.y;
    int e = d_exp_idx[k];
    const block_iq4_xs* W = W_base + (size_t)e * (size_t)rows * 2;
    const int32_t* x_q8 = x_q8_base + (size_t)k * 128;
    const float* x_scales = x_scales_base + (size_t)k * 16;
    float* y = y_base + (size_t)k * (size_t)rows;

    __shared__ int32_t s_xq[128];
    __shared__ float   s_xs[16];
    __shared__ int8_t  s_lut[16];
    s_xq[threadIdx.x] = x_q8[threadIdx.x];
    if (threadIdx.x < 16) {
        s_xs[threadIdx.x] = x_scales[threadIdx.x];
        const int8_t init_lut[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
        s_lut[threadIdx.x] = init_lut[threadIdx.x];
    }
    __syncthreads();

    // 128 threads = 64 rows per block (2 threads per row: b = threadIdx.x & 1)
    int row = blockIdx.x * 64 + (threadIdx.x >> 1);
    int b   = threadIdx.x & 1;
    if (row >= rows) return;

    const block_iq4_xs* blk = W + (size_t)row * 2 + b;
    float d_super = __half2float(*reinterpret_cast<const __half*>(&blk->d));
    uint16_t sh = blk->scales_h;
    const uint8_t* sl = blk->scales_l;
    const uint2* qs2 = reinterpret_cast<const uint2*>(blk->qs);
    float acc = 0.0f;
    #pragma unroll
    for (int ib = 0; ib < 8; ib++) {
        int ls = ((sl[ib >> 1] >> ((ib & 1) * 4)) & 0x0f) | (((sh >> (2 * ib)) & 0x03) << 4);
        float dl = d_super * (float)(ls - 32) * s_xs[b * 8 + ib];
        uint2 q01 = qs2[ib * 2 + 0];
        uint2 q23 = qs2[ib * 2 + 1];
        const int32_t* xq = s_xq + b * 64 + ib * 8;
        int32_t isum = 0;
        uint32_t words[4] = { q01.x, q01.y, q23.x, q23.y };
        #pragma unroll
        for (int w = 0; w < 4; w++) {
            uint32_t qv = words[w];
            int32_t lo = (int32_t)(uint8_t)s_lut[qv & 0x0f]
                       | ((int32_t)(uint8_t)s_lut[(qv >> 8) & 0x0f] << 8)
                       | ((int32_t)(uint8_t)s_lut[(qv >> 16) & 0x0f] << 16)
                       | ((int32_t)(uint8_t)s_lut[(qv >> 24) & 0x0f] << 24);
            int32_t hi = (int32_t)(uint8_t)s_lut[(qv >> 4) & 0x0f]
                       | ((int32_t)(uint8_t)s_lut[(qv >> 12) & 0x0f] << 8)
                       | ((int32_t)(uint8_t)s_lut[(qv >> 20) & 0x0f] << 16)
                       | ((int32_t)(uint8_t)s_lut[(qv >> 28) & 0x0f] << 24);
            isum = __dp4a(lo, xq[w], isum);
            isum = __dp4a(hi, xq[w + 4], isum);
        }
        acc += dl * (float)isum;
    }
    acc += __shfl_down_sync(0xffffffff, acc, 1);
    if (b == 0) y[row] = acc;
}


__global__ void __launch_bounds__(128, 4)
iq4xs_gemv_sm86_cols2048_top8(const block_iq4_xs* __restrict__ W_base,
                              const int32_t* __restrict__ d_exp_idx,
                              const int32_t* __restrict__ x_q8,
                              const float* __restrict__ x_scales,
                              float* __restrict__ y_base,
                              int rows) {
    int k = blockIdx.y;
    int e = d_exp_idx[k];
    const block_iq4_xs* W = W_base + (size_t)e * (size_t)rows * 8;
    float* y = y_base + (size_t)k * (size_t)rows;

    __shared__ int32_t s_xq[512];
    __shared__ float   s_xs[64];
    __shared__ int8_t  s_lut[16];
    for (int i = threadIdx.x; i < 512; i += 128) s_xq[i] = x_q8[i];
    if (threadIdx.x < 64) s_xs[threadIdx.x] = x_scales[threadIdx.x];
    if (threadIdx.x < 16) {
        const int8_t init_lut[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
        s_lut[threadIdx.x] = init_lut[threadIdx.x];
    }
    __syncthreads();

    // 128 threads = 16 rows per block (8 threads per row: b = threadIdx.x & 7)
    int row = blockIdx.x * 16 + (threadIdx.x >> 3);
    int b   = threadIdx.x & 7;
    if (row >= rows) return;

    const block_iq4_xs* blk = W + (size_t)row * 8 + b;
    float d_super = __half2float(*reinterpret_cast<const __half*>(&blk->d));
    uint16_t sh = blk->scales_h;
    const uint8_t* sl = blk->scales_l;
    const uint2* qs2 = reinterpret_cast<const uint2*>(blk->qs);
    float acc = 0.0f;
    #pragma unroll
    for (int ib = 0; ib < 8; ib++) {
        int ls = ((sl[ib >> 1] >> ((ib & 1) * 4)) & 0x0f) | (((sh >> (2 * ib)) & 0x03) << 4);
        float dl = d_super * (float)(ls - 32) * s_xs[b * 8 + ib];
        uint2 q01 = qs2[ib * 2 + 0];
        uint2 q23 = qs2[ib * 2 + 1];
        const int32_t* xq = s_xq + b * 64 + ib * 8;
        int32_t isum = 0;
        uint32_t words[4] = { q01.x, q01.y, q23.x, q23.y };
        #pragma unroll
        for (int w = 0; w < 4; w++) {
            uint32_t qv = words[w];
            int32_t lo = (int32_t)(uint8_t)s_lut[qv & 0x0f]
                       | ((int32_t)(uint8_t)s_lut[(qv >> 8) & 0x0f] << 8)
                       | ((int32_t)(uint8_t)s_lut[(qv >> 16) & 0x0f] << 16)
                       | ((int32_t)(uint8_t)s_lut[(qv >> 24) & 0x0f] << 24);
            int32_t hi = (int32_t)(uint8_t)s_lut[(qv >> 4) & 0x0f]
                       | ((int32_t)(uint8_t)s_lut[(qv >> 12) & 0x0f] << 8)
                       | ((int32_t)(uint8_t)s_lut[(qv >> 20) & 0x0f] << 16)
                       | ((int32_t)(uint8_t)s_lut[(qv >> 28) & 0x0f] << 24);
            isum = __dp4a(lo, xq[w], isum);
            isum = __dp4a(hi, xq[w + 4], isum);
        }
        acc += dl * (float)isum;
    }
    acc += __shfl_down_sync(0xffffffff, acc, 4);
    acc += __shfl_down_sync(0xffffffff, acc, 2);
    acc += __shfl_down_sync(0xffffffff, acc, 1);
    if (b == 0) y[row] = acc;
}

extern "C" void iq4xs_gemv_v6_top8_stream(const void* W_base, const int32_t* d_exp_idx,
                                          const int32_t* xq, const float* xs, float* y,
                                          int rows, int cols, int x_batched, cudaStream_t st) {
    if (cols == 512 && x_batched) {
        dim3 grid((rows + 63) / 64, 8);
        iq4xs_gemv_sm86_cols512_top8<<<grid, 128, 0, st>>>((const block_iq4_xs*)W_base, d_exp_idx, xq, xs, y, rows);
        return;
    }
    if (false && cols == 2048 && !x_batched) {
        dim3 grid((rows + 15) / 16, 8);
        iq4xs_gemv_sm86_cols2048_top8<<<grid, 128, 0, st>>>((const block_iq4_xs*)W_base, d_exp_idx, xq, xs, y, rows);
        return;
    }
    int nb = cols / 256;
    size_t smem = (size_t)cols + (size_t)(cols / 32) * sizeof(float);
    dim3 grid((rows + 15) / 16, 8);
    iq4xs_gemv_sm86_v6_top8<<<grid, 128, smem, st>>>((const block_iq4_xs*)W_base, d_exp_idx, xq, xs, y, rows, nb, x_batched);
}


__global__ void __launch_bounds__(128, 4)
q8_0_gemv_sm86_cols256(const block_q8_0* __restrict__ W, const int32_t* __restrict__ x_q8,
                       const float* __restrict__ x_scales, float* __restrict__ y, int rows) {
    __shared__ int32_t s_xq[64];
    __shared__ float   s_xs[8];
    if (threadIdx.x < 64) s_xq[threadIdx.x] = x_q8[threadIdx.x];
    if (threadIdx.x < 8)  s_xs[threadIdx.x] = x_scales[threadIdx.x];
    __syncthreads();
    int row = blockIdx.x * 16 + (threadIdx.x >> 3);
    int b   = threadIdx.x & 7;
    if (row >= rows) return;
    const block_q8_0* blk = W + (size_t)row * 8 + b;
    float d = __half2float(*reinterpret_cast<const __half*>(&blk->d)) * s_xs[b];
    const uint16_t* w16 = reinterpret_cast<const uint16_t*>(blk->qs);
    const int32_t* xq = s_xq + b * 8;
    int32_t isum = 0;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        int32_t w4 = (int32_t)((uint32_t)w16[2*i] | ((uint32_t)w16[2*i + 1] << 16));
        isum = __dp4a(w4, xq[i], isum);
    }
    float acc = d * (float)isum;
    acc += __shfl_down_sync(0xffffffff, acc, 4);
    acc += __shfl_down_sync(0xffffffff, acc, 2);
    acc += __shfl_down_sync(0xffffffff, acc, 1);
    if (b == 0) y[row] = acc;
}

extern "C" void q8_0_gemv_stream(const void* W, const int32_t* xq, const float* xs, float* y, int rows, int cols, cudaStream_t st) {
    if (cols == 256) {
        q8_0_gemv_sm86_cols256<<<(rows + 15) / 16, 128, 0, st>>>((const block_q8_0*)W, xq, xs, y, rows);
        return;
    }
    int nb = cols / 32;
    size_t smem = (size_t)cols + (size_t)nb * sizeof(float);
    int blocks = (rows + 3) / 4;
    q8_0_gemv_sm86_kernel<<<blocks, 128, smem, st>>>((const block_q8_0*)W, xq, xs, y, rows, nb);
}

extern "C" void q8_1_quant_stream(const float* x, int8_t* xq, float* xs, int n, cudaStream_t st) {
    int nb = n / 32;
    quantize_f32_to_q8_1_kernel<<<(nb + 63) / 64, 64, 0, st>>>(x, xq, xs, n);
}

// Step 3: Token Embedding Q8_0 Row Lookup (dequantizes row  of token_embd.weight [2048, 248320] into f32[2048])
__global__ void token_embd_q8_0_lookup_kernel(const block_q8_0* __restrict__ embd_w,
                                              int tok_id, float* __restrict__ out, int embd) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= embd) return;
    int nb_per_row = embd / 32;
    int b = i / 32;
    int j = i & 31;
    const block_q8_0* blk = embd_w + (size_t)tok_id * nb_per_row + b;
    float d = __half2float(*reinterpret_cast<const __half*>(&blk->d));
    out[i] = d * (float)blk->qs[j];
}

// Fast 1-block GPU argmax over 248,320 logits
__global__ void argmax_f32_kernel(const float* __restrict__ logits, int n, int32_t* __restrict__ out_id) {
    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];
    int tid = threadIdx.x;
    float best_v = -1e30f;
    int32_t best_i = 0;
    for (int i = tid; i < n; i += 256) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off && s_val[tid + off] > s_val[tid]) {
            s_val[tid] = s_val[tid + off];
            s_idx[tid] = s_idx[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0) *out_id = s_idx[0];
}

extern "C" void token_embd_lookup_stream(const void* embd_w, int tok_id, float* out, int embd, cudaStream_t st) {
    token_embd_q8_0_lookup_kernel<<<(embd + 255) / 256, 256, 0, st>>>((const block_q8_0*)embd_w, tok_id, out, embd);
}

extern "C" void argmax_248k_stream(const float* logits, int n, int32_t* out_id, cudaStream_t st) {
    argmax_f32_kernel<<<1, 256, 0, st>>>(logits, n, out_id);
}


__global__ void q8_0_gemm_batch16_sm86_kernel(const block_q8_0* __restrict__ W,
                                              const int32_t* __restrict__ x_q8_batch,
                                              const float* __restrict__ x_scales_batch,
                                              float* __restrict__ y_batch,
                                              int rows, int nb_per_row, int B) {
    // 4 warps = 4 rows per block; each warp reads row W[row] ONCE and accumulates B outputs!
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;

    const block_q8_0* r = W + (size_t)row * nb_per_row;
    int xq_stride = nb_per_row * 8;
    float acc[16];
    #pragma unroll
    for (int t = 0; t < 16; t++) acc[t] = 0.0f;

    for (int b = lane; b < nb_per_row; b += 32) {
        const block_q8_0* blk = r + b;
        float wd = __half2float(*reinterpret_cast<const __half*>(&blk->d));
        const uint16_t* w16 = reinterpret_cast<const uint16_t*>(blk->qs);
        int32_t w4[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            w4[i] = (int32_t)((uint32_t)w16[2*i] | ((uint32_t)w16[2*i + 1] << 16));
        }
        for (int t = 0; t < B; t++) {
            const int32_t* xq = x_q8_batch + (size_t)t * xq_stride + b * 8;
            float d = wd * x_scales_batch[(size_t)t * nb_per_row + b];
            int32_t isum = 0;
            #pragma unroll
            for (int i = 0; i < 8; i++) isum = __dp4a(w4[i], xq[i], isum);
            acc[t] += d * (float)isum;
        }
    }
    for (int t = 0; t < B; t++) {
        float v = acc[t];
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        if (lane == 0) y_batch[(size_t)t * rows + row] = v;
    }
}

__global__ void __launch_bounds__(128)
q8_0_gemm_batch2_sm86_kernel(const block_q8_0* __restrict__ W,
                             const int32_t* __restrict__ x_q8_batch,
                             const float* __restrict__ x_scales_batch,
                             float* __restrict__ y_batch,
                             int rows, int nb_per_row) {
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;

    const block_q8_0* r = W + (size_t)row * nb_per_row;
    int xq_stride = nb_per_row * 8;
    const int32_t* xq0_base = x_q8_batch;
    const int32_t* xq1_base = x_q8_batch + xq_stride;
    const float* xs0_base = x_scales_batch;
    const float* xs1_base = x_scales_batch + nb_per_row;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = lane; b < nb_per_row; b += 32) {
        const block_q8_0* blk = r + b;
        float wd = __half2float(*reinterpret_cast<const __half*>(&blk->d));
        const uint16_t* w16 = reinterpret_cast<const uint16_t*>(blk->qs);
        int32_t isum0 = 0, isum1 = 0;
        const int32_t* xq0 = xq0_base + b * 8;
        const int32_t* xq1 = xq1_base + b * 8;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            int32_t wv = (int32_t)((uint32_t)w16[2*i] | ((uint32_t)w16[2*i + 1] << 16));
            isum0 = __dp4a(wv, xq0[i], isum0);
            isum1 = __dp4a(wv, xq1[i], isum1);
        }
        acc0 += wd * xs0_base[b] * (float)isum0;
        acc1 += wd * xs1_base[b] * (float)isum1;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xffffffff, acc0, off);
        acc1 += __shfl_down_sync(0xffffffff, acc1, off);
    }
    if (lane == 0) {
        y_batch[row] = acc0;
        y_batch[(size_t)rows + row] = acc1;
    }
}

extern "C" void q8_0_gemm_batch_stream(const void* W, const int32_t* xq_batch, const float* xs_batch,
                                       float* y_batch, int rows, int cols, int B, cudaStream_t st) {
    int nb = cols / 32;
    int blocks = (rows + 3) / 4;
    if (B == 2) {
        q8_0_gemm_batch2_sm86_kernel<<<blocks, 128, 0, st>>>((const block_q8_0*)W, xq_batch, xs_batch, y_batch, rows, nb);
    } else {
        q8_0_gemm_batch16_sm86_kernel<<<blocks, 128, 0, st>>>((const block_q8_0*)W, xq_batch, xs_batch, y_batch, rows, nb, B);
    }
}


__global__ void __launch_bounds__(128, 4)
iq4xs_gemv_sm86_v6_top8_batch(const block_iq4_xs* __restrict__ W_base,
                              const int32_t* __restrict__ d_exp_idx_b, // [B, 8]
                              const int32_t* __restrict__ x_q8_base,
                              const float* __restrict__ x_scales_base,
                              float* __restrict__ y_base,
                              int rows, int nb_per_row, int x_per_tk) {
    int tk = blockIdx.y; // 0 .. 8*B - 1
    int t  = tk >> 3;
    int e  = d_exp_idx_b[tk];
    int match_tk = -1;
    if (gridDim.y == 16) {
        if (tk >= 8) {
            for (int j = 0; j < 8; ++j) {
                if (d_exp_idx_b[j] == e) return; // handled in single pass by token 0's CTA j
            }
        } else {
            for (int j = 8; j < 16; ++j) {
                if (d_exp_idx_b[j] == e) { match_tk = j; break; }
            }
        }
    }
    const block_iq4_xs* W = W_base + (size_t)e * (size_t)rows * (size_t)nb_per_row;
    int x_idx = x_per_tk ? tk : t;
    const int32_t* x_q8 = x_q8_base + (size_t)x_idx * (size_t)nb_per_row * 64;
    const float* x_scales = x_scales_base + (size_t)x_idx * (size_t)nb_per_row * 8;
    float* y = y_base + (size_t)tk * (size_t)rows;

    extern __shared__ int32_t smem[];
    int xq_words = nb_per_row * 64;
    int xs_floats = nb_per_row * 8;
    int32_t* s_xq = smem;
    float*   s_xs = reinterpret_cast<float*>(smem + xq_words);
    int32_t* s_xq1 = smem + xq_words + xs_floats;
    float*   s_xs1 = reinterpret_cast<float*>(s_xq1 + xq_words);
    for (int i = threadIdx.x; i < xq_words; i += blockDim.x) s_xq[i] = x_q8[i];
    for (int i = threadIdx.x; i < xs_floats; i += blockDim.x) s_xs[i] = x_scales[i];
    if (match_tk >= 0) {
        int x_idx1 = x_per_tk ? match_tk : (match_tk >> 3);
        const int32_t* x_q8_1 = x_q8_base + (size_t)x_idx1 * (size_t)nb_per_row * 64;
        const float* x_scales_1 = x_scales_base + (size_t)x_idx1 * (size_t)nb_per_row * 8;
        for (int i = threadIdx.x; i < xq_words; i += blockDim.x) s_xq1[i] = x_q8_1[i];
        for (int i = threadIdx.x; i < xs_floats; i += blockDim.x) s_xs1[i] = x_scales_1[i];
    }
    __shared__ int8_t s_lut[16];
    if (threadIdx.x < 16) {
        const int8_t init_lut[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
        s_lut[threadIdx.x] = init_lut[threadIdx.x];
    }
    __syncthreads();

    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    int base_row = blockIdx.x * 16 + warp_id * 4;
    if (base_row >= rows) return;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int n_iter = (nb_per_row + 31) >> 5;
    for (int it = 0; it < n_iter; it++) {
        int b_raw = it * 32 + lane;
        int b_safe = (b_raw < nb_per_row) ? b_raw : 0;
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            int row = base_row + r;
            if (row < rows) {
                const block_iq4_xs* blk = W + (size_t)row * nb_per_row + b_safe;
                float d_super = __half2float(*reinterpret_cast<const __half*>(&blk->d));
                uint16_t sh = blk->scales_h;
                const uint8_t* sl = blk->scales_l;
                const uint2* qs2 = reinterpret_cast<const uint2*>(blk->qs);
                float row_sum = 0.0f, row_sum1 = 0.0f;
                #pragma unroll
                for (int ib = 0; ib < 8; ib++) {
                    int ls = ((sl[ib >> 1] >> ((ib & 1) * 4)) & 0x0f) | (((sh >> (2 * ib)) & 0x03) << 4);
                    float dw = d_super * (float)(ls - 32);
                    uint2 q01 = qs2[ib * 2 + 0];
                    uint2 q23 = qs2[ib * 2 + 1];
                    const int32_t* xq = s_xq + b_safe * 64 + ib * 8;
                    const int32_t* xq1 = s_xq1 + b_safe * 64 + ib * 8;
                    int32_t isum = 0, isum1 = 0;
                    uint32_t words[4] = { q01.x, q01.y, q23.x, q23.y };
                    #pragma unroll
                    for (int w = 0; w < 4; w++) {
                        uint32_t qv = words[w];
                        int32_t lo = (int32_t)(uint8_t)s_lut[qv & 0x0f]
                                   | ((int32_t)(uint8_t)s_lut[(qv >> 8) & 0x0f] << 8)
                                   | ((int32_t)(uint8_t)s_lut[(qv >> 16) & 0x0f] << 16)
                                   | ((int32_t)(uint8_t)s_lut[(qv >> 24) & 0x0f] << 24);
                        int32_t hi = (int32_t)(uint8_t)s_lut[(qv >> 4) & 0x0f]
                                   | ((int32_t)(uint8_t)s_lut[(qv >> 12) & 0x0f] << 8)
                                   | ((int32_t)(uint8_t)s_lut[(qv >> 20) & 0x0f] << 16)
                                   | ((int32_t)(uint8_t)s_lut[(qv >> 28) & 0x0f] << 24);
                        isum = __dp4a(lo, xq[w], isum);
                        isum = __dp4a(hi, xq[w + 4], isum);
                        if (match_tk >= 0) {
                            isum1 = __dp4a(lo, xq1[w], isum1);
                            isum1 = __dp4a(hi, xq1[w + 4], isum1);
                        }
                    }
                    row_sum += dw * s_xs[b_safe * 8 + ib] * (float)isum;
                    if (match_tk >= 0) row_sum1 += dw * s_xs1[b_safe * 8 + ib] * (float)isum1;
                }
                if (b_raw < nb_per_row) {
                    acc[r] += row_sum;
                    if (match_tk >= 0) acc1[r] += row_sum1;
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; r++) {
        float v = acc[r];
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        if (lane == 0 && (base_row + r) < rows) y[base_row + r] = v;
        if (match_tk >= 0) {
            float v1 = acc1[r];
            for (int off = 16; off > 0; off >>= 1) v1 += __shfl_down_sync(0xffffffff, v1, off);
            if (lane == 0 && (base_row + r) < rows) y_base[(size_t)match_tk * rows + base_row + r] = v1;
        }
    }
}

__global__ void __launch_bounds__(128, 4)
iq4xs_gemv_sm86_cols512_top8_batch(const block_iq4_xs* __restrict__ W_base,
                                   const int32_t* __restrict__ d_exp_idx_b,
                                   const int32_t* __restrict__ x_q8_base,
                                   const float* __restrict__ x_scales_base,
                                   float* __restrict__ y_base,
                                   int rows) {
    int tk = blockIdx.y;
    int e = d_exp_idx_b[tk];
    const block_iq4_xs* W = W_base + (size_t)e * (size_t)rows * 2;
    const int32_t* x_q8 = x_q8_base + (size_t)tk * 128;
    const float* x_scales = x_scales_base + (size_t)tk * 16;
    float* y = y_base + (size_t)tk * (size_t)rows;

    __shared__ int32_t s_xq[128];
    __shared__ float   s_xs[16];
    __shared__ int8_t  s_lut[16];
    s_xq[threadIdx.x] = x_q8[threadIdx.x];
    if (threadIdx.x < 16) {
        s_xs[threadIdx.x] = x_scales[threadIdx.x];
        const int8_t init_lut[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
        s_lut[threadIdx.x] = init_lut[threadIdx.x];
    }
    __syncthreads();

    int row = blockIdx.x * 64 + (threadIdx.x >> 1);
    int b   = threadIdx.x & 1;
    if (row >= rows) return;

    const block_iq4_xs* blk = W + (size_t)row * 2 + b;
    float d_super = __half2float(*reinterpret_cast<const __half*>(&blk->d));
    uint16_t sh = blk->scales_h;
    const uint8_t* sl = blk->scales_l;
    const uint2* qs2 = reinterpret_cast<const uint2*>(blk->qs);
    float acc = 0.0f;
    #pragma unroll
    for (int ib = 0; ib < 8; ib++) {
        int ls = ((sl[ib >> 1] >> ((ib & 1) * 4)) & 0x0f) | (((sh >> (2 * ib)) & 0x03) << 4);
        float dl = d_super * (float)(ls - 32) * s_xs[b * 8 + ib];
        uint2 q01 = qs2[ib * 2 + 0];
        uint2 q23 = qs2[ib * 2 + 1];
        const int32_t* xq = s_xq + b * 64 + ib * 8;
        int32_t isum = 0;
        uint32_t words[4] = { q01.x, q01.y, q23.x, q23.y };
        #pragma unroll
        for (int w = 0; w < 4; w++) {
            uint32_t qv = words[w];
            int32_t lo = (int32_t)(uint8_t)s_lut[qv & 0x0f]
                       | ((int32_t)(uint8_t)s_lut[(qv >> 8) & 0x0f] << 8)
                       | ((int32_t)(uint8_t)s_lut[(qv >> 16) & 0x0f] << 16)
                       | ((int32_t)(uint8_t)s_lut[(qv >> 24) & 0x0f] << 24);
            int32_t hi = (int32_t)(uint8_t)s_lut[(qv >> 4) & 0x0f]
                       | ((int32_t)(uint8_t)s_lut[(qv >> 12) & 0x0f] << 8)
                       | ((int32_t)(uint8_t)s_lut[(qv >> 20) & 0x0f] << 16)
                       | ((int32_t)(uint8_t)s_lut[(qv >> 28) & 0x0f] << 24);
            isum = __dp4a(lo, xq[w], isum);
            isum = __dp4a(hi, xq[w + 4], isum);
        }
        acc += dl * (float)isum;
    }
    acc += __shfl_down_sync(0xffffffff, acc, 1);
    if (b == 0) y[row] = acc;
}

extern "C" void iq4xs_gemv_v6_top8_batch_stream(const void* W_base, const int32_t* d_exp_idx_b,
                                                const int32_t* xq, const float* xs, float* y,
                                                int rows, int cols, int x_per_tk, int B, cudaStream_t st) {
    if (cols == 512 && x_per_tk) {
        dim3 grid((rows + 63) / 64, 8 * B);
        iq4xs_gemv_sm86_cols512_top8_batch<<<grid, 128, 0, st>>>((const block_iq4_xs*)W_base, d_exp_idx_b, xq, xs, y, rows);
        return;
    }
    int nb = cols / 256;
    size_t smem = ((size_t)cols + (size_t)(cols / 32) * sizeof(float)) * (B == 2 ? 2 : 1);
    dim3 grid((rows + 15) / 16, 8 * B);
    iq4xs_gemv_sm86_v6_top8_batch<<<grid, 128, smem, st>>>((const block_iq4_xs*)W_base, d_exp_idx_b, xq, xs, y, rows, nb, x_per_tk);
}


struct __attribute__((packed)) block_q4_0 {
    uint16_t d;
    uint8_t  qs[16];
};

__global__ void q4_0_gemv_sm86_kernel(const block_q4_0* __restrict__ W,
                                      const int32_t* __restrict__ x_q8,
                                      const float* __restrict__ x_scales,
                                      float* __restrict__ y,
                                      int rows, int nb_per_row) {
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const block_q4_0* r = W + (size_t)row * nb_per_row;
    float acc = 0.0f;
    for (int b = lane; b < nb_per_row; b += 32) {
        const block_q4_0* blk = r + b;
        float d = __half2float(*reinterpret_cast<const __half*>(&blk->d)) * x_scales[b];
        const uint16_t* q16 = reinterpret_cast<const uint16_t*>(blk->qs);
        const int32_t* xq = x_q8 + b * 8;
        int32_t isum = 0;
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            uint32_t qv = (uint32_t)q16[2*i] | ((uint32_t)q16[2*i + 1] << 16);
            int32_t lo = ((int32_t)((qv & 0x0f) - 8) & 0xff)
                       | (((int32_t)(((qv >> 8) & 0x0f) - 8) & 0xff) << 8)
                       | (((int32_t)(((qv >> 16) & 0x0f) - 8) & 0xff) << 16)
                       | (((int32_t)(((qv >> 24) & 0x0f) - 8) & 0xff) << 24);
            int32_t hi = ((int32_t)(((qv >> 4) & 0x0f) - 8) & 0xff)
                       | (((int32_t)(((qv >> 12) & 0x0f) - 8) & 0xff) << 8)
                       | (((int32_t)(((qv >> 20) & 0x0f) - 8) & 0xff) << 16)
                       | (((int32_t)(((qv >> 28) & 0x0f) - 8) & 0xff) << 24);
            isum = __dp4a(lo, xq[i], isum);
            isum = __dp4a(hi, xq[i + 4], isum);
        }
        acc += d * (float)isum;
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
    if (lane == 0) y[row] = acc;
}

__global__ void q4_0_gemv_sm86_top8_kernel(const block_q4_0* __restrict__ W_base,
                                           const int32_t* __restrict__ d_exp_idx,
                                           const int32_t* __restrict__ x_q8_base,
                                           const float* __restrict__ x_scales_base,
                                           float* __restrict__ y_base,
                                           int rows, int nb_per_row, int x_batched) {
    int k = blockIdx.y;
    int e = d_exp_idx[k];
    const block_q4_0* W = W_base + (size_t)e * (size_t)rows * (size_t)nb_per_row;
    const int32_t* x_q8 = x_batched ? (x_q8_base + (size_t)k * (size_t)nb_per_row * 8) : x_q8_base;
    const float* x_scales = x_batched ? (x_scales_base + (size_t)k * (size_t)nb_per_row) : x_scales_base;
    float* y = y_base + (size_t)k * (size_t)rows;

    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const block_q4_0* r = W + (size_t)row * nb_per_row;
    float acc = 0.0f;
    for (int b = lane; b < nb_per_row; b += 32) {
        const block_q4_0* blk = r + b;
        float d = __half2float(*reinterpret_cast<const __half*>(&blk->d)) * x_scales[b];
        const uint16_t* q16 = reinterpret_cast<const uint16_t*>(blk->qs);
        const int32_t* xq = x_q8 + b * 8;
        int32_t isum = 0;
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            uint32_t qv = (uint32_t)q16[2*i] | ((uint32_t)q16[2*i + 1] << 16);
            int32_t lo = ((int32_t)((qv & 0x0f) - 8) & 0xff)
                       | (((int32_t)(((qv >> 8) & 0x0f) - 8) & 0xff) << 8)
                       | (((int32_t)(((qv >> 16) & 0x0f) - 8) & 0xff) << 16)
                       | (((int32_t)(((qv >> 24) & 0x0f) - 8) & 0xff) << 24);
            int32_t hi = ((int32_t)(((qv >> 4) & 0x0f) - 8) & 0xff)
                       | (((int32_t)(((qv >> 12) & 0x0f) - 8) & 0xff) << 8)
                       | (((int32_t)(((qv >> 20) & 0x0f) - 8) & 0xff) << 16)
                       | (((int32_t)(((qv >> 28) & 0x0f) - 8) & 0xff) << 24);
            isum = __dp4a(lo, xq[i], isum);
            isum = __dp4a(hi, xq[i + 4], isum);
        }
        acc += d * (float)isum;
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
    if (lane == 0) y[row] = acc;
}

extern "C" void q4_0_gemv_stream(const void* W, const int32_t* xq, const float* xs, float* y, int rows, int cols, cudaStream_t st) {
    int nb = cols / 32;
    q4_0_gemv_sm86_kernel<<<(rows + 3) / 4, 128, 0, st>>>((const block_q4_0*)W, xq, xs, y, rows, nb);
}
extern "C" void q4_0_gemv_top8_stream(const void* W_base, const int32_t* d_exp_idx,
                                      const int32_t* xq, const float* xs, float* y,
                                      int rows, int cols, int x_batched, cudaStream_t st) {
    int nb = cols / 32;
    dim3 grid((rows + 3) / 4, 8);
    q4_0_gemv_sm86_top8_kernel<<<grid, 128, 0, st>>>((const block_q4_0*)W_base, d_exp_idx, xq, xs, y, rows, nb, x_batched);
}


#include <cublas_v2.h>

__global__ void dequant_q8_0_to_fp16_kernel(const block_q8_0* __restrict__ W, half* __restrict__ out, int total_blocks) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= total_blocks) return;
    const block_q8_0* blk = W + b;
    float d = __half2float(*reinterpret_cast<const __half*>(&blk->d));
    uint4* dst4 = reinterpret_cast<uint4*>(out + (size_t)b * 32);
    #pragma unroll
    for (int g = 0; g < 4; g++) {
        half2 h2[4];
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            int idx = g * 8 + i * 2;
            h2[i] = __floats2half2_rn(d * (float)blk->qs[idx], d * (float)blk->qs[idx + 1]);
        }
        dst4[g] = *reinterpret_cast<const uint4*>(h2);
    }
}

__global__ void f32_to_fp16_kernel(const float* __restrict__ src, half* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

static cublasHandle_t g_cublas[3] = { nullptr, nullptr, nullptr };
static half* g_w_fp16[3] = { nullptr, nullptr, nullptr };
static half* g_x_fp16[3] = { nullptr, nullptr, nullptr };
static void* g_cublas_ws[3] = { nullptr, nullptr, nullptr };

extern "C" void glicc_cublas_init(int dev) {
    cudaSetDevice(dev);
    if (!g_cublas[dev]) {
        cublasCreate(&g_cublas[dev]);
        cublasSetMathMode(g_cublas[dev], CUBLAS_TENSOR_OP_MATH);
        cudaMalloc(&g_cublas_ws[dev], (size_t)8 * 1024 * 1024);
        cublasSetWorkspace(g_cublas[dev], g_cublas_ws[dev], (size_t)8 * 1024 * 1024);
        cudaMalloc(&g_w_fp16[dev], (size_t)2048 * 2048 * 2); // 8 MB reusable tile
        cudaMalloc(&g_x_fp16[dev], (size_t)256 * 8192 * 2);
    }
}

extern "C" void q8_0_gemm_int8_tc_stream(int dev, const void* W_q8, const float* x_f32, float* y_f32,
                                         int rows, int cols, int B, cudaStream_t st);

extern "C" void q8_0_gemm_cublas_stream(int dev, const void* W_q8, const float* x_f32, float* y_f32,
                                        int rows, int cols, int B, cudaStream_t st) {
    if (B >= 16 && (cols & 31) == 0) {
        q8_0_gemm_int8_tc_stream(dev, W_q8, x_f32, y_f32, rows, cols, B, st);
        return;
    }
    if (!g_cublas[dev]) {
        glicc_cublas_init(dev);
    }
    cublasSetStream(g_cublas[dev], st);
    int xn = B * cols;
    f32_to_fp16_kernel<<<(xn + 255) / 256, 256, 0, st>>>(x_f32, g_x_fp16[dev], xn);
    float alpha = 1.0f, beta = 0.0f;
    int max_rows = (2048 * 2048) / cols;
    if (max_rows < 1) max_rows = 1;
    for (int r0 = 0; r0 < rows; r0 += max_rows) {
        int rc = (rows - r0 < max_rows) ? (rows - r0) : max_rows;
        int total_blocks = (rc * cols) / 32;
        dequant_q8_0_to_fp16_kernel<<<(total_blocks + 255) / 256, 256, 0, st>>>(
            (const block_q8_0*)W_q8 + (size_t)r0 * (size_t)(cols / 32), g_w_fp16[dev], total_blocks);
        cublasGemmEx(g_cublas[dev], CUBLAS_OP_T, CUBLAS_OP_N,
                     rc, B, cols,
                     &alpha,
                     g_w_fp16[dev], CUDA_R_16F, cols,
                     g_x_fp16[dev], CUDA_R_16F, cols,
                     &beta,
                     y_f32 + r0, CUDA_R_32F, rows,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
}

extern "C" void dequant_dense_to_fp16_stream(int ggml_type, const void* W, __half* dst, int rows, int cols, cudaStream_t st);

extern "C" void dense_gemm_cublas_stream(int dev, int ggml_type, const void* W, const float* x_f32, float* y_f32,
                                         int rows, int cols, int B, cudaStream_t st) {
    if (ggml_type == 8) {
        q8_0_gemm_cublas_stream(dev, W, x_f32, y_f32, rows, cols, B, st);
        return;
    }
    if (!g_cublas[dev]) glicc_cublas_init(dev);
    cublasSetStream(g_cublas[dev], st);
    int xn = B * cols;
    f32_to_fp16_kernel<<<(xn + 255) / 256, 256, 0, st>>>(x_f32, g_x_fp16[dev], xn);
    float alpha = 1.0f, beta = 0.0f;
    size_t row_bytes = (ggml_type == 30) ? ((size_t)cols * 2) :
                       (ggml_type == 14) ? ((size_t)(cols / 256) * 210) :
                       (ggml_type == 12) ? ((size_t)(cols / 256) * 144) :
                       (ggml_type == 13) ? ((size_t)(cols / 256) * 176) :
                       (ggml_type == 23) ? ((size_t)(cols / 256) * 136) : ((size_t)(cols / 32) * 34);
    int max_rows = (2048 * 2048) / cols;
    if (max_rows < 1) max_rows = 1;
    for (int r0 = 0; r0 < rows; r0 += max_rows) {
        int rc = (rows - r0 < max_rows) ? (rows - r0) : max_rows;
        dequant_dense_to_fp16_stream(ggml_type, (const uint8_t*)W + (size_t)r0 * row_bytes, g_w_fp16[dev], rc, cols, st);
        cublasGemmEx(g_cublas[dev], CUBLAS_OP_T, CUBLAS_OP_N,
                     rc, B, cols,
                     &alpha,
                     g_w_fp16[dev], CUDA_R_16F, cols,
                     g_x_fp16[dev], CUDA_R_16F, cols,
                     &beta,
                     y_f32 + r0, CUDA_R_32F, rows,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
}


// ---- MegaBlocks-style Grouped IQ4_XS MoE GEMM (reads each expert weight ONCE for all tokens routed to it!) ----
__global__ void moe_group_by_expert_kernel(const int32_t* __restrict__ d_exp_idx_b, int total_tk,
                                           int32_t* __restrict__ exp_count,
                                           int32_t* __restrict__ exp_offset,
                                           int32_t* __restrict__ sorted_tk) {
    // Single block, 256 threads (one per expert e=0..255)
    int e = threadIdx.x;
    int cnt = 0;
    for (int tk = 0; tk < total_tk; tk++) {
        if (d_exp_idx_b[tk] == e) cnt++;
    }
    exp_count[e] = cnt;
    __shared__ int32_t sm[256];
    sm[e] = cnt;
    __syncthreads();
    if (e == 0) {
        int sum = 0;
        for (int i = 0; i < 256; i++) {
            int c = sm[i];
            exp_offset[i] = sum;
            sum += c;
        }
        exp_offset[256] = sum;
    }
    __syncthreads();
    int off = exp_offset[e];
    int pos = 0;
    for (int tk = 0; tk < total_tk; tk++) {
        if (d_exp_idx_b[tk] == e) {
            sorted_tk[off + pos] = tk;
            pos++;
        }
    }
}

__global__ void __launch_bounds__(128, 4)
iq4xs_gemm_grouped_sm86_kernel(const block_iq4_xs* __restrict__ W_base,
                               const int32_t* __restrict__ exp_count,
                               const int32_t* __restrict__ exp_offset,
                               const int32_t* __restrict__ sorted_tk,
                               const int32_t* __restrict__ x_q8_base,
                               const float* __restrict__ x_scales_base,
                               float* __restrict__ y_base,
                               int rows, int nb_per_row, int x_per_tk) {
    int e = blockIdx.y; // 0..255
    int cnt = exp_count[e];
    if (cnt == 0) return;
    int off = exp_offset[e];

    __shared__ int8_t s_lut[16];
    if (threadIdx.x < 16) {
        const int8_t init_lut[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
        s_lut[threadIdx.x] = init_lut[threadIdx.x];
    }
    __syncthreads();

    // 4 warps = 4 rows per block; each warp reads expert e weights ONCE and computes up to 32 tokens in registers!
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;

    const block_iq4_xs* r = W_base + ((size_t)e * (size_t)rows + (size_t)row) * (size_t)nb_per_row;
    int xq_stride = nb_per_row * 64;
    int xs_stride = nb_per_row * 8;

    // Process tokens routed to expert e in tiles of 8 so registers stay small (zero spill!)
    for (int base_i = 0; base_i < cnt; base_i += 8) {
        int tile_n = cnt - base_i;
        if (tile_n > 8) tile_n = 8;
        int tk_arr[8];
        int xidx_arr[8];
        float acc[8] = {0,0,0,0,0,0,0,0};
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            int tk = (j < tile_n) ? sorted_tk[off + base_i + j] : 0;
            tk_arr[j] = tk;
            xidx_arr[j] = x_per_tk ? tk : (tk >> 3);
        }
        const int n_iter = (nb_per_row + 31) >> 5;
        for (int it = 0; it < n_iter; it++) {
            int b_raw = it * 32 + lane;
            int b_safe = (b_raw < nb_per_row) ? b_raw : 0;
            const block_iq4_xs* blk = r + b_safe;
            float d_super = __half2float(*reinterpret_cast<const __half*>(&blk->d));
            uint16_t sh = blk->scales_h;
            const uint8_t* sl = blk->scales_l;
            const uint2* qs2 = reinterpret_cast<const uint2*>(blk->qs);
            #pragma unroll
            for (int ib = 0; ib < 8; ib++) {
                int ls = ((sl[ib >> 1] >> ((ib & 1) * 4)) & 0x0f) | (((sh >> (2 * ib)) & 0x03) << 4);
                float dl_base = d_super * (float)(ls - 32);
                uint2 q01 = qs2[ib * 2 + 0];
                uint2 q23 = qs2[ib * 2 + 1];
                uint32_t words[4] = { q01.x, q01.y, q23.x, q23.y };
                int32_t lo_w[4], hi_w[4];
                #pragma unroll
                for (int w = 0; w < 4; w++) {
                    uint32_t qv = words[w];
                    lo_w[w] = (int32_t)(uint8_t)s_lut[qv & 0x0f]
                            | ((int32_t)(uint8_t)s_lut[(qv >> 8) & 0x0f] << 8)
                            | ((int32_t)(uint8_t)s_lut[(qv >> 16) & 0x0f] << 16)
                            | ((int32_t)(uint8_t)s_lut[(qv >> 24) & 0x0f] << 24);
                    hi_w[w] = (int32_t)(uint8_t)s_lut[(qv >> 4) & 0x0f]
                            | ((int32_t)(uint8_t)s_lut[(qv >> 12) & 0x0f] << 8)
                            | ((int32_t)(uint8_t)s_lut[(qv >> 20) & 0x0f] << 16)
                            | ((int32_t)(uint8_t)s_lut[(qv >> 28) & 0x0f] << 24);
                }
                for (int j = 0; j < tile_n; j++) {
                    int xi = xidx_arr[j];
                    float dl = dl_base * x_scales_base[(size_t)xi * xs_stride + b_safe * 8 + ib];
                    const int32_t* xq = x_q8_base + (size_t)xi * xq_stride + b_safe * 64 + ib * 8;
                    int32_t isum = 0;
                    #pragma unroll
                    for (int w = 0; w < 4; w++) {
                        isum = __dp4a(lo_w[w], xq[w], isum);
                        isum = __dp4a(hi_w[w], xq[w + 4], isum);
                    }
                    if (b_raw < nb_per_row) acc[j] += dl * (float)isum;
                }
            }
        }
        for (int j = 0; j < tile_n; j++) {
            float v = acc[j];
            for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
            if (lane == 0) y_base[(size_t)tk_arr[j] * (size_t)rows + row] = v;
        }
    }
}

extern "C" void moe_group_by_expert_stream(const int32_t* d_exp_idx_b, int B,
                                           int32_t* exp_count, int32_t* exp_offset, int32_t* sorted_tk,
                                           cudaStream_t st) {
    moe_group_by_expert_kernel<<<1, 256, 0, st>>>(d_exp_idx_b, B * 8, exp_count, exp_offset, sorted_tk);
}

extern "C" void iq4xs_gemm_grouped_stream(const void* W_base,
                                          const int32_t* exp_count, const int32_t* exp_offset, const int32_t* sorted_tk,
                                          const int32_t* xq, const float* xs, float* y,
                                          int rows, int cols, int x_per_tk, cudaStream_t st) {
    int nb = cols / 256;
    dim3 grid((rows + 3) / 4, 256);
    iq4xs_gemm_grouped_sm86_kernel<<<grid, 128, 0, st>>>((const block_iq4_xs*)W_base, exp_count, exp_offset, sorted_tk, xq, xs, y, rows, nb, x_per_tk);
}


// ---- cuBLAS FP16 Tensor-Core Grouped IQ4_XS MoE (reuses g_w_fp16[dev], zero extra VRAM!) ----
__global__ void dequant_iq4xs_to_fp16_kernel(const block_iq4_xs* __restrict__ W, half* __restrict__ out, int total_blocks) {
    // 1 thread per sub-block (8 sub-blocks per block_iq4_xs = 32 elements per thread)
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int b  = idx >> 3;
    int ib = idx & 7;
    if (b >= total_blocks) return;

    const int8_t lut[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
    const block_iq4_xs* blk = W + b;
    float d_super = __half2float(*reinterpret_cast<const __half*>(&blk->d));
    int ls = ((blk->scales_l[ib >> 1] >> ((ib & 1) * 4)) & 0x0f) | (((blk->scales_h >> (2 * ib)) & 0x03) << 4);
    float dl = d_super * (float)(ls - 32);
    const uint8_t* qs = blk->qs + ib * 16;
    half* dst = out + (size_t)b * 256 + ib * 32;
    #pragma unroll
    for (int i = 0; i < 16; i++) {
        uint8_t q = qs[i];
        dst[i]      = __float2half(dl * (float)lut[q & 0x0f]);
        dst[i + 16] = __float2half(dl * (float)lut[q >> 4]);
    }
}

__global__ void gather_f32_to_fp16_kernel(const float* __restrict__ x_base, const int32_t* __restrict__ sorted_tk,
                                          int off, int cnt, int cols, int x_per_tk, half* __restrict__ dst) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = cnt * cols;
    if (idx >= total) return;
    int j = idx / cols;
    int c = idx - j * cols;
    int tk = sorted_tk[off + j];
    int xi = x_per_tk ? tk : (tk >> 3);
    dst[idx] = __float2half(x_base[(size_t)xi * cols + c]);
}

__global__ void scatter_f32_kernel(const float* __restrict__ src, const int32_t* __restrict__ sorted_tk,
                                   int off, int cnt, int rows, float* __restrict__ y_base) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = cnt * rows;
    if (idx >= total) return;
    int j = idx / rows;
    int r = idx - j * rows;
    int tk = sorted_tk[off + j];
    y_base[(size_t)tk * rows + r] = src[idx];
}

static float* g_y_moe_tmp[3] = { nullptr, nullptr, nullptr };

extern "C" void iq4xs_gemm_grouped_cublas_stream(int dev, const void* W_base,
                                                 const int32_t* h_ecnt, const int32_t* h_eoff,
                                                 const int32_t* d_sorted_tk,
                                                 const float* x_f32_base, float* y_f32_base,
                                                 int rows, int cols, int x_per_tk, cudaStream_t st) {
    if (!g_y_moe_tmp[dev]) cudaMalloc(&g_y_moe_tmp[dev], (size_t)64 * 2048 * 4);
    cublasSetStream(g_cublas[dev], st);
    int nb_exp = (rows * cols) / 256;
    int deq_threads = nb_exp * 8;
    float alpha = 1.0f, beta = 0.0f;

    for (int e = 0; e < 256; e++) {
        int cnt = h_ecnt[e];
        if (cnt == 0) continue;
        int off = h_eoff[e];
        const block_iq4_xs* W_e = (const block_iq4_xs*)W_base + (size_t)e * (size_t)nb_exp;
        dequant_iq4xs_to_fp16_kernel<<<(deq_threads + 255) / 256, 256, 0, st>>>(W_e, g_w_fp16[dev], nb_exp);
        int g_tot = cnt * cols;
        gather_f32_to_fp16_kernel<<<(g_tot + 255) / 256, 256, 0, st>>>(x_f32_base, d_sorted_tk, off, cnt, cols, x_per_tk, g_x_fp16[dev]);
        cublasGemmEx(g_cublas[dev], CUBLAS_OP_T, CUBLAS_OP_N,
                     rows, cnt, cols,
                     &alpha,
                     g_w_fp16[dev], CUDA_R_16F, cols,
                     g_x_fp16[dev], CUDA_R_16F, cols,
                     &beta,
                     g_y_moe_tmp[dev], CUDA_R_32F, rows,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        int s_tot = cnt * rows;
        scatter_f32_kernel<<<(s_tot + 255) / 256, 256, 0, st>>>(g_y_moe_tmp[dev], d_sorted_tk, off, cnt, rows, y_f32_base);
    }
}

// === Q8_0 Top-8 MoE GEMV (for AtomicChat blk.40 Q8_0 MTP) ===
__global__ void q8_0_gemv_sm86_top8_kernel(const block_q8_0* __restrict__ W_base,
                                           const int32_t* __restrict__ d_exp_idx,
                                           const int32_t* __restrict__ x_q8_base,
                                           const float* __restrict__ x_scales_base,
                                           float* __restrict__ y_base,
                                           int rows, int nb_per_row, int x_batched) {
    int k = blockIdx.y;
    int e = d_exp_idx[k];
    const block_q8_0* W = W_base + (size_t)e * (size_t)rows * (size_t)nb_per_row;
    const int32_t* x_q8 = x_batched ? (x_q8_base + (size_t)k * (size_t)nb_per_row * 8) : x_q8_base;
    const float* x_scales = x_batched ? (x_scales_base + (size_t)k * (size_t)nb_per_row) : x_scales_base;
    float* y = y_base + (size_t)k * (size_t)rows;

    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const block_q8_0* r = W + (size_t)row * nb_per_row;
    float acc = 0.0f;
    for (int b = lane; b < nb_per_row; b += 32) {
        const block_q8_0* blk = r + b;
        float d = __half2float(*reinterpret_cast<const __half*>(&blk->d)) * x_scales[b];
        const int16_t* q16 = reinterpret_cast<const int16_t*>(blk->qs);
        const int32_t* xq = x_q8 + b * 8;
        int32_t isum = 0;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            uint32_t lo = (uint16_t)q16[2 * i];
            uint32_t hi = (uint16_t)q16[2 * i + 1];
            int32_t wv = (int32_t)(lo | (hi << 16));
            isum = __dp4a(wv, xq[i], isum);
        }
        acc += d * (float)isum;
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
    if (lane == 0) y[row] = acc;
}

extern "C" void q8_0_gemv_top8_stream(const void* W_base, const int32_t* d_exp_idx,
                                      const int32_t* xq, const float* xs, float* y,
                                      int rows, int cols, int x_batched, cudaStream_t st) {
    int nb = cols / 32;
    dim3 grid((rows + 3) / 4, 8);
    q8_0_gemv_sm86_top8_kernel<<<grid, 128, 0, st>>>((const block_q8_0*)W_base, d_exp_idx, xq, xs, y, rows, nb, x_batched);
}

// === Q4_K & Q5_K Top-8 MoE GEMV (T=1 and Batched B) ===
struct __attribute__((packed)) block_q4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qs[128];
};

struct __attribute__((packed)) block_q5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qh[32];
    uint8_t  qs[128];
};

__device__ __forceinline__ void get_scale_min_k4_sm86(int j, const uint8_t* __restrict__ q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4)  | ((q[j]     >> 6) << 4);
    }
}

__device__ __forceinline__ float dot_q4_k_block(const block_q4_K* __restrict__ blk,
                                                const int32_t* __restrict__ xq_blk,
                                                const float* __restrict__ xs_blk) {
    float d_sup = __half2float(*reinterpret_cast<const __half*>(&blk->d));
    float m_sup = __half2float(*reinterpret_cast<const __half*>(&blk->dmin));
    float acc = 0.0f;
    #pragma unroll
    for (int g = 0; g < 4; g++) {
        uint8_t sc0, mn0, sc1, mn1;
        get_scale_min_k4_sm86(2 * g + 0, blk->scales, &sc0, &mn0);
        get_scale_min_k4_sm86(2 * g + 1, blk->scales, &sc1, &mn1);
        float d1 = d_sup * (float)sc0, m1 = m_sup * (float)mn0;
        float d2 = d_sup * (float)sc1, m2 = m_sup * (float)mn1;
        const uint8_t* q = blk->qs + g * 32;
        const int32_t* xq0 = xq_blk + (2 * g + 0) * 8;
        const int32_t* xq1 = xq_blk + (2 * g + 1) * 8;
        int32_t iq0 = 0, ix0 = 0, iq1 = 0, ix1 = 0;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            uint8_t b0 = q[4*i + 0], b1 = q[4*i + 1], b2 = q[4*i + 2], b3 = q[4*i + 3];
            int32_t lo = (int32_t)(b0 & 0x0f) | ((int32_t)(b1 & 0x0f) << 8) | ((int32_t)(b2 & 0x0f) << 16) | ((int32_t)(b3 & 0x0f) << 24);
            int32_t hi = (int32_t)(b0 >> 4)   | ((int32_t)(b1 >> 4)   << 8) | ((int32_t)(b2 >> 4)   << 16) | ((int32_t)(b3 >> 4)   << 24);
            iq0 = __dp4a(lo, xq0[i], iq0);
            ix0 = __dp4a(0x01010101, xq0[i], ix0);
            iq1 = __dp4a(hi, xq1[i], iq1);
            ix1 = __dp4a(0x01010101, xq1[i], ix1);
        }
        acc += xs_blk[2 * g + 0] * (d1 * (float)iq0 - m1 * (float)ix0);
        acc += xs_blk[2 * g + 1] * (d2 * (float)iq1 - m2 * (float)ix1);
    }
    return acc;
}

__device__ __forceinline__ float dot_q5_k_block(const block_q5_K* __restrict__ blk,
                                                const int32_t* __restrict__ xq_blk,
                                                const float* __restrict__ xs_blk) {
    float d_sup = __half2float(*reinterpret_cast<const __half*>(&blk->d));
    float m_sup = __half2float(*reinterpret_cast<const __half*>(&blk->dmin));
    float acc = 0.0f;
    #pragma unroll
    for (int g = 0; g < 4; g++) {
        uint8_t sc0, mn0, sc1, mn1;
        get_scale_min_k4_sm86(2 * g + 0, blk->scales, &sc0, &mn0);
        get_scale_min_k4_sm86(2 * g + 1, blk->scales, &sc1, &mn1);
        float d1 = d_sup * (float)sc0, m1 = m_sup * (float)mn0;
        float d2 = d_sup * (float)sc1, m2 = m_sup * (float)mn1;
        const uint8_t* q = blk->qs + g * 32;
        const uint8_t* qh = blk->qh;
        uint8_t u1 = (uint8_t)(1u << (2 * g));
        uint8_t u2 = (uint8_t)(2u << (2 * g));
        const int32_t* xq0 = xq_blk + (2 * g + 0) * 8;
        const int32_t* xq1 = xq_blk + (2 * g + 1) * 8;
        int32_t iq0 = 0, ix0 = 0, iq1 = 0, ix1 = 0;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            uint8_t b0 = q[4*i + 0], b1 = q[4*i + 1], b2 = q[4*i + 2], b3 = q[4*i + 3];
            uint8_t h0 = qh[4*i + 0], h1 = qh[4*i + 1], h2 = qh[4*i + 2], h3 = qh[4*i + 3];
            int32_t lo = ((int32_t)((b0 & 0x0f) + ((h0 & u1) ? 16 : 0)))
                       | ((int32_t)((b1 & 0x0f) + ((h1 & u1) ? 16 : 0)) << 8)
                       | ((int32_t)((b2 & 0x0f) + ((h2 & u1) ? 16 : 0)) << 16)
                       | ((int32_t)((b3 & 0x0f) + ((h3 & u1) ? 16 : 0)) << 24);
            int32_t hi = ((int32_t)((b0 >> 4)   + ((h0 & u2) ? 16 : 0)))
                       | ((int32_t)((b1 >> 4)   + ((h1 & u2) ? 16 : 0)) << 8)
                       | ((int32_t)((b2 >> 4)   + ((h2 & u2) ? 16 : 0)) << 16)
                       | ((int32_t)((b3 >> 4)   + ((h3 & u2) ? 16 : 0)) << 24);
            iq0 = __dp4a(lo, xq0[i], iq0);
            ix0 = __dp4a(0x01010101, xq0[i], ix0);
            iq1 = __dp4a(hi, xq1[i], iq1);
            ix1 = __dp4a(0x01010101, xq1[i], ix1);
        }
        acc += xs_blk[2 * g + 0] * (d1 * (float)iq0 - m1 * (float)ix0);
        acc += xs_blk[2 * g + 1] * (d2 * (float)iq1 - m2 * (float)ix1);
    }
    return acc;
}

__global__ void q4_k_gemv_sm86_top8_kernel(const block_q4_K* __restrict__ W_base,
                                           const int32_t* __restrict__ d_exp_idx,
                                           const int32_t* __restrict__ x_q8_base,
                                           const float* __restrict__ x_scales_base,
                                           float* __restrict__ y_base,
                                           int rows, int nb_per_row, int x_batched) {
    int tk = blockIdx.y;
    int e = d_exp_idx[tk];
    int x_idx = x_batched ? tk : (tk >> 3);
    const block_q4_K* W = W_base + (size_t)e * (size_t)rows * (size_t)nb_per_row;
    const int32_t* x_q8 = x_q8_base + (size_t)x_idx * (size_t)nb_per_row * 64;
    const float* x_scales = x_scales_base + (size_t)x_idx * (size_t)nb_per_row * 8;
    float* y = y_base + (size_t)tk * (size_t)rows;

    if (nb_per_row == 2) {
        int sub_lane = threadIdx.x & 1;
        int row = blockIdx.x * 64 + (threadIdx.x >> 1);
        if (row >= rows) return;
        const block_q4_K* r = W + (size_t)row * 2;
        float acc = dot_q4_k_block(r + sub_lane, x_q8 + sub_lane * 64, x_scales + sub_lane * 8);
        acc += __shfl_down_sync(0xffffffff, acc, 1);
        if (sub_lane == 0) y[row] = acc;
    } else {
        int sub_lane = threadIdx.x & 7;
        int row = blockIdx.x * 16 + (threadIdx.x >> 3);
        if (row >= rows) return;
        const block_q4_K* r = W + (size_t)row * nb_per_row;
        float acc = 0.0f;
        for (int b = sub_lane; b < nb_per_row; b += 8) {
            acc += dot_q4_k_block(r + b, x_q8 + b * 64, x_scales + b * 8);
        }
        acc += __shfl_down_sync(0xffffffff, acc, 4);
        acc += __shfl_down_sync(0xffffffff, acc, 2);
        acc += __shfl_down_sync(0xffffffff, acc, 1);
        if (sub_lane == 0) y[row] = acc;
    }
}

__global__ void q5_k_gemv_sm86_top8_kernel(const block_q5_K* __restrict__ W_base,
                                           const int32_t* __restrict__ d_exp_idx,
                                           const int32_t* __restrict__ x_q8_base,
                                           const float* __restrict__ x_scales_base,
                                           float* __restrict__ y_base,
                                           int rows, int nb_per_row, int x_batched) {
    int tk = blockIdx.y;
    int e = d_exp_idx[tk];
    int x_idx = x_batched ? tk : (tk >> 3);
    const block_q5_K* W = W_base + (size_t)e * (size_t)rows * (size_t)nb_per_row;
    const int32_t* x_q8 = x_q8_base + (size_t)x_idx * (size_t)nb_per_row * 64;
    const float* x_scales = x_scales_base + (size_t)x_idx * (size_t)nb_per_row * 8;
    float* y = y_base + (size_t)tk * (size_t)rows;

    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const block_q5_K* r = W + (size_t)row * nb_per_row;
    float acc = 0.0f;
    for (int b = lane; b < nb_per_row; b += 32) {
        acc += dot_q5_k_block(r + b, x_q8 + b * 64, x_scales + b * 8);
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
    if (lane == 0) y[row] = acc;
}

extern "C" void q4_k_gemv_v6_top8_stream(const void* W_base, const int32_t* d_exp_idx,
                                         const int32_t* xq, const float* xs, float* y,
                                         int rows, int cols, int x_batched, cudaStream_t st) {
    int nb = cols / 256;
    int rpb = (nb == 2) ? 64 : 16;
    dim3 grid((rows + rpb - 1) / rpb, 8);
    q4_k_gemv_sm86_top8_kernel<<<grid, 128, 0, st>>>((const block_q4_K*)W_base, d_exp_idx, xq, xs, y, rows, nb, x_batched);
}

extern "C" void q4_k_gemv_v6_top8_batch_stream(const void* W_base, const int32_t* d_exp_idx_b,
                                               const int32_t* xq, const float* xs, float* y,
                                               int rows, int cols, int x_per_tk, int B, cudaStream_t st) {
    int nb = cols / 256;
    int rpb = (nb == 2) ? 64 : 16;
    dim3 grid((rows + rpb - 1) / rpb, 8 * B);
    q4_k_gemv_sm86_top8_kernel<<<grid, 128, 0, st>>>((const block_q4_K*)W_base, d_exp_idx_b, xq, xs, y, rows, nb, x_per_tk);
}

extern "C" void q5_k_gemv_v6_top8_stream(const void* W_base, const int32_t* d_exp_idx,
                                         const int32_t* xq, const float* xs, float* y,
                                         int rows, int cols, int x_batched, cudaStream_t st) {
    int nb = cols / 256;
    dim3 grid((rows + 3) / 4, 8);
    q5_k_gemv_sm86_top8_kernel<<<grid, 128, 0, st>>>((const block_q5_K*)W_base, d_exp_idx, xq, xs, y, rows, nb, x_batched);
}

extern "C" void q5_k_gemv_v6_top8_batch_stream(const void* W_base, const int32_t* d_exp_idx_b,
                                               const int32_t* xq, const float* xs, float* y,
                                               int rows, int cols, int x_per_tk, int B, cudaStream_t st) {
    int nb = cols / 256;
    dim3 grid((rows + 3) / 4, 8 * B);
    q5_k_gemv_sm86_top8_kernel<<<grid, 128, 0, st>>>((const block_q5_K*)W_base, d_exp_idx_b, xq, xs, y, rows, nb, x_per_tk);
}

// ---- IQ3_S (ggml_type = 21, 110 bytes per 256 weights) __dp4a Decode Kernel ----
#include "iq3s_grid.cuh"

struct __attribute__((packed)) block_iq3_s {
    uint16_t d;
    uint8_t  qs[64];
    uint8_t  qh[8];
    uint8_t  signs[32];
    uint8_t  scales[4];
};

__device__ __forceinline__ float dot_iq3_s_block(const block_iq3_s* __restrict__ blk,
                                                 const int32_t* __restrict__ x_q8,
                                                 const float* __restrict__ x_scales,
                                                 const uint32_t* __restrict__ grid) {
    float d_sup = __half2float(*reinterpret_cast<const __half*>(&blk->d));
    float sum = 0.0f;
    #pragma unroll
    for (int ib = 0; ib < 8; ib++) {
        int sc = (blk->scales[ib >> 1] >> ((ib & 1) * 4)) & 0x0f;
        float dl = d_sup * (1.0f + 2.0f * (float)sc) * x_scales[ib];
        uint8_t qh_b = blk->qh[ib];
        int32_t isum = 0;
        #pragma unroll
        for (int l = 0; l < 8; l++) {
            int gidx = (int)blk->qs[ib * 8 + l] | (((int)(qh_b >> l) & 1) << 8);
            uint32_t g = grid[gidx];
            uint8_t sb = blk->signs[ib * 4 + (l >> 1)] >> ((l & 1) * 4);
            int8_t w0 = (int8_t)(g & 0xff);         if (sb & 1) w0 = -w0;
            int8_t w1 = (int8_t)((g >> 8) & 0xff);  if (sb & 2) w1 = -w1;
            int8_t w2 = (int8_t)((g >> 16) & 0xff); if (sb & 4) w2 = -w2;
            int8_t w3 = (int8_t)((g >> 24) & 0xff); if (sb & 8) w3 = -w3;
            int32_t wp = ((int32_t)(uint8_t)w0)
                       | (((int32_t)(uint8_t)w1) << 8)
                       | (((int32_t)(uint8_t)w2) << 16)
                       | (((int32_t)(uint8_t)w3) << 24);
            isum = __dp4a(wp, x_q8[ib * 8 + l], isum);
        }
        sum += dl * (float)isum;
    }
    return sum;
}

__global__ void __launch_bounds__(128)
iq3_s_gemv_sm86_top8_kernel(const block_iq3_s* __restrict__ W_base,
                            const int32_t* __restrict__ d_exp_idx,
                            const int32_t* __restrict__ x_q8_base,
                            const float* __restrict__ x_scales_base,
                            float* __restrict__ y_base,
                            int rows, int nb_per_row, int x_batched) {
    __shared__ uint32_t s_grid[512];
    for (int i = threadIdx.x; i < 512; i += 128) s_grid[i] = IQ3S_GRID[i];
    __syncthreads();

    int k = blockIdx.y;
    int exp_id = d_exp_idx[k];
    const block_iq3_s* W = W_base + (size_t)exp_id * (size_t)rows * (size_t)nb_per_row;
    int x_slot = x_batched ? k : (k >> 3);
    const int32_t* x_q8 = x_q8_base + (size_t)x_slot * (size_t)nb_per_row * 64;
    const float* x_scales = x_scales_base + (size_t)x_slot * (size_t)nb_per_row * 8;
    float* y = y_base + (size_t)k * (size_t)rows;

    if (nb_per_row == 2) {
        int sub_lane = threadIdx.x & 1;
        int row = blockIdx.x * 64 + (threadIdx.x >> 1);
        if (row >= rows) return;
        const block_iq3_s* r = W + (size_t)row * 2;
        float acc = dot_iq3_s_block(r + sub_lane, x_q8 + sub_lane * 64, x_scales + sub_lane * 8, s_grid);
        acc += __shfl_down_sync(0xffffffff, acc, 1);
        if (sub_lane == 0) y[row] = acc;
    } else {
        int sub_lane = threadIdx.x & 7;
        int row = blockIdx.x * 16 + (threadIdx.x >> 3);
        if (row >= rows) return;
        const block_iq3_s* r = W + (size_t)row * nb_per_row;
        float acc = 0.0f;
        for (int b = sub_lane; b < nb_per_row; b += 8) {
            acc += dot_iq3_s_block(r + b, x_q8 + b * 64, x_scales + b * 8, s_grid);
        }
        acc += __shfl_down_sync(0xffffffff, acc, 4);
        acc += __shfl_down_sync(0xffffffff, acc, 2);
        acc += __shfl_down_sync(0xffffffff, acc, 1);
        if (sub_lane == 0) y[row] = acc;
    }
}

extern "C" void iq3_s_gemv_v6_top8_stream(const void* W_base, const int32_t* d_exp_idx,
                                          const int32_t* xq, const float* xs, float* y,
                                          int rows, int cols, int x_batched, cudaStream_t st) {
    int nb = cols / 256;
    int rpb = (nb == 2) ? 64 : 16;
    dim3 grid((rows + rpb - 1) / rpb, 8);
    iq3_s_gemv_sm86_top8_kernel<<<grid, 128, 0, st>>>((const block_iq3_s*)W_base, d_exp_idx, xq, xs, y, rows, nb, x_batched);
}


__device__ __forceinline__ float dot_iq3_s_coop8(const block_iq3_s* __restrict__ blk,
                                                 const int32_t* __restrict__ x_q8,
                                                 const float* __restrict__ x_scales,
                                                 const uint32_t* __restrict__ grid,
                                                 int ib) {
    float d_sup = __half2float(*reinterpret_cast<const __half*>(&blk->d));
    int sc = (blk->scales[ib >> 1] >> ((ib & 1) * 4)) & 0x0f;
    float dl = d_sup * (1.0f + 2.0f * (float)sc) * x_scales[ib];
    uint8_t qh_b = blk->qh[ib];
    int32_t isum = 0;
    #pragma unroll
    for (int l = 0; l < 8; l++) {
        int gidx = (int)blk->qs[ib * 8 + l] | (((int)(qh_b >> l) & 1) << 8);
        uint32_t g = grid[gidx];
        uint8_t sb = blk->signs[ib * 4 + (l >> 1)] >> ((l & 1) * 4);
        int8_t w0 = (int8_t)(g & 0xff);         if (sb & 1) w0 = -w0;
        int8_t w1 = (int8_t)((g >> 8) & 0xff);  if (sb & 2) w1 = -w1;
        int8_t w2 = (int8_t)((g >> 16) & 0xff); if (sb & 4) w2 = -w2;
        int8_t w3 = (int8_t)((g >> 24) & 0xff); if (sb & 8) w3 = -w3;
        int32_t w4 = ((int32_t)(uint8_t)w0) | (((int32_t)(uint8_t)w1) << 8)
                   | (((int32_t)(uint8_t)w2) << 16) | (((int32_t)(uint8_t)w3) << 24);
        isum = __dp4a(w4, x_q8[ib * 8 + l], isum);
    }
    return dl * (float)isum;
}

__device__ __forceinline__ float2 dot_iq3_s_coop8_b2(const block_iq3_s* __restrict__ blk,
                                                     const int32_t* __restrict__ x_q8_0, const float* __restrict__ x_sc_0,
                                                     const int32_t* __restrict__ x_q8_1, const float* __restrict__ x_sc_1,
                                                     const uint32_t* __restrict__ grid,
                                                     int ib) {
    float d_sup = __half2float(*reinterpret_cast<const __half*>(&blk->d));
    int sc = (blk->scales[ib >> 1] >> ((ib & 1) * 4)) & 0x0f;
    float base_dl = d_sup * (1.0f + 2.0f * (float)sc);
    uint8_t qh_b = blk->qh[ib];
    int32_t isum0 = 0, isum1 = 0;
    #pragma unroll
    for (int l = 0; l < 8; l++) {
        int gidx = (int)blk->qs[ib * 8 + l] | (((int)(qh_b >> l) & 1) << 8);
        uint32_t g = grid[gidx];
        uint8_t sb = blk->signs[ib * 4 + (l >> 1)] >> ((l & 1) * 4);
        int8_t w0 = (int8_t)(g & 0xff);         if (sb & 1) w0 = -w0;
        int8_t w1 = (int8_t)((g >> 8) & 0xff);  if (sb & 2) w1 = -w1;
        int8_t w2 = (int8_t)((g >> 16) & 0xff); if (sb & 4) w2 = -w2;
        int8_t w3 = (int8_t)((g >> 24) & 0xff); if (sb & 8) w3 = -w3;
        int32_t w4 = ((int32_t)(uint8_t)w0) | (((int32_t)(uint8_t)w1) << 8)
                   | (((int32_t)(uint8_t)w2) << 16) | (((int32_t)(uint8_t)w3) << 24);
        isum0 = __dp4a(w4, x_q8_0[ib * 8 + l], isum0);
        isum1 = __dp4a(w4, x_q8_1[ib * 8 + l], isum1);
    }
    return make_float2(base_dl * x_sc_0[ib] * (float)isum0, base_dl * x_sc_1[ib] * (float)isum1);
}

__global__ void __launch_bounds__(128, 6)
iq3_s_gemv_sm86_top8_b2_dedup_kernel(const block_iq3_s* __restrict__ W_base,
                                     const int32_t* __restrict__ d_exp_idx,
                                     const int32_t* __restrict__ x_q8_base,
                                     const float* __restrict__ x_scales_base,
                                     float* __restrict__ y_base,
                                     int rows, int nb_per_row, int x_batched) {
    int k = blockIdx.y;
    int exp_id = d_exp_idx[k];
    int match_k = -1;
    if (k >= 8) {
        for (int j = 0; j < 8; ++j) if (d_exp_idx[j] == exp_id) return;
    } else {
        for (int j = 8; j < 16; ++j) if (d_exp_idx[j] == exp_id) { match_k = j; break; }
    }
    __shared__ uint32_t s_grid[512];
    for (int i = threadIdx.x; i < 512; i += 128) s_grid[i] = IQ3S_GRID[i];
    __syncthreads();

    int sub_lane = threadIdx.x & 7;
    int row = blockIdx.x * 16 + (threadIdx.x >> 3);
    if (row >= rows) return;
    const block_iq3_s* r = W_base + ((size_t)exp_id * (size_t)rows + (size_t)row) * (size_t)nb_per_row;
    int x0 = x_batched ? k : (k >> 3);
    const int32_t* xq0 = x_q8_base     + (size_t)x0 * (size_t)nb_per_row * 64;
    const float*   xs0 = x_scales_base + (size_t)x0 * (size_t)nb_per_row * 8;
    if (match_k >= 0) {
        int x1 = x_batched ? match_k : (match_k >> 3);
        const int32_t* xq1 = x_q8_base     + (size_t)x1 * (size_t)nb_per_row * 64;
        const float*   xs1 = x_scales_base + (size_t)x1 * (size_t)nb_per_row * 8;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int b = 0; b < nb_per_row; ++b) {
            float2 v = dot_iq3_s_coop8_b2(r + b, xq0 + b * 64, xs0 + b * 8, xq1 + b * 64, xs1 + b * 8, s_grid, sub_lane);
            acc0 += v.x; acc1 += v.y;
        }
        acc0 += __shfl_down_sync(0xffffffff, acc0, 4); acc0 += __shfl_down_sync(0xffffffff, acc0, 2); acc0 += __shfl_down_sync(0xffffffff, acc0, 1);
        acc1 += __shfl_down_sync(0xffffffff, acc1, 4); acc1 += __shfl_down_sync(0xffffffff, acc1, 2); acc1 += __shfl_down_sync(0xffffffff, acc1, 1);
        if (sub_lane == 0) {
            y_base[(size_t)k * rows + row] = acc0;
            y_base[(size_t)match_k * rows + row] = acc1;
        }
    } else {
        float acc = 0.0f;
        for (int b = 0; b < nb_per_row; ++b) {
            acc += dot_iq3_s_coop8(r + b, xq0 + b * 64, xs0 + b * 8, s_grid, sub_lane);
        }
        acc += __shfl_down_sync(0xffffffff, acc, 4); acc += __shfl_down_sync(0xffffffff, acc, 2); acc += __shfl_down_sync(0xffffffff, acc, 1);
        if (sub_lane == 0) y_base[(size_t)k * rows + row] = acc;
    }
}

__global__ void iq3_s_gemv_sm86_top8_b4_dedup_kernel(const block_iq3_s* __restrict__, const int32_t* __restrict__, const int32_t* __restrict__, const float* __restrict__, float* __restrict__, int, int, int);
extern "C" void iq3_s_gemv_v6_top8_batch_stream(const void* W_base, const int32_t* d_exp_idx_b,
                                                const int32_t* xq, const float* xs, float* y,
                                                int rows, int cols, int x_per_tk, int B, cudaStream_t st) {
    int nb = cols / 256;
    if (B == 2) {
        dim3 grid((rows + 15) / 16, 16);
        iq3_s_gemv_sm86_top8_b2_dedup_kernel<<<grid, 128, 0, st>>>((const block_iq3_s*)W_base, d_exp_idx_b, xq, xs, y, rows, nb, x_per_tk);
    } else if (B == 4) {
        dim3 grid((rows + 15) / 16, 32);
        iq3_s_gemv_sm86_top8_b4_dedup_kernel<<<grid, 128, 0, st>>>((const block_iq3_s*)W_base, d_exp_idx_b, xq, xs, y, rows, nb, x_per_tk);
    } else {
        int rpb = (nb == 2) ? 64 : 16;
        dim3 grid((rows + rpb - 1) / rpb, 8 * B);
        iq3_s_gemv_sm86_top8_kernel<<<grid, 128, 0, st>>>((const block_iq3_s*)W_base, d_exp_idx_b, xq, xs, y, rows, nb, x_per_tk);
    }
}


// ---- Fused B=2 Expert-Dedup MoE (gate + up + SwiGLU + Q8_1) for IQ3_S & Q4_K ----
__device__ __forceinline__ void quant32_smem_to_q8(const float* s_val, int8_t* xq_dst, float* xs_dst, int lane) {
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

__global__ void __launch_bounds__(256, 4)
iq3_s_moe_fused_gate_up_swiglu_q8_b2_kernel(
    const block_iq3_s* __restrict__ W_gate_base,
    const block_iq3_s* __restrict__ W_up_base,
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
    __shared__ uint32_t s_grid[512];
    __shared__ float s_sw0[32], s_sw1[32];
    for (int i = threadIdx.x; i < 512; i += 256) s_grid[i] = IQ3S_GRID[i];
    __syncthreads();

    int sub_lane = threadIdx.x & 7;
    int local_r  = threadIdx.x >> 3; // 0..31 (exact 1 Q8_1 block!)
    int row      = blockIdx.x * 32 + local_r;
    if (row >= rows) return;

    size_t row_off = ((size_t)exp_id * (size_t)rows + (size_t)row) * (size_t)nb_per_row;
    const block_iq3_s* rg = W_gate_base + row_off;
    const block_iq3_s* ru = W_up_base   + row_off;
    int x0 = k >> 3;
    const int32_t* xq0 = x_q8_base     + (size_t)x0 * (size_t)nb_per_row * 64;
    const float*   xs0 = x_scales_base + (size_t)x0 * (size_t)nb_per_row * 8;

    if (match_k >= 0) {
        int x1 = match_k >> 3;
        const int32_t* xq1 = x_q8_base     + (size_t)x1 * (size_t)nb_per_row * 64;
        const float*   xs1 = x_scales_base + (size_t)x1 * (size_t)nb_per_row * 8;
        float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
        for (int b = 0; b < nb_per_row; ++b) {
            float2 vg = dot_iq3_s_coop8_b2(rg + b, xq0 + b * 64, xs0 + b * 8, xq1 + b * 64, xs1 + b * 8, s_grid, sub_lane);
            float2 vu = dot_iq3_s_coop8_b2(ru + b, xq0 + b * 64, xs0 + b * 8, xq1 + b * 64, xs1 + b * 8, s_grid, sub_lane);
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
            quant32_smem_to_q8(s_sw0, out_xq + ((size_t)k * rows + blk_idx * 32), out_xs + ((size_t)k * (rows / 32) + blk_idx), threadIdx.x);
        } else if (threadIdx.x < 64) {
            int blk_idx = blockIdx.x;
            quant32_smem_to_q8(s_sw1, out_xq + ((size_t)match_k * rows + blk_idx * 32), out_xs + ((size_t)match_k * (rows / 32) + blk_idx), threadIdx.x - 32);
        }
    } else {
        float g0 = 0.0f, u0 = 0.0f;
        for (int b = 0; b < nb_per_row; ++b) {
            g0 += dot_iq3_s_coop8(rg + b, xq0 + b * 64, xs0 + b * 8, s_grid, sub_lane);
            u0 += dot_iq3_s_coop8(ru + b, xq0 + b * 64, xs0 + b * 8, s_grid, sub_lane);
        }
        g0 += __shfl_down_sync(0xffffffff, g0, 4); g0 += __shfl_down_sync(0xffffffff, g0, 2); g0 += __shfl_down_sync(0xffffffff, g0, 1);
        u0 += __shfl_down_sync(0xffffffff, u0, 4); u0 += __shfl_down_sync(0xffffffff, u0, 2); u0 += __shfl_down_sync(0xffffffff, u0, 1);
        if (sub_lane == 0) s_sw0[local_r] = (g0 / (1.0f + expf(-g0))) * u0;
        __syncthreads();
        if (threadIdx.x < 32) {
            int blk_idx = blockIdx.x;
            quant32_smem_to_q8(s_sw0, out_xq + ((size_t)k * rows + blk_idx * 32), out_xs + ((size_t)k * (rows / 32) + blk_idx), threadIdx.x);
        }
    }
}

extern "C" void iq3_s_moe_fused_gate_up_swiglu_q8_b2_stream(
    const void* W_gate, const void* W_up, const int32_t* d_exp_idx,
    const int32_t* xq, const float* xs, int8_t* out_xq, float* out_xs,
    int rows, int cols, cudaStream_t st)
{
    dim3 grid((rows + 31) / 32, 16);
    iq3_s_moe_fused_gate_up_swiglu_q8_b2_kernel<<<grid, 256, 0, st>>>(
        (const block_iq3_s*)W_gate, (const block_iq3_s*)W_up, d_exp_idx, xq, xs, out_xq, out_xs, rows, cols / 256);
}


__global__ void __launch_bounds__(256, 4)
iq3_s_moe_fused_gate_up_swiglu_q8_b4_kernel(
    const block_iq3_s* __restrict__ W_gate_base,
    const block_iq3_s* __restrict__ W_up_base,
    const int32_t* __restrict__ d_exp_idx,
    const int32_t* __restrict__ x_q8_base,
    const float* __restrict__ x_scales_base,
    int8_t* __restrict__ out_xq,
    float* __restrict__ out_xs,
    int rows, int nb_per_row)
{
    int k = blockIdx.y; // 0..31
    int exp_id = d_exp_idx[k];
    for (int j = 0; j < k; ++j) if (d_exp_idx[j] == exp_id) return;
    int slots[4]; int n_m = 0;
    for (int j = k; j < 32; ++j) if (d_exp_idx[j] == exp_id && n_m < 4) slots[n_m++] = j;

    __shared__ uint32_t s_grid[512];
    __shared__ float s_sw[4][32];
    for (int i = threadIdx.x; i < 512; i += 256) s_grid[i] = IQ3S_GRID[i];
    __syncthreads();

    int sub_lane = threadIdx.x & 7;
    int local_r  = threadIdx.x >> 3;
    int row      = blockIdx.x * 32 + local_r;
    if (row >= rows) return;

    size_t row_off = ((size_t)exp_id * (size_t)rows + (size_t)row) * (size_t)nb_per_row;
    const block_iq3_s* rg = W_gate_base + row_off;
    const block_iq3_s* ru = W_up_base   + row_off;
    float gv[4] = {0,0,0,0}, uv[4] = {0,0,0,0};
    for (int b = 0; b < nb_per_row; ++b) {
        const block_iq3_s* bg = rg + b;
        const block_iq3_s* bu = ru + b;
        for (int m = 0; m < n_m; ++m) {
            int xm = slots[m] >> 3;
            const int32_t* xqm = x_q8_base     + (size_t)xm * (size_t)nb_per_row * 64 + b * 64;
            const float*   xsm = x_scales_base + (size_t)xm * (size_t)nb_per_row * 8  + b * 8;
            gv[m] += dot_iq3_s_coop8(bg, xqm, xsm, s_grid, sub_lane);
            uv[m] += dot_iq3_s_coop8(bu, xqm, xsm, s_grid, sub_lane);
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
        quant32_smem_to_q8(s_sw[w], out_xq + ((size_t)sk * rows + blockIdx.x * 32), out_xs + ((size_t)sk * (rows / 32) + blockIdx.x), l);
    }
}

__global__ void __launch_bounds__(128, 6)
iq3_s_gemv_sm86_top8_b4_dedup_kernel(
    const block_iq3_s* __restrict__ W_base,
    const int32_t* __restrict__ d_exp_idx,
    const int32_t* __restrict__ x_q8_base,
    const float* __restrict__ x_scales_base,
    float* __restrict__ y_base,
    int rows, int nb_per_row, int x_batched)
{
    int k = blockIdx.y; // 0..31
    int exp_id = d_exp_idx[k];
    for (int j = 0; j < k; ++j) if (d_exp_idx[j] == exp_id) return;
    int slots[4]; int n_m = 0;
    for (int j = k; j < 32; ++j) if (d_exp_idx[j] == exp_id && n_m < 4) slots[n_m++] = j;

    __shared__ uint32_t s_grid[512];
    for (int i = threadIdx.x; i < 512; i += 128) s_grid[i] = IQ3S_GRID[i];
    __syncthreads();

    int sub_lane = threadIdx.x & 7;
    int row = blockIdx.x * 16 + (threadIdx.x >> 3);
    if (row >= rows) return;
    const block_iq3_s* r = W_base + ((size_t)exp_id * (size_t)rows + (size_t)row) * (size_t)nb_per_row;
    float acc[4] = {0,0,0,0};
    for (int b = 0; b < nb_per_row; ++b) {
        const block_iq3_s* blk = r + b;
        for (int m = 0; m < n_m; ++m) {
            int xm = x_batched ? slots[m] : (slots[m] >> 3);
            const int32_t* xqm = x_q8_base     + (size_t)xm * (size_t)nb_per_row * 64 + b * 64;
            const float*   xsm = x_scales_base + (size_t)xm * (size_t)nb_per_row * 8  + b * 8;
            acc[m] += dot_iq3_s_coop8(blk, xqm, xsm, s_grid, sub_lane);
        }
    }
    for (int m = 0; m < n_m; ++m) {
        float a = acc[m];
        a += __shfl_down_sync(0xffffffff, a, 4); a += __shfl_down_sync(0xffffffff, a, 2); a += __shfl_down_sync(0xffffffff, a, 1);
        if (sub_lane == 0) y_base[(size_t)slots[m] * rows + row] = a;
    }
}

extern "C" void iq3_s_moe_fused_gate_up_swiglu_q8_b4_stream(
    const void* W_gate, const void* W_up, const int32_t* d_exp_idx,
    const int32_t* xq, const float* xs, int8_t* out_xq, float* out_xs,
    int rows, int cols, cudaStream_t st)
{
    dim3 grid((rows + 31) / 32, 32);
    iq3_s_moe_fused_gate_up_swiglu_q8_b4_kernel<<<grid, 256, 0, st>>>(
        (const block_iq3_s*)W_gate, (const block_iq3_s*)W_up, d_exp_idx, xq, xs, out_xq, out_xs, rows, cols / 256);
}
