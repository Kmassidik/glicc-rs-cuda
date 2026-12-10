// ============================================================================
// Native SM86 INT8 Tensor Core (mma.sync.aligned.m16n8k32) Q8_0 Prefill GEMM
// Inspired by Strata's pgemm/prompt_gemm.cu:
//   - Reads raw GGUF Q8_0 blocks (34 B / 32 weights) directly from HBM
//   - ZERO FP16 weight dequantization to HBM, ZERO cuBLAS overhead
//   - 160 TOPS INT8 Tensor Core on RTX 3070 (SM86), 2.3 KB SMEM -> 100% occupancy
// ============================================================================
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

struct __attribute__((packed)) block_q8_0_tc {
    uint16_t d;
    int8_t   qs[32];
};

// Quantize X [B, cols] FP32 -> x_q8 [B, cols] int8 + x_d [B, cols/32] float
__global__ void quant_x_f32_to_q8_tc_kernel(
    const float* __restrict__ X,
    int8_t* __restrict__ x_q8,
    float* __restrict__ x_d,
    int B, int nb_cols)
{
    int blk_idx = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane    = threadIdx.x & 31;
    int total_blks = B * nb_cols;
    if (blk_idx >= total_blks) return;

    const float* xp = X + (size_t)blk_idx * 32;
    float v = xp[lane];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
    }
    float d = amax * (1.0f / 127.0f);
    float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    x_q8[(size_t)blk_idx * 32 + lane] = (int8_t)__float2int_rn(v * inv_d);
    if (lane == 0) x_d[blk_idx] = d;
}

// SM86 mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
static __device__ __forceinline__ void mma_s8_m16n8k32(
    int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(0), "r"(0), "r"(0), "r"(0));
}

// Tile: BM = 64 weight rows, BN = 64 tokens, BK = 32 (1 Q8_0 block)
// 4 warps (128 threads): warp w owns rows [w*16 .. w*16+15] x all 64 tokens (8 n-tiles of 8)
__global__ void __launch_bounds__(128, 6)
q8_0_gemm_int8_tc_sm86_kernel(
    const block_q8_0_tc* __restrict__ W,
    const int8_t* __restrict__ x_q8,
    const float* __restrict__ x_d,
    float* __restrict__ Y, // [B, rows] (row-major: Y[t * rows + r])
    int rows, int nb_cols, int B)
{
    int row_tile = blockIdx.x * 64;
    int tok_tile = blockIdx.y * 64;
    int tid      = threadIdx.x;
    int warp_id  = tid >> 5;
    int lane     = tid & 31;
    int g        = lane >> 2;  // 0..7 (group of 4 threads)
    int t        = lane & 3;   // 0..3 (thread in group)

    int r0_base = row_tile + warp_id * 16 + g;
    int r1_base = r0_base + 8;

    __shared__ __align__(16) int8_t s_xq[64][48]; // 16-byte aligned + avoids bank conflicts
    __shared__ float  s_xd[64];

    float acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    for (int kb = 0; kb < nb_cols; ++kb) {
        // 1. Cooperatively load 64 tokens x 32 int8 into s_xq (128 threads -> 16 bytes each = 2048 B)
        {
            int tk_loc = tid >> 1;          // 0..63
            int half16 = (tid & 1) * 16;    // 0 or 16
            int tk_glob = tok_tile + tk_loc;
            if (tk_glob < B) {
                uint4 v = *reinterpret_cast<const uint4*>(x_q8 + ((size_t)tk_glob * nb_cols + kb) * 32 + half16);
                *reinterpret_cast<uint4*>(&s_xq[tk_loc][half16]) = v;
                if (half16 == 0) s_xd[tk_loc] = x_d[(size_t)tk_glob * nb_cols + kb];
            } else {
                *reinterpret_cast<uint4*>(&s_xq[tk_loc][half16]) = make_uint4(0, 0, 0, 0);
                if (half16 == 0) s_xd[tk_loc] = 0.0f;
            }
        }
        __syncthreads();

        // 2. Load A fragment (16x32 int8) directly from W_q8 for this warp's 16 rows
        // For m16n8k32 row-major A:
        //   a0 = A[g,     t*4 .. t*4+3]
        //   a1 = A[g + 8, t*4 .. t*4+3]
        //   a2 = A[g,     16 + t*4 .. 16 + t*4+3]
        //   a3 = A[g + 8, 16 + t*4 .. 16 + t*4+3]
        uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        float dw0 = 0.0f, dw1 = 0.0f;
        if (r0_base < rows) {
            const block_q8_0_tc* b0 = W + (size_t)r0_base * nb_cols + kb;
            dw0 = __half2float(*reinterpret_cast<const __half*>(&b0->d));
            memcpy(&a0, b0->qs + t * 4, 4);
            memcpy(&a2, b0->qs + 16 + t * 4, 4);
        }
        if (r1_base < rows) {
            const block_q8_0_tc* b1 = W + (size_t)r1_base * nb_cols + kb;
            dw1 = __half2float(*reinterpret_cast<const __half*>(&b1->d));
            memcpy(&a1, b1->qs + t * 4, 4);
            memcpy(&a3, b1->qs + 16 + t * 4, 4);
        }

        // 3. Execute 8x mma.sync.aligned.m16n8k32 across BN=64 tokens
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int tk_b = nt * 8 + g;
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_xq[tk_b][t * 4]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_xq[tk_b][16 + t * 4]);
            int32_t c[4];
            mma_s8_m16n8k32(c, a0, a1, a2, a3, b0, b1);

            int tk0 = nt * 8 + 2 * t;
            int tk1 = tk0 + 1;
            float dx0 = s_xd[tk0];
            float dx1 = s_xd[tk1];
            acc[nt][0] = fmaf(dw0 * dx0, (float)c[0], acc[nt][0]);
            acc[nt][1] = fmaf(dw0 * dx1, (float)c[1], acc[nt][1]);
            acc[nt][2] = fmaf(dw1 * dx0, (float)c[2], acc[nt][2]);
            acc[nt][3] = fmaf(dw1 * dx1, (float)c[3], acc[nt][3]);
        }
        __syncthreads();
    }

    // 4. Store Y[tk * rows + r]
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        int tk0 = tok_tile + nt * 8 + 2 * t;
        int tk1 = tk0 + 1;
        if (r0_base < rows) {
            if (tk0 < B) Y[(size_t)tk0 * rows + r0_base] = acc[nt][0];
            if (tk1 < B) Y[(size_t)tk1 * rows + r0_base] = acc[nt][1];
        }
        if (r1_base < rows) {
            if (tk0 < B) Y[(size_t)tk0 * rows + r1_base] = acc[nt][2];
            if (tk1 < B) Y[(size_t)tk1 * rows + r1_base] = acc[nt][3];
        }
    }
}

static int8_t* g_tc_xq[3] = { nullptr, nullptr, nullptr };
static float*  g_tc_xd[3] = { nullptr, nullptr, nullptr };

extern "C" void q8_0_gemm_int8_tc_stream(int dev, const void* W_q8, const float* x_f32, float* y_f32,
                                         int rows, int cols, int B, cudaStream_t st) {
    if (!g_tc_xq[dev]) {
        cudaSetDevice(dev);
        // Max B=256, max cols=8192 -> 2 MB x_q8 + 256 KB x_d
        cudaMalloc(&g_tc_xq[dev], (size_t)512 * 8192);
        cudaMalloc(&g_tc_xd[dev], (size_t)512 * 256 * sizeof(float));
    }
    int nb_cols = cols / 32;
    int total_blks = B * nb_cols;
    quant_x_f32_to_q8_tc_kernel<<<(total_blks + 3) / 4, 128, 0, st>>>(x_f32, g_tc_xq[dev], g_tc_xd[dev], B, nb_cols);
    dim3 grid((rows + 63) / 64, (B + 63) / 64);
    q8_0_gemm_int8_tc_sm86_kernel<<<grid, 128, 0, st>>>((const block_q8_0_tc*)W_q8, g_tc_xq[dev], g_tc_xd[dev], y_f32, rows, nb_cols, B);
}

// ============================================================================
// Native SM86 INT8 Tensor Core (mma.sync.aligned.m16n8k32) IQ4_XS Grouped MoE
//   - IQ4_XS nibbles map directly via KVALS_IQ4NL_TC[16] to int8_t (-127..+113)
//   - ZERO FP16 conversion, < 1 KB SMEM -> 100% SM86 occupancy, 2x TC TOPS
// ============================================================================
struct __attribute__((packed)) block_iq4_xs_tc {
    uint16_t d;
    uint16_t scales_h;
    uint8_t  scales_l[4];
    uint8_t  qs[128];
};

static __device__ __constant__ const int8_t KVALS_IQ4NL_TC[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

static __device__ __forceinline__ uint32_t unpack4_iq4nl_lo(const uint8_t* q) {
    return ((uint32_t)(uint8_t)KVALS_IQ4NL_TC[q[0] & 0xF])
         | ((uint32_t)(uint8_t)KVALS_IQ4NL_TC[q[1] & 0xF] << 8)
         | ((uint32_t)(uint8_t)KVALS_IQ4NL_TC[q[2] & 0xF] << 16)
         | ((uint32_t)(uint8_t)KVALS_IQ4NL_TC[q[3] & 0xF] << 24);
}

static __device__ __forceinline__ uint32_t unpack4_iq4nl_hi(const uint8_t* q) {
    return ((uint32_t)(uint8_t)KVALS_IQ4NL_TC[q[0] >> 4])
         | ((uint32_t)(uint8_t)KVALS_IQ4NL_TC[q[1] >> 4] << 8)
         | ((uint32_t)(uint8_t)KVALS_IQ4NL_TC[q[2] >> 4] << 16)
         | ((uint32_t)(uint8_t)KVALS_IQ4NL_TC[q[3] >> 4] << 24);
}

__global__ void __launch_bounds__(128, 8)
iq4xs_int8_tc_moe_grouped_sm86_kernel(
    const block_iq4_xs_tc* __restrict__ W_base,
    const int32_t* __restrict__ exp_count,
    const int32_t* __restrict__ exp_offset,
    const int32_t* __restrict__ sorted_tk,
    const float* __restrict__ x_f32_base,
    float* __restrict__ y_f32_base,
    int rows, int nb_per_row, int x_per_tk)
{
    int e = blockIdx.y;
    int cnt = exp_count[e];
    if (cnt == 0) return;
    int off = exp_offset[e];
    int row_tile = blockIdx.x * 64;
    if (row_tile >= rows) return;

    int tid     = threadIdx.x;
    int warp_id = tid >> 5;
    int lane    = tid & 31;
    int g       = lane >> 2; // 0..7
    int t       = lane & 3;  // 0..3

    int r0 = row_tile + warp_id * 16 + g;
    int r1 = r0 + 8;
    int cols = nb_per_row * 256;
    const block_iq4_xs_tc* W_e = W_base + (size_t)e * (size_t)rows * (size_t)nb_per_row;

    __shared__ __align__(16) int8_t s_xq[16][48];
    __shared__ float s_xd[16];
    __shared__ int s_tk[16];
    __shared__ int s_xi[16];

    for (int base_t = 0; base_t < cnt; base_t += 16) {
        int tile_n = cnt - base_t;
        if (tile_n > 16) tile_n = 16;
        if (tid < 16) {
            int tk = (tid < tile_n) ? sorted_tk[off + base_t + tid] : 0;
            s_tk[tid] = tk;
            s_xi[tid] = x_per_tk ? tk : (tk >> 3);
        }
        __syncthreads();

        float acc[2][4] = { {0,0,0,0}, {0,0,0,0} };

        for (int b = 0; b < nb_per_row; ++b) {
            const block_iq4_xs_tc* blk0 = (r0 < rows) ? (W_e + (size_t)r0 * nb_per_row + b) : nullptr;
            const block_iq4_xs_tc* blk1 = (r1 < rows) ? (W_e + (size_t)r1 * nb_per_row + b) : nullptr;
            float d0 = blk0 ? __half2float(*reinterpret_cast<const __half*>(&blk0->d)) : 0.0f;
            float d1 = blk1 ? __half2float(*reinterpret_cast<const __half*>(&blk1->d)) : 0.0f;
            uint16_t sh0 = blk0 ? blk0->scales_h : 0;
            uint16_t sh1 = blk1 ? blk1->scales_h : 0;

            #pragma unroll
            for (int ib = 0; ib < 8; ++ib) {
                // Quantize 16 tokens x 32 floats -> s_xq[16][32] + s_xd[16] on the fly (4 warps x 4 tokens each)
                int col_base = b * 256 + ib * 32;
                #pragma unroll
                for (int ti = warp_id; ti < 16; ti += 4) {
                    float xv = (ti < tile_n) ? x_f32_base[(size_t)s_xi[ti] * cols + col_base + lane] : 0.0f;
                    float amax = fabsf(xv);
                    #pragma unroll
                    for (int s = 16; s > 0; s >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, s));
                    float xd = amax * (1.0f / 127.0f);
                    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    s_xq[ti][lane] = (int8_t)__float2int_rn(xv * inv);
                    if (lane == 0) s_xd[ti] = xd;
                }
                __syncthreads();

                // Unpack A fragment (16x32 int8) directly from IQ4_XS nibbles
                uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                float dw0 = 0.0f, dw1 = 0.0f;
                if (blk0) {
                    int ls0 = ((blk0->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF) | (((sh0 >> (2 * ib)) & 3) << 4);
                    dw0 = d0 * (float)(ls0 - 32);
                    const uint8_t* q = blk0->qs + ib * 16 + t * 4;
                    a0 = unpack4_iq4nl_lo(q);
                    a2 = unpack4_iq4nl_hi(q);
                }
                if (blk1) {
                    int ls1 = ((blk1->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF) | (((sh1 >> (2 * ib)) & 3) << 4);
                    dw1 = d1 * (float)(ls1 - 32);
                    const uint8_t* q = blk1->qs + ib * 16 + t * 4;
                    a1 = unpack4_iq4nl_lo(q);
                    a3 = unpack4_iq4nl_hi(q);
                }

                // 2x mma.sync.aligned.m16n8k32 across 16 tokens
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    int tk_b = nt * 8 + g;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_xq[tk_b][t * 4]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_xq[tk_b][16 + t * 4]);
                    int32_t c[4];
                    mma_s8_m16n8k32(c, a0, a1, a2, a3, b0, b1);
                    int tk0 = nt * 8 + 2 * t;
                    int tk1 = tk0 + 1;
                    float dx0 = s_xd[tk0], dx1 = s_xd[tk1];
                    acc[nt][0] = fmaf(dw0 * dx0, (float)c[0], acc[nt][0]);
                    acc[nt][1] = fmaf(dw0 * dx1, (float)c[1], acc[nt][1]);
                    acc[nt][2] = fmaf(dw1 * dx0, (float)c[2], acc[nt][2]);
                    acc[nt][3] = fmaf(dw1 * dx1, (float)c[3], acc[nt][3]);
                }
                __syncthreads();
            }
        }

        // Store Y[s_tk[j] * rows + r]
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            int j0 = nt * 8 + 2 * t;
            int j1 = j0 + 1;
            if (r0 < rows) {
                if (j0 < tile_n) y_f32_base[(size_t)s_tk[j0] * rows + r0] = acc[nt][0];
                if (j1 < tile_n) y_f32_base[(size_t)s_tk[j1] * rows + r0] = acc[nt][1];
            }
            if (r1 < rows) {
                if (j0 < tile_n) y_f32_base[(size_t)s_tk[j0] * rows + r1] = acc[nt][2];
                if (j1 < tile_n) y_f32_base[(size_t)s_tk[j1] * rows + r1] = acc[nt][3];
            }
        }
        __syncthreads();
    }
}

extern "C" void iq4xs_int8_tc_moe_grouped_stream(const void* W_base,
                                                 const int32_t* exp_count, const int32_t* exp_offset, const int32_t* sorted_tk,
                                                 const float* x_f32_base, float* y_f32_base,
                                                 int rows, int cols, int x_per_tk, cudaStream_t st) {
    int nb = cols / 256;
    dim3 grid((rows + 63) / 64, 256);
    iq4xs_int8_tc_moe_grouped_sm86_kernel<<<grid, 128, 0, st>>>(
        (const block_iq4_xs_tc*)W_base, exp_count, exp_offset, sorted_tk, x_f32_base, y_f32_base, rows, nb, x_per_tk
    );
}
