// ============================================================================
// glicc-rs-cuda: Muse-Glimmer-1.5-30B Native 3-GPU Tensor Parallel Engine
// Target Hardware: 3x NVIDIA RTX 3060 Ti (SM 8.6, 8 GB GDDR6 each, no P2P)
//
// Key Engineering Properties:
//   - True TP=3 across all 3 GPUs (1,344 GB/s aggregate GDDR6 bandwidth)
//   - Exact 256-weight IQ4_XS super-block alignment (zero padding / requant):
//       * Attention Q/Gate/O: 12 / 10 / 10 heads (1536 / 1280 / 1280 = 6/5/5 blks)
//       * Dense FFN Gate/Up/Down: 6656 / 6656 / 6656 (26/26/26 blks)
//       * Vocab LM Head (Q6_K): 67350 / 67350 / 67348 rows
//   - Pure CUDA Pinned-Host FP16 AllReduce (50 us @ B=1, 85 us @ B=16)
//   - Hybrid SWA=2048 (39 layers) + Global (13 layers) F16 KV Cache
//   - 8-lane coalesced __dp4a IQ4_XS / Q5_K / Q6_K GEMV & B-batched GEMM
//   - Target-layer hidden capture [2, 14, 26, 38, 50] for DFlash-2
// ============================================================================

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <vector>
#include <string>
#include <unordered_map>
#include <chrono>
#include <algorithm>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <dlfcn.h>

// ---- Minimal NCCL C ABI (zero header dependency, loaded via dlopen("libnccl.so.2")) ----
typedef struct ncclComm* ncclComm_t;
typedef int ncclResult_t;
static constexpr int NCCL_FLOAT32  = 7;
static constexpr int NCCL_BFLOAT16 = 9;
static constexpr int NCCL_SUM      = 0;
typedef ncclResult_t (*pfn_ncclCommInitAll)(ncclComm_t*, int, const int*);
typedef ncclResult_t (*pfn_ncclGroupStart)();
typedef ncclResult_t (*pfn_ncclGroupEnd)();
typedef ncclResult_t (*pfn_ncclAllReduce)(const void*, void*, size_t, int, int, ncclComm_t, cudaStream_t);
typedef ncclResult_t (*pfn_ncclBroadcast)(const void*, void*, size_t, int, int, ncclComm_t, cudaStream_t);

struct NcclRuntime {
    void* handle;
    pfn_ncclCommInitAll comm_init_all;
    pfn_ncclGroupStart  group_start;
    pfn_ncclGroupEnd    group_end;
    pfn_ncclAllReduce   all_reduce;
    pfn_ncclBroadcast   broadcast;
    ncclComm_t          comms[3];
    bool                enabled;
};

static void nccl_try_init(NcclRuntime& nc) {
    memset(&nc, 0, sizeof(nc));
    const char* paths[] = {
        "/root/Desktop/selfhostllm/.venv/lib/python3.12/site-packages/nvidia/nccl/lib/libnccl.so.2",
        "libnccl.so.2",
        "/usr/lib/x86_64-linux-gnu/libnccl.so.2",
        nullptr
    };
    for (int i = 0; paths[i]; i++) {
        nc.handle = dlopen(paths[i], RTLD_NOW | RTLD_GLOBAL);
        if (nc.handle) {
            fprintf(stderr, "[MUSE-TP3] Loaded NCCL from %s\n", paths[i]);
            break;
        }
    }
    if (!nc.handle) return;
    nc.comm_init_all = (pfn_ncclCommInitAll)dlsym(nc.handle, "ncclCommInitAll");
    nc.group_start   = (pfn_ncclGroupStart) dlsym(nc.handle, "ncclGroupStart");
    nc.group_end     = (pfn_ncclGroupEnd)   dlsym(nc.handle, "ncclGroupEnd");
    nc.all_reduce    = (pfn_ncclAllReduce)  dlsym(nc.handle, "ncclAllReduce");
    nc.broadcast     = (pfn_ncclBroadcast)  dlsym(nc.handle, "ncclBroadcast");
    if (!nc.comm_init_all || !nc.group_start || !nc.group_end || !nc.all_reduce) return;
    int devs[3] = {0, 1, 2};
    ncclResult_t r = nc.comm_init_all(nc.comms, 3, devs);
    if (r == 0) {
        nc.enabled = true;
        fprintf(stderr, "[MUSE-TP3] NCCL 3-GPU async AllReduce ENABLED!\n");
    } else {
        fprintf(stderr, "[MUSE-TP3] ncclCommInitAll returned %d, falling back to pinned-host AllReduce\n", r);
    }
}

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "[MUSE-TP3] CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while (0)

// ---- Model Constants (Muse-Glimmer-1.5-30B) ----
static constexpr int MUSE_N_LAYERS     = 52;
static constexpr int MUSE_N_EMBD       = 6656;
static constexpr int MUSE_N_FF         = 19968;
static constexpr int MUSE_N_FF_SHARD   = 6656; // 19968 / 3 = 6656 (exact!)
static constexpr int MUSE_N_HEAD       = 32;
static constexpr int MUSE_N_HEAD_KV    = 2;
static constexpr int MUSE_HEAD_DIM     = 128;
static constexpr int MUSE_N_VOCAB      = 202048;
static constexpr int MUSE_SWA_WINDOW   = 2048;
static constexpr int MUSE_MAX_BATCH     = 16;   // DFlash-2 decode/verify batch size = 16
static constexpr int MUSE_PREFILL_BATCH = 512;  // Turbo B=512 cuBLAS FP16 Tensor Core prefill!
static constexpr float MUSE_RMS_EPS    = 1e-5f;
static constexpr float MUSE_POST_EPS   = 1e-8f;
static constexpr float MUSE_ROPE_BASE  = 500000.0f;
static constexpr float MUSE_LOGIT_SCALE = 0.1961161345243454f;
static constexpr float MUSE_SOFTCAP    = 20.0f;

static constexpr int MUSE_Q_HEADS[3]   = {12, 10, 10};
static constexpr int MUSE_Q_OFFSET[3]  = {0, 12, 22};
static constexpr int MUSE_VOCAB_N[3]   = {67350, 67350, 67348};
static constexpr int MUSE_VOCAB_OFF[3] = {0, 67350, 134700};
static constexpr int MUSE_TARGET_LAYERS[5] = {2, 14, 26, 38, 50};

// ---- Packed GGML Quant Structs ----
struct __attribute__((packed)) muse_block_iq4_xs {
    uint16_t d;
    uint16_t scales_h;
    uint8_t  scales_l[4];
    uint8_t  qs[128];
}; // 136 bytes / 256 weights

struct __attribute__((packed)) muse_block_q5_k {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qh[32];
    uint8_t  qs[128];
}; // 176 bytes / 256 weights

struct __attribute__((packed)) muse_block_q6_k {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t  scales[16];
    uint16_t d;
}; // 210 bytes / 256 weights

struct __attribute__((packed)) muse_block_q8_1 {
    float  d;      // scale
    float  s;      // sum of unscaled x (for dmin terms in Q5_K)
    int8_t qs[32]; // quantized int8 values
}; // 40 bytes / 32 floats

// ---- Boot-Time Repacked SM86 MMA-Coalesced IQ4_XS Tile (16 rows x 32 weights) ----
// 100% coalesced 128-byte warp reads for BOTH B=1 (4-lane __dp4a) and B=2..16 (mma.sync.m16n8k32)!
struct alignas(16) MuseIQ4MmaTile {
    uint32_t qs_lo[32]; // rows 0..7:  lane t=(g*4+r) reads row g,   bytes r*4..r*4+3 (128B coalesced)
    uint32_t qs_hi[32]; // rows 8..15: lane t=(g*4+r) reads row g+8, bytes r*4..r*4+3 (128B coalesced)
    uint16_t dl[16];    // precomputed fp16: d * (ls - 32) for rows 0..15 (32B, zero runtime scale unpack!)
}; // 288 bytes per 16x32 tile

static inline uint16_t fp32_to_fp16_host(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x1000u) >> 13));
}

static __device__ __constant__ const int8_t MUSE_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};
static const int8_t MUSE_IQ4NL_HOST[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

static inline float fp16_to_fp32_host(uint16_t h) {
    uint32_t s = (h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t f;
    if (e == 0) {
        if (m == 0) f = s;
        else {
            e = 1;
            while (!(m & 0x0400u)) { m <<= 1; e--; }
            m &= 0x03FFu;
            f = s | ((e + 112) << 23) | (m << 13);
        }
    } else if (e == 31) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + 112) << 23) | (m << 13);
    }
    float out;
    memcpy(&out, &f, 4);
    return out;
}

static inline void dequant_iq4_xs_row_host(const muse_block_iq4_xs* row, float* out, int K) {
    int nb = K / 256;
    for (int b = 0; b < nb; b++) {
        float d = fp16_to_fp32_host(row[b].d);
        uint16_t sh = row[b].scales_h;
        for (int ib = 0; ib < 8; ib++) {
            int ls = ((row[b].scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F) | (((sh >> (2 * ib)) & 0x03) << 4);
            float dl = d * (float)(ls - 32);
            const uint8_t* q = row[b].qs + ib * 16;
            float* dst = out + b * 256 + ib * 32;
            for (int j = 0; j < 16; j++) {
                dst[j]      = dl * (float)MUSE_IQ4NL_HOST[q[j] & 0x0F];
                dst[j + 16] = dl * (float)MUSE_IQ4NL_HOST[q[j] >> 4];
            }
        }
    }
}

// Repack [M, K/256] row-major IQ4_XS (with optional K-block slice) into [M/16, K/32] MuseIQ4MmaTile
static void repack_iq4_xs_to_mma(
    const muse_block_iq4_xs* src, int src_stride_blks, int k_blk_off,
    int M, int K, std::vector<MuseIQ4MmaTile>& out
) {
    int n_m_tiles = M / 16;
    int n_k_tiles = K / 32; // = (K/256) * 8
    int nb_k = K / 256;
    out.resize((size_t)n_m_tiles * n_k_tiles);
    for (int mt = 0; mt < n_m_tiles; mt++) {
        for (int blk = 0; blk < nb_k; blk++) {
            for (int ib = 0; ib < 8; ib++) {
                MuseIQ4MmaTile& tile = out[(size_t)mt * n_k_tiles + blk * 8 + ib];
                for (int rr = 0; rr < 16; rr++) {
                    const muse_block_iq4_xs& wb = src[(size_t)(mt * 16 + rr) * src_stride_blks + k_blk_off + blk];
                    float df = fp16_to_fp32_host(wb.d);
                    int ls = ((wb.scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F) | (((wb.scales_h >> (2 * ib)) & 0x03) << 4);
                    tile.dl[rr] = fp32_to_fp16_host(df * (float)(ls - 32));
                    const uint32_t* qsrc = reinterpret_cast<const uint32_t*>(wb.qs + ib * 16);
                    uint32_t* qdst = (rr < 8) ? (tile.qs_lo + rr * 4) : (tile.qs_hi + (rr - 8) * 4);
                    qdst[0] = qsrc[0]; qdst[1] = qsrc[1]; qdst[2] = qsrc[2]; qdst[3] = qsrc[3];
                }
            }
        }
    }
}

// ============================================================================
// CUDA Kernels (SM 8.6 Optimized)
// ============================================================================

static __device__ __forceinline__ int32_t muse_pack4(int a, int b, int c, int d) {
    return (a & 0xFF) | ((b & 0xFF) << 8) | ((c & 0xFF) << 16) | ((d & 0xFF) << 24);
}

static __device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    return v;
}

static inline void dequant_q5_k_row_host(const muse_block_q5_k* row, uint16_t* out_fp16, int K) {
    int nb = K / 256;
    for (int b = 0; b < nb; b++) {
        float d    = fp16_to_fp32_host(row[b].d);
        float dmin = fp16_to_fp32_host(row[b].dmin);
        for (int ib = 0; ib < 8; ib++) {
            uint8_t sc, m;
            if (ib < 4) {
                sc = row[b].scales[ib] & 63;
                m  = row[b].scales[ib + 4] & 63;
            } else {
                sc = (row[b].scales[ib + 4] & 0xF) | ((row[b].scales[ib - 4] >> 6) << 4);
                m  = (row[b].scales[ib + 4] >> 4)  | ((row[b].scales[ib    ] >> 6) << 4);
            }
            float dl = d * (float)sc;
            float ml = dmin * (float)m;
            int qs_grp = ib >> 1;
            int is_hi  = ib & 1;
            int hm_bit = 1 << ib;
            const uint8_t* qs = row[b].qs + qs_grp * 32;
            const uint8_t* qh = row[b].qh;
            uint16_t* dst = out_fp16 + b * 256 + ib * 32;
            for (int l = 0; l < 32; l++) {
                int q = (is_hi ? (qs[l] >> 4) : (qs[l] & 0xF)) | ((qh[l] & hm_bit) ? 16 : 0);
                dst[l] = fp32_to_fp16_host(dl * (float)q - ml);
            }
        }
    }
}

static inline void dequant_iq4_xs_row_fp16_host(const muse_block_iq4_xs* row, uint16_t* out_fp16, int K) {
    float tmp[MUSE_N_EMBD];
    dequant_iq4_xs_row_host(row, tmp, K);
    for (int i = 0; i < K; i++) out_fp16[i] = fp32_to_fp16_host(tmp[i]);
}

// ---- Dequantize chunk of Q6_K [M_chunk, K/256] -> FP16 [M_chunk, K] on GPU for cuBLAS HGEMM ----
__global__ void muse_dequant_q6_k_fp16_kernel(
    const muse_block_q6_k* __restrict__ W,
    __half*                __restrict__ out,
    int M, int K
) {
    int row = blockIdx.x;
    if (row >= M) return;
    int nb = K >> 8;
    int tid = threadIdx.x; // 0..255 (1 thread per element in a 256-elem Q6_K block)
    int half_idx = tid >> 7;        // 0 or 1
    int rem      = tid & 127;       // 0..127
    int q_grp    = rem >> 5;        // 0..3
    int l        = rem & 31;        // 0..31
    int ql_off   = half_idx * 64 + (q_grp & 1) * 32 + l;
    int qh_off   = half_idx * 32 + l;
    int ql_shift = (q_grp >= 2) ? 4 : 0;
    int qh_shift = q_grp * 2;
    int sc_idx   = half_idx * 8 + q_grp * 2 + (l >> 4);

    const muse_block_q6_k* w_row = W + (size_t)row * nb;
    __half* dst_row = out + (size_t)row * K;
    for (int blk = 0; blk < nb; blk++) {
        const muse_block_q6_k* wb = w_row + blk;
        float d = __half2float(__ldg(reinterpret_cast<const __half*>(&wb->d)));
        int q = (((__ldg(&wb->ql[ql_off]) >> ql_shift) & 0xF) | (((__ldg(&wb->qh[qh_off]) >> qh_shift) & 3) << 4)) - 32;
        float dl = d * (float)__ldg(&wb->scales[sc_idx]);
        dst_row[blk * 256 + tid] = __float2half(dl * (float)q);
    }
}

// ---- Zero-Copy GPU-0 FP32 AllReduce Kernel (67% less PCIe traffic, 100% FP32 precision!) ----
// GPU 0 reads its own VRAM partial + GPU1/GPU2 pinned mapped host partials, writes GPU0 VRAM + h_reduced!
__global__ void muse_reduce3_gpu0_fp32_kernel(
    float*       __restrict__ d0,     // GPU 0 VRAM in/out
    const float* __restrict__ h1,     // GPU 1 mapped host partial
    const float* __restrict__ h2,     // GPU 2 mapped host partial
    float*       __restrict__ h_out,  // mapped host output for GPU 1 & 2
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float s = d0[i] + h1[i] + h2[i];
        d0[i] = s;
        h_out[i] = s;
    }
}

__global__ void muse_fp32_to_fp16_kernel(const float* __restrict__ in, __half* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half(in[i]);
}

__global__ void muse_apply_logit_cap_kernel(float* __restrict__ logits, int n, float scale, float softcap) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float l = logits[i] * scale;
        if (softcap > 0.0f) l = softcap * tanhf(l / softcap);
        logits[i] = l;
    }
}

// ---- Quantize FP32 [B, K] -> Q8_1 [B, K/32] ----
__global__ void muse_quantize_q8_1_kernel(const float* __restrict__ x, muse_block_q8_1* __restrict__ out, int K) {
    int b_idx = blockIdx.y;
    int blk   = blockIdx.x * blockDim.y + threadIdx.y;
    int nb    = K >> 5;
    if (blk >= nb) return;

    int lane = threadIdx.x; // 0..31
    float v = x[(size_t)b_idx * K + (blk << 5) + lane];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));

    float d = amax / 127.0f;
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * id);
    q = max(-127, min(127, q));

    float sum = v;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);

    muse_block_q8_1* dst = out + (size_t)b_idx * nb + blk;
    dst->qs[lane] = (int8_t)q;
    if (lane == 0) {
        dst->d = d;
        dst->s = sum;
    }
}

// ---- RMSNorm (optional weight, optional Q8_1 + FP16 fused output) ----
__global__ void muse_rmsnorm_q8_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y_fp32,
    __half* __restrict__ y_fp16,
    muse_block_q8_1* __restrict__ y_q8,
    int N, float eps
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    const float* xb = x + (size_t)b * N;
    float* yb = y_fp32 ? (y_fp32 + (size_t)b * N) : nullptr;
    __half* yh = y_fp16 ? (y_fp16 + (size_t)b * N) : nullptr;

    float ss = 0.0f;
    for (int i = tid; i < N; i += blockDim.x) {
        float v = xb[i];
        ss += v * v;
    }
    ss = warp_reduce_sum(ss);
    __shared__ float smem[32];
    int wid = tid >> 5, lane = tid & 31;
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        ss = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        ss = warp_reduce_sum(ss);
        if (lane == 0) smem[0] = rsqrtf(ss / (float)N + eps);
    }
    __syncthreads();
    float inv = smem[0];

    // Write FP32, FP16, and/or quantize directly to Q8_1 (1 warp per 32-elem block)
    int nb = N >> 5;
    int n_warps = blockDim.x >> 5;
    for (int blk = wid; blk < nb; blk += n_warps) {
        int idx = (blk << 5) + lane;
        float v = xb[idx] * inv * (w ? w[idx] : 1.0f);
        if (yb) yb[idx] = v;
        if (yh) yh[idx] = __float2half(v);
        if (y_q8) {
            float amax = fabsf(v);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            float d = amax / 127.0f;
            float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = max(-127, min(127, __float2int_rn(v * id)));
            float sum = v;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
            muse_block_q8_1* dst = y_q8 + (size_t)b * nb + blk;
            dst->qs[lane] = (int8_t)q;
            if (lane == 0) { dst->d = d; dst->s = sum; }
        }
    }
}

// ---- Fused Post-Norm (1e-8) + Residual Add + Optional Pre-Norm (1e-5) + FP16 + Q8_1 ----
__global__ void muse_postnorm_res_prenorm_q8_kernel(
    const float*  __restrict__ partial_sum, // [B, N] from FP32 AllReduce
    const float*  __restrict__ post_w,      // [N]
    float*        __restrict__ residual,    // [B, N] in/out
    const float*  __restrict__ pre_w,       // [N] optional
    __half*       __restrict__ out_fp16,    // [B, N] optional
    muse_block_q8_1* __restrict__ out_q8,   // [B, N/32] optional
    int N, float post_eps, float pre_eps
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int wid = tid >> 5, lane = tid & 31;
    int n_warps = blockDim.x >> 5;
    const float* pb = partial_sum + (size_t)b * N;
    float* rb = residual + (size_t)b * N;
    __half* yh = out_fp16 ? (out_fp16 + (size_t)b * N) : nullptr;

    // 1. RMS of partial_sum
    float ss1 = 0.0f;
    for (int i = tid; i < N; i += blockDim.x) {
        float v = pb[i];
        ss1 += v * v;
    }
    ss1 = warp_reduce_sum(ss1);
    __shared__ float smem[32];
    if (lane == 0) smem[wid] = ss1;
    __syncthreads();
    if (wid == 0) {
        ss1 = (lane < n_warps) ? smem[lane] : 0.0f;
        ss1 = warp_reduce_sum(ss1);
        if (lane == 0) smem[0] = rsqrtf(ss1 / (float)N + post_eps);
    }
    __syncthreads();
    float inv1 = smem[0];

    // 2. Update residual and compute RMS for pre-norm simultaneously
    float ss2 = 0.0f;
    for (int i = tid; i < N; i += blockDim.x) {
        float r = rb[i] + pb[i] * inv1 * post_w[i];
        rb[i] = r;
        ss2 += r * r;
    }
    if (!out_q8 && !yh) return;

    ss2 = warp_reduce_sum(ss2);
    if (lane == 0) smem[wid] = ss2;
    __syncthreads();
    if (wid == 0) {
        ss2 = (lane < n_warps) ? smem[lane] : 0.0f;
        ss2 = warp_reduce_sum(ss2);
        if (lane == 0) smem[0] = rsqrtf(ss2 / (float)N + pre_eps);
    }
    __syncthreads();
    float inv2 = smem[0];

    int nb = N >> 5;
    for (int blk = wid; blk < nb; blk += n_warps) {
        int idx = (blk << 5) + lane;
        float v = rb[idx] * inv2 * pre_w[idx];
        if (yh) yh[idx] = __float2half(v);
        if (out_q8) {
            float amax = fabsf(v);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            float d = amax / 127.0f;
            float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = max(-127, min(127, __float2int_rn(v * id)));
            float sum = v;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
            muse_block_q8_1* dst = out_q8 + (size_t)b * nb + blk;
            dst->qs[lane] = (int8_t)q;
            if (lane == 0) { dst->d = d; dst->s = sum; }
        }
    }
}

// ---- 0-Conflict Register-Only IQ4NL 4-Byte Unpacker via SM86 __byte_perm ----
// Packs 4 nibbles (n0, n1, n2, n3) -> 4 signed int8_t in 1 int32_t (ZERO SMEM, ZERO bank conflicts!)
static __device__ __forceinline__ uint32_t iq4nl_unpack4(uint32_t n0, uint32_t n1, uint32_t n2, uint32_t n3) {
    // Low 8 values:  {-127, -104, -83, -65, -49, -35, -22, -10}
    //   0x81, 0x98, 0xAD, 0xBF  |  0xCF, 0xDD, 0xEA, 0xF6
    // High 8 values: {1, 13, 25, 38, 53, 69, 89, 113}
    //   0x01, 0x0D, 0x19, 0x26  |  0x35, 0x45, 0x59, 0x71
    constexpr uint32_t LO_A = 0xBFAD9881u;
    constexpr uint32_t LO_B = 0xF6EADDCFu;
    constexpr uint32_t HI_A = 0x26190D01u;
    constexpr uint32_t HI_B = 0x71594535u;
    uint32_t sel = (n0 & 7u) | ((n1 & 7u) << 4) | ((n2 & 7u) << 8) | ((n3 & 7u) << 12);
    uint32_t vlo = __byte_perm(LO_A, LO_B, sel);
    uint32_t vhi = __byte_perm(HI_A, HI_B, sel);
    // Build per-byte mask: 0xFF where nibble >= 8, 0x00 where nibble < 8
    uint32_t m0 = (n0 & 8u) ? 0x000000FFu : 0u;
    uint32_t m1 = (n1 & 8u) ? 0x0000FF00u : 0u;
    uint32_t m2 = (n2 & 8u) ? 0x00FF0000u : 0u;
    uint32_t m3 = (n3 & 8u) ? 0xFF000000u : 0u;
    uint32_t mask = m0 | m1 | m2 | m3;
    return (vlo & ~mask) | (vhi & mask);
}

// ---- SM 8.6 INT8 Tensor Core mma.sync.m16n8k32 Helper ----
static __device__ __forceinline__ void mma_s8_m16n8k32(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    int32_t z = 0;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(z), "r"(z), "r"(z), "r"(z)
    );
}

// ---- ULTRA-FAST REPACKED IQ4_XS B=1 GEMV (100% Coalesced 128B Warp Reads, 16 rows/warp!) ----
__global__ void muse_gemv_iq4_repacked_b1_kernel(
    const MuseIQ4MmaTile*  __restrict__ W, // [M/16, K/32]
    const muse_block_q8_1* __restrict__ X, // [K/32]
    float*                 __restrict__ Y, // [M]
    int M, int K
) {
    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2; // 0..7 (row within 8-row half)
    int r    = lane & 3;  // 0..3 (4 bytes of qs = 4 lo + 4 hi elements)

    int mt = blockIdx.x * (blockDim.x >> 5) + wid;
    int row0 = mt * 16 + g;
    int row1 = row0 + 8;
    if (mt * 16 >= M) return;

    int n_kt = K >> 5; // K / 32
    const MuseIQ4MmaTile* w_row = W + (size_t)mt * n_kt;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int kt = 0; kt < n_kt; kt++) {
        const MuseIQ4MmaTile* tile = w_row + kt;
        // 100% COALESCED 128-BYTE WARP LOADS!
        uint32_t q0 = __ldg(&tile->qs_lo[lane]);
        uint32_t q1 = __ldg(&tile->qs_hi[lane]);
        float dl0 = __half2float(__ldg(reinterpret_cast<const __half*>(&tile->dl[g])));
        float dl1 = __half2float(__ldg(reinterpret_cast<const __half*>(&tile->dl[g + 8])));

        int32_t a0 = (int32_t)iq4nl_unpack4(q0 & 0xFu, (q0 >> 8) & 0xFu, (q0 >> 16) & 0xFu, (q0 >> 24) & 0xFu);
        int32_t a2 = (int32_t)iq4nl_unpack4((q0 >> 4) & 0xFu, (q0 >> 12) & 0xFu, (q0 >> 20) & 0xFu, (q0 >> 28) & 0xFu);
        int32_t a1 = (int32_t)iq4nl_unpack4(q1 & 0xFu, (q1 >> 8) & 0xFu, (q1 >> 16) & 0xFu, (q1 >> 24) & 0xFu);
        int32_t a3 = (int32_t)iq4nl_unpack4((q1 >> 4) & 0xFu, (q1 >> 12) & 0xFu, (q1 >> 20) & 0xFu, (q1 >> 28) & 0xFu);

        const muse_block_q8_1* xb = X + kt;
        int32_t x0 = __ldg(reinterpret_cast<const int32_t*>(xb->qs + r * 4));
        int32_t x1 = __ldg(reinterpret_cast<const int32_t*>(xb->qs + 16 + r * 4));
        float xd = __ldg(&xb->d);

        int dp0 = __dp4a(a0, x0, 0); dp0 = __dp4a(a2, x1, dp0);
        int dp1 = __dp4a(a1, x0, 0); dp1 = __dp4a(a3, x1, dp1);
        acc0 += dl0 * xd * (float)dp0;
        acc1 += dl1 * xd * (float)dp1;
    }

    // 4-lane reduction within each group of 4 lanes (r = 0..3)
    acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 2);
    acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 1);
    acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 2);
    acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 1);
    if (r == 0) {
        if (row0 < M) Y[row0] = acc0;
        if (row1 < M) Y[row1] = acc1;
    }
}

// ---- Turbo Prefill Kernels: Coalesced MuseIQ4MmaTile -> FP16 Dequant + BF16 AllReduce + SwiGLU FP16 ----
// 4 warps/block = 128 threads = 4 (16x32) tiles per block -> unpacks directly into gpu.d_lm_f16_tile [M, K]
__global__ void muse_dequant_iq4_repacked_fp16_kernel(
    const MuseIQ4MmaTile* __restrict__ W,   // [M/16, K/32]
    __half*               __restrict__ dst, // [M, K]
    int M, int K
) {
    int n_mt = M >> 4;
    int n_kt = K >> 5;
    int tile_idx = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (tile_idx >= n_mt * n_kt) return;
    int mt   = tile_idx / n_kt;
    int kt   = tile_idx - mt * n_kt;
    int lane = threadIdx.x & 31;
    int g    = lane >> 2;
    int r    = lane & 3;

    const MuseIQ4MmaTile* tile = W + tile_idx;
    uint32_t q0 = __ldg(&tile->qs_lo[lane]);
    uint32_t q1 = __ldg(&tile->qs_hi[lane]);
    float dl0 = __half2float(__ldg(reinterpret_cast<const __half*>(&tile->dl[g])));
    float dl1 = __half2float(__ldg(reinterpret_cast<const __half*>(&tile->dl[g + 8])));

    uint32_t a0 = iq4nl_unpack4(q0 & 0xFu, (q0 >> 8) & 0xFu, (q0 >> 16) & 0xFu, (q0 >> 24) & 0xFu);
    uint32_t a2 = iq4nl_unpack4((q0 >> 4) & 0xFu, (q0 >> 12) & 0xFu, (q0 >> 20) & 0xFu, (q0 >> 28) & 0xFu);
    uint32_t a1 = iq4nl_unpack4(q1 & 0xFu, (q1 >> 8) & 0xFu, (q1 >> 16) & 0xFu, (q1 >> 24) & 0xFu);
    uint32_t a3 = iq4nl_unpack4((q1 >> 4) & 0xFu, (q1 >> 12) & 0xFu, (q1 >> 20) & 0xFu, (q1 >> 28) & 0xFu);

    int row0 = mt * 16 + g;
    int row1 = row0 + 8;
    int col0 = kt * 32 + r * 4;
    int col1 = col0 + 16;

    __half* d0 = dst + (size_t)row0 * K;
    __half* d1 = dst + (size_t)row1 * K;
    const int8_t* p0 = reinterpret_cast<const int8_t*>(&a0);
    const int8_t* p2 = reinterpret_cast<const int8_t*>(&a2);
    const int8_t* p1 = reinterpret_cast<const int8_t*>(&a1);
    const int8_t* p3 = reinterpret_cast<const int8_t*>(&a3);

    #pragma unroll
    for (int i = 0; i < 4; i++) {
        d0[col0 + i] = __float2half(dl0 * (float)p0[i]);
        d0[col1 + i] = __float2half(dl0 * (float)p2[i]);
        d1[col0 + i] = __float2half(dl1 * (float)p1[i]);
        d1[col1 + i] = __float2half(dl1 * (float)p3[i]);
    }
}

__global__ void muse_swiglu_fp16_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    __half*      __restrict__ out_f16,
    int total_n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_n) {
        float g = gate[idx];
        float v = (g / (1.0f + expf(-g))) * up[idx];
        out_f16[idx] = __float2half(v);
    }
}

__global__ void muse_fp32_to_bf16_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        uint32_t bits = __float_as_uint(src[idx]);
        // Round-to-nearest-even BF16 (full FP32 exponent range: zero overflow!)
        if ((bits & 0x7FFFFFFFu) <= 0x7F800000u) {
            bits += 0x7FFFu + ((bits >> 16) & 1u);
        }
        dst[idx] = (uint16_t)(bits >> 16);
    }
}

__global__ void muse_bf16_to_fp32_kernel(const uint16_t* __restrict__ src, float* __restrict__ dst, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        uint32_t bits = ((uint32_t)src[idx]) << 16;
        dst[idx] = __uint_as_float(bits);
    }
}

// ---- FUSED Dual IQ4_XS SM86 Tensor Core GEMM (ffn_gate + ffn_up + SwiGLU in ONE kernel!) ----
// Reads X into SMEM ONCE, computes both gate and up, writes silu(gate)*up directly (zero d_ffn_up DRAM traffic!)
template<int N_TILES>
__global__ void muse_ffn_gate_up_swiglu_mma_kernel(
    const MuseIQ4MmaTile*  __restrict__ W_gate, // [M/16, K/32]
    const MuseIQ4MmaTile*  __restrict__ W_up,   // [M/16, K/32]
    const muse_block_q8_1* __restrict__ X,      // [B, K/32]
    float*                 __restrict__ Y,      // [B, M] = silu(gate) * up
    int M, int K, int B
) {
    __shared__ int8_t s_xqs[N_TILES * 8][8][32];
    __shared__ float  s_xd [N_TILES * 8][8];

    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;
    int r    = lane & 3;

    int mt   = blockIdx.x * (blockDim.x >> 5) + wid;
    int row0 = mt * 16 + g;
    int row1 = row0 + 8;

    int nb_k  = K >> 8;
    int nb_q8 = K >> 5;

    const MuseIQ4MmaTile* wg_row = (mt * 16 < M) ? (W_gate + (size_t)mt * nb_q8) : nullptr;
    const MuseIQ4MmaTile* wu_row = (mt * 16 < M) ? (W_up   + (size_t)mt * nb_q8) : nullptr;

    float g0[N_TILES][2], g1[N_TILES][2];
    float u0[N_TILES][2], u1[N_TILES][2];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; nt++) {
        g0[nt][0] = g0[nt][1] = g1[nt][0] = g1[nt][1] = 0.0f;
        u0[nt][0] = u0[nt][1] = u1[nt][0] = u1[nt][1] = 0.0f;
    }

    int total_q8 = N_TILES * 8 * 8;
    for (int blk = 0; blk < nb_k; blk++) {
        for (int idx = tid; idx < total_q8 * 8; idx += blockDim.x) {
            int q_idx = idx >> 3, w_idx = idx & 7, tok = q_idx >> 3, ib = q_idx & 7;
            if (tok < B) {
                const muse_block_q8_1* xb = X + (size_t)tok * nb_q8 + blk * 8 + ib;
                reinterpret_cast<uint32_t*>(s_xqs[tok][ib])[w_idx] = __ldg(reinterpret_cast<const uint32_t*>(xb->qs) + w_idx);
                if (w_idx == 0) s_xd[tok][ib] = __ldg(&xb->d);
            } else {
                reinterpret_cast<uint32_t*>(s_xqs[tok][ib])[w_idx] = 0;
                if (w_idx == 0) s_xd[tok][ib] = 0.0f;
            }
        }
        __syncthreads();

        if (wg_row) {
            #pragma unroll
            for (int ib = 0; ib < 8; ib++) {
                // Gate tile
                const MuseIQ4MmaTile* tg = wg_row + blk * 8 + ib;
                uint32_t qg0 = __ldg(&tg->qs_lo[lane]), qg1 = __ldg(&tg->qs_hi[lane]);
                float dlg0 = __half2float(__ldg(reinterpret_cast<const __half*>(&tg->dl[g])));
                float dlg1 = __half2float(__ldg(reinterpret_cast<const __half*>(&tg->dl[g + 8])));
                uint32_t ag0 = iq4nl_unpack4(qg0 & 0xFu, (qg0 >> 8) & 0xFu, (qg0 >> 16) & 0xFu, (qg0 >> 24) & 0xFu);
                uint32_t ag2 = iq4nl_unpack4((qg0 >> 4) & 0xFu, (qg0 >> 12) & 0xFu, (qg0 >> 20) & 0xFu, (qg0 >> 28) & 0xFu);
                uint32_t ag1 = iq4nl_unpack4(qg1 & 0xFu, (qg1 >> 8) & 0xFu, (qg1 >> 16) & 0xFu, (qg1 >> 24) & 0xFu);
                uint32_t ag3 = iq4nl_unpack4((qg1 >> 4) & 0xFu, (qg1 >> 12) & 0xFu, (qg1 >> 20) & 0xFu, (qg1 >> 28) & 0xFu);

                // Up tile
                const MuseIQ4MmaTile* tu = wu_row + blk * 8 + ib;
                uint32_t qu0 = __ldg(&tu->qs_lo[lane]), qu1 = __ldg(&tu->qs_hi[lane]);
                float dlu0 = __half2float(__ldg(reinterpret_cast<const __half*>(&tu->dl[g])));
                float dlu1 = __half2float(__ldg(reinterpret_cast<const __half*>(&tu->dl[g + 8])));
                uint32_t au0 = iq4nl_unpack4(qu0 & 0xFu, (qu0 >> 8) & 0xFu, (qu0 >> 16) & 0xFu, (qu0 >> 24) & 0xFu);
                uint32_t au2 = iq4nl_unpack4((qu0 >> 4) & 0xFu, (qu0 >> 12) & 0xFu, (qu0 >> 20) & 0xFu, (qu0 >> 28) & 0xFu);
                uint32_t au1 = iq4nl_unpack4(qu1 & 0xFu, (qu1 >> 8) & 0xFu, (qu1 >> 16) & 0xFu, (qu1 >> 24) & 0xFu);
                uint32_t au3 = iq4nl_unpack4((qu1 >> 4) & 0xFu, (qu1 >> 12) & 0xFu, (qu1 >> 20) & 0xFu, (qu1 >> 28) & 0xFu);

                #pragma unroll
                for (int nt = 0; nt < N_TILES; nt++) {
                    int tok_b = nt * 8 + g;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xqs[tok_b][ib] + r * 4);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xqs[tok_b][ib] + 16 + r * 4);
                    float xd0 = s_xd[nt * 8 + r * 2][ib], xd1 = s_xd[nt * 8 + r * 2 + 1][ib];
                    int32_t c0, c1, c2, c3;
                    mma_s8_m16n8k32(c0, c1, c2, c3, ag0, ag1, ag2, ag3, b0, b1);
                    g0[nt][0] += dlg0 * xd0 * (float)c0; g0[nt][1] += dlg0 * xd1 * (float)c1;
                    g1[nt][0] += dlg1 * xd0 * (float)c2; g1[nt][1] += dlg1 * xd1 * (float)c3;
                    mma_s8_m16n8k32(c0, c1, c2, c3, au0, au1, au2, au3, b0, b1);
                    u0[nt][0] += dlu0 * xd0 * (float)c0; u0[nt][1] += dlu0 * xd1 * (float)c1;
                    u1[nt][0] += dlu1 * xd0 * (float)c2; u1[nt][1] += dlu1 * xd1 * (float)c3;
                }
            }
        }
        __syncthreads();
    }

    if (wg_row) {
        auto swiglu = [](float gx, float ux) -> float { return (gx / (1.0f + expf(-gx))) * ux; };
        #pragma unroll
        for (int nt = 0; nt < N_TILES; nt++) {
            int col0 = nt * 8 + r * 2, col1 = col0 + 1;
            if (row0 < M) {
                if (col0 < B) Y[(size_t)col0 * M + row0] = swiglu(g0[nt][0], u0[nt][0]);
                if (col1 < B) Y[(size_t)col1 * M + row0] = swiglu(g0[nt][1], u0[nt][1]);
            }
            if (row1 < M) {
                if (col0 < B) Y[(size_t)col0 * M + row1] = swiglu(g1[nt][0], u1[nt][0]);
                if (col1 < B) Y[(size_t)col1 * M + row1] = swiglu(g1[nt][1], u1[nt][1]);
            }
        }
    }
}

// ---- ULTRA-FAST REPACKED SM 8.6 INT8 Tensor Core IQ4_XS GEMM for B = 2..16 ----
// 100% COALESCED 128-BYTE WARP LOADS + ZERO SMEM FOR W + NATIVE mma.sync.m16n8k32!
template<int N_TILES> // N_TILES = 1 (B<=8) or 2 (B<=16)
__global__ void muse_gemm_iq4_repacked_mma_kernel(
    const MuseIQ4MmaTile*  __restrict__ W, // [M/16, K/32]
    const muse_block_q8_1* __restrict__ X, // [B, K/32]
    float*                 __restrict__ Y, // [B, M]
    int M, int K, int B
) {
    __shared__ int8_t s_xqs[N_TILES * 8][8][32]; // 4 KB (B=16)
    __shared__ float  s_xd [N_TILES * 8][8];     // 512 B

    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2; // 0..7
    int r    = lane & 3;  // 0..3

    int mt   = blockIdx.x * (blockDim.x >> 5) + wid;
    int row0 = mt * 16 + g;
    int row1 = row0 + 8;

    int nb_k  = K >> 8; // K / 256
    int nb_q8 = K >> 5; // K / 32

    const MuseIQ4MmaTile* w_row = (mt * 16 < M) ? (W + (size_t)mt * nb_q8) : nullptr;

    float acc0[N_TILES][2];
    float acc1[N_TILES][2];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; nt++) {
        acc0[nt][0] = 0.0f; acc0[nt][1] = 0.0f;
        acc1[nt][0] = 0.0f; acc1[nt][1] = 0.0f;
    }

    int total_tokens = N_TILES * 8;
    for (int blk = 0; blk < nb_k; blk++) {
        int total_q8 = total_tokens * 8;
        for (int idx = tid; idx < total_q8 * 8; idx += blockDim.x) {
            int q_idx = idx >> 3;
            int w_idx = idx & 7;
            int tok   = q_idx >> 3;
            int ib    = q_idx & 7;
            if (tok < B) {
                const muse_block_q8_1* xb = X + (size_t)tok * nb_q8 + blk * 8 + ib;
                reinterpret_cast<uint32_t*>(s_xqs[tok][ib])[w_idx] = __ldg(reinterpret_cast<const uint32_t*>(xb->qs) + w_idx);
                if (w_idx == 0) s_xd[tok][ib] = __ldg(&xb->d);
            } else {
                reinterpret_cast<uint32_t*>(s_xqs[tok][ib])[w_idx] = 0;
                if (w_idx == 0) s_xd[tok][ib] = 0.0f;
            }
        }
        __syncthreads();

        if (w_row) {
            #pragma unroll
            for (int ib = 0; ib < 8; ib++) {
                const MuseIQ4MmaTile* tile = w_row + blk * 8 + ib;
                // 100% COALESCED 128-BYTE WARP LOADS!
                uint32_t q0 = __ldg(&tile->qs_lo[lane]);
                uint32_t q1 = __ldg(&tile->qs_hi[lane]);
                float dl0 = __half2float(__ldg(reinterpret_cast<const __half*>(&tile->dl[g])));
                float dl1 = __half2float(__ldg(reinterpret_cast<const __half*>(&tile->dl[g + 8])));

                uint32_t a0 = iq4nl_unpack4(q0 & 0xFu, (q0 >> 8) & 0xFu, (q0 >> 16) & 0xFu, (q0 >> 24) & 0xFu);
                uint32_t a2 = iq4nl_unpack4((q0 >> 4) & 0xFu, (q0 >> 12) & 0xFu, (q0 >> 20) & 0xFu, (q0 >> 28) & 0xFu);
                uint32_t a1 = iq4nl_unpack4(q1 & 0xFu, (q1 >> 8) & 0xFu, (q1 >> 16) & 0xFu, (q1 >> 24) & 0xFu);
                uint32_t a3 = iq4nl_unpack4((q1 >> 4) & 0xFu, (q1 >> 12) & 0xFu, (q1 >> 20) & 0xFu, (q1 >> 28) & 0xFu);

                #pragma unroll
                for (int nt = 0; nt < N_TILES; nt++) {
                    int tok_b = nt * 8 + g;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xqs[tok_b][ib] + r * 4);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xqs[tok_b][ib] + 16 + r * 4);
                    int32_t c0, c1, c2, c3;
                    mma_s8_m16n8k32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
                    float xd0 = s_xd[nt * 8 + r * 2    ][ib];
                    float xd1 = s_xd[nt * 8 + r * 2 + 1][ib];
                    acc0[nt][0] += dl0 * xd0 * (float)c0;
                    acc0[nt][1] += dl0 * xd1 * (float)c1;
                    acc1[nt][0] += dl1 * xd0 * (float)c2;
                    acc1[nt][1] += dl1 * xd1 * (float)c3;
                }
            }
        }
        __syncthreads();
    }

    if (w_row) {
        #pragma unroll
        for (int nt = 0; nt < N_TILES; nt++) {
            int col0 = nt * 8 + r * 2;
            int col1 = col0 + 1;
            if (row0 < M) {
                if (col0 < B) Y[(size_t)col0 * M + row0] = acc0[nt][0];
                if (col1 < B) Y[(size_t)col1 * M + row0] = acc0[nt][1];
            }
            if (row1 < M) {
                if (col0 < B) Y[(size_t)col0 * M + row1] = acc1[nt][0];
                if (col1 < B) Y[(size_t)col1 * M + row1] = acc1[nt][1];
            }
        }
    }
}

// ---- Coalesced IQ4_XS __dp4a GEMV (B=1) + Shared-Memory Tiled GEMM (B=2..16) ----
// 8 warps/block (256 threads) = 8 output rows sharing X in __shared__ + zero-stall SMEM LUT!
template<int B_MAX>
__global__ void muse_gemm_iq4_xs_kernel(
    const muse_block_iq4_xs* __restrict__ W, // [M, K/256]
    const muse_block_q8_1*   __restrict__ X, // [B, K/32]
    float*                   __restrict__ Y, // [B, M]
    int M, int K, int B
) {
    __shared__ int8_t s_lut[16];
    // For B > 1: cache 1 super-block (8 Q8_1 blocks = 256 elems) for all B tokens in SMEM!
    // Max size: 16 * 8 * 40 bytes = 5,120 bytes (fits easily in 48 KB SMEM with high occupancy!)
    __shared__ muse_block_q8_1 s_x[B_MAX * 8];

    int tid = threadIdx.x;
    if (tid < 16) s_lut[tid] = MUSE_IQ4NL[tid];

    int wid = tid >> 5;
    int lane = tid & 31;
    int row = blockIdx.x * (blockDim.x >> 5) + wid;

    int nb_k = K >> 8;  // K / 256
    int nb_q8 = K >> 5; // K / 32
    int ib = lane >> 2; // sub-block 0..7
    int l4 = lane & 3;  // 0..3 -> 4 bytes of qs

    const muse_block_iq4_xs* w_row = (row < M) ? (W + (size_t)row * nb_k) : nullptr;

    float acc[B_MAX];
    #pragma unroll
    for (int b = 0; b < B_MAX; b++) acc[b] = 0.0f;

    if constexpr (B_MAX == 1) {
        __syncthreads();
        if (!w_row) return;
        for (int blk = 0; blk < nb_k; blk++) {
            const muse_block_iq4_xs* wb = w_row + blk;
            float d = __half2float(__ldg(reinterpret_cast<const __half*>(&wb->d)));
            uint16_t sh = __ldg(&wb->scales_h);
            uint8_t sl = __ldg(&wb->scales_l[ib >> 1]);
            int ls = ((sl >> (4 * (ib & 1))) & 0x0F) | (((sh >> (2 * ib)) & 0x03) << 4);
            float dl = d * (float)(ls - 32);

            uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(wb->qs + ib * 16 + l4 * 4));
            int32_t w_lo = (int32_t)iq4nl_unpack4(q4 & 0xFu, (q4 >> 8) & 0xFu, (q4 >> 16) & 0xFu, (q4 >> 24) & 0xFu);
            int32_t w_hi = (int32_t)iq4nl_unpack4((q4 >> 4) & 0xFu, (q4 >> 12) & 0xFu, (q4 >> 20) & 0xFu, (q4 >> 28) & 0xFu);

            const muse_block_q8_1* xb = X + blk * 8 + ib;
            int32_t x_lo = __ldg(reinterpret_cast<const int32_t*>(xb->qs + l4 * 4));
            int32_t x_hi = __ldg(reinterpret_cast<const int32_t*>(xb->qs + 16 + l4 * 4));
            int dp = __dp4a(w_lo, x_lo, 0);
            dp = __dp4a(w_hi, x_hi, dp);
            acc[0] += dl * __ldg(&xb->d) * (float)dp;
        }
        float sum = warp_reduce_sum(acc[0]);
        if (lane == 0) Y[row] = sum;
    } else {
        int total_u32 = (B * 8 * (int)sizeof(muse_block_q8_1)) >> 2;
        for (int blk = 0; blk < nb_k; blk++) {
            // Cooperatively load B * 8 Q8_1 blocks into SMEM (all 256 threads!)
            uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(s_x);
            for (int i = tid; i < total_u32; i += blockDim.x) {
                int blk_linear = i / 10; // 40 bytes = 10 uint32s per Q8_1 block
                int word_in_blk = i % 10;
                int b_idx = blk_linear >> 3;
                int sub_ib = blk_linear & 7;
                const uint32_t* src_blk = reinterpret_cast<const uint32_t*>(X + (size_t)b_idx * nb_q8 + blk * 8 + sub_ib);
                dst_u32[i] = __ldg(src_blk + word_in_blk);
            }
            __syncthreads();

            if (w_row) {
                const muse_block_iq4_xs* wb = w_row + blk;
                float d = __half2float(__ldg(reinterpret_cast<const __half*>(&wb->d)));
                uint16_t sh = __ldg(&wb->scales_h);
                uint8_t sl = __ldg(&wb->scales_l[ib >> 1]);
                int ls = ((sl >> (4 * (ib & 1))) & 0x0F) | (((sh >> (2 * ib)) & 0x03) << 4);
                float dl = d * (float)(ls - 32);

                uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(wb->qs + ib * 16 + l4 * 4));
                int32_t w_lo = muse_pack4(
                    s_lut[(q4      ) & 0xF], s_lut[(q4 >>  8) & 0xF],
                    s_lut[(q4 >> 16) & 0xF], s_lut[(q4 >> 24) & 0xF]
                );
                int32_t w_hi = muse_pack4(
                    s_lut[(q4 >>  4) & 0xF], s_lut[(q4 >> 12) & 0xF],
                    s_lut[(q4 >> 20) & 0xF], s_lut[(q4 >> 28) & 0xF]
                );

                #pragma unroll
                for (int b = 0; b < B_MAX; b++) {
                    if (b < B) {
                        const muse_block_q8_1* xb = s_x + b * 8 + ib;
                        int32_t x_lo = *reinterpret_cast<const int32_t*>(xb->qs + l4 * 4);
                        int32_t x_hi = *reinterpret_cast<const int32_t*>(xb->qs + 16 + l4 * 4);
                        int dp = __dp4a(w_lo, x_lo, 0);
                        dp = __dp4a(w_hi, x_hi, dp);
                        acc[b] += dl * xb->d * (float)dp;
                    }
                }
            }
            __syncthreads();
        }
        if (w_row) {
            #pragma unroll
            for (int b = 0; b < B_MAX; b++) {
                if (b < B) {
                    float sum = warp_reduce_sum(acc[b]);
                    if (lane == 0) Y[(size_t)b * M + row] = sum;
                }
            }
        }
    }
}

// ---- Coalesced Q5_K __dp4a GEMV/GEMM (used for attn_v [6656, 256]) ----
template<int B_MAX>
__global__ void muse_gemm_q5_k_kernel(
    const muse_block_q5_k* __restrict__ W,
    const muse_block_q8_1* __restrict__ X,
    float*                 __restrict__ Y,
    int M, int K, int B
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * (blockDim.x >> 5) + wid;
    if (row >= M) return;

    int nb_k = K >> 8;
    int nb_q8 = K >> 5;
    int ib = lane >> 2; // 0..7 (32-elem sub-block)
    int l4 = lane & 3;  // 0..3 -> 8 elements (two 4-byte groups)

    const muse_block_q5_k* w_row = W + (size_t)row * nb_k;
    float acc[B_MAX];
    #pragma unroll
    for (int b = 0; b < B_MAX; b++) acc[b] = 0.0f;

    for (int blk = 0; blk < nb_k; blk++) {
        const muse_block_q5_k* wb = w_row + blk;
        float d    = __half2float(*reinterpret_cast<const __half*>(&wb->d));
        float dmin = __half2float(*reinterpret_cast<const __half*>(&wb->dmin));

        // Decode 6-bit scale & min for sub-block ib
        uint8_t sc, m;
        if (ib < 4) {
            sc = wb->scales[ib] & 63;
            m  = wb->scales[ib + 4] & 63;
        } else {
            sc = (wb->scales[ib + 4] & 0xF) | ((wb->scales[ib - 4] >> 6) << 4);
            m  = (wb->scales[ib + 4] >> 4)  | ((wb->scales[ib    ] >> 6) << 4);
        }
        float dl = d * (float)sc;
        float ml = dmin * (float)m;

        int qs_grp = ib >> 1;      // 0..3 (64-elem group = 32 bytes of qs)
        int is_hi  = ib & 1;       // 0 = low nibbles, 1 = high nibbles
        int off8   = l4 * 8;       // 0, 8, 16, 24 within 32-elem sub-block
        const uint8_t* qs_ptr = wb->qs + qs_grp * 32 + off8;
        const uint8_t* qh_ptr = wb->qh + off8;
        int hm_bit = 1 << ib;

        int32_t w0, w1;
        {
            int q0 = (is_hi ? (qs_ptr[0] >> 4) : (qs_ptr[0] & 0xF)) | ((qh_ptr[0] & hm_bit) ? 16 : 0);
            int q1 = (is_hi ? (qs_ptr[1] >> 4) : (qs_ptr[1] & 0xF)) | ((qh_ptr[1] & hm_bit) ? 16 : 0);
            int q2 = (is_hi ? (qs_ptr[2] >> 4) : (qs_ptr[2] & 0xF)) | ((qh_ptr[2] & hm_bit) ? 16 : 0);
            int q3 = (is_hi ? (qs_ptr[3] >> 4) : (qs_ptr[3] & 0xF)) | ((qh_ptr[3] & hm_bit) ? 16 : 0);
            w0 = muse_pack4(q0, q1, q2, q3);
            int q4 = (is_hi ? (qs_ptr[4] >> 4) : (qs_ptr[4] & 0xF)) | ((qh_ptr[4] & hm_bit) ? 16 : 0);
            int q5 = (is_hi ? (qs_ptr[5] >> 4) : (qs_ptr[5] & 0xF)) | ((qh_ptr[5] & hm_bit) ? 16 : 0);
            int q6 = (is_hi ? (qs_ptr[6] >> 4) : (qs_ptr[6] & 0xF)) | ((qh_ptr[6] & hm_bit) ? 16 : 0);
            int q7 = (is_hi ? (qs_ptr[7] >> 4) : (qs_ptr[7] & 0xF)) | ((qh_ptr[7] & hm_bit) ? 16 : 0);
            w1 = muse_pack4(q4, q5, q6, q7);
        }

        int q8_idx = blk * 8 + ib;
        #pragma unroll
        for (int b = 0; b < B_MAX; b++) {
            if (b < B) {
                const muse_block_q8_1* xb = X + (size_t)b * nb_q8 + q8_idx;
                int32_t x0 = *reinterpret_cast<const int32_t*>(xb->qs + off8);
                int32_t x1 = *reinterpret_cast<const int32_t*>(xb->qs + off8 + 4);
                int dp = __dp4a(w0, x0, 0);
                dp = __dp4a(w1, x1, dp);
                float contrib = dl * xb->d * (float)dp;
                if (l4 == 0) contrib -= ml * xb->s;
                acc[b] += contrib;
            }
        }
    }

    #pragma unroll
    for (int b = 0; b < B_MAX; b++) {
        if (b < B) {
            float sum = warp_reduce_sum(acc[b]);
            if (lane == 0) Y[(size_t)b * M + row] = sum;
        }
    }
}

// ---- SM 8.6 INT8 Tensor Core Q6_K LM Head for B = 2..16 ----
// 1 warp computes 16 vocab rows x up to 16 tokens using native mma.sync.m16n8k32!
template<int N_TILES>
__global__ void muse_lm_head_q6_k_mma_kernel(
    const muse_block_q6_k* __restrict__ W, // [M_shard, K/256]
    const muse_block_q8_1* __restrict__ X, // [B, K/32]
    float*                 __restrict__ Y, // [B, M_shard]
    int M, int K, int B,
    float logit_scale, float softcap
) {
    __shared__ int8_t s_xqs[N_TILES * 8][8][32];
    __shared__ float  s_xd [N_TILES * 8][8];

    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2; // 0..7
    int r    = lane & 3;  // 0..3

    int row_base = (blockIdx.x * (blockDim.x >> 5) + wid) * 16;
    int row0 = row_base + g;
    int row1 = row0 + 8;

    int nb_k  = K >> 8;
    int nb_q8 = K >> 5;

    const muse_block_q6_k* w_r0 = (row0 < M) ? (W + (size_t)row0 * nb_k) : nullptr;
    const muse_block_q6_k* w_r1 = (row1 < M) ? (W + (size_t)row1 * nb_k) : nullptr;

    float acc0[N_TILES][2];
    float acc1[N_TILES][2];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; nt++) {
        acc0[nt][0] = 0.0f; acc0[nt][1] = 0.0f;
        acc1[nt][0] = 0.0f; acc1[nt][1] = 0.0f;
    }

    int total_tokens = N_TILES * 8;
    for (int blk = 0; blk < nb_k; blk++) {
        int total_q8 = total_tokens * 8;
        for (int idx = tid; idx < total_q8 * 8; idx += blockDim.x) {
            int q_idx = idx >> 3;
            int w_idx = idx & 7;
            int tok   = q_idx >> 3;
            int ib    = q_idx & 7;
            if (tok < B) {
                const muse_block_q8_1* xb = X + (size_t)tok * nb_q8 + blk * 8 + ib;
                reinterpret_cast<uint32_t*>(s_xqs[tok][ib])[w_idx] = __ldg(reinterpret_cast<const uint32_t*>(xb->qs) + w_idx);
                if (w_idx == 0) s_xd[tok][ib] = __ldg(&xb->d);
            } else {
                reinterpret_cast<uint32_t*>(s_xqs[tok][ib])[w_idx] = 0;
                if (w_idx == 0) s_xd[tok][ib] = 0.0f;
            }
        }
        __syncthreads();

        if (row_base < M) {
            const muse_block_q6_k* wb0 = w_r0 ? (w_r0 + blk) : nullptr;
            const muse_block_q6_k* wb1 = w_r1 ? (w_r1 + blk) : nullptr;
            float d0_f = wb0 ? __half2float(__ldg(reinterpret_cast<const __half*>(&wb0->d))) : 0.0f;
            float d1_f = wb1 ? __half2float(__ldg(reinterpret_cast<const __half*>(&wb1->d))) : 0.0f;

            // 8 x 32-elem sub-blocks inside each 256-elem Q6_K block
            // NOTE: Q6_K has 16 scales (1 per 16 elems), so lo-16 and hi-16 of each 32-elem sub-block have SEPARATE scales!
            // We split each 32-elem sub-block into lo-16 (zeroing hi-16) and hi-16 (zeroing lo-16) or scale-merge:
            // Even cleaner: 2 mma.sync calls? No! Just scale-match by doing 2 half-k MMAs or keeping 16-elem scale!
            // Wait: in mma.sync.m16n8k32, k=0..15 is a0/a1 and k=16..31 is a2/a3!
            // So passing (a0, a1, 0, 0) computes k=0..15 with scale[2*ib], and (0, 0, a2, a3) computes k=16..31 with scale[2*ib+1]!
            #pragma unroll
            for (int ib = 0; ib < 8; ib++) {
                int half_idx = ib >> 2;      // 0 or 1
                int q_grp    = ib & 3;       // 0..3
                int ql_off   = half_idx * 64 + (q_grp & 1) * 32;
                int qh_off   = half_idx * 32;
                int ql_shift = (q_grp >= 2) ? 4 : 0;
                int qh_shift = q_grp * 2;
                int sc_lo    = half_idx * 8 + q_grp * 2;
                int sc_hi    = sc_lo + 1;

                auto unpack_q6_4 = [&](const muse_block_q6_k* wb, int elem_off) -> uint32_t {
                    if (!wb) return 0;
                    const uint8_t* ql = wb->ql + ql_off + elem_off;
                    const uint8_t* qh = wb->qh + qh_off + elem_off;
                    int q0 = (((__ldg(ql + 0) >> ql_shift) & 0xF) | (((__ldg(qh + 0) >> qh_shift) & 3) << 4)) - 32;
                    int q1 = (((__ldg(ql + 1) >> ql_shift) & 0xF) | (((__ldg(qh + 1) >> qh_shift) & 3) << 4)) - 32;
                    int q2 = (((__ldg(ql + 2) >> ql_shift) & 0xF) | (((__ldg(qh + 2) >> qh_shift) & 3) << 4)) - 32;
                    int q3 = (((__ldg(ql + 3) >> ql_shift) & 0xF) | (((__ldg(qh + 3) >> qh_shift) & 3) << 4)) - 32;
                    return (uint32_t)muse_pack4(q0, q1, q2, q3);
                };

                uint32_t a0 = unpack_q6_4(wb0, r * 4);
                uint32_t a2 = unpack_q6_4(wb0, 16 + r * 4);
                uint32_t a1 = unpack_q6_4(wb1, r * 4);
                uint32_t a3 = unpack_q6_4(wb1, 16 + r * 4);

                float dl0_lo = wb0 ? (d0_f * (float)__ldg(&wb0->scales[sc_lo])) : 0.0f;
                float dl0_hi = wb0 ? (d0_f * (float)__ldg(&wb0->scales[sc_hi])) : 0.0f;
                float dl1_lo = wb1 ? (d1_f * (float)__ldg(&wb1->scales[sc_lo])) : 0.0f;
                float dl1_hi = wb1 ? (d1_f * (float)__ldg(&wb1->scales[sc_hi])) : 0.0f;

                #pragma unroll
                for (int nt = 0; nt < N_TILES; nt++) {
                    int tok_b = nt * 8 + g;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xqs[tok_b][ib] + r * 4);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xqs[tok_b][ib] + 16 + r * 4);
                    float xd0 = s_xd[nt * 8 + r * 2    ][ib];
                    float xd1 = s_xd[nt * 8 + r * 2 + 1][ib];

                    int32_t c0, c1, c2, c3;
                    mma_s8_m16n8k32(c0, c1, c2, c3, a0, a1, 0u, 0u, b0, 0u);
                    acc0[nt][0] += dl0_lo * xd0 * (float)c0;
                    acc0[nt][1] += dl0_lo * xd1 * (float)c1;
                    acc1[nt][0] += dl1_lo * xd0 * (float)c2;
                    acc1[nt][1] += dl1_lo * xd1 * (float)c3;

                    mma_s8_m16n8k32(c0, c1, c2, c3, 0u, 0u, a2, a3, 0u, b1);
                    acc0[nt][0] += dl0_hi * xd0 * (float)c0;
                    acc0[nt][1] += dl0_hi * xd1 * (float)c1;
                    acc1[nt][0] += dl1_hi * xd0 * (float)c2;
                    acc1[nt][1] += dl1_hi * xd1 * (float)c3;
                }
            }
        }
        __syncthreads();
    }

    auto apply_cap = [&](float l) -> float {
        l *= logit_scale;
        if (softcap > 0.0f) l = softcap * tanhf(l / softcap);
        return l;
    };
    #pragma unroll
    for (int nt = 0; nt < N_TILES; nt++) {
        int col0 = nt * 8 + r * 2;
        int col1 = col0 + 1;
        if (row0 < M) {
            if (col0 < B) Y[(size_t)col0 * M + row0] = apply_cap(acc0[nt][0]);
            if (col1 < B) Y[(size_t)col1 * M + row0] = apply_cap(acc0[nt][1]);
        }
        if (row1 < M) {
            if (col0 < B) Y[(size_t)col0 * M + row1] = apply_cap(acc1[nt][0]);
            if (col1 < B) Y[(size_t)col1 * M + row1] = apply_cap(acc1[nt][1]);
        }
    }
}

// ---- Coalesced Q6_K __dp4a LM Head (SMEM-cached X for B>1) + logit_scale + softcap=20.0 ----
template<int B_MAX>
__global__ void muse_lm_head_q6_k_kernel(
    const muse_block_q6_k* __restrict__ W, // [M_shard, K/256]
    const muse_block_q8_1* __restrict__ X, // [B, K/32]
    float*                 __restrict__ Y, // [B, M_shard]
    int M, int K, int B,
    float logit_scale, float softcap
) {
    __shared__ int8_t s_xqs[B_MAX][8][32];
    __shared__ float  s_xd [B_MAX][8];

    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int row  = blockIdx.x * (blockDim.x >> 5) + wid;

    int nb_k = K >> 8;
    int nb_q8 = K >> 5;
    int half_idx = lane >> 4;
    int q_grp    = (lane >> 2) & 3;
    int l4       = lane & 3;
    int ib_lane  = half_idx * 4 + q_grp; // 0..7
    int off8     = l4 * 8;

    const muse_block_q6_k* w_row = (row < M) ? (W + (size_t)row * nb_k) : nullptr;
    float acc[B_MAX];
    #pragma unroll
    for (int b = 0; b < B_MAX; b++) acc[b] = 0.0f;

    for (int blk = 0; blk < nb_k; blk++) {
        if constexpr (B_MAX > 1) {
            int total_q8 = B * 8;
            for (int idx = tid; idx < total_q8 * 8; idx += blockDim.x) {
                int q_idx = idx >> 3;
                int w_idx = idx & 7;
                int tok   = q_idx >> 3;
                int ib    = q_idx & 7;
                const muse_block_q8_1* xb = X + (size_t)tok * nb_q8 + blk * 8 + ib;
                reinterpret_cast<uint32_t*>(s_xqs[tok][ib])[w_idx] = __ldg(reinterpret_cast<const uint32_t*>(xb->qs) + w_idx);
                if (w_idx == 0) s_xd[tok][ib] = __ldg(&xb->d);
            }
            __syncthreads();
        }

        if (w_row) {
            const muse_block_q6_k* wb = w_row + blk;
            float d = __half2float(__ldg(reinterpret_cast<const __half*>(&wb->d)));
            const uint8_t* ql = wb->ql + half_idx * 64 + (q_grp & 1) * 32;
            const uint8_t* qh = wb->qh + half_idx * 32;
            int ql_shift = (q_grp >= 2) ? 4 : 0;
            int qh_shift = q_grp * 2;
            int sc_idx = half_idx * 8 + q_grp * 2 + (l4 >> 1);
            float dl = d * (float)__ldg(&wb->scales[sc_idx]);

            int32_t w0, w1;
            {
                int q0 = (((__ldg(ql+off8+0) >> ql_shift) & 0xF) | (((__ldg(qh+off8+0) >> qh_shift) & 3) << 4)) - 32;
                int q1 = (((__ldg(ql+off8+1) >> ql_shift) & 0xF) | (((__ldg(qh+off8+1) >> qh_shift) & 3) << 4)) - 32;
                int q2 = (((__ldg(ql+off8+2) >> ql_shift) & 0xF) | (((__ldg(qh+off8+2) >> qh_shift) & 3) << 4)) - 32;
                int q3 = (((__ldg(ql+off8+3) >> ql_shift) & 0xF) | (((__ldg(qh+off8+3) >> qh_shift) & 3) << 4)) - 32;
                w0 = muse_pack4(q0, q1, q2, q3);
                int q4 = (((__ldg(ql+off8+4) >> ql_shift) & 0xF) | (((__ldg(qh+off8+4) >> qh_shift) & 3) << 4)) - 32;
                int q5 = (((__ldg(ql+off8+5) >> ql_shift) & 0xF) | (((__ldg(qh+off8+5) >> qh_shift) & 3) << 4)) - 32;
                int q6 = (((__ldg(ql+off8+6) >> ql_shift) & 0xF) | (((__ldg(qh+off8+6) >> qh_shift) & 3) << 4)) - 32;
                int q7 = (((__ldg(ql+off8+7) >> ql_shift) & 0xF) | (((__ldg(qh+off8+7) >> qh_shift) & 3) << 4)) - 32;
                w1 = muse_pack4(q4, q5, q6, q7);
            }

            if constexpr (B_MAX == 1) {
                const muse_block_q8_1* xb = X + blk * 8 + ib_lane;
                int32_t x0 = __ldg(reinterpret_cast<const int32_t*>(xb->qs + off8));
                int32_t x1 = __ldg(reinterpret_cast<const int32_t*>(xb->qs + off8 + 4));
                int dp = __dp4a(w0, x0, 0);
                dp = __dp4a(w1, x1, dp);
                acc[0] += dl * __ldg(&xb->d) * (float)dp;
            } else {
                #pragma unroll
                for (int b = 0; b < B_MAX; b++) {
                    if (b < B) {
                        int32_t x0 = *reinterpret_cast<const int32_t*>(s_xqs[b][ib_lane] + off8);
                        int32_t x1 = *reinterpret_cast<const int32_t*>(s_xqs[b][ib_lane] + off8 + 4);
                        int dp = __dp4a(w0, x0, 0);
                        dp = __dp4a(w1, x1, dp);
                        acc[b] += dl * s_xd[b][ib_lane] * (float)dp;
                    }
                }
            }
        }
        if constexpr (B_MAX > 1) __syncthreads();
    }

    if (w_row) {
        #pragma unroll
        for (int b = 0; b < B_MAX; b++) {
            if (b < B) {
                float l = warp_reduce_sum(acc[b]);
                if (lane == 0) {
                    l *= logit_scale;
                    if (softcap > 0.0f) l = softcap * tanhf(l / softcap);
                    Y[(size_t)b * M + row] = l;
                }
            }
        }
    }
}

// ---- Fused QK-Norm + NORM RoPE + KV Cache Write ----
// Grid: (n_heads_q + n_heads_kv, B), Block: 64 threads (1 thread per pair of dims in head_dim=128)
__global__ void muse_qknorm_rope_kv_kernel(
    float*       __restrict__ Q,       // [B, n_q * 128]
    const float* __restrict__ K_in,    // [B, 2 * 128]
    const float* __restrict__ V_in,    // [B, 2 * 128]
    const float* __restrict__ q_norm,  // [128]
    const float* __restrict__ k_norm,  // [128]
    __half*      __restrict__ k_cache, // [max_slots, 2, 128]
    __half*      __restrict__ v_cache, // [max_slots, 2, 128]
    int n_q, int pos0, int max_slots, bool is_swa, float eps, float rope_base
) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    int p = threadIdx.x; // 0..63 (pair index: 2*p, 2*p+1)
    int pos = pos0 + b;

    if (h < n_q) {
        float* qh = Q + ((size_t)b * n_q + h) * 128;
        float v0 = qh[2 * p], v1 = qh[2 * p + 1];
        float ss = v0 * v0 + v1 * v1;
        // 64 threads = 2 warps
        __shared__ float sm[2];
        int wid = p >> 5, lane = p & 31;
        ss = warp_reduce_sum(ss);
        if (lane == 0) sm[wid] = ss;
        __syncthreads();
        float inv = rsqrtf((sm[0] + sm[1]) / 128.0f + eps);
        v0 *= inv * q_norm[2 * p];
        v1 *= inv * q_norm[2 * p + 1];
        if (is_swa) {
            float freq = powf(rope_base, -2.0f * (float)p / 128.0f);
            float ang = (float)pos * freq;
            float c, s;
            __sincosf(ang, &s, &c);
            qh[2 * p]     = v0 * c - v1 * s;
            qh[2 * p + 1] = v0 * s + v1 * c;
        } else {
            // Muse-Glimmer: RoPE on SWA layers, NoPE on global layers (il % 4 == 3)
            qh[2 * p]     = v0;
            qh[2 * p + 1] = v1;
        }
    } else {
        int kh_idx = h - n_q; // 0 or 1
        const float* ki = K_in + ((size_t)b * MUSE_N_HEAD_KV + kh_idx) * 128;
        const float* vi = V_in + ((size_t)b * MUSE_N_HEAD_KV + kh_idx) * 128;
        float v0 = ki[2 * p], v1 = ki[2 * p + 1];
        float ss = v0 * v0 + v1 * v1;
        __shared__ float sm[2];
        int wid = p >> 5, lane = p & 31;
        ss = warp_reduce_sum(ss);
        if (lane == 0) sm[wid] = ss;
        __syncthreads();
        float inv = rsqrtf((sm[0] + sm[1]) / 128.0f + eps);
        v0 *= inv * k_norm[2 * p];
        v1 *= inv * k_norm[2 * p + 1];
        int slot = is_swa ? (pos % max_slots) : pos;
        __half* kc = k_cache + ((size_t)slot * MUSE_N_HEAD_KV + kh_idx) * 128;
        __half* vc = v_cache + ((size_t)slot * MUSE_N_HEAD_KV + kh_idx) * 128;
        if (is_swa) {
            float freq = powf(rope_base, -2.0f * (float)p / 128.0f);
            float ang = (float)pos * freq;
            float c, s;
            __sincosf(ang, &s, &c);
            kc[2 * p]     = __float2half(v0 * c - v1 * s);
            kc[2 * p + 1] = __float2half(v0 * s + v1 * c);
        } else {
            kc[2 * p]     = __float2half(v0);
            kc[2 * p + 1] = __float2half(v1);
        }
        vc[2 * p]     = __float2half(vi[2 * p]);
        vc[2 * p + 1] = __float2half(vi[2 * p + 1]);
    }
}

// ---- Fused FlashAttention-Style SMEM-Tiled Causal SDPA + Sigmoid Gate + Q8_1 Quantize ----
// Grid: (n_q, (B + 7) / 8), Block: 256 threads (8 warps = up to 8 query tokens sharing 16-token K/V SMEM tiles!)
__global__ void muse_sdpa_gated_q8_kernel(
    const float*  __restrict__ Q,       // [B, n_q, 128]
    const float*  __restrict__ gate,    // [B, n_q, 128]
    const __half* __restrict__ k_cache, // [max_slots, 2, 128]
    const __half* __restrict__ v_cache, // [max_slots, 2, 128]
    muse_block_q8_1* __restrict__ out_q8, // [B, n_q * 4]
    __half*          __restrict__ out_f16, // optional [B, n_q * 128] for B>16 cuBLAS O-proj
    int n_q, int q_head_off, int pos0, int max_slots, bool is_swa, int B
) {
    __shared__ __half s_K[16][128];
    __shared__ __half s_V[16][128];

    int h      = blockIdx.x;
    int b_base = blockIdx.y * 8;
    int tid    = threadIdx.x;
    int wid    = tid >> 5;   // 0..7 (query index within 8-token tile)
    int lane   = tid & 31;   // 0..31 (4 head dims: lane, lane+32, lane+64, lane+96)
    int b      = b_base + wid;
    int b_end  = min(B - 1, b_base + 7);

    int global_h = q_head_off + h;
    int kv_h     = global_h >> 4; // 32 Q heads / 2 KV heads = 16 Q per KV!

    int pos_min  = pos0 + b_base;
    int pos_max  = pos0 + b_end;
    int t_start  = is_swa ? max(0, pos_min - MUSE_SWA_WINDOW + 1) : 0;

    int my_pos   = pos0 + b;
    int my_start = is_swa ? max(0, my_pos - MUSE_SWA_WINDOW + 1) : 0;

    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if (b < B) {
        const float* qp = Q + ((size_t)b * n_q + h) * 128;
        q0 = qp[lane];
        q1 = qp[lane + 32];
        q2 = qp[lane + 64];
        q3 = qp[lane + 96];
    }

    const float scale = 0.08838834764831845f; // 1 / sqrt(128)
    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int t0 = t_start; t0 <= pos_max; t0 += 16) {
        int t_len = min(16, pos_max - t0 + 1);
        for (int idx = tid; idx < t_len * 64; idx += 256) {
            int ti   = idx >> 6;
            int h2   = idx & 63;
            int t    = t0 + ti;
            int slot = is_swa ? (t % max_slots) : t;
            const __half2* ks = reinterpret_cast<const __half2*>(k_cache + ((size_t)slot * MUSE_N_HEAD_KV + kv_h) * 128);
            const __half2* vs = reinterpret_cast<const __half2*>(v_cache + ((size_t)slot * MUSE_N_HEAD_KV + kv_h) * 128);
            reinterpret_cast<__half2*>(s_K[ti])[h2] = ks[h2];
            reinterpret_cast<__half2*>(s_V[ti])[h2] = vs[h2];
        }
        __syncthreads();

        if (b < B) {
            for (int ti = 0; ti < t_len; ti++) {
                int t = t0 + ti;
                if (t < my_start || t > my_pos) continue;
                float dot = q0 * __half2float(s_K[ti][lane])
                          + q1 * __half2float(s_K[ti][lane + 32])
                          + q2 * __half2float(s_K[ti][lane + 64])
                          + q3 * __half2float(s_K[ti][lane + 96]);
                dot = warp_reduce_sum(dot);
                float score = __shfl_sync(0xFFFFFFFFu, dot, 0) * scale;
                float m_new = fmaxf(m_max, score);
                float alpha = expf(m_max - m_new);
                float p_w   = expf(score - m_new);
                l_sum = l_sum * alpha + p_w;
                acc0  = acc0  * alpha + p_w * __half2float(s_V[ti][lane]);
                acc1  = acc1  * alpha + p_w * __half2float(s_V[ti][lane + 32]);
                acc2  = acc2  * alpha + p_w * __half2float(s_V[ti][lane + 64]);
                acc3  = acc3  * alpha + p_w * __half2float(s_V[ti][lane + 96]);
                m_max = m_new;
            }
        }
        __syncthreads();
    }

    if (b < B) {
        float inv_l = 1.0f / l_sum;
        const float* gp = gate + ((size_t)b * n_q + h) * 128;
        float vals[4] = {
            (acc0 * inv_l) / (1.0f + expf(-gp[lane])),
            (acc1 * inv_l) / (1.0f + expf(-gp[lane + 32])),
            (acc2 * inv_l) / (1.0f + expf(-gp[lane + 64])),
            (acc3 * inv_l) / (1.0f + expf(-gp[lane + 96])),
        };
        if (out_f16) {
            __half* dst16 = out_f16 + ((size_t)b * n_q + h) * 128;
            dst16[lane]      = __float2half(vals[0]);
            dst16[lane + 32] = __float2half(vals[1]);
            dst16[lane + 64] = __float2half(vals[2]);
            dst16[lane + 96] = __float2half(vals[3]);
        }
        if (out_q8) {
            int nb_q8 = n_q * 4;
            #pragma unroll
            for (int qblk = 0; qblk < 4; qblk++) {
                float v = vals[qblk];
                float amax = fabsf(v);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
                float dq = amax / 127.0f;
                float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                int q = max(-127, min(127, __float2int_rn(v * id)));
                float sum = v;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
                muse_block_q8_1* dst = out_q8 + (size_t)b * nb_q8 + h * 4 + qblk;
                dst->qs[lane] = (int8_t)q;
                if (lane == 0) { dst->d = dq; dst->s = sum; }
            }
        }
    }
}

// ---- GQA-Fused Multi-Token Split-K FlashDecoding (All Q heads sharing kv_h + 4 tokens/tile share 1 KV load!) ----
// Cuts GDDR6 KV cache reads by 6x while saturating all 38 SMs across BOTH Global (32 splits) and SWA (8 splits) layers!
__global__ void muse_gqa_flash_decode_splitk_kernel(
    const float*  __restrict__ Q,       // [B, n_q, 128]
    const __half* __restrict__ k_cache, // [max_slots, 2, 128]
    const __half* __restrict__ v_cache, // [max_slots, 2, 128]
    float*        __restrict__ part,    // [n_splits, B, n_q, 130] (reuses free d_ffn_up!)
    int n_q, int q_head_off, int pos0, int max_slots, bool is_swa, int B
) {
    __shared__ __half s_K[16][128];
    __shared__ __half s_V[16][128];

    int grp      = blockIdx.x;
    int b_base   = blockIdx.y * 4;
    int sk       = blockIdx.z;
    int n_splits = gridDim.z;
    int tid      = threadIdx.x; // 0..383 (12 warps)
    int wid      = tid >> 5;
    int lane     = tid & 31;

    int split_local = 16 - q_head_off;
    int h_start, h_count;
    if (split_local > 0 && split_local < n_q) {
        h_start = (grp == 0) ? 0 : split_local;
        h_count = (grp == 0) ? split_local : (n_q - split_local);
    } else {
        h_start = 0;
        h_count = n_q;
    }
    int h    = h_start + wid;
    int kv_h = (q_head_off + h_start) >> 4;

    int b_end     = min(B - 1, b_base + 3);
    int win_begin = is_swa ? max(0, (pos0 + b_base) - (max_slots - 1)) : 0;
    int win_end   = (pos0 + b_end) + 1;
    int win_len   = win_end - win_begin;

    int total_tiles  = (win_len + 15) >> 4;
    int tiles_per_sk = (total_tiles + n_splits - 1) / n_splits;
    int t_begin      = win_begin + sk * tiles_per_sk * 16;
    int t_limit      = min(win_end, win_begin + (sk + 1) * tiles_per_sk * 16);

    float q0[4], q1[4], q2[4], q3[4];
    float m_max[4], l_sum[4], acc0[4], acc1[4], acc2[4], acc3[4];
    int my_pos[4], my_start[4];

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        int bj = b_base + j;
        my_pos[j]   = pos0 + bj;
        my_start[j] = is_swa ? max(0, my_pos[j] - (max_slots - 1)) : 0;
        m_max[j] = -1e30f;
        l_sum[j] = 0.0f;
        acc0[j] = 0.0f; acc1[j] = 0.0f; acc2[j] = 0.0f; acc3[j] = 0.0f;
        if (wid < h_count && bj < B) {
            const float* qp = Q + ((size_t)bj * n_q + h) * 128;
            q0[j] = qp[lane];
            q1[j] = qp[lane + 32];
            q2[j] = qp[lane + 64];
            q3[j] = qp[lane + 96];
        } else {
            q0[j] = 0.0f; q1[j] = 0.0f; q2[j] = 0.0f; q3[j] = 0.0f;
        }
    }

    const float scale = 0.08838834764831845f;

    for (int t0 = t_begin; t0 < t_limit; t0 += 16) {
        int t_len = min(16, t_limit - t0);
        for (int idx = tid; idx < t_len * 64; idx += 384) {
            int ti   = idx >> 6;
            int h2   = idx & 63;
            int t    = t0 + ti;
            int slot = is_swa ? (t % max_slots) : t;
            const __half2* ks = reinterpret_cast<const __half2*>(k_cache + ((size_t)slot * MUSE_N_HEAD_KV + kv_h) * 128);
            const __half2* vs = reinterpret_cast<const __half2*>(v_cache + ((size_t)slot * MUSE_N_HEAD_KV + kv_h) * 128);
            reinterpret_cast<__half2*>(s_K[ti])[h2] = ks[h2];
            reinterpret_cast<__half2*>(s_V[ti])[h2] = vs[h2];
        }
        __syncthreads();

        if (wid < h_count) {
            for (int ti = 0; ti < t_len; ti++) {
                int t = t0 + ti;
                float k0 = __half2float(s_K[ti][lane]);
                float k1 = __half2float(s_K[ti][lane + 32]);
                float k2 = __half2float(s_K[ti][lane + 64]);
                float k3 = __half2float(s_K[ti][lane + 96]);
                float v0 = __half2float(s_V[ti][lane]);
                float v1 = __half2float(s_V[ti][lane + 32]);
                float v2 = __half2float(s_V[ti][lane + 64]);
                float v3 = __half2float(s_V[ti][lane + 96]);

                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    int bj = b_base + j;
                    if (bj < B && t >= my_start[j] && t <= my_pos[j]) {
                        float dot = q0[j] * k0 + q1[j] * k1 + q2[j] * k2 + q3[j] * k3;
                        dot = warp_reduce_sum(dot);
                        float score = __shfl_sync(0xFFFFFFFFu, dot, 0) * scale;
                        float m_new = fmaxf(m_max[j], score);
                        float alpha = expf(m_max[j] - m_new);
                        float p_w   = expf(score - m_new);
                        l_sum[j] = l_sum[j] * alpha + p_w;
                        acc0[j]  = acc0[j]  * alpha + p_w * v0;
                        acc1[j]  = acc1[j]  * alpha + p_w * v1;
                        acc2[j]  = acc2[j]  * alpha + p_w * v2;
                        acc3[j]  = acc3[j]  * alpha + p_w * v3;
                        m_max[j] = m_new;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (wid < h_count) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int bj = b_base + j;
            if (bj < B) {
                float* dst = part + (((size_t)sk * B + bj) * n_q + h) * 130;
                if (lane == 0) {
                    dst[0] = m_max[j];
                    dst[1] = l_sum[j];
                }
                dst[2 + lane]      = acc0[j];
                dst[2 + lane + 32] = acc1[j];
                dst[2 + lane + 64] = acc2[j];
                dst[2 + lane + 96] = acc3[j];
            }
        }
    }
}

__global__ void muse_flash_decode_reduce_gated_q8_kernel(
    const float*     __restrict__ part,   // [n_splits, B, n_q, 130]
    const float*     __restrict__ gate,   // [B, n_q, 128]
    muse_block_q8_1* __restrict__ out_q8, // [B, n_q * 4]
    int n_q, int B, int n_splits
) {
    int h    = blockIdx.x;
    int b    = blockIdx.y;
    int d    = threadIdx.x; // 0..127
    int wid  = d >> 5;
    int lane = d & 31;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc   = 0.0f;

    for (int sk = 0; sk < n_splits; sk++) {
        const float* ps = part + (((size_t)sk * B + b) * n_q + h) * 130;
        float ls = ps[1];
        if (ls <= 0.0f) continue;
        float ms = ps[0];
        float as = ps[2 + d];
        float m_new = fmaxf(m_max, ms);
        float alpha = expf(m_max - m_new);
        float beta  = expf(ms - m_new);
        l_sum = l_sum * alpha + ls * beta;
        acc   = acc   * alpha + as * beta;
        m_max = m_new;
    }

    float g = gate[((size_t)b * n_q + h) * 128 + d];
    float out_v = ((l_sum > 0.0f) ? (acc / l_sum) : 0.0f) / (1.0f + expf(-g));

    float amax = fabsf(out_v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    float dq = amax / 127.0f;
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = max(-127, min(127, __float2int_rn(out_v * id)));
    float sum = out_v;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);

    int nb_q8 = n_q * 4;
    muse_block_q8_1* dst = out_q8 + (size_t)b * nb_q8 + h * 4 + wid;
    dst->qs[lane] = (int8_t)q;
    if (lane == 0) { dst->d = dq; dst->s = sum; }
}

// ---- Fused SwiGLU + Q8_1 Quantize ----
__global__ void muse_swiglu_q8_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    muse_block_q8_1* __restrict__ out_q8,
    int N
) {
    int b = blockIdx.y;
    int blk = blockIdx.x * blockDim.y + threadIdx.y;
    int nb = N >> 5;
    if (blk >= nb) return;
    int lane = threadIdx.x;
    size_t idx = (size_t)b * N + (blk << 5) + lane;
    float g = gate[idx];
    float v = (g / (1.0f + expf(-g))) * up[idx];

    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    float d = amax / 127.0f;
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = max(-127, min(127, __float2int_rn(v * id)));
    float sum = v;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);

    muse_block_q8_1* dst = out_q8 + (size_t)b * nb + blk;
    dst->qs[lane] = (int8_t)q;
    if (lane == 0) { dst->d = d; dst->s = sum; }
}

// ---- Parallel Argmax on GPU shard ----
__global__ void muse_argmax_kernel(const float* __restrict__ logits, int M, int B, int* __restrict__ out_idx, float* __restrict__ out_val) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    const float* lb = logits + (size_t)b * M;
    float best_v = -1e30f;
    int best_i = 0;
    for (int i = tid; i < M; i += blockDim.x) {
        float v = lb[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    __shared__ float sv[32];
    __shared__ int   si[32];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        int   oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v) { best_v = ov; best_i = oi; }
    }
    int wid = tid >> 5, lane = tid & 31;
    if (lane == 0) { sv[wid] = best_v; si[wid] = best_i; }
    __syncthreads();
    if (wid == 0) {
        best_v = (lane < (blockDim.x >> 5)) ? sv[lane] : -1e30f;
        best_i = (lane < (blockDim.x >> 5)) ? si[lane] : 0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
            int   oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
            if (ov > best_v) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) { out_idx[b] = best_i; out_val[b] = best_v; }
    }
}

// ============================================================================
// Engine State (3x RTX 3060 Ti TP=3)
// ============================================================================

struct MuseLayerGPU {
    float* attn_norm;
    float* attn_q_norm;
    float* attn_k_norm;
    float* post_attn_norm;
    float* ffn_norm;
    float* post_ffw_norm;

    MuseIQ4MmaTile*  attn_q;      // [q_dim/16, 6656/32]
    MuseIQ4MmaTile*  attn_gate;   // [q_dim/16, 6656/32]
    __half*          attn_k_f16;  // [256, 6656] FP16 for cuBLAS Tensor Cores!
    __half*          attn_v_f16;  // [256, 6656] FP16 for cuBLAS Tensor Cores!
    MuseIQ4MmaTile*  attn_output; // [6656/16,  q_dim/32]

    MuseIQ4MmaTile*  ffn_gate;    // [6656/16,  6656/32]
    MuseIQ4MmaTile*  ffn_up;      // [6656/16,  6656/32]
    MuseIQ4MmaTile*  ffn_down;    // [6656/16,  6656/32]

    __half* k_cache;                // [max_slots, 2, 128]
    __half* v_cache;                // [max_slots, 2, 128]
    int     max_slots;
    bool    is_swa;
};

struct MuseGPU {
    int dev;
    cudaStream_t stream;
    cublasHandle_t cublas;
    MuseLayerGPU layers[MUSE_N_LAYERS];
    float* output_norm;
    muse_block_q6_k* output_w;      // [vocab_shard, 6656/256]

    // Scratch buffers (sized for MUSE_MAX_BATCH = 16)
    float*           d_hidden;      // [16, 6656]
    __half*          d_x_f16;       // [16, 6656] FP16 for cuBLAS K/V & LM Head!
    __half*          d_lm_f16_tile; // [8192, 6656] FP16 dequant tile (109 MiB)
    muse_block_q8_1* d_x_q8;        // [16, 6656/32]
    float*           d_q;           // [16, 1536]
    float*           d_gate;        // [16, 1536]
    float*           d_k;           // [16, 256]
    float*           d_v;           // [16, 256]
    muse_block_q8_1* d_attn_q8;     // [16, 1536/32]
    float*           d_partial;     // [16, 6656] FP32
    float*           d_ffn_gate;    // [16, 6656]
    float*           d_ffn_up;      // [16, 6656]
    muse_block_q8_1* d_ffn_q8;      // [16, 6656/32]
    float*           d_logits;      // [16, 67350]
    int*             d_arg_idx;     // [16]
    float*           d_arg_val;     // [16]
};

struct MuseEngine {
    MuseGPU gpus[3];
    NcclRuntime nccl;
    // Mapped pinned host buffers for fallback FP32 AllReduce
    float*  h_partial[3];           // [16, 6656] per GPU (cudaHostAllocMapped)
    float*  h_reduced;              // [16, 6656] (cudaHostAllocMapped)
    float*  h_embd_in;              // [16, 6656]
    int*    h_arg_idx[3];           // [16]
    float*  h_arg_val[3];           // [16]

    // Captured target-layer hiddens: on-device GPU 0 buffer for B<=16 decode (0 PCIe!) + host buffer for B>16 prefill
    float*  h_target_hiddens;
    float*  d_target_hiddens_16;
    bool    last_capture_on_gpu0;

    // mmap'd GGUF file (token_embd stays in host RAM!)
    void*   mmap_base;
    size_t  mmap_size;
    int     fd;
    const muse_block_iq4_xs* host_tok_embd; // [202048, 6656/256]

    int     max_ctx;
    int     cur_pos;
};

// ---- Async NCCL 3-GPU AllReduce (BF16 for B>=2 decode+prefill = 2x PCIe/QPI speed!) ----
static inline void muse_allreduce_fp32(MuseEngine* eng, int B) {
    int n = B * MUSE_N_EMBD;
    if (eng->nccl.enabled) {
        if (B >= 2) {
            for (int g = 0; g < 3; g++) {
                cudaSetDevice(g);
                uint16_t* bf_buf = reinterpret_cast<uint16_t*>(eng->gpus[g].d_lm_f16_tile);
                muse_fp32_to_bf16_kernel<<<(n + 255) / 256, 256, 0, eng->gpus[g].stream>>>(
                    eng->gpus[g].d_partial, bf_buf, n
                );
            }
            eng->nccl.group_start();
            for (int g = 0; g < 3; g++) {
                cudaSetDevice(g);
                uint16_t* bf_buf = reinterpret_cast<uint16_t*>(eng->gpus[g].d_lm_f16_tile);
                eng->nccl.all_reduce(bf_buf, bf_buf, (size_t)n,
                                     NCCL_BFLOAT16, NCCL_SUM, eng->nccl.comms[g], eng->gpus[g].stream);
            }
            eng->nccl.group_end();
            for (int g = 0; g < 3; g++) {
                cudaSetDevice(g);
                uint16_t* bf_buf = reinterpret_cast<uint16_t*>(eng->gpus[g].d_lm_f16_tile);
                muse_bf16_to_fp32_kernel<<<(n + 255) / 256, 256, 0, eng->gpus[g].stream>>>(
                    bf_buf, eng->gpus[g].d_partial, n
                );
            }
            return;
        }
        eng->nccl.group_start();
        for (int g = 0; g < 3; g++) {
            cudaSetDevice(g);
            eng->nccl.all_reduce(eng->gpus[g].d_partial, eng->gpus[g].d_partial, (size_t)n,
                                 NCCL_FLOAT32, NCCL_SUM, eng->nccl.comms[g], eng->gpus[g].stream);
        }
        eng->nccl.group_end();
        return;
    }
    size_t bytes = (size_t)n * sizeof(float);
    for (int g = 0; g < 3; g++) {
        cudaSetDevice(g);
        cudaMemcpyAsync(eng->h_partial[g], eng->gpus[g].d_partial, bytes, cudaMemcpyDeviceToHost, eng->gpus[g].stream);
    }
    for (int g = 0; g < 3; g++) {
        cudaSetDevice(g);
        cudaStreamSynchronize(eng->gpus[g].stream);
    }
    const float* __restrict__ a = eng->h_partial[0];
    const float* __restrict__ b = eng->h_partial[1];
    const float* __restrict__ c = eng->h_partial[2];
    float* __restrict__ out = eng->h_reduced;
    for (int i = 0; i < n; i++) out[i] = a[i] + b[i] + c[i];
    for (int g = 0; g < 3; g++) {
        cudaSetDevice(g);
        cudaMemcpyAsync(eng->gpus[g].d_partial, out, bytes, cudaMemcpyHostToDevice, eng->gpus[g].stream);
    }
}

// ---- Dispatch helpers for Repacked IQ4_XS: 4 warps/block (64 rows/block) ----
static inline void launch_iq4_xs(
    const MuseIQ4MmaTile* W, const muse_block_q8_1* X, float* Y,
    int M, int K, int B, cudaStream_t st
) {
    const int warps_per_blk = 4;
    dim3 grid((M + warps_per_blk * 16 - 1) / (warps_per_blk * 16));
    dim3 block(warps_per_blk * 32);
    if (B == 1)       muse_gemv_iq4_repacked_b1_kernel<<<grid, block, 0, st>>>(W, X, Y, M, K);
    else if (B <= 8)  muse_gemm_iq4_repacked_mma_kernel<1><<<grid, block, 0, st>>>(W, X, Y, M, K, B);
    else              muse_gemm_iq4_repacked_mma_kernel<2><<<grid, block, 0, st>>>(W, X, Y, M, K, B);
}

// ---- Turbo B>16 cuBLAS FP16 Tensor Core GEMM using pre-allocated d_lm_f16_tile (0 extra VRAM!) ----
static inline void launch_iq4_cublas_f16(
    MuseGPU& gpu, const MuseIQ4MmaTile* W, const __half* X_f16, float* Y,
    int M, int K, int B
) {
    int n_tiles = (M >> 4) * (K >> 5);
    muse_dequant_iq4_repacked_fp16_kernel<<<(n_tiles + 3) / 4, 128, 0, gpu.stream>>>(W, gpu.d_lm_f16_tile, M, K);
    const float alpha_1 = 1.0f, beta_0 = 0.0f;
    cublasGemmEx(gpu.cublas, CUBLAS_OP_T, CUBLAS_OP_N, M, B, K,
                 &alpha_1, gpu.d_lm_f16_tile, CUDA_R_16F, K,
                 X_f16, CUDA_R_16F, K,
                 &beta_0, Y, CUDA_R_32F, M,
                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

static inline void launch_q5_k(
    const muse_block_q5_k* W, const muse_block_q8_1* X, float* Y,
    int M, int K, int B, cudaStream_t st
) {
    const int warps_per_blk = 4;
    dim3 grid((M + warps_per_blk - 1) / warps_per_blk);
    dim3 block(warps_per_blk * 32);
    if (B == 1)      muse_gemm_q5_k_kernel<1><<<grid, block, 0, st>>>(W, X, Y, M, K, B);
    else if (B <= 4) muse_gemm_q5_k_kernel<4><<<grid, block, 0, st>>>(W, X, Y, M, K, B);
    else if (B <= 8) muse_gemm_q5_k_kernel<8><<<grid, block, 0, st>>>(W, X, Y, M, K, B);
    else             muse_gemm_q5_k_kernel<16><<<grid, block, 0, st>>>(W, X, Y, M, K, B);
}

static inline void launch_q6_k_lm(
    const muse_block_q6_k* W, const muse_block_q8_1* X, float* Y,
    int M, int K, int B, cudaStream_t st,
    float lscale = MUSE_LOGIT_SCALE, float scap = MUSE_SOFTCAP
) {
    const int warps_per_blk = 8; // 8 warps/block = 8x X reuse in SMEM!
    dim3 grid((M + warps_per_blk - 1) / warps_per_blk);
    dim3 block(warps_per_blk * 32);
    if (B == 1)      muse_lm_head_q6_k_kernel<1><<<grid, block, 0, st>>>(W, X, Y, M, K, 1, lscale, scap);
    else if (B <= 4) muse_lm_head_q6_k_kernel<4><<<grid, block, 0, st>>>(W, X, Y, M, K, B, lscale, scap);
    else if (B <= 8) muse_lm_head_q6_k_kernel<8><<<grid, block, 0, st>>>(W, X, Y, M, K, B, lscale, scap);
    else             muse_lm_head_q6_k_kernel<16><<<grid, block, 0, st>>>(W, X, Y, M, K, B, lscale, scap);
}

// ============================================================================
// Minimal GGUF v3 Parser (for direct weight sharding onto 3x RTX 3060 Ti)
// ============================================================================

struct GgufTensorInfo {
    uint64_t dims[4];
    uint32_t nd;
    uint32_t type;
    uint64_t offset;
};

static uint64_t gguf_read_u64(const uint8_t*& p) { uint64_t v; memcpy(&v, p, 8); p += 8; return v; }
static uint32_t gguf_read_u32(const uint8_t*& p) { uint32_t v; memcpy(&v, p, 4); p += 4; return v; }
static std::string gguf_read_str(const uint8_t*& p) {
    uint64_t n = gguf_read_u64(p);
    std::string s((const char*)p, n);
    p += n;
    return s;
}
static void gguf_skip_val(const uint8_t*& p, uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: p += 1; break;
        case 2: case 3: p += 2; break;
        case 4: case 5: case 6: p += 4; break;
        case 10: case 11: case 12: p += 8; break;
        case 8: { uint64_t n = gguf_read_u64(p); p += n; break; }
        case 9: {
            uint32_t et = gguf_read_u32(p);
            uint64_t n  = gguf_read_u64(p);
            for (uint64_t i = 0; i < n; i++) gguf_skip_val(p, et);
            break;
        }
        default: fprintf(stderr, "Unknown GGUF kv type %u\n", t); exit(1);
    }
}

extern "C" MuseEngine* muse_tp3_init(const char* gguf_path, int max_ctx) {
    auto* eng = new MuseEngine();
    memset(eng, 0, sizeof(MuseEngine));
    eng->max_ctx = max_ctx;

    eng->fd = open(gguf_path, O_RDONLY);
    if (eng->fd < 0) { perror("open gguf"); exit(1); }
    struct stat st;
    fstat(eng->fd, &st);
    eng->mmap_size = st.st_size;
    eng->mmap_base = mmap(nullptr, eng->mmap_size, PROT_READ, MAP_PRIVATE, eng->fd, 0);
    if (eng->mmap_base == MAP_FAILED) { perror("mmap"); exit(1); }
    madvise(eng->mmap_base, eng->mmap_size, MADV_SEQUENTIAL);

    const uint8_t* p = (const uint8_t*)eng->mmap_base;
    if (memcmp(p, "GGUF", 4) != 0) { fprintf(stderr, "Not a GGUF file\n"); exit(1); }
    p += 4;
    uint32_t ver = gguf_read_u32(p);
    uint64_t n_tensors = gguf_read_u64(p);
    uint64_t n_kv = gguf_read_u64(p);
    (void)ver;

    uint64_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; i++) {
        std::string k = gguf_read_str(p);
        uint32_t vt = gguf_read_u32(p);
        if (k == "general.alignment" && vt == 4) alignment = gguf_read_u32(p);
        else gguf_skip_val(p, vt);
    }

    std::unordered_map<std::string, GgufTensorInfo> tmap;
    for (uint64_t i = 0; i < n_tensors; i++) {
        std::string name = gguf_read_str(p);
        GgufTensorInfo info = {};
        info.nd = gguf_read_u32(p);
        for (uint32_t d = 0; d < info.nd; d++) info.dims[d] = gguf_read_u64(p);
        info.type = gguf_read_u32(p);
        info.offset = gguf_read_u64(p);
        tmap[name] = info;
    }
    size_t hdr_bytes = (size_t)(p - (const uint8_t*)eng->mmap_base);
    size_t data_off = (hdr_bytes + alignment - 1) & ~(alignment - 1);
    const uint8_t* data_base = (const uint8_t*)eng->mmap_base + data_off;

    auto get_ptr = [&](const std::string& name) -> const uint8_t* {
        auto it = tmap.find(name);
        if (it == tmap.end()) { fprintf(stderr, "[MUSE-TP3] Missing tensor: %s\n", name.c_str()); exit(1); }
        return data_base + it->second.offset;
    };

    eng->host_tok_embd = (const muse_block_iq4_xs*)get_ptr("token_embd.weight");

    // Allocate mapped pinned host buffers (sized for MUSE_PREFILL_BATCH = 512)
    for (int g = 0; g < 3; g++) {
        CUDA_CHECK(cudaHostAlloc(&eng->h_partial[g], MUSE_PREFILL_BATCH * MUSE_N_EMBD * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped));
        CUDA_CHECK(cudaHostAlloc(&eng->h_arg_idx[g], MUSE_MAX_BATCH * sizeof(int), cudaHostAllocPortable));
        CUDA_CHECK(cudaHostAlloc(&eng->h_arg_val[g], MUSE_MAX_BATCH * sizeof(float), cudaHostAllocPortable));
    }
    CUDA_CHECK(cudaHostAlloc(&eng->h_reduced, MUSE_PREFILL_BATCH * MUSE_N_EMBD * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped));
    CUDA_CHECK(cudaHostAlloc(&eng->h_embd_in, MUSE_PREFILL_BATCH * MUSE_N_EMBD * sizeof(float), cudaHostAllocPortable));
    eng->h_target_hiddens = (float*)malloc(5ULL * MUSE_PREFILL_BATCH * MUSE_N_EMBD * sizeof(float));
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaMalloc(&eng->d_target_hiddens_16, 5ULL * MUSE_MAX_BATCH * MUSE_N_EMBD * sizeof(float)));

    // Upload sharded weights + KV cache to each of the 3 GPUs
    for (int g = 0; g < 3; g++) {
        CUDA_CHECK(cudaSetDevice(g));
        MuseGPU& gpu = eng->gpus[g];
        gpu.dev = g;
        CUDA_CHECK(cudaStreamCreate(&gpu.stream));
        cublasCreate(&gpu.cublas);
        cublasSetStream(gpu.cublas, gpu.stream);
        cublasSetMathMode(gpu.cublas, CUBLAS_TENSOR_OP_MATH);

        auto upload = [&](const void* src, size_t bytes) -> void* {
            void* dst = nullptr;
            CUDA_CHECK(cudaMalloc(&dst, bytes));
            CUDA_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
            return dst;
        };

        int q_heads = MUSE_Q_HEADS[g];
        int q_off   = MUSE_Q_OFFSET[g];
        int q_dim   = q_heads * MUSE_HEAD_DIM;       // 1536, 1280, 1280
        int q_blks  = q_dim / 256;                   // 6, 5, 5
        int q_blk_off = (q_off * MUSE_HEAD_DIM) / 256; // 0, 6, 11

        for (int il = 0; il < MUSE_N_LAYERS; il++) {
            MuseLayerGPU& L = gpu.layers[il];
            std::string pf = "blk." + std::to_string(il) + ".";

            L.attn_norm      = (float*)upload(get_ptr(pf + "attn_norm.weight"),           MUSE_N_EMBD * 4);
            L.attn_q_norm    = (float*)upload(get_ptr(pf + "attn_q_norm.weight"),         MUSE_HEAD_DIM * 4);
            L.attn_k_norm    = (float*)upload(get_ptr(pf + "attn_k_norm.weight"),         MUSE_HEAD_DIM * 4);
            L.post_attn_norm = (float*)upload(get_ptr(pf + "post_attention_norm.weight"), MUSE_N_EMBD * 4);
            L.ffn_norm       = (float*)upload(get_ptr(pf + "ffn_norm.weight"),            MUSE_N_EMBD * 4);
            L.post_ffw_norm  = (float*)upload(get_ptr(pf + "post_ffw_norm.weight"),       MUSE_N_EMBD * 4);

            // Row-sharded attn_q & attn_gate: repack into MMA-coalesced tiles
            int embd_blks_per_row = MUSE_N_EMBD / 256; // 26
            std::vector<MuseIQ4MmaTile> repacked;
            repack_iq4_xs_to_mma((const muse_block_iq4_xs*)get_ptr(pf + "attn_q.weight") + (size_t)q_off * MUSE_HEAD_DIM * embd_blks_per_row,
                                 embd_blks_per_row, 0, q_dim, MUSE_N_EMBD, repacked);
            L.attn_q = (MuseIQ4MmaTile*)upload(repacked.data(), repacked.size() * sizeof(MuseIQ4MmaTile));

            repack_iq4_xs_to_mma((const muse_block_iq4_xs*)get_ptr(pf + "attn_gate.weight") + (size_t)q_off * MUSE_HEAD_DIM * embd_blks_per_row,
                                 embd_blks_per_row, 0, q_dim, MUSE_N_EMBD, repacked);
            L.attn_gate = (MuseIQ4MmaTile*)upload(repacked.data(), repacked.size() * sizeof(MuseIQ4MmaTile));

            // Replicated tiny K & V pre-dequanted to FP16 for cuBLAS Tensor Cores (<0.5 ms total x52L!)
            {
                std::vector<uint16_t> kv_f16(256ULL * MUSE_N_EMBD);
                const muse_block_iq4_xs* k_src = (const muse_block_iq4_xs*)get_ptr(pf + "attn_k.weight");
                for (int r = 0; r < 256; r++)
                    dequant_iq4_xs_row_fp16_host(k_src + (size_t)r * embd_blks_per_row, kv_f16.data() + (size_t)r * MUSE_N_EMBD, MUSE_N_EMBD);
                L.attn_k_f16 = (__half*)upload(kv_f16.data(), kv_f16.size() * sizeof(uint16_t));

                const muse_block_q5_k* v_src = (const muse_block_q5_k*)get_ptr(pf + "attn_v.weight");
                for (int r = 0; r < 256; r++)
                    dequant_q5_k_row_host(v_src + (size_t)r * embd_blks_per_row, kv_f16.data() + (size_t)r * MUSE_N_EMBD, MUSE_N_EMBD);
                L.attn_v_f16 = (__half*)upload(kv_f16.data(), kv_f16.size() * sizeof(uint16_t));
            }

            // K-sharded attn_output: full row is 16 IQ4_XS blocks, GPU g takes q_blks starting at q_blk_off
            repack_iq4_xs_to_mma((const muse_block_iq4_xs*)get_ptr(pf + "attn_output.weight"),
                                 16, q_blk_off, MUSE_N_EMBD, q_dim, repacked);
            L.attn_output = (MuseIQ4MmaTile*)upload(repacked.data(), repacked.size() * sizeof(MuseIQ4MmaTile));

            // Row-sharded ffn_gate & ffn_up: [6656, 6656/256]
            size_t ffn_row_blk_off = (size_t)g * MUSE_N_FF_SHARD * embd_blks_per_row;
            repack_iq4_xs_to_mma((const muse_block_iq4_xs*)get_ptr(pf + "ffn_gate.weight") + ffn_row_blk_off,
                                 embd_blks_per_row, 0, MUSE_N_FF_SHARD, MUSE_N_EMBD, repacked);
            L.ffn_gate = (MuseIQ4MmaTile*)upload(repacked.data(), repacked.size() * sizeof(MuseIQ4MmaTile));

            repack_iq4_xs_to_mma((const muse_block_iq4_xs*)get_ptr(pf + "ffn_up.weight") + ffn_row_blk_off,
                                 embd_blks_per_row, 0, MUSE_N_FF_SHARD, MUSE_N_EMBD, repacked);
            L.ffn_up = (MuseIQ4MmaTile*)upload(repacked.data(), repacked.size() * sizeof(MuseIQ4MmaTile));

            // K-sharded ffn_down: full row is 78 IQ4_XS blocks (19968/256), GPU g takes 26 blocks starting at g*26
            repack_iq4_xs_to_mma((const muse_block_iq4_xs*)get_ptr(pf + "ffn_down.weight"),
                                 78, g * (MUSE_N_FF_SHARD / 256), MUSE_N_EMBD, MUSE_N_FF_SHARD, repacked);
            L.ffn_down = (MuseIQ4MmaTile*)upload(repacked.data(), repacked.size() * sizeof(MuseIQ4MmaTile));

            // KV Cache: SWA=2048 for il % 4 != 3, Global=max_ctx for il % 4 == 3
            L.is_swa    = (il % 4) != 3;
            L.max_slots = L.is_swa ? MUSE_SWA_WINDOW : max_ctx;
            size_t kv_bytes = (size_t)L.max_slots * MUSE_N_HEAD_KV * MUSE_HEAD_DIM * sizeof(__half);
            CUDA_CHECK(cudaMalloc(&L.k_cache, kv_bytes));
            CUDA_CHECK(cudaMalloc(&L.v_cache, kv_bytes));
        }

        // Output norm + sharded Q6_K LM Head
        gpu.output_norm = (float*)upload(get_ptr("output_norm.weight"), MUSE_N_EMBD * 4);
        size_t q6_row_bytes = (MUSE_N_EMBD / 256) * sizeof(muse_block_q6_k);
        gpu.output_w = (muse_block_q6_k*)upload(
            get_ptr("output.weight") + (size_t)MUSE_VOCAB_OFF[g] * q6_row_bytes,
            (size_t)MUSE_VOCAB_N[g] * q6_row_bytes
        );

        // Scratch buffers (sized for MUSE_PREFILL_BATCH = 512 turbo prefill; d_logits stays 16!)
        CUDA_CHECK(cudaMalloc(&gpu.d_hidden,      MUSE_PREFILL_BATCH * MUSE_N_EMBD * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&gpu.d_x_f16,       MUSE_PREFILL_BATCH * MUSE_N_EMBD * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&gpu.d_lm_f16_tile, 8192ULL * MUSE_N_EMBD * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&gpu.d_x_q8,        MUSE_MAX_BATCH * (MUSE_N_EMBD / 32) * sizeof(muse_block_q8_1)));
        CUDA_CHECK(cudaMalloc(&gpu.d_q,        MUSE_PREFILL_BATCH * q_dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&gpu.d_gate,     MUSE_PREFILL_BATCH * q_dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&gpu.d_k,        MUSE_PREFILL_BATCH * 256 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&gpu.d_v,        MUSE_PREFILL_BATCH * 256 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&gpu.d_attn_q8,  MUSE_MAX_BATCH * (q_dim / 32) * sizeof(muse_block_q8_1)));
        CUDA_CHECK(cudaMalloc(&gpu.d_partial,  MUSE_PREFILL_BATCH * MUSE_N_EMBD * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&gpu.d_ffn_gate, MUSE_PREFILL_BATCH * MUSE_N_FF_SHARD * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&gpu.d_ffn_up,   MUSE_PREFILL_BATCH * MUSE_N_FF_SHARD * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&gpu.d_ffn_q8,   MUSE_MAX_BATCH * (MUSE_N_FF_SHARD / 32) * sizeof(muse_block_q8_1)));
        CUDA_CHECK(cudaMalloc(&gpu.d_logits,   16ULL * MUSE_VOCAB_N[g] * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&gpu.d_arg_idx,  MUSE_MAX_BATCH * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&gpu.d_arg_val,  MUSE_MAX_BATCH * sizeof(float)));

        size_t free_b = 0, tot_b = 0;
        cudaMemGetInfo(&free_b, &tot_b);
        fprintf(stderr, "[MUSE-TP3] GPU %d loaded (ctx=%d): %.2f GiB used / %.2f GiB free\n",
                g, max_ctx, (tot_b - free_b) / 1073741824.0, free_b / 1073741824.0);
    }

    nccl_try_init(eng->nccl);
    return eng;
}

extern "C" void muse_tp3_reset_kv(MuseEngine* eng) {
    eng->cur_pos = 0;
}

// Forward pass for B tokens (1 <= B <= 512) starting at pos0.
// B <= 16 uses low-latency MMA/GEMV decode; B > 16 uses Turbo cuBLAS FP16 Tensor Core + BF16 NCCL!
extern "C" void muse_tp3_forward_ex(MuseEngine* eng, const int* tokens, int B, int pos0, bool compute_logits, int* out_tokens, bool capture_dflash) {
    const bool turbo = (B > 16);
    // 1. Host IQ4_XS embedding lookup + unweighted RMSNorm on GPU
    int embd_blks = MUSE_N_EMBD / 256;
    for (int b = 0; b < B; b++) {
        dequant_iq4_xs_row_host(eng->host_tok_embd + (size_t)tokens[b] * embd_blks, eng->h_embd_in + (size_t)b * MUSE_N_EMBD, MUSE_N_EMBD);
    }
    size_t hid_bytes = (size_t)B * MUSE_N_EMBD * sizeof(float);
    for (int g = 0; g < 3; g++) {
        cudaSetDevice(g);
        cudaStream_t st = eng->gpus[g].stream;
        cudaMemcpyAsync(eng->gpus[g].d_hidden, eng->h_embd_in, hid_bytes, cudaMemcpyHostToDevice, st);
    }
    // Wait for H2D copy to complete before host can safely overwrite h_embd_in on next prefill chunk!
    for (int g = 0; g < 3; g++) {
        cudaSetDevice(g);
        cudaStreamSynchronize(eng->gpus[g].stream);
    }
    for (int g = 0; g < 3; g++) {
        cudaSetDevice(g);
        cudaStream_t st = eng->gpus[g].stream;
        // Unweighted embedding RMSNorm (muse-glimmer.cpp:70)
        muse_rmsnorm_q8_kernel<<<B, 256, 0, st>>>(eng->gpus[g].d_hidden, nullptr, eng->gpus[g].d_hidden, nullptr, nullptr, MUSE_N_EMBD, MUSE_RMS_EPS);
        // Pre-attn norm for layer 0 -> FP16 (+ Q8_1 when !turbo)
        muse_rmsnorm_q8_kernel<<<B, 256, 0, st>>>(eng->gpus[g].d_hidden, eng->gpus[g].layers[0].attn_norm, nullptr, eng->gpus[g].d_x_f16, turbo ? nullptr : eng->gpus[g].d_x_q8, MUSE_N_EMBD, MUSE_RMS_EPS);
    }

    // 2. 52 Transformer Layers (TP=3)
    if (capture_dflash) {
        eng->last_capture_on_gpu0 = (B <= MUSE_MAX_BATCH);
    }
    const float alpha_1 = 1.0f, beta_0 = 0.0f;
    for (int il = 0; il < MUSE_N_LAYERS; il++) {
        // Optional DFlash-2 target layer capture (on-device GPU 0 for B<=16 decode = 0 PCIe!)
        if (capture_dflash) {
            for (int t = 0; t < 5; t++) {
                if (il == MUSE_TARGET_LAYERS[t]) {
                    cudaSetDevice(0);
                    if (B <= MUSE_MAX_BATCH) {
                        cudaMemcpyAsync(eng->d_target_hiddens_16 + (size_t)t * MUSE_MAX_BATCH * MUSE_N_EMBD,
                                        eng->gpus[0].d_hidden, hid_bytes, cudaMemcpyDeviceToDevice, eng->gpus[0].stream);
                    } else {
                        cudaMemcpyAsync(eng->h_target_hiddens + (size_t)t * MUSE_PREFILL_BATCH * MUSE_N_EMBD,
                                        eng->gpus[0].d_hidden, hid_bytes, cudaMemcpyDeviceToHost, eng->gpus[0].stream);
                    }
                }
            }
        }

        // Attention Q, Gate, K, V, QK-Norm+RoPE+KV, Gated SDPA, O-proj partial
        for (int g = 0; g < 3; g++) {
            cudaSetDevice(g);
            MuseGPU& gpu = eng->gpus[g];
            MuseLayerGPU& L = gpu.layers[il];
            cudaStream_t st = gpu.stream;
            int q_heads = MUSE_Q_HEADS[g];
            int q_dim   = q_heads * MUSE_HEAD_DIM;

            if (turbo) {
                launch_iq4_cublas_f16(gpu, L.attn_q,    gpu.d_x_f16, gpu.d_q,    q_dim, MUSE_N_EMBD, B);
                launch_iq4_cublas_f16(gpu, L.attn_gate, gpu.d_x_f16, gpu.d_gate, q_dim, MUSE_N_EMBD, B);
            } else {
                launch_iq4_xs(L.attn_q,    gpu.d_x_q8, gpu.d_q,    q_dim, MUSE_N_EMBD, B, st);
                launch_iq4_xs(L.attn_gate, gpu.d_x_q8, gpu.d_gate, q_dim, MUSE_N_EMBD, B, st);
            }
            cublasGemmEx(gpu.cublas, CUBLAS_OP_T, CUBLAS_OP_N, 256, B, MUSE_N_EMBD,
                         &alpha_1, L.attn_k_f16, CUDA_R_16F, MUSE_N_EMBD,
                         gpu.d_x_f16, CUDA_R_16F, MUSE_N_EMBD,
                         &beta_0, gpu.d_k, CUDA_R_32F, 256,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            cublasGemmEx(gpu.cublas, CUBLAS_OP_T, CUBLAS_OP_N, 256, B, MUSE_N_EMBD,
                         &alpha_1, L.attn_v_f16, CUDA_R_16F, MUSE_N_EMBD,
                         gpu.d_x_f16, CUDA_R_16F, MUSE_N_EMBD,
                         &beta_0, gpu.d_v, CUDA_R_32F, 256,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            muse_qknorm_rope_kv_kernel<<<dim3(q_heads + MUSE_N_HEAD_KV, B), 64, 0, st>>>(
                gpu.d_q, gpu.d_k, gpu.d_v, L.attn_q_norm, L.attn_k_norm,
                L.k_cache, L.v_cache, q_heads, pos0, L.max_slots, L.is_swa, MUSE_RMS_EPS, MUSE_ROPE_BASE
            );

            if (!turbo && pos0 >= 256) {
                int n_kv_grps = (g == 1) ? 2 : 1;
                int n_splits  = L.is_swa ? 8 : 32;
                muse_gqa_flash_decode_splitk_kernel<<<dim3(n_kv_grps, (B + 3) / 4, n_splits), 384, 0, st>>>(
                    gpu.d_q, L.k_cache, L.v_cache, gpu.d_ffn_up,
                    q_heads, MUSE_Q_OFFSET[g], pos0, L.max_slots, L.is_swa, B
                );
                muse_flash_decode_reduce_gated_q8_kernel<<<dim3(q_heads, B), 128, 0, st>>>(
                    gpu.d_ffn_up, gpu.d_gate, gpu.d_attn_q8, q_heads, B, n_splits
                );
            } else {
                muse_sdpa_gated_q8_kernel<<<dim3(q_heads, (B + 7) / 8), 256, 0, st>>>(
                    gpu.d_q, gpu.d_gate, L.k_cache, L.v_cache,
                    turbo ? nullptr : gpu.d_attn_q8,
                    turbo ? gpu.d_x_f16 : nullptr,
                    q_heads, MUSE_Q_OFFSET[g], pos0, L.max_slots, L.is_swa, B
                );
            }

            if (turbo) {
                launch_iq4_cublas_f16(gpu, L.attn_output, gpu.d_x_f16, gpu.d_partial, MUSE_N_EMBD, q_dim, B);
            } else {
                launch_iq4_xs(L.attn_output, gpu.d_attn_q8, gpu.d_partial, MUSE_N_EMBD, q_dim, B, st);
            }
        }

        // AllReduce #1 (Attention O-proj)
        muse_allreduce_fp32(eng, B);

        // Post-Attn Norm + Residual + Pre-FFN Norm + SwiGLU FFN + Down-proj partial
        for (int g = 0; g < 3; g++) {
            cudaSetDevice(g);
            MuseGPU& gpu = eng->gpus[g];
            MuseLayerGPU& L = gpu.layers[il];
            cudaStream_t st = gpu.stream;

            muse_postnorm_res_prenorm_q8_kernel<<<B, 256, 0, st>>>(
                gpu.d_partial, L.post_attn_norm, gpu.d_hidden, L.ffn_norm,
                turbo ? gpu.d_x_f16 : nullptr,
                turbo ? nullptr : gpu.d_x_q8,
                MUSE_N_EMBD, MUSE_POST_EPS, MUSE_RMS_EPS
            );

            if (turbo) {
                launch_iq4_cublas_f16(gpu, L.ffn_gate, gpu.d_x_f16, gpu.d_ffn_gate, MUSE_N_FF_SHARD, MUSE_N_EMBD, B);
                launch_iq4_cublas_f16(gpu, L.ffn_up,   gpu.d_x_f16, gpu.d_ffn_up,   MUSE_N_FF_SHARD, MUSE_N_EMBD, B);
                int tot_ff = B * MUSE_N_FF_SHARD;
                muse_swiglu_fp16_kernel<<<(tot_ff + 255) / 256, 256, 0, st>>>(gpu.d_ffn_gate, gpu.d_ffn_up, gpu.d_x_f16, tot_ff);
                launch_iq4_cublas_f16(gpu, L.ffn_down, gpu.d_x_f16, gpu.d_partial,  MUSE_N_EMBD, MUSE_N_FF_SHARD, B);
            } else if (B == 1) {
                launch_iq4_xs(L.ffn_gate, gpu.d_x_q8, gpu.d_ffn_gate, MUSE_N_FF_SHARD, MUSE_N_EMBD, 1, st);
                launch_iq4_xs(L.ffn_up,   gpu.d_x_q8, gpu.d_ffn_up,   MUSE_N_FF_SHARD, MUSE_N_EMBD, 1, st);
                int nb_ff = MUSE_N_FF_SHARD >> 5;
                muse_swiglu_q8_kernel<<<dim3((nb_ff + 3) / 4, 1), dim3(32, 4), 0, st>>>(
                    gpu.d_ffn_gate, gpu.d_ffn_up, gpu.d_ffn_q8, MUSE_N_FF_SHARD
                );
                launch_iq4_xs(L.ffn_down, gpu.d_ffn_q8, gpu.d_partial, MUSE_N_EMBD, MUSE_N_FF_SHARD, 1, st);
            } else {
                const int wpb = 4;
                dim3 g_ff((MUSE_N_FF_SHARD + wpb * 16 - 1) / (wpb * 16));
                dim3 b_ff(wpb * 32);
                if (B <= 8) muse_ffn_gate_up_swiglu_mma_kernel<1><<<g_ff, b_ff, 0, st>>>(L.ffn_gate, L.ffn_up, gpu.d_x_q8, gpu.d_ffn_gate, MUSE_N_FF_SHARD, MUSE_N_EMBD, B);
                else        muse_ffn_gate_up_swiglu_mma_kernel<2><<<g_ff, b_ff, 0, st>>>(L.ffn_gate, L.ffn_up, gpu.d_x_q8, gpu.d_ffn_gate, MUSE_N_FF_SHARD, MUSE_N_EMBD, B);
                int nb_ff = MUSE_N_FF_SHARD >> 5;
                muse_quantize_q8_1_kernel<<<dim3((nb_ff + 3) / 4, B), dim3(32, 4), 0, st>>>(gpu.d_ffn_gate, gpu.d_ffn_q8, MUSE_N_FF_SHARD);
                launch_iq4_xs(L.ffn_down, gpu.d_ffn_q8, gpu.d_partial, MUSE_N_EMBD, MUSE_N_FF_SHARD, B, st);
            }
        }

        // AllReduce #2 (FFN Down-proj)
        muse_allreduce_fp32(eng, B);

        // Post-FFN Norm + Residual + Pre-Attn Norm of NEXT layer (or Final Norm on last layer!)
        for (int g = 0; g < 3; g++) {
            cudaSetDevice(g);
            MuseGPU& gpu = eng->gpus[g];
            MuseLayerGPU& L = gpu.layers[il];
            cudaStream_t st = gpu.stream;

            const float* next_pre_w = (il + 1 < MUSE_N_LAYERS) ? gpu.layers[il + 1].attn_norm : (compute_logits ? gpu.output_norm : nullptr);
            muse_block_q8_1* next_q8 = (!turbo && (il + 1 < MUSE_N_LAYERS || compute_logits)) ? gpu.d_x_q8 : nullptr;
            __half* next_f16 = (il + 1 < MUSE_N_LAYERS || compute_logits) ? gpu.d_x_f16 : nullptr;

            muse_postnorm_res_prenorm_q8_kernel<<<B, 256, 0, st>>>(
                gpu.d_partial, L.post_ffw_norm, gpu.d_hidden, next_pre_w, next_f16, next_q8,
                MUSE_N_EMBD, MUSE_POST_EPS, MUSE_RMS_EPS
            );
        }
    }

    eng->cur_pos = pos0 + B;
    if (!compute_logits || !out_tokens) return;

    // 3. Parallel Vocab-Sharded Q6_K LM Head + Argmax
    // B <= 16 (!turbo): direct SMEM-cached Q6_K __dp4a + fused logit_scale/softcap (5.9x less GDDR6 traffic than FP16 dequant!)
    for (int g = 0; g < 3; g++) {
        cudaSetDevice(g);
        MuseGPU& gpu = eng->gpus[g];
        cudaStream_t st = gpu.stream;
        int V = MUSE_VOCAB_N[g];
        if (!turbo) {
            launch_q6_k_lm(gpu.output_w, gpu.d_x_q8, gpu.d_logits, V, MUSE_N_EMBD, B, st);
        } else {
            int nb_k = MUSE_N_EMBD / 256;
            const int CHUNK = 8192;
            for (int row0 = 0; row0 < V; row0 += CHUNK) {
                int m = std::min(CHUNK, V - row0);
                muse_dequant_q6_k_fp16_kernel<<<m, 256, 0, st>>>(gpu.output_w + (size_t)row0 * nb_k, gpu.d_lm_f16_tile, m, MUSE_N_EMBD);
                cublasGemmEx(gpu.cublas, CUBLAS_OP_T, CUBLAS_OP_N, m, B, MUSE_N_EMBD,
                             &alpha_1, gpu.d_lm_f16_tile, CUDA_R_16F, MUSE_N_EMBD,
                             gpu.d_x_f16, CUDA_R_16F, MUSE_N_EMBD,
                             &beta_0, gpu.d_logits + row0, CUDA_R_32F, V,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            }
            int tot_l = B * V;
            muse_apply_logit_cap_kernel<<<(tot_l + 255) / 256, 256, 0, st>>>(gpu.d_logits, tot_l, MUSE_LOGIT_SCALE, MUSE_SOFTCAP);
        }
        muse_argmax_kernel<<<B, 256, 0, st>>>(gpu.d_logits, V, B, gpu.d_arg_idx, gpu.d_arg_val);
        cudaMemcpyAsync(eng->h_arg_idx[g], gpu.d_arg_idx, B * sizeof(int), cudaMemcpyDeviceToHost, st);
        cudaMemcpyAsync(eng->h_arg_val[g], gpu.d_arg_val, B * sizeof(float), cudaMemcpyDeviceToHost, st);
    }
    for (int g = 0; g < 3; g++) {
        cudaSetDevice(g);
        cudaStreamSynchronize(eng->gpus[g].stream);
    }
    for (int b = 0; b < B; b++) {
        float best_v = -1e30f;
        int best_tok = 0;
        for (int g = 0; g < 3; g++) {
            if (eng->h_arg_val[g][b] > best_v) {
                best_v = eng->h_arg_val[g][b];
                best_tok = MUSE_VOCAB_OFF[g] + eng->h_arg_idx[g][b];
            }
        }
        out_tokens[b] = best_tok;
    }
}

extern "C" void muse_tp3_forward(MuseEngine* eng, const int* tokens, int B, int pos0, bool compute_logits, int* out_tokens) {
    muse_tp3_forward_ex(eng, tokens, B, pos0, compute_logits, out_tokens, true);
}

#include "muse_dflash2_tp3.cu"

typedef int (*MuseTokenCb)(int tok_id, void* user);

// Full Hybrid 16K N-Gram + TP=3 DFlash-2 Speculative Generation!
extern "C" int muse_tp3_generate_spec(
    MuseEngine* eng, DFlashEngine* df,
    const int* prompt_tokens, int n_prompt,
    int max_gen, int draft_block,
    MuseTokenCb cb, void* cb_user,
    int* out_n_gen, double* out_tps, double* out_mean_len
) {
    muse_tp3_reset_kv(eng);
    if (df) df->ctx_len = 0;

    std::vector<int> history(prompt_tokens, prompt_tokens + n_prompt);
    int out_toks[16];

    // 1. Prefill in chunks of 16
    int pos = 0;
    int last_tok = 0;
    while (pos < n_prompt) {
        int chunk = std::min(16, n_prompt - pos);
        bool is_last = (pos + chunk == n_prompt);
        muse_tp3_forward(eng, prompt_tokens + pos, chunk, pos, is_last, out_toks);
        if (df) dflash2_tp3_inject(df, chunk, pos);
        if (is_last) last_tok = out_toks[chunk - 1];
        pos += chunk;
    }

    auto emit = [&](int tok) -> bool {
        history.push_back(tok);
        if (cb && cb(tok, cb_user) != 0) return false;
        return (tok != 200001 && tok != 200008); // EOS / EOT
    };

    int n_gen = 0;
    int n_steps = 0;
    int ngram_hits = 0;
    auto t0 = std::chrono::high_resolution_clock::now();

    if (!emit(last_tok)) {
        if (out_n_gen) *out_n_gen = 1;
        if (out_tps) *out_tps = 0.0;
        return 1;
    }
    n_gen++;

    int cur_tok = last_tok;
    while (n_gen < max_gen && pos + draft_block < eng->max_ctx) {
        int verify_in[16];
        verify_in[0] = cur_tok;
        int n_draft = 0;

        // Fast-path: 16K 4->3->2-gram Prompt-Lookup (0.05 ms!)
        int ng = ngram_lookup_draft(history, draft_block - 1, verify_in + 1);
        if (ng >= 2) {
            n_draft = ng;
            ngram_hits++;
        } else if (df) {
            n_draft = draft_block - 1;
            dflash2_tp3_draft(df, cur_tok, draft_block, verify_in + 1);
        }

        int B = 1 + n_draft;
        muse_tp3_forward(eng, verify_in, B, pos, true, out_toks);
        n_steps++;

        // Lossless greedy verification: compare out_toks[k] against verify_in[k+1]
        int accepted = 0;
        while (accepted < n_draft && out_toks[accepted] == verify_in[accepted + 1]) {
            accepted++;
        }
        int n_commit = accepted + 1; // accepted draft tokens + 1 bonus token from target!

        // Inject the (n_commit) verified tokens' target hiddens into DFlash-2 KV cache
        if (df) dflash2_tp3_inject(df, n_commit, pos);
        pos += n_commit;

        bool cont = true;
        for (int k = 0; k < n_commit && n_gen < max_gen; k++) {
            int tok = out_toks[k];
            n_gen++;
            if (!emit(tok)) { cont = false; break; }
            cur_tok = tok;
        }
        if (!cont) break;
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    if (out_n_gen) *out_n_gen = n_gen;
    if (out_tps) *out_tps = (sec > 0.0) ? ((double)n_gen / sec) : 0.0;
    if (out_mean_len) *out_mean_len = (n_steps > 0) ? ((double)n_gen / (double)n_steps) : 1.0;
    fprintf(stderr, "[MUSE-SPEC] n_gen=%d steps=%d mean_len=%.2f ngram_hits=%d tps=%.2f tok/s (B_draft=%d)\n",
            n_gen, n_steps, (n_steps > 0 ? (double)n_gen / n_steps : 1.0), ngram_hits,
            (sec > 0.0 ? n_gen / sec : 0.0), draft_block);
    return n_gen;
}

// ---- 8-Slot Host-RAM KV Prefix Snapshot Pool (2 Immortal System Slots + 6 LRU Turn Slots) ----
// Saves & restores replicated 52-layer Muse + 5-layer DFlash-2 KV caches in ~20-35 ms (~340 MB/slot out of 128 GB RAM),
// so OpenCode background summary jobs, multi-turn chats, and brand-new chats NEVER wipe the 16K prefix cache!
static constexpr int MUSE_NUM_SYS_SNAPS  = 2;
static constexpr int MUSE_NUM_TOTAL_SNAPS = 8;

struct MuseKvSnapshot {
    std::vector<int> tokens;
    uint64_t stamp = 0;
    uint16_t* pinned_slab = nullptr;
    size_t slab_cap_halfs = 0;
    size_t main_k_off[MUSE_N_LAYERS] = {};
    size_t main_v_off[MUSE_N_LAYERS] = {};
    size_t main_halfs[MUSE_N_LAYERS] = {};
    size_t df_k_off[DF_N_LAYERS] = {};
    size_t df_v_off[DF_N_LAYERS] = {};
    size_t df_halfs = 0;
};

struct MuseHandle {
    MuseEngine*   eng;
    DFlashEngine* df;
    std::vector<int> cached_prompt; // currently live in GPU VRAM
    uint64_t snap_clock = 0;
    MuseKvSnapshot snaps[MUSE_NUM_TOTAL_SNAPS];
};

static void muse_save_kv_snapshot(MuseHandle* h, const int* toks, int len, bool is_sys) {
    if (len < 256) return;
    // Check if an identical snapshot already exists
    for (int s = 0; s < MUSE_NUM_TOTAL_SNAPS; s++) {
        if ((int)h->snaps[s].tokens.size() == len &&
            h->snaps[s].tokens[len - 1] == toks[len - 1] &&
            memcmp(h->snaps[s].tokens.data(), toks, (size_t)len * sizeof(int)) == 0) {
            h->snaps[s].stamp = ++h->snap_clock;
            return;
        }
    }
    int slot_begin = is_sys ? 0 : MUSE_NUM_SYS_SNAPS;
    int slot_end   = is_sys ? MUSE_NUM_SYS_SNAPS : MUSE_NUM_TOTAL_SNAPS;
    int best_s = slot_begin;
    uint64_t oldest = UINT64_MAX;
    for (int s = slot_begin; s < slot_end; s++) {
        if (h->snaps[s].tokens.empty()) { best_s = s; break; }
        // If this turn slot is a strict prefix of our new longer turn, upgrade it in-place!
        if (!is_sys && (int)h->snaps[s].tokens.size() < len &&
            memcmp(h->snaps[s].tokens.data(), toks, h->snaps[s].tokens.size() * sizeof(int)) == 0) {
            best_s = s;
            break;
        }
        if (h->snaps[s].stamp < oldest) {
            oldest = h->snaps[s].stamp;
            best_s = s;
        }
    }

    MuseKvSnapshot& sn = h->snaps[best_s];
    sn.tokens.assign(toks, toks + len);
    sn.stamp = ++h->snap_clock;

    MuseEngine* eng = h->eng;
    DFlashEngine* df = h->df;
    size_t swa_slots = (len >= MUSE_SWA_WINDOW) ? (size_t)MUSE_SWA_WINDOW : (size_t)len;

    // Compute exact contiguous slab layout in pinned host RAM
    size_t cur_off = 0;
    for (int il = 0; il < MUSE_N_LAYERS; il++) {
        MuseLayerGPU& L = eng->gpus[0].layers[il];
        size_t slots = L.is_swa ? swa_slots : (size_t)len;
        size_t nh = slots * MUSE_N_HEAD_KV * MUSE_HEAD_DIM;
        sn.main_halfs[il] = nh;
        sn.main_k_off[il] = cur_off; cur_off += nh;
        sn.main_v_off[il] = cur_off; cur_off += nh;
    }
    if (df) {
        size_t df_slots = (len >= DF_SWA_WINDOW) ? (size_t)DF_SWA_WINDOW : (size_t)len;
        size_t df_nh = df_slots * DF_N_HEAD_KV * MUSE_HEAD_DIM;
        sn.df_halfs = df_nh;
        for (int il = 0; il < DF_N_LAYERS; il++) {
            sn.df_k_off[il] = cur_off; cur_off += df_nh;
            sn.df_v_off[il] = cur_off; cur_off += df_nh;
        }
    } else {
        sn.df_halfs = 0;
    }

    if (cur_off > sn.slab_cap_halfs) {
        if (sn.pinned_slab) CUDA_CHECK(cudaFreeHost(sn.pinned_slab));
        size_t new_cap = std::max(cur_off + (cur_off >> 2), (size_t)(160ULL * 1024 * 1024));
        CUDA_CHECK(cudaHostAlloc(&sn.pinned_slab, new_cap * sizeof(uint16_t), cudaHostAllocPortable));
        sn.slab_cap_halfs = new_cap;
    }

    // True concurrent PCIe DMA D2H across all 3 GPUs into pinned host slab!
    for (int il = 0; il < MUSE_N_LAYERS; il++) {
        int g = il % 3;
        cudaSetDevice(g);
        MuseLayerGPU& L = eng->gpus[g].layers[il];
        size_t bytes = sn.main_halfs[il] * sizeof(uint16_t);
        cudaMemcpyAsync(sn.pinned_slab + sn.main_k_off[il], L.k_cache, bytes, cudaMemcpyDeviceToHost, eng->gpus[g].stream);
        cudaMemcpyAsync(sn.pinned_slab + sn.main_v_off[il], L.v_cache, bytes, cudaMemcpyDeviceToHost, eng->gpus[g].stream);
    }
    if (df && sn.df_halfs > 0) {
        size_t bytes = sn.df_halfs * sizeof(uint16_t);
        for (int il = 0; il < DF_N_LAYERS; il++) {
            int g = il % 3;
            cudaSetDevice(g);
            DFlashLayerGPU& DL = df->gpus[g].layers[il];
            cudaMemcpyAsync(sn.pinned_slab + sn.df_k_off[il], DL.k_cache, bytes, cudaMemcpyDeviceToHost, eng->gpus[g].stream);
            cudaMemcpyAsync(sn.pinned_slab + sn.df_v_off[il], DL.v_cache, bytes, cudaMemcpyDeviceToHost, eng->gpus[g].stream);
        }
    }
    for (int g = 0; g < 3; g++) {
        cudaSetDevice(g);
        cudaStreamSynchronize(eng->gpus[g].stream);
    }
}

static void muse_restore_kv_snapshot(MuseHandle* h, int slot, int restore_len) {
    MuseKvSnapshot& sn = h->snaps[slot];
    sn.stamp = ++h->snap_clock;
    MuseEngine* eng = h->eng;
    DFlashEngine* df = h->df;
    auto t0 = std::chrono::high_resolution_clock::now();

    // Queue true non-blocking pinned-memory H2D DMA across all 3 GPUs concurrently!
    for (int g = 0; g < 3; g++) {
        cudaSetDevice(g);
        cudaStream_t st = eng->gpus[g].stream;
        for (int il = 0; il < MUSE_N_LAYERS; il++) {
            MuseLayerGPU& L = eng->gpus[g].layers[il];
            size_t bytes = sn.main_halfs[il] * sizeof(uint16_t);
            cudaMemcpyAsync(L.k_cache, sn.pinned_slab + sn.main_k_off[il], bytes, cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(L.v_cache, sn.pinned_slab + sn.main_v_off[il], bytes, cudaMemcpyHostToDevice, st);
        }
        if (df && sn.df_halfs > 0) {
            size_t bytes = sn.df_halfs * sizeof(uint16_t);
            for (int il = 0; il < DF_N_LAYERS; il++) {
                DFlashLayerGPU& DL = df->gpus[g].layers[il];
                cudaMemcpyAsync(DL.k_cache, sn.pinned_slab + sn.df_k_off[il], bytes, cudaMemcpyHostToDevice, st);
                cudaMemcpyAsync(DL.v_cache, sn.pinned_slab + sn.df_v_off[il], bytes, cudaMemcpyHostToDevice, st);
            }
        }
    }
    for (int g = 0; g < 3; g++) {
        cudaSetDevice(g);
        cudaStreamSynchronize(eng->gpus[g].stream);
    }
    eng->cur_pos = restore_len;
    if (df) df->ctx_len = restore_len;
    h->cached_prompt.assign(sn.tokens.begin(), sn.tokens.begin() + restore_len);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
    fprintf(stderr, "[MUSE-SNAP] Restored slot #%d (%d toks) to 3x GPUs in %.1f ms\n", slot, restore_len, ms);
}

extern "C" void* muse_tp3_create(const char* main_path, const char* df_path, int max_ctx) {
    auto* h = new MuseHandle();
    h->eng = muse_tp3_init(main_path, max_ctx);
    h->df  = (df_path && df_path[0]) ? dflash2_tp3_init(h->eng, df_path) : nullptr;
    return (void*)h;
}

// Production FFI: cb(tok_id, cb_user) returns 1 to continue, 0 to stop (matches rust_token_cb!)
extern "C" int muse_tp3_generate_ffi(
    void* handle_ptr,
    const int* prompt_tokens, int n_prompt,
    int max_gen, int draft_block,
    MuseTokenCb cb, void* cb_user,
    int* out_n_gen, double* out_tps
) {
    auto* h = (MuseHandle*)handle_ptr;
    MuseEngine* eng = h->eng;
    DFlashEngine* df = h->df;
    if (n_prompt <= 0) {
        if (out_n_gen) *out_n_gen = 0;
        if (out_tps) *out_tps = 0.0;
        return 0;
    }
    if (n_prompt >= eng->max_ctx - 32) n_prompt = eng->max_ctx - 32;

    int max_lcp = n_prompt - 1;

    // 1. Check live in-VRAM sequence first (valid if rewind <= 32 or total len <= 2048 so SWA ring is intact)
    int vram_lcp = 0;
    int vram_lim = std::min((int)h->cached_prompt.size(), max_lcp);
    while (vram_lcp < vram_lim && h->cached_prompt[vram_lcp] == prompt_tokens[vram_lcp]) vram_lcp++;
    int vram_rewind = (int)h->cached_prompt.size() - vram_lcp;
    // Exact 0-rewind required once SWA=2048 ring buffer has wrapped so zero ring slots are overwritten!
    bool vram_valid = (vram_lcp > 0) && ((int)h->cached_prompt.size() <= MUSE_SWA_WINDOW || vram_rewind == 0);
    if (!vram_valid) vram_lcp = 0;

    // 2. Check all 8 Host-RAM KV Snapshots for a longer valid prefix (only worth H2D restore if >= +128 toks)!
    int best_snap = -1;
    int best_snap_lcp = vram_lcp;
    for (int s = 0; s < MUSE_NUM_TOTAL_SNAPS; s++) {
        const auto& stoks = h->snaps[s].tokens;
        if (stoks.empty()) continue;
        int slen = (int)stoks.size();
        int lim = std::min(slen, max_lcp);
        if (lim < best_snap_lcp + 128) continue;
        int slcp = 0;
        while (slcp < lim && stoks[slcp] == prompt_tokens[slcp]) slcp++;
        int srewind = slen - slcp;
        bool svalid = (slcp >= vram_lcp + 128) && (slen <= MUSE_SWA_WINDOW || srewind == 0);
        if (svalid && slcp > best_snap_lcp) {
            best_snap_lcp = slcp;
            best_snap = s;
        }
    }

    int lcp = 0;
    if (best_snap >= 0) {
        lcp = best_snap_lcp;
        muse_restore_kv_snapshot(h, best_snap, lcp);
    } else if (vram_lcp > 0) {
        lcp = vram_lcp;
        eng->cur_pos = lcp;
        if (df) df->ctx_len = lcp;
    } else {
        lcp = 0;
        muse_tp3_reset_kv(eng);
        if (df) df->ctx_len = 0;
    }

    // Detect end of system prompt (first <|eot|> = 200008) so we can snapshot it cleanly at 0-rewind!
    int sys_snap_pos = 0;
    for (int i = 0; i < n_prompt - 1; i++) {
        if (prompt_tokens[i] == 200008) {
            if (i + 1 >= 256) sys_snap_pos = i + 1;
            break;
        }
    }

    std::vector<int> history(prompt_tokens, prompt_tokens + n_prompt);
    int out_toks[16];

    // 3. Turbo B=512 cuBLAS FP16 Tensor Core + BF16 NCCL prefill for [lcp .. n_prompt - 1),
    //    stepping onto sys_snap_pos to save immortal system snapshot, and saving turn snapshot at n_prompt - 1!
    int pos = lcp;
    int last_tok = 0;
    int df_start = std::max(0, n_prompt - MUSE_SWA_WINDOW);
    if (sys_snap_pos > lcp) {
        df_start = std::min(df_start, std::max(0, sys_snap_pos - MUSE_SWA_WINDOW));
    }
    auto t_pf0 = std::chrono::high_resolution_clock::now();
    while (pos < n_prompt) {
        int rem = n_prompt - pos;
        int chunk;
        bool is_last;
        if (rem > 1) {
            chunk = std::min(MUSE_PREFILL_BATCH, rem - 1);
            // Land cleanly on sys_snap_pos and n_prompt - 1 boundaries!
            if (sys_snap_pos > pos && pos + chunk > sys_snap_pos) {
                chunk = sys_snap_pos - pos;
            }
            is_last = false;
        } else {
            chunk = 1;
            is_last = true;
        }
        bool need_df = (df != nullptr) && (pos + chunk > df_start);
        muse_tp3_forward_ex(eng, prompt_tokens + pos, chunk, pos, is_last, out_toks, need_df);
        if (need_df) {
            int sub_start = std::max(0, df_start - pos);
            for (int off = sub_start; off < chunk; off += 16) {
                int sub_n = std::min(16, chunk - off);
                dflash2_tp3_inject(df, sub_n, pos + off, off);
            }
        }
        if (is_last) last_tok = out_toks[chunk - 1];
        pos += chunk;

        if (pos == sys_snap_pos) {
            muse_save_kv_snapshot(h, prompt_tokens, sys_snap_pos, true);
        }
        if (pos == n_prompt - 1 && n_prompt - 1 >= 256 && (n_prompt - 1) != sys_snap_pos) {
            muse_save_kv_snapshot(h, prompt_tokens, n_prompt - 1, false);
        }

        if (!is_last && cb && cb(-1, cb_user) == 0) {
            h->cached_prompt.assign(prompt_tokens, prompt_tokens + pos);
            if (out_n_gen) *out_n_gen = 0;
            if (out_tps) *out_tps = 0.0;
            return 0;
        }
    }
    double pf_sec = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t_pf0).count();
    if (n_prompt - lcp >= 512) {
        fprintf(stderr, "[MUSE-PREFILL] prefilled %d new toks (lcp=%d/%d) in %.2fs (%.1f tok/s)\n",
                n_prompt - lcp, lcp, n_prompt, pf_sec, (pf_sec > 0 ? (n_prompt - lcp) / pf_sec : 0.0));
    }

    // Muse-Glimmer multi-recipient decode state machine:
    // 1. Intercepts premature `<|eot|>` (200008) / `<|end_of_text|>` (200001) emitted inside `to=self`
    //    (before any `to=user` or `to=<tool>` message) and cleanly injects `<|eom|><|start|>assistant to`
    //    so OpenCode/OMP never ends a turn with `+Thought` and zero visible output.
    // 2. Caps runaway `to=self` overthinking (~72-96 tokens) and transitions to `to=<tool>` / `to=user`.
    // 3. Keeps GPU KV slots, DFlash-2 KV slots, and `cached_prompt` 100% aligned on early stops/transitions.
    static constexpr int TOK_EOS       = 200001; // <|end_of_text|>
    static constexpr int TOK_EOM       = 200007; // <|eom|>
    static constexpr int TOK_EOT       = 200008; // <|eot|>
    static constexpr int TOK_START     = 200022; // <|start|>
    static constexpr int TOK_MSG       = 200023; // <|message|>
    static constexpr int TOK_ASSISTANT = 140680; // assistant
    static constexpr int TOK_SP_TO     = 328;    // " to"
    static constexpr int TOK_EQ_SELF   = 19669;  // "=self"
    static constexpr int TOK_SELF      = 2540;   // "self"
    static constexpr int TOK_EQ_USER   = 76976;  // "=user"
    static constexpr int TOK_USER      = 1556;   // "user"
    static constexpr int TOK_PERIOD    = 26;     // "."

    // gen_phase: 0 = recipient header (`<|start|>assistant ... <|message|>`),
    //            1 = inside `to=self<|message|>` private reasoning,
    //            2 = inside visible/tool body (`to=user`, `to=commentary`, `to=<tool>`, or raw completion)
    int gen_phase = 2;
    if (n_prompt >= 2 && prompt_tokens[n_prompt - 2] == TOK_START && prompt_tokens[n_prompt - 1] == TOK_ASSISTANT) {
        gen_phase = 0;
    } else if (n_prompt >= 3 && prompt_tokens[n_prompt - 1] == TOK_MSG &&
               (prompt_tokens[n_prompt - 2] == TOK_EQ_SELF || prompt_tokens[n_prompt - 2] == TOK_SELF)) {
        gen_phase = 1;
    }
    bool hdr_is_self = false;
    bool has_non_self = (gen_phase == 2);
    bool forced_self_exit = false;
    int  self_toks = 0;
    int  hdr_toks = 0;

    auto observe_tok = [&](int tok) {
        if (gen_phase == 0) {
            hdr_toks++;
            if (tok == TOK_EQ_SELF || tok == TOK_SELF) {
                hdr_is_self = true;
            } else if (tok == TOK_MSG) {
                gen_phase = hdr_is_self ? 1 : 2;
                if (gen_phase == 1) self_toks = 0;
                hdr_is_self = false;
                hdr_toks = 0;
            } else if (hdr_toks > 16) {
                gen_phase = 2;
                hdr_is_self = false;
                hdr_toks = 0;
            }
        } else if (gen_phase == 1) {
            if (tok == TOK_EOM) {
                gen_phase = 0;
                hdr_is_self = false;
                hdr_toks = 0;
            } else {
                self_toks++;
            }
        } else {
            if (tok == TOK_EOM) {
                gen_phase = 0;
                hdr_is_self = false;
                hdr_toks = 0;
            } else {
                has_non_self = true;
            }
        }
    };

    auto emit_raw = [&](int tok) -> bool {
        history.push_back(tok);
        observe_tok(tok);
        if (cb && cb(tok, cb_user) == 0) return false;
        return true;
    };

    int n_gen = 0;
    int n_steps = 0;
    int ngram_hits = 0;
    auto t0 = std::chrono::high_resolution_clock::now();

    // Precondition: history.size() == pos, with KV [0..pos-1] & DFlash [0..pos-1] committed.
    // Postcondition on true: history.size() == pos + 1 and cur_tok_out == history[pos].
    auto force_exit_self = [&](int& cur_tok_out, const char* reason) -> bool {
        if (forced_self_exit || pos + 8 >= eng->max_ctx) return false;
        forced_self_exit = true;
        fprintf(stderr, "[MUSE-SELF-GUARD] Intercepted %s in to=self (self_toks=%d, pos=%d) -> forcing recipient transition\n",
                reason, self_toks, pos);
        const int inj[4] = {TOK_EOM, TOK_START, TOK_ASSISTANT, TOK_SP_TO};
        for (int m = 0; m < 4; m++) {
            if (n_gen >= max_gen || !emit_raw(inj[m])) return false;
            n_gen++;
        }
        int tmp_out[16];
        muse_tp3_forward(eng, inj, 4, pos, true, tmp_out);
        n_steps++;
        if (df) dflash2_tp3_inject(df, 4, pos);
        pos += 4;
        eng->cur_pos = pos;

        int next_tok = tmp_out[3];
        if (next_tok == TOK_EQ_SELF || next_tok == TOK_SELF ||
            next_tok == TOK_EOT || next_tok == TOK_EOS || next_tok == TOK_EOM) {
            if (n_gen >= max_gen || !emit_raw(TOK_EQ_USER)) return false;
            n_gen++;
            int u_in[1] = {TOK_EQ_USER};
            muse_tp3_forward(eng, u_in, 1, pos, false, tmp_out);
            n_steps++;
            if (df) dflash2_tp3_inject(df, 1, pos);
            pos += 1;
            eng->cur_pos = pos;

            if (n_gen >= max_gen || !emit_raw(TOK_MSG)) return false;
            n_gen++;
            cur_tok_out = TOK_MSG;
            return true;
        }
        if (n_gen >= max_gen || !emit_raw(next_tok)) return false;
        n_gen++;
        cur_tok_out = next_tok;
        return true;
    };

    if (max_gen > 0) {
        int cur_tok = 0;
        bool run_decode = false;
        if (last_tok == TOK_EOS || last_tok == TOK_EOT) {
            if (gen_phase == 1 && !forced_self_exit) {
                run_decode = force_exit_self(cur_tok, "premature EOT at tok 0");
            } else if (gen_phase == 0 && !forced_self_exit && !has_non_self && pos + 4 < eng->max_ctx) {
                forced_self_exit = true;
                const int u_hdr[2] = {TOK_SP_TO, TOK_EQ_USER};
                if (emit_raw(u_hdr[0]) && (++n_gen < max_gen) && emit_raw(u_hdr[1])) {
                    n_gen++;
                    int tmp_out[16];
                    muse_tp3_forward(eng, u_hdr, 2, pos, false, tmp_out);
                    n_steps++;
                    if (df) dflash2_tp3_inject(df, 2, pos);
                    pos += 2;
                    eng->cur_pos = pos;
                    if (n_gen < max_gen && emit_raw(TOK_MSG)) {
                        n_gen++;
                        cur_tok = TOK_MSG;
                        run_decode = true;
                    }
                }
            }
        } else if (emit_raw(last_tok)) {
            n_gen++;
            cur_tok = last_tok;
            run_decode = true;
        }

        if (run_decode) {
            while (n_gen < max_gen && pos + draft_block < eng->max_ctx) {
                int verify_in[16];
                verify_in[0] = cur_tok;
                int n_draft = 0;

                int ng = ngram_lookup_draft(history, draft_block - 1, verify_in + 1);
                if (ng >= 2) {
                    n_draft = ng;
                    ngram_hits++;
                } else if (df) {
                    n_draft = draft_block - 1;
                    dflash2_tp3_draft(df, cur_tok, draft_block, verify_in + 1);
                }

                int B = 1 + n_draft;
                muse_tp3_forward(eng, verify_in, B, pos, true, out_toks);
                n_steps++;

                int accepted = 0;
                while (accepted < n_draft && out_toks[accepted] == verify_in[accepted + 1]) accepted++;
                int n_commit = accepted + 1;

                bool cont = true;
                bool special_transition = false;
                for (int k = 0; k < n_commit; k++) {
                    if (n_gen >= max_gen) {
                        if (df) dflash2_tp3_inject(df, k + 1, pos);
                        pos += k + 1;
                        eng->cur_pos = pos;
                        cont = false;
                        special_transition = true;
                        break;
                    }
                    int tok = out_toks[k];

                    // Prevent a second `to=self` header right after we already force-exited `to=self`
                    if (forced_self_exit && gen_phase == 0 && (tok == TOK_SELF || tok == TOK_EQ_SELF)) {
                        if (df) dflash2_tp3_inject(df, k + 1, pos);
                        pos += k + 1;
                        eng->cur_pos = pos;
                        int rep = (tok == TOK_SELF) ? TOK_USER : TOK_EQ_USER;
                        if (!emit_raw(rep)) { cont = false; }
                        else { n_gen++; cur_tok = rep; }
                        special_transition = true;
                        break;
                    }

                    if (tok == TOK_EOS || tok == TOK_EOT) {
                        if (!forced_self_exit && (gen_phase == 1 || (gen_phase == 0 && !has_non_self && hdr_is_self))) {
                            if (df) dflash2_tp3_inject(df, k + 1, pos);
                            pos += k + 1;
                            eng->cur_pos = pos;
                            if (!force_exit_self(cur_tok, "premature EOT")) { cont = false; }
                            special_transition = true;
                            break;
                        }
                        // Normal EOS / EOT termination: commit exact `k + 1` verified KV slots
                        if (df) dflash2_tp3_inject(df, k + 1, pos);
                        pos += k + 1;
                        eng->cur_pos = pos;
                        cont = false;
                        special_transition = true;
                        break;
                    }

                    if (!emit_raw(tok)) {
                        if (df) dflash2_tp3_inject(df, k + 1, pos);
                        pos += k + 1;
                        eng->cur_pos = pos;
                        cont = false;
                        special_transition = true;
                        break;
                    }
                    n_gen++;
                    cur_tok = tok;

                    // Cap runaway `to=self` thinking at ~72-96 tokens so OpenCode never stalls 12s+ in `+Thought`
                    if (gen_phase == 1 && !forced_self_exit &&
                        ((self_toks >= 72 && tok == TOK_PERIOD) || self_toks >= 96)) {
                        int already_in_kv = (k < accepted) ? (k + 2) : (k + 1);
                        if (df) dflash2_tp3_inject(df, already_in_kv, pos);
                        pos += already_in_kv;
                        eng->cur_pos = pos;
                        if (k == accepted) {
                            int one[1] = {tok};
                            int dummy[4];
                            muse_tp3_forward(eng, one, 1, pos, false, dummy);
                            n_steps++;
                            if (df) dflash2_tp3_inject(df, 1, pos);
                            pos += 1;
                            eng->cur_pos = pos;
                        }
                        if (!force_exit_self(cur_tok, "thinking budget")) { cont = false; }
                        special_transition = true;
                        break;
                    }
                }

                if (!special_transition) {
                    if (df) dflash2_tp3_inject(df, n_commit, pos);
                    pos += n_commit;
                    eng->cur_pos = pos;
                }
                if (!cont) break;
            }
        }
    }

    int cached_len = std::min((int)history.size(), pos);
    h->cached_prompt.assign(history.begin(), history.begin() + cached_len);
    auto t1 = std::chrono::high_resolution_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    double tps = (sec > 0.0) ? ((double)n_gen / sec) : 0.0;
    if (out_n_gen) *out_n_gen = n_gen;
    if (out_tps) *out_tps = tps;
    fprintf(stderr, "[MUSE-PROD] prompt=%d (lcp=%d) gen=%d steps=%d mean_len=%.2f ng=%d tps=%.2f tok/s\n",
            n_prompt, lcp, n_gen, n_steps, (n_steps > 0 ? (double)n_gen / n_steps : 1.0), ngram_hits, tps);
    return n_gen;
}

#ifdef MUSE_STANDALONE_TEST
int main(int argc, char** argv) {
    const char* path = (argc > 1) ? argv[1]
        : "/root/Desktop/selfhostllm/models/gguf/muse-glimmer-1.5-uncensored/Muse-Glimmer-1.5-30B-Uncensored-IQ4_XS.gguf";
    const char* df_path = (argc > 2) ? argv[2]
        : "/root/Desktop/selfhostllm/models/gguf/muse-glimmer-1.5-uncensored/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf";
    int ctx = (argc > 3) ? atoi(argv[3]) : 32768;

    auto t_load0 = std::chrono::high_resolution_clock::now();
    MuseEngine* eng = muse_tp3_init(path, ctx);
    DFlashEngine* df = dflash2_tp3_init(eng, df_path);
    auto t_load1 = std::chrono::high_resolution_clock::now();
    printf("Loaded Muse-Glimmer-1.5 + DFlash-2 TP=3 in %.2f s\n",
           std::chrono::duration<double>(t_load1 - t_load0).count());

    // Exact tokenized prompt: "<|begin_of_text|><|start|>user<|message|>Write a Fibonacci function in Rust, Python, Go, TypeScript, and C++.<|eot|><|start|>assistant to=user<|message|>"
    int prompt2[] = {200000, 200022, 1556, 200023, 10064, 262, 75714, 1023, 310, 59527, 24, 13940, 24, 3403, 24, 6807, 8639, 24, 341, 354, 1881, 26, 200008, 200022, 140680, 328, 76976, 200023};

    for (int B_draft : {8, 16}) {
        std::vector<int> ids;
        auto cb = [](int tok, void* u) -> int { ((std::vector<int>*)u)->push_back(tok); return 0; };
        int n_gen = 0; double tps = 0, mlen = 0;
        muse_tp3_generate_spec(eng, df, prompt2, sizeof(prompt2)/sizeof(int), 350, B_draft, cb, &ids, &n_gen, &tps, &mlen);
        printf("B_draft=%2d | n_gen=%d | mean_len=%.2f | SPEED = %.2f tok/s\n", B_draft, n_gen, mlen, tps);
        printf("  First 20 IDs:");
        for (int i = 0; i < std::min((int)ids.size(), 20); i++) printf(" %d", ids[i]);
        printf("\n");
    }
    return 0;
}
#endif
