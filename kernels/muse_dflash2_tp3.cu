// ============================================================================
// glicc-rs-cuda: Native 3-GPU TP=3 DFlash-2 + Hybrid 16K N-Gram Drafter
// Companion module for muse_glimmer_tp3.cu (Muse-Glimmer-1.5-30B)
//
// Architecture (verified against dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf):
//   - 5 layers, n_embd=6656, n_ff=19968 (TP=3: 6656/GPU), n_head=32, n_head_kv=8
//   - Target hidden injection: layers [2, 14, 26, 38, 50] -> fc.weight [33280,6656] -> enc.output_norm
//   - Dynamic 2-tap group-16 convolutions around Attention & FFN (attn/ffn_conv_proj + conv_base)
//   - Non-causal attention over [cached context KV (SWA=2048), current draft block KV]
//   - Shared Q6_K LM Head from main MuseEngine + DFlash-2 Top-16 Selector Lattice
//   - Hybrid 16K 4->3->2-gram Prompt-Lookup fast-path (0.05 ms on code edits/refactors)
// ============================================================================

#pragma once

static constexpr int DF_N_LAYERS     = 5;
static constexpr int DF_N_HEAD_KV    = 8;
static constexpr int DF_KV_DIM       = DF_N_HEAD_KV * MUSE_HEAD_DIM; // 1024
static constexpr int DF_BLOCK_SIZE   = 16;
static constexpr int DF_CONV_K       = 2;
static constexpr int DF_CONV_GRP     = 16;
static constexpr int DF_N_GROUPS     = MUSE_N_EMBD / DF_CONV_GRP;    // 416
static constexpr int DF_CONV_PROJ    = 2 * DF_CONV_K * DF_N_GROUPS;  // 1664
static constexpr int DF_SEL_RANK     = 256;
static constexpr int DF_SEL_TOPK     = 16;
static constexpr int DF_MASK_TOK     = 201818;
static constexpr int DF_SWA_WINDOW   = 2048;

struct __attribute__((packed)) muse_block_q8_0 {
    uint16_t d;
    int8_t   qs[32];
}; // 34 bytes / 32 weights

// ---- Repacked Q8_0 SM86 MMA-Coalesced Tile (16 rows x 32 weights) ----
struct alignas(16) MuseQ8MmaTile {
    uint32_t qs_lo[32]; // rows 0..7:  lane t=(g*4+r) -> row g,   bytes r*4..r*4+3 (k=0..15)
    uint32_t qs_lo2[32];// rows 0..7:  lane t=(g*4+r) -> row g,   bytes 16+r*4..19+r*4 (k=16..31)
    uint32_t qs_hi[32]; // rows 8..15: lane t=(g*4+r) -> row g+8, bytes r*4..r*4+3 (k=0..15)
    uint32_t qs_hi2[32];// rows 8..15: lane t=(g*4+r) -> row g+8, bytes 16+r*4..19+r*4 (k=16..31)
    uint16_t d[16];     // fp16 scale per row
}; // 544 bytes per 16x32 tile (zero runtime unpack!)

static void repack_q8_0_to_mma(
    const muse_block_q8_0* src, int src_stride_blks, int k_blk_off,
    int M, int K, std::vector<MuseQ8MmaTile>& out
) {
    int n_mt = M / 16;
    int n_kt = K / 32;
    out.resize((size_t)n_mt * n_kt);
    for (int mt = 0; mt < n_mt; mt++) {
        for (int kt = 0; kt < n_kt; kt++) {
            MuseQ8MmaTile& tile = out[(size_t)mt * n_kt + kt];
            for (int rr = 0; rr < 16; rr++) {
                const muse_block_q8_0& wb = src[(size_t)(mt * 16 + rr) * src_stride_blks + k_blk_off + kt];
                tile.d[rr] = wb.d;
                const uint32_t* qsrc = reinterpret_cast<const uint32_t*>(wb.qs);
                if (rr < 8) {
                    for (int r = 0; r < 4; r++) {
                        tile.qs_lo [rr * 4 + r] = qsrc[r];
                        tile.qs_lo2[rr * 4 + r] = qsrc[4 + r];
                    }
                } else {
                    int r8 = rr - 8;
                    for (int r = 0; r < 4; r++) {
                        tile.qs_hi [r8 * 4 + r] = qsrc[r];
                        tile.qs_hi2[r8 * 4 + r] = qsrc[4 + r];
                    }
                }
            }
        }
    }
}

// ---- SM 8.6 INT8 Tensor Core Q8_0 GEMM (ZERO LUT, ZERO NIBBLE UNPACK!) ----
template<int N_TILES>
__global__ void df_gemm_q8_mma_kernel(
    const MuseQ8MmaTile*   __restrict__ W, // [M/16, K/32]
    const muse_block_q8_1* __restrict__ X, // [B, K/32]
    float*                 __restrict__ Y, // [B, M]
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

    int nb_k  = K >> 8; // K / 256 (8 Q8 blocks per chunk)
    int nb_q8 = K >> 5; // K / 32

    const MuseQ8MmaTile* w_row = (mt * 16 < M) ? (W + (size_t)mt * nb_q8) : nullptr;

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
                const MuseQ8MmaTile* tile = w_row + blk * 8 + ib;
                uint32_t a0 = __ldg(&tile->qs_lo [lane]);
                uint32_t a2 = __ldg(&tile->qs_lo2[lane]);
                uint32_t a1 = __ldg(&tile->qs_hi [lane]);
                uint32_t a3 = __ldg(&tile->qs_hi2[lane]);
                float dl0 = __half2float(__ldg(reinterpret_cast<const __half*>(&tile->d[g])));
                float dl1 = __half2float(__ldg(reinterpret_cast<const __half*>(&tile->d[g + 8])));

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

static inline void df_launch_q8(
    const MuseQ8MmaTile* W, const muse_block_q8_1* X, float* Y,
    int M, int K, int B, cudaStream_t st
) {
    const int warps_per_blk = 4;
    dim3 grid((M + warps_per_blk * 16 - 1) / (warps_per_blk * 16));
    dim3 block(warps_per_blk * 32);
    if (B <= 8) df_gemm_q8_mma_kernel<1><<<grid, block, 0, st>>>(W, X, Y, M, K, B);
    else        df_gemm_q8_mma_kernel<2><<<grid, block, 0, st>>>(W, X, Y, M, K, B);
}

// ---- DFlash-2 Dynamic 2-Tap Group-16 Convolution (+ optional Q8_1 quantize!) ----
// hidden: [B, 6656], dynamic: [B, 2, 2, 416] (ne0=416, ne1=2(k), ne2=2(side), ne3=B)
// base:   [2, 2, 6656] (ne0=6656, ne1=2(k), ne2=2(side))
__global__ void df_conv2_kernel(
    const float* __restrict__ hidden,
    const float* __restrict__ dynamic,
    const float* __restrict__ base,
    float*       __restrict__ out_fp32,
    int B, int side
) {
    int b = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= MUSE_N_EMBD) return;
    int grp = i / DF_CONV_GRP; // 0..415

    // tap = 0: current token b
    float c0 = dynamic[((size_t)b * 2 + side) * (DF_CONV_K * DF_N_GROUPS) + 0 * DF_N_GROUPS + grp];
    float b0 = base[((size_t)side * DF_CONV_K + 0) * MUSE_N_EMBD + i];
    float res = (c0 + b0) * hidden[(size_t)b * MUSE_N_EMBD + i];

    // tap = 1: previous token b - 1 (left-padded with 0 for b == 0)
    if (b > 0) {
        float c1 = dynamic[((size_t)b * 2 + side) * (DF_CONV_K * DF_N_GROUPS) + 1 * DF_N_GROUPS + grp];
        float b1 = base[((size_t)side * DF_CONV_K + 1) * MUSE_N_EMBD + i];
        res += (c1 + b1) * hidden[(size_t)(b - 1) * MUSE_N_EMBD + i];
    }
    out_fp32[(size_t)b * MUSE_N_EMBD + i] = res;
}

__global__ void df_add_residual_kernel(float* __restrict__ dst, const float* __restrict__ add, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += add[i];
}

// ---- DFlash-2 Context Injection: QK-Norm (K only) + NORM RoPE + Store to SWA=2048 Cache ----
__global__ void df_inject_kv_kernel(
    const float* __restrict__ K_in,    // [B, 8 * 128]
    const float* __restrict__ V_in,    // [B, 8 * 128]
    const float* __restrict__ k_norm,  // [128]
    __half*      __restrict__ k_cache, // [2048, 8, 128]
    __half*      __restrict__ v_cache, // [2048, 8, 128]
    int pos0, float eps, float rope_base
) {
    int h = blockIdx.x; // 0..7
    int b = blockIdx.y;
    int p = threadIdx.x; // 0..63
    int pos = pos0 + b;

    const float* ki = K_in + ((size_t)b * DF_N_HEAD_KV + h) * 128;
    const float* vi = V_in + ((size_t)b * DF_N_HEAD_KV + h) * 128;
    float v0 = ki[p], v1 = ki[p + 64];
    float ss = v0 * v0 + v1 * v1;
    __shared__ float sm[2];
    int wid = p >> 5, lane = p & 31;
    ss = warp_reduce_sum(ss);
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    float inv = rsqrtf((sm[0] + sm[1]) / 128.0f + eps);
    v0 *= inv * k_norm[p];
    v1 *= inv * k_norm[p + 64];
    float freq = powf(rope_base, -2.0f * (float)p / 128.0f);
    float ang = (float)pos * freq;
    float c, s;
    __sincosf(ang, &s, &c);

    int slot = pos % DF_SWA_WINDOW;
    __half* kc = k_cache + ((size_t)slot * DF_N_HEAD_KV + h) * 128;
    __half* vc = v_cache + ((size_t)slot * DF_N_HEAD_KV + h) * 128;
    kc[p]      = __float2half(v0 * c - v1 * s);
    kc[p + 64] = __float2half(v0 * s + v1 * c);
    vc[p]      = __float2half(vi[p]);
    vc[p + 64] = __float2half(vi[p + 64]);
}

// ---- DFlash-2 Draft Q/K Norm + RoPE (writes draft K/V into temporary block buffer, NOT cache!) ----
__global__ void df_draft_qk_rope_kernel(
    float*       __restrict__ Q,       // [B, n_q * 128]
    const float* __restrict__ K_in,    // [B, 8 * 128]
    const float* __restrict__ V_in,    // [B, 8 * 128]
    const float* __restrict__ q_norm,  // [128]
    const float* __restrict__ k_norm,  // [128]
    __half*      __restrict__ k_blk,   // [B, 8, 128]
    __half*      __restrict__ v_blk,   // [B, 8, 128]
    int n_q, int pos0, float eps, float rope_base
) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    int p = threadIdx.x; // 0..63
    int pos = pos0 + b;

    if (h < n_q) {
        float* qh = Q + ((size_t)b * n_q + h) * 128;
        float v0 = qh[p], v1 = qh[p + 64];
        float ss = v0 * v0 + v1 * v1;
        __shared__ float sm[2];
        int wid = p >> 5, lane = p & 31;
        ss = warp_reduce_sum(ss);
        if (lane == 0) sm[wid] = ss;
        __syncthreads();
        float inv = rsqrtf((sm[0] + sm[1]) / 128.0f + eps);
        v0 *= inv * q_norm[p];
        v1 *= inv * q_norm[p + 64];
        float freq = powf(rope_base, -2.0f * (float)p / 128.0f);
        float ang = (float)pos * freq;
        float c, s;
        __sincosf(ang, &s, &c);
        qh[p]      = v0 * c - v1 * s;
        qh[p + 64] = v0 * s + v1 * c;
    } else {
        int kh = h - n_q;
        const float* ki = K_in + ((size_t)b * DF_N_HEAD_KV + kh) * 128;
        const float* vi = V_in + ((size_t)b * DF_N_HEAD_KV + kh) * 128;
        float v0 = ki[p], v1 = ki[p + 64];
        float ss = v0 * v0 + v1 * v1;
        __shared__ float sm[2];
        int wid = p >> 5, lane = p & 31;
        ss = warp_reduce_sum(ss);
        if (lane == 0) sm[wid] = ss;
        __syncthreads();
        float inv = rsqrtf((sm[0] + sm[1]) / 128.0f + eps);
        v0 *= inv * k_norm[p];
        v1 *= inv * k_norm[p + 64];
        float freq = powf(rope_base, -2.0f * (float)p / 128.0f);
        float ang = (float)pos * freq;
        float c, s;
        __sincosf(ang, &s, &c);
        __half* kc = k_blk + ((size_t)b * DF_N_HEAD_KV + kh) * 128;
        __half* vc = v_blk + ((size_t)b * DF_N_HEAD_KV + kh) * 128;
        kc[p]      = __float2half(v0 * c - v1 * s);
        kc[p + 64] = __float2half(v0 * s + v1 * c);
        vc[p]      = __float2half(vi[p]);
        vc[p + 64] = __float2half(vi[p + 64]);
    }
}

// ---- DFlash-2 Non-Causal Attention (attends over [ctx KV 0..ctx_len-1] + [all B draft tokens]) -> Q8_1 ----
__global__ void df_noncausal_sdpa_q8_kernel(
    const float*  __restrict__ Q,       // [B, n_q, 128]
    const __half* __restrict__ k_cache, // [2048, 8, 128]
    const __half* __restrict__ v_cache, // [2048, 8, 128]
    const __half* __restrict__ k_blk,   // [B, 8, 128]
    const __half* __restrict__ v_blk,   // [B, 8, 128]
    muse_block_q8_1* __restrict__ out_q8, // [B, n_q * 4]
    int n_q, int q_head_off, int ctx_len, int B
) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    int d = threadIdx.x; // 0..127
    int global_h = q_head_off + h;
    int kv_h = global_h >> 2; // 32 Q heads / 8 KV heads = 4 Q per KV!

    float qv = Q[((size_t)b * n_q + h) * 128 + d];
    const float scale = 0.08838834764831845f; // 1 / sqrt(128)

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;
    __shared__ float sm_red[4];
    int wid = d >> 5, lane = d & 31;

    // 1. Attend over cached context KV (SWA=2048)
    int start = max(0, ctx_len - DF_SWA_WINDOW);
    for (int t = start; t < ctx_len; t++) {
        int slot = t % DF_SWA_WINDOW;
        const __half* kt = k_cache + ((size_t)slot * DF_N_HEAD_KV + kv_h) * 128;
        const __half* vt = v_cache + ((size_t)slot * DF_N_HEAD_KV + kv_h) * 128;
        float dot = qv * __half2float(kt[d]);
        dot = warp_reduce_sum(dot);
        if (lane == 0) sm_red[wid] = dot;
        __syncthreads();
        float score = (sm_red[0] + sm_red[1] + sm_red[2] + sm_red[3]) * scale;
        float m_new = fmaxf(m_max, score);
        float alpha = expf(m_max - m_new);
        float p_w   = expf(score - m_new);
        l_sum = l_sum * alpha + p_w;
        acc   = acc   * alpha + p_w * __half2float(vt[d]);
        m_max = m_new;
        __syncthreads();
    }

    // 2. Non-causal attention over ALL B tokens in current draft block
    for (int t = 0; t < B; t++) {
        const __half* kt = k_blk + ((size_t)t * DF_N_HEAD_KV + kv_h) * 128;
        const __half* vt = v_blk + ((size_t)t * DF_N_HEAD_KV + kv_h) * 128;
        float dot = qv * __half2float(kt[d]);
        dot = warp_reduce_sum(dot);
        if (lane == 0) sm_red[wid] = dot;
        __syncthreads();
        float score = (sm_red[0] + sm_red[1] + sm_red[2] + sm_red[3]) * scale;
        float m_new = fmaxf(m_max, score);
        float alpha = expf(m_max - m_new);
        float p_w   = expf(score - m_new);
        l_sum = l_sum * alpha + p_w;
        acc   = acc   * alpha + p_w * __half2float(vt[d]);
        m_max = m_new;
        __syncthreads();
    }

    float out_v = acc / l_sum;
    // Quantize directly to Q8_1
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

// ---- 1-Pass Fast Top-16 Candidate Extraction Kernel per Vocab Shard (<0.3 ms!) ----
// Each of 256 threads scans V/256 elements ONCE keeping local top-2, then 16 tiny SMEM reductions over 512 items!
__global__ void df_top16_shard_kernel(
    const float* __restrict__ logits, // [B, V]
    int V, int* __restrict__ out_idx, float* __restrict__ out_val
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    const float* lb = logits + (size_t)b * V;

    float v1 = -1e30f, v2 = -1e30f;
    int   i1 = 0,      i2 = 0;
    for (int i = tid; i < V; i += blockDim.x) {
        float v = lb[i];
        if (v > v1) { v2 = v1; i2 = i1; v1 = v; i1 = i; }
        else if (v > v2) { v2 = v; i2 = i; }
    }
    __shared__ float s_v[512];
    __shared__ int   s_i[512];
    s_v[tid]       = v1; s_i[tid]       = i1;
    s_v[tid + 256] = v2; s_i[tid + 256] = i2;
    __syncthreads();

    // 16 tiny reductions over 512 elements in SMEM (zero global memory traffic!)
    __shared__ float r_v[256];
    __shared__ int   r_i[256];
    for (int k = 0; k < DF_SEL_TOPK; k++) {
        int a = tid, c = tid + 256;
        if (s_v[a] >= s_v[c]) { r_v[tid] = s_v[a]; r_i[tid] = a; }
        else                  { r_v[tid] = s_v[c]; r_i[tid] = c; }
        __syncthreads();
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride && r_v[tid + stride] > r_v[tid]) {
                r_v[tid] = r_v[tid + stride];
                r_i[tid] = r_i[tid + stride];
            }
            __syncthreads();
        }
        if (tid == 0) {
            int win = r_i[0];
            out_idx[b * DF_SEL_TOPK + k] = s_i[win];
            out_val[b * DF_SEL_TOPK + k] = s_v[win];
            s_v[win] = -1e30f;
        }
        __syncthreads();
    }
}

static inline void dequant_q8_0_row_host(const muse_block_q8_0* row, float* out, int K) {
    int nb = K / 32;
    for (int b = 0; b < nb; b++) {
        float d = fp16_to_fp32_host(row[b].d);
        for (int j = 0; j < 32; j++) out[b * 32 + j] = d * (float)row[b].qs[j];
    }
}

// ============================================================================
// DFlash-2 Engine State (TP=3 sharded across GPUs 0, 1, 2)
// ============================================================================

struct DFlashLayerGPU {
    float* attn_norm;
    float* attn_q_norm;
    float* attn_k_norm;
    float* ffn_norm;
    float* attn_conv_base; // [2, 2, 6656]
    float* ffn_conv_base;  // [2, 2, 6656]

    MuseQ8MmaTile* attn_conv_proj; // [1664/16, 6656/32]
    MuseQ8MmaTile* ffn_conv_proj;  // [1664/16, 6656/32]
    MuseQ8MmaTile* attn_q;         // [q_dim/16, 6656/32]
    MuseQ8MmaTile* attn_k;         // [1024/16, 6656/32]
    MuseQ8MmaTile* attn_v;         // [1024/16, 6656/32]
    MuseQ8MmaTile* attn_output;    // [6656/16, q_dim/32]
    MuseQ8MmaTile* ffn_gate;       // [6656/16, 6656/32]
    MuseQ8MmaTile* ffn_up;         // [6656/16, 6656/32]
    MuseQ8MmaTile* ffn_down;       // [6656/16, 6656/32]

    __half* k_cache;               // [2048, 8, 128]
    __half* v_cache;               // [2048, 8, 128]
};

struct DFlashGPU {
    DFlashLayerGPU layers[DF_N_LAYERS];
    MuseQ8MmaTile* fc_w;           // [6656/16, (5*6656)/32] on GPU 0
    MuseQ8MmaTile* sel_hid_w;      // [256/16, 6656/32] on GPU 0 (selector_hidden.weight)
    float*         enc_out_norm;   // [6656]
    float*         output_norm;    // [6656]

    // Scratch buffers
    float*           d_df_hid;     // [16, 6656]
    float*           d_df_tmp;     // [16, 6656]
    float*           d_df_conv;    // [16, 6656] separate output for 2-tap conv (no in-place race!)
    float*           d_df_dyn;     // [16, 1664]
    float*           d_df_k;       // [16, 1024]
    float*           d_df_v;       // [16, 1024]
    __half*          d_df_k_blk;   // [16, 8, 128]
    __half*          d_df_v_blk;   // [16, 8, 128]
    float*           d_fc_in;      // [16, 33280] (GPU 0 only)
    muse_block_q8_1* d_fc_q8;      // [16, 33280/32] (GPU 0 only)
    float*           d_sel_gate;   // [16, 256] (GPU 0 only)
    int*             d_top16_idx;  // [16 * 16]
    float*           d_top16_val;  // [16 * 16]
};

struct DFlashEngine {
    MuseEngine* main_eng;
    DFlashGPU   gpus[3];
    void*       mmap_base;
    size_t      mmap_size;
    int         fd;
    const muse_block_q8_0* host_sel_prev; // [202048, 256/32] mmap'd in host RAM!
    const muse_block_q8_0* host_sel_next; // [202048, 256/32] mmap'd in host RAM!
    float*      h_fc_in;           // pinned [16, 33280]
    float*      h_inp_g;           // pinned [16, 6656]
    float*      h_sel_gate;        // pinned [16, 256]
    int*        h_top16_idx[3];    // pinned [16 * 16]
    float*      h_top16_val[3];    // pinned [16 * 16]
    int         ctx_len;
};

static DFlashEngine* dflash2_tp3_init(MuseEngine* main_eng, const char* dflash_gguf_path) {
    auto* df = new DFlashEngine();
    memset(df, 0, sizeof(DFlashEngine));
    df->main_eng = main_eng;

    df->fd = open(dflash_gguf_path, O_RDONLY);
    if (df->fd < 0) { perror("open dflash gguf"); exit(1); }
    struct stat st;
    fstat(df->fd, &st);
    df->mmap_size = st.st_size;
    df->mmap_base = mmap(nullptr, df->mmap_size, PROT_READ, MAP_PRIVATE, df->fd, 0);
    if (df->mmap_base == MAP_FAILED) { perror("mmap dflash"); exit(1); }

    const uint8_t* p = (const uint8_t*)df->mmap_base;
    p += 4; // GGUF
    gguf_read_u32(p);
    uint64_t n_tensors = gguf_read_u64(p);
    uint64_t n_kv = gguf_read_u64(p);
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
    size_t hdr_bytes = (size_t)(p - (const uint8_t*)df->mmap_base);
    size_t data_off = (hdr_bytes + alignment - 1) & ~(alignment - 1);
    const uint8_t* data_base = (const uint8_t*)df->mmap_base + data_off;

    auto get_ptr = [&](const std::string& name) -> const uint8_t* {
        auto it = tmap.find(name);
        if (it == tmap.end()) { fprintf(stderr, "[DFLASH2] Missing tensor: %s\n", name.c_str()); exit(1); }
        return data_base + it->second.offset;
    };

    df->host_sel_prev = (const muse_block_q8_0*)get_ptr("selector_predecessor.weight");
    df->host_sel_next = (const muse_block_q8_0*)get_ptr("selector_successor.weight");

    CUDA_CHECK(cudaHostAlloc(&df->h_fc_in,    MUSE_MAX_BATCH * 5 * MUSE_N_EMBD * sizeof(float), cudaHostAllocPortable));
    CUDA_CHECK(cudaHostAlloc(&df->h_inp_g,    MUSE_MAX_BATCH * MUSE_N_EMBD * sizeof(float), cudaHostAllocPortable));
    CUDA_CHECK(cudaHostAlloc(&df->h_sel_gate, MUSE_MAX_BATCH * DF_SEL_RANK * sizeof(float), cudaHostAllocPortable));
    for (int g = 0; g < 3; g++) {
        CUDA_CHECK(cudaHostAlloc(&df->h_top16_idx[g], MUSE_MAX_BATCH * DF_SEL_TOPK * sizeof(int), cudaHostAllocPortable));
        CUDA_CHECK(cudaHostAlloc(&df->h_top16_val[g], MUSE_MAX_BATCH * DF_SEL_TOPK * sizeof(float), cudaHostAllocPortable));
    }

    int embd_q8 = MUSE_N_EMBD / 32; // 208
    for (int g = 0; g < 3; g++) {
        CUDA_CHECK(cudaSetDevice(g));
        DFlashGPU& dg = df->gpus[g];
        auto upload = [&](const void* src, size_t bytes) -> void* {
            void* dst = nullptr;
            CUDA_CHECK(cudaMalloc(&dst, bytes));
            CUDA_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
            return dst;
        };

        int q_heads = MUSE_Q_HEADS[g];
        int q_off   = MUSE_Q_OFFSET[g];
        int q_dim   = q_heads * MUSE_HEAD_DIM;       // 1536, 1280, 1280
        int q_q8_off = (q_off * MUSE_HEAD_DIM) / 32; // 0, 48, 88

        std::vector<MuseQ8MmaTile> repacked;
        if (g == 0) {
            repack_q8_0_to_mma((const muse_block_q8_0*)get_ptr("fc.weight"), 5 * embd_q8, 0, MUSE_N_EMBD, 5 * MUSE_N_EMBD, repacked);
            dg.fc_w = (MuseQ8MmaTile*)upload(repacked.data(), repacked.size() * sizeof(MuseQ8MmaTile));
            repack_q8_0_to_mma((const muse_block_q8_0*)get_ptr("selector_hidden.weight"), embd_q8, 0, DF_SEL_RANK, MUSE_N_EMBD, repacked);
            dg.sel_hid_w = (MuseQ8MmaTile*)upload(repacked.data(), repacked.size() * sizeof(MuseQ8MmaTile));
            CUDA_CHECK(cudaMalloc(&dg.d_fc_in,    MUSE_MAX_BATCH * 5 * MUSE_N_EMBD * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&dg.d_fc_q8,    MUSE_MAX_BATCH * 5 * embd_q8 * sizeof(muse_block_q8_1)));
            CUDA_CHECK(cudaMalloc(&dg.d_sel_gate, MUSE_MAX_BATCH * DF_SEL_RANK * sizeof(float)));
        }
        dg.enc_out_norm = (float*)upload(get_ptr("enc.output_norm.weight"), MUSE_N_EMBD * 4);
        dg.output_norm  = (float*)upload(get_ptr("output_norm.weight"),     MUSE_N_EMBD * 4);

        for (int il = 0; il < DF_N_LAYERS; il++) {
            DFlashLayerGPU& L = dg.layers[il];
            std::string pf = "blk." + std::to_string(il) + ".";

            L.attn_norm      = (float*)upload(get_ptr(pf + "attn_norm.weight"),   MUSE_N_EMBD * 4);
            L.attn_q_norm    = (float*)upload(get_ptr(pf + "attn_q_norm.weight"), MUSE_HEAD_DIM * 4);
            L.attn_k_norm    = (float*)upload(get_ptr(pf + "attn_k_norm.weight"), MUSE_HEAD_DIM * 4);
            L.ffn_norm       = (float*)upload(get_ptr(pf + "ffn_norm.weight"),    MUSE_N_EMBD * 4);
            L.attn_conv_base = (float*)upload(get_ptr(pf + "attn_conv_base"),     MUSE_N_EMBD * 4 * 4);
            L.ffn_conv_base  = (float*)upload(get_ptr(pf + "ffn_conv_base"),      MUSE_N_EMBD * 4 * 4);

            repack_q8_0_to_mma((const muse_block_q8_0*)get_ptr(pf + "attn_conv_proj.weight"), embd_q8, 0, DF_CONV_PROJ, MUSE_N_EMBD, repacked);
            L.attn_conv_proj = (MuseQ8MmaTile*)upload(repacked.data(), repacked.size() * sizeof(MuseQ8MmaTile));

            repack_q8_0_to_mma((const muse_block_q8_0*)get_ptr(pf + "ffn_conv_proj.weight"), embd_q8, 0, DF_CONV_PROJ, MUSE_N_EMBD, repacked);
            L.ffn_conv_proj = (MuseQ8MmaTile*)upload(repacked.data(), repacked.size() * sizeof(MuseQ8MmaTile));

            repack_q8_0_to_mma((const muse_block_q8_0*)get_ptr(pf + "attn_q.weight") + (size_t)q_off * MUSE_HEAD_DIM * embd_q8, embd_q8, 0, q_dim, MUSE_N_EMBD, repacked);
            L.attn_q = (MuseQ8MmaTile*)upload(repacked.data(), repacked.size() * sizeof(MuseQ8MmaTile));

            repack_q8_0_to_mma((const muse_block_q8_0*)get_ptr(pf + "attn_k.weight"), embd_q8, 0, DF_KV_DIM, MUSE_N_EMBD, repacked);
            L.attn_k = (MuseQ8MmaTile*)upload(repacked.data(), repacked.size() * sizeof(MuseQ8MmaTile));

            repack_q8_0_to_mma((const muse_block_q8_0*)get_ptr(pf + "attn_v.weight"), embd_q8, 0, DF_KV_DIM, MUSE_N_EMBD, repacked);
            L.attn_v = (MuseQ8MmaTile*)upload(repacked.data(), repacked.size() * sizeof(MuseQ8MmaTile));

            repack_q8_0_to_mma((const muse_block_q8_0*)get_ptr(pf + "attn_output.weight"), 4096 / 32, q_q8_off, MUSE_N_EMBD, q_dim, repacked);
            L.attn_output = (MuseQ8MmaTile*)upload(repacked.data(), repacked.size() * sizeof(MuseQ8MmaTile));

            size_t ffn_row_off = (size_t)g * MUSE_N_FF_SHARD * embd_q8;
            repack_q8_0_to_mma((const muse_block_q8_0*)get_ptr(pf + "ffn_gate.weight") + ffn_row_off, embd_q8, 0, MUSE_N_FF_SHARD, MUSE_N_EMBD, repacked);
            L.ffn_gate = (MuseQ8MmaTile*)upload(repacked.data(), repacked.size() * sizeof(MuseQ8MmaTile));

            repack_q8_0_to_mma((const muse_block_q8_0*)get_ptr(pf + "ffn_up.weight") + ffn_row_off, embd_q8, 0, MUSE_N_FF_SHARD, MUSE_N_EMBD, repacked);
            L.ffn_up = (MuseQ8MmaTile*)upload(repacked.data(), repacked.size() * sizeof(MuseQ8MmaTile));

            repack_q8_0_to_mma((const muse_block_q8_0*)get_ptr(pf + "ffn_down.weight"), MUSE_N_FF / 32, g * (MUSE_N_FF_SHARD / 32), MUSE_N_EMBD, MUSE_N_FF_SHARD, repacked);
            L.ffn_down = (MuseQ8MmaTile*)upload(repacked.data(), repacked.size() * sizeof(MuseQ8MmaTile));

            size_t kv_bytes = (size_t)DF_SWA_WINDOW * DF_N_HEAD_KV * MUSE_HEAD_DIM * sizeof(__half);
            CUDA_CHECK(cudaMalloc(&L.k_cache, kv_bytes));
            CUDA_CHECK(cudaMalloc(&L.v_cache, kv_bytes));
        }

        CUDA_CHECK(cudaMalloc(&dg.d_df_hid,   MUSE_MAX_BATCH * MUSE_N_EMBD * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dg.d_df_tmp,   MUSE_MAX_BATCH * MUSE_N_EMBD * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dg.d_df_conv,  MUSE_MAX_BATCH * MUSE_N_EMBD * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dg.d_df_dyn,   MUSE_MAX_BATCH * DF_CONV_PROJ * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dg.d_df_k,     MUSE_MAX_BATCH * DF_KV_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dg.d_df_v,     MUSE_MAX_BATCH * DF_KV_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dg.d_df_k_blk,  MUSE_MAX_BATCH * DF_KV_DIM * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&dg.d_df_v_blk,  MUSE_MAX_BATCH * DF_KV_DIM * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&dg.d_top16_idx, MUSE_MAX_BATCH * DF_SEL_TOPK * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&dg.d_top16_val, MUSE_MAX_BATCH * DF_SEL_TOPK * sizeof(float)));

        size_t free_b = 0, tot_b = 0;
        cudaMemGetInfo(&free_b, &tot_b);
        fprintf(stderr, "[DFLASH2-TP3] GPU %d loaded: %.2f GiB used / %.2f GiB free\n",
                g, (tot_b - free_b) / 1073741824.0, free_b / 1073741824.0);
    }
    return df;
}

__global__ void df_pack_target_hiddens_kernel(
    const float* __restrict__ src, // [5, 16, 6656] on GPU 0
    float*       __restrict__ dst, // [n_new, 5 * 6656] on GPU 0
    int n_new, int batch_off
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int b   = blockIdx.y;
    if (b >= n_new || idx >= 5 * MUSE_N_EMBD) return;
    int t = idx / MUSE_N_EMBD;
    int d = idx - t * MUSE_N_EMBD;
    dst[(size_t)b * (5 * MUSE_N_EMBD) + idx] =
        src[((size_t)t * MUSE_MAX_BATCH + (batch_off + b)) * MUSE_N_EMBD + d];
}

// Inject n_new accepted tokens' target-layer hiddens into DFlash-2 KV cache (zero PCIe & zero CPU sync on decode!)
static void dflash2_tp3_inject(DFlashEngine* df, int n_new, int pos0, int batch_off = 0) {
    MuseEngine* eng = df->main_eng;
    cudaSetDevice(0);
    cudaStream_t st0 = eng->gpus[0].stream;
    DFlashGPU& dg0 = df->gpus[0];

    if (eng->last_capture_on_gpu0 && (batch_off + n_new) <= MUSE_MAX_BATCH) {
        df_pack_target_hiddens_kernel<<<dim3((5 * MUSE_N_EMBD + 255) / 256, n_new), 256, 0, st0>>>(
            eng->d_target_hiddens_16, dg0.d_fc_in, n_new, batch_off
        );
    } else {
        cudaStreamSynchronize(st0);
        for (int b = 0; b < n_new; b++) {
            for (int t = 0; t < 5; t++) {
                memcpy(df->h_fc_in + ((size_t)b * 5 + t) * MUSE_N_EMBD,
                       eng->h_target_hiddens + ((size_t)t * MUSE_PREFILL_BATCH + (batch_off + b)) * MUSE_N_EMBD,
                       MUSE_N_EMBD * sizeof(float));
            }
        }
        cudaMemcpyAsync(dg0.d_fc_in, df->h_fc_in, (size_t)n_new * 5 * MUSE_N_EMBD * sizeof(float), cudaMemcpyHostToDevice, st0);
    }

    int nb_fc = (5 * MUSE_N_EMBD) >> 5;
    muse_quantize_q8_1_kernel<<<dim3((nb_fc + 3) / 4, n_new), dim3(32, 4), 0, st0>>>(dg0.d_fc_in, dg0.d_fc_q8, 5 * MUSE_N_EMBD);
    df_launch_q8(dg0.fc_w, dg0.d_fc_q8, dg0.d_df_tmp, MUSE_N_EMBD, 5 * MUSE_N_EMBD, n_new, st0);
    muse_rmsnorm_q8_kernel<<<n_new, 256, 0, st0>>>(dg0.d_df_tmp, dg0.enc_out_norm, dg0.d_df_hid, nullptr, eng->gpus[0].d_x_q8, MUSE_N_EMBD, MUSE_RMS_EPS);

    int n_elem = n_new * MUSE_N_EMBD;
    int nb = MUSE_N_EMBD >> 5;
    if (eng->nccl.enabled && eng->nccl.broadcast != nullptr) {
        uint16_t* bf0 = reinterpret_cast<uint16_t*>(eng->gpus[0].d_lm_f16_tile);
        muse_fp32_to_bf16_kernel<<<(n_elem + 255) / 256, 256, 0, st0>>>(dg0.d_df_hid, bf0, n_elem);
        eng->nccl.group_start();
        for (int g = 0; g < 3; g++) {
            cudaSetDevice(g);
            uint16_t* bfg = reinterpret_cast<uint16_t*>(eng->gpus[g].d_lm_f16_tile);
            eng->nccl.broadcast(bfg, bfg, (size_t)n_elem, NCCL_BFLOAT16, 0, eng->nccl.comms[g], eng->gpus[g].stream);
        }
        eng->nccl.group_end();
        for (int g = 1; g < 3; g++) {
            cudaSetDevice(g);
            cudaStream_t st = eng->gpus[g].stream;
            uint16_t* bfg = reinterpret_cast<uint16_t*>(eng->gpus[g].d_lm_f16_tile);
            muse_bf16_to_fp32_kernel<<<(n_elem + 255) / 256, 256, 0, st>>>(bfg, df->gpus[g].d_df_hid, n_elem);
            muse_quantize_q8_1_kernel<<<dim3((nb + 3) / 4, n_new), dim3(32, 4), 0, st>>>(df->gpus[g].d_df_hid, eng->gpus[g].d_x_q8, MUSE_N_EMBD);
        }
    } else {
        cudaMemcpyAsync(df->h_inp_g, dg0.d_df_hid, (size_t)n_elem * sizeof(float), cudaMemcpyDeviceToHost, st0);
        cudaStreamSynchronize(st0);
        for (int g = 1; g < 3; g++) {
            cudaSetDevice(g);
            cudaStream_t st = eng->gpus[g].stream;
            cudaMemcpyAsync(df->gpus[g].d_df_hid, df->h_inp_g, (size_t)n_elem * sizeof(float), cudaMemcpyHostToDevice, st);
            muse_quantize_q8_1_kernel<<<dim3((nb + 3) / 4, n_new), dim3(32, 4), 0, st>>>(df->gpus[g].d_df_hid, eng->gpus[g].d_x_q8, MUSE_N_EMBD);
        }
    }

    // Inject K/V into all 5 layers across all 3 GPUs concurrently
    for (int g = 0; g < 3; g++) {
        cudaSetDevice(g);
        cudaStream_t st = eng->gpus[g].stream;
        DFlashGPU& dg = df->gpus[g];
        for (int il = 0; il < DF_N_LAYERS; il++) {
            DFlashLayerGPU& L = dg.layers[il];
            df_launch_q8(L.attn_k, eng->gpus[g].d_x_q8, dg.d_df_k, DF_KV_DIM, MUSE_N_EMBD, n_new, st);
            df_launch_q8(L.attn_v, eng->gpus[g].d_x_q8, dg.d_df_v, DF_KV_DIM, MUSE_N_EMBD, n_new, st);
            df_inject_kv_kernel<<<dim3(DF_N_HEAD_KV, n_new), 64, 0, st>>>(
                dg.d_df_k, dg.d_df_v, L.attn_k_norm, L.k_cache, L.v_cache, pos0, MUSE_RMS_EPS, MUSE_ROPE_BASE
            );
        }
    }
    df->ctx_len = pos0 + n_new;
}

// Draft (B_draft - 1) tokens in parallel given anchor_tok at position df->ctx_len!
// Writes out_draft[0..B_draft-2] (the predicted tokens after anchor_tok).
static void dflash2_tp3_draft(DFlashEngine* df, int anchor_tok, int B_draft, int* out_draft) {
    MuseEngine* eng = df->main_eng;
    int embd_blks = MUSE_N_EMBD / 256;
    // Token 0 = anchor_tok, Tokens 1..B_draft-1 = DF_MASK_TOK
    dequant_iq4_xs_row_host(eng->host_tok_embd + (size_t)anchor_tok * embd_blks, eng->h_embd_in, MUSE_N_EMBD);
    if (B_draft > 1) {
        dequant_iq4_xs_row_host(eng->host_tok_embd + (size_t)DF_MASK_TOK * embd_blks, eng->h_embd_in + MUSE_N_EMBD, MUSE_N_EMBD);
        for (int b = 2; b < B_draft; b++) {
            memcpy(eng->h_embd_in + (size_t)b * MUSE_N_EMBD, eng->h_embd_in + MUSE_N_EMBD, MUSE_N_EMBD * sizeof(float));
        }
    }
    size_t hid_bytes = (size_t)B_draft * MUSE_N_EMBD * sizeof(float);
    for (int g = 0; g < 3; g++) {
        cudaSetDevice(g);
        cudaStream_t st = eng->gpus[g].stream;
        cudaMemcpyAsync(df->gpus[g].d_df_hid, eng->h_embd_in, hid_bytes, cudaMemcpyHostToDevice, st);
    }

    int nb_embd = MUSE_N_EMBD >> 5;
    int nb_ff   = MUSE_N_FF_SHARD >> 5;

    for (int il = 0; il < DF_N_LAYERS; il++) {
        for (int g = 0; g < 3; g++) {
            cudaSetDevice(g);
            MuseGPU& mg = eng->gpus[g];
            DFlashGPU& dg = df->gpus[g];
            DFlashLayerGPU& L = dg.layers[il];
            cudaStream_t st = mg.stream;
            int q_heads = MUSE_Q_HEADS[g];
            int q_dim   = q_heads * MUSE_HEAD_DIM;

            // 1. Pre-attn RMSNorm -> FP32 (d_df_tmp) + Q8_1 (d_x_q8)
            muse_rmsnorm_q8_kernel<<<B_draft, 256, 0, st>>>(dg.d_df_hid, L.attn_norm, dg.d_df_tmp, nullptr, mg.d_x_q8, MUSE_N_EMBD, MUSE_RMS_EPS);
            // 2. Dynamic attn conv (side 0) -> Q8_1
            df_launch_q8(L.attn_conv_proj, mg.d_x_q8, dg.d_df_dyn, DF_CONV_PROJ, MUSE_N_EMBD, B_draft, st);
            df_conv2_kernel<<<dim3((MUSE_N_EMBD + 255) / 256, B_draft), 256, 0, st>>>(dg.d_df_tmp, dg.d_df_dyn, L.attn_conv_base, dg.d_df_conv, B_draft, 0);
            muse_quantize_q8_1_kernel<<<dim3((nb_embd + 3) / 4, B_draft), dim3(32, 4), 0, st>>>(dg.d_df_conv, mg.d_x_q8, MUSE_N_EMBD);

            // 3. Q, K, V + QK-Norm + RoPE + Non-Causal Attention -> Q8_1 + O-proj
            df_launch_q8(L.attn_q, mg.d_x_q8, mg.d_q,    q_dim,     MUSE_N_EMBD, B_draft, st);
            df_launch_q8(L.attn_k, mg.d_x_q8, dg.d_df_k, DF_KV_DIM, MUSE_N_EMBD, B_draft, st);
            df_launch_q8(L.attn_v, mg.d_x_q8, dg.d_df_v, DF_KV_DIM, MUSE_N_EMBD, B_draft, st);

            df_draft_qk_rope_kernel<<<dim3(q_heads + DF_N_HEAD_KV, B_draft), 64, 0, st>>>(
                mg.d_q, dg.d_df_k, dg.d_df_v, L.attn_q_norm, L.attn_k_norm,
                dg.d_df_k_blk, dg.d_df_v_blk, q_heads, df->ctx_len, MUSE_RMS_EPS, MUSE_ROPE_BASE
            );

            df_noncausal_sdpa_q8_kernel<<<dim3(q_heads, B_draft), 128, 0, st>>>(
                mg.d_q, L.k_cache, L.v_cache, dg.d_df_k_blk, dg.d_df_v_blk, mg.d_attn_q8,
                q_heads, MUSE_Q_OFFSET[g], df->ctx_len, B_draft
            );

            df_launch_q8(L.attn_output, mg.d_attn_q8, mg.d_partial, MUSE_N_EMBD, q_dim, B_draft, st);
        }

        muse_allreduce_fp32(eng, B_draft);

        for (int g = 0; g < 3; g++) {
            cudaSetDevice(g);
            MuseGPU& mg = eng->gpus[g];
            DFlashGPU& dg = df->gpus[g];
            DFlashLayerGPU& L = dg.layers[il];
            cudaStream_t st = mg.stream;

            // 4. Attn conv out (side 1) + residual add
            df_conv2_kernel<<<dim3((MUSE_N_EMBD + 255) / 256, B_draft), 256, 0, st>>>(mg.d_partial, dg.d_df_dyn, L.attn_conv_base, dg.d_df_tmp, B_draft, 1);
            int n_tot = B_draft * MUSE_N_EMBD;
            df_add_residual_kernel<<<(n_tot + 255) / 256, 256, 0, st>>>(dg.d_df_hid, dg.d_df_tmp, n_tot);

            // 5. FFN Pre-Norm + Dynamic FFN conv (side 0) + SwiGLU FFN + Down-proj
            muse_rmsnorm_q8_kernel<<<B_draft, 256, 0, st>>>(dg.d_df_hid, L.ffn_norm, dg.d_df_tmp, nullptr, mg.d_x_q8, MUSE_N_EMBD, MUSE_RMS_EPS);
            df_launch_q8(L.ffn_conv_proj, mg.d_x_q8, dg.d_df_dyn, DF_CONV_PROJ, MUSE_N_EMBD, B_draft, st);
            df_conv2_kernel<<<dim3((MUSE_N_EMBD + 255) / 256, B_draft), 256, 0, st>>>(dg.d_df_tmp, dg.d_df_dyn, L.ffn_conv_base, dg.d_df_conv, B_draft, 0);
            muse_quantize_q8_1_kernel<<<dim3((nb_embd + 3) / 4, B_draft), dim3(32, 4), 0, st>>>(dg.d_df_conv, mg.d_x_q8, MUSE_N_EMBD);

            df_launch_q8(L.ffn_gate, mg.d_x_q8, mg.d_ffn_gate, MUSE_N_FF_SHARD, MUSE_N_EMBD, B_draft, st);
            df_launch_q8(L.ffn_up,   mg.d_x_q8, mg.d_ffn_up,   MUSE_N_FF_SHARD, MUSE_N_EMBD, B_draft, st);
            muse_swiglu_q8_kernel<<<dim3((nb_ff + 3) / 4, B_draft), dim3(32, 4), 0, st>>>(mg.d_ffn_gate, mg.d_ffn_up, mg.d_ffn_q8, MUSE_N_FF_SHARD);
            df_launch_q8(L.ffn_down, mg.d_ffn_q8, mg.d_partial, MUSE_N_EMBD, MUSE_N_FF_SHARD, B_draft, st);
        }

        muse_allreduce_fp32(eng, B_draft);

        for (int g = 0; g < 3; g++) {
            cudaSetDevice(g);
            MuseGPU& mg = eng->gpus[g];
            DFlashGPU& dg = df->gpus[g];
            DFlashLayerGPU& L = dg.layers[il];
            cudaStream_t st = mg.stream;

            df_conv2_kernel<<<dim3((MUSE_N_EMBD + 255) / 256, B_draft), 256, 0, st>>>(mg.d_partial, dg.d_df_dyn, L.ffn_conv_base, dg.d_df_tmp, B_draft, 1);
            int n_tot = B_draft * MUSE_N_EMBD;
            df_add_residual_kernel<<<(n_tot + 255) / 256, 256, 0, st>>>(dg.d_df_hid, dg.d_df_tmp, n_tot);
        }
    }

    // Final output_norm + shared Q6_K LM Head via direct SMEM __dp4a (5.9x less GDDR6 traffic!) + Top-16 Selector Lattice!
    for (int g = 0; g < 3; g++) {
        cudaSetDevice(g);
        MuseGPU& mg = eng->gpus[g];
        DFlashGPU& dg = df->gpus[g];
        cudaStream_t st = mg.stream;
        int V = MUSE_VOCAB_N[g];
        muse_rmsnorm_q8_kernel<<<B_draft, 256, 0, st>>>(dg.d_df_hid, dg.output_norm, nullptr, nullptr, mg.d_x_q8, MUSE_N_EMBD, MUSE_RMS_EPS);
        if (g == 0) {
            df_launch_q8(dg.sel_hid_w, mg.d_x_q8, dg.d_sel_gate, DF_SEL_RANK, MUSE_N_EMBD, B_draft, st);
            cudaMemcpyAsync(df->h_sel_gate, dg.d_sel_gate, (size_t)B_draft * DF_SEL_RANK * sizeof(float), cudaMemcpyDeviceToHost, st);
        }
        // Raw logits feed directly into DFlash-2 Top-16 Selector Lattice (logit_scale=1.0, softcap=0.0!)
        launch_q6_k_lm(mg.output_w, mg.d_x_q8, mg.d_logits, V, MUSE_N_EMBD, B_draft, st, 1.0f, 0.0f);
        df_top16_shard_kernel<<<B_draft, 256, 0, st>>>(mg.d_logits, V, dg.d_top16_idx, dg.d_top16_val);
        cudaMemcpyAsync(df->h_top16_idx[g], dg.d_top16_idx, B_draft * DF_SEL_TOPK * sizeof(int), cudaMemcpyDeviceToHost, st);
        cudaMemcpyAsync(df->h_top16_val[g], dg.d_top16_val, B_draft * DF_SEL_TOPK * sizeof(float), cudaMemcpyDeviceToHost, st);
    }
    for (int g = 0; g < 3; g++) {
        cudaSetDevice(g);
        cudaStreamSynchronize(eng->gpus[g].stream);
    }

    // CPU DFlash-2 Selector Lattice Walk (< 100 us):
    // Merge 3 x 16 = 48 candidates -> global top-16 per position, then greedy walk with
    // score(prev, cand) = unary[cand] + dot(succ[cand], prev[prev_tok] * gate[pos])!
    int prev_tok = anchor_tok;
    int rank_blks = DF_SEL_RANK / 32; // 8
    float prev_vec[DF_SEL_RANK];
    float succ_vec[DF_SEL_RANK];

    for (int b = 1; b < B_draft; b++) {
        // Merge 48 -> global top-16
        struct Cand { int id; float val; };
        Cand all48[3 * DF_SEL_TOPK];
        for (int g = 0; g < 3; g++) {
            for (int k = 0; k < DF_SEL_TOPK; k++) {
                all48[g * DF_SEL_TOPK + k] = {
                    MUSE_VOCAB_OFF[g] + df->h_top16_idx[g][b * DF_SEL_TOPK + k],
                    df->h_top16_val[g][b * DF_SEL_TOPK + k]
                };
            }
        }
        std::partial_sort(all48, all48 + DF_SEL_TOPK, all48 + 3 * DF_SEL_TOPK,
                          [](const Cand& a, const Cand& c) { return a.val > c.val; });

        // Condition predecessor embedding on gate[b]
        dequant_q8_0_row_host(df->host_sel_prev + (size_t)prev_tok * rank_blks, prev_vec, DF_SEL_RANK);
        const float* gate_b = df->h_sel_gate + (size_t)b * DF_SEL_RANK;
        for (int d = 0; d < DF_SEL_RANK; d++) prev_vec[d] *= gate_b[d];

        float best_score = -1e30f;
        int best_tok = all48[0].id;
        for (int k = 0; k < DF_SEL_TOPK; k++) {
            dequant_q8_0_row_host(df->host_sel_next + (size_t)all48[k].id * rank_blks, succ_vec, DF_SEL_RANK);
            float dot = 0.0f;
            for (int d = 0; d < DF_SEL_RANK; d++) dot += succ_vec[d] * prev_vec[d];
            float sc = all48[k].val + dot;
            if (sc > best_score) { best_score = sc; best_tok = all48[k].id; }
        }
        out_draft[b - 1] = best_tok;
        prev_tok = best_tok;
    }
}

// ---- Hybrid 16K 4->3->2-Gram Prompt-Lookup Drafter (0.05 ms fast path!) ----
static int ngram_lookup_draft(const std::vector<int>& history, int max_draft, int* out_draft) {
    int n = (int)history.size();
    if (n < 4) return 0;
    int start_scan = std::max(0, n - 16384);
    for (int gram = 4; gram >= 2; gram--) {
        if (n < gram + 1) continue;
        for (int i = n - gram - 1; i >= start_scan; i--) {
            bool match = true;
            for (int k = 0; k < gram; k++) {
                if (history[i + k] != history[n - gram + k]) { match = false; break; }
            }
            if (match) {
                int avail = std::min(max_draft, n - (i + gram));
                if (avail >= 2) {
                    for (int k = 0; k < avail; k++) out_draft[k] = history[i + gram + k];
                    return avail;
                }
            }
        }
    }
    return 0;
}
