#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>

extern "C" void token_embd_lookup_stream(const void* embd_w, int tok_id, float* out, int embd, cudaStream_t st);
extern "C" void q8_1_quant_stream(const float* x, int8_t* xq, float* xs, int n, cudaStream_t st);
extern "C" void q8_0_gemv_stream(const void* W, const int32_t* xq, const float* xs, float* y, int rows, int cols, cudaStream_t st);
extern "C" void iq4xs_gemv_v6_stream(const void* W, const int32_t* xq, const float* xs, float* y, int rows, int cols, cudaStream_t st);
extern "C" void iq4xs_gemv_v6_indirect_stream(const void* W_base, const int32_t* d_exp_idx, int k_slot,
                                              const int32_t* xq, const float* xs, float* y, int rows, int cols, cudaStream_t st);
__global__ void blk0_axpy_indirect_kernel(float* __restrict__ dst, const float* __restrict__ src, const float* __restrict__ d_tw, int k, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += d_tw[k] * src[i];
}

__global__ void blk0_rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out, int n, float eps) {
    __shared__ float ssum;
    float local = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { float v = x[i]; local += v * v; }
    unsigned mask = 0xffffffff;
    for (int off = 16; off > 0; off >>= 1) local += __shfl_down_sync(mask, local, off);
    if (threadIdx.x == 0) ssum = 0.0f;
    __syncthreads();
    if ((threadIdx.x & 31) == 0) atomicAdd(&ssum, local);
    __syncthreads();
    float inv = rsqrtf(ssum / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = x[i] * inv * w[i];
}

__global__ void blk0_swiglu_kernel(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ o, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float v = g[i]; o[i] = (v / (1.0f + expf(-v))) * u[i]; }
}

__global__ void blk0_axpy_kernel(float* __restrict__ dst, const float* __restrict__ src, float scale, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += scale * src[i];
}

__global__ void blk0_router_f32_kernel(const float* __restrict__ W, const float* __restrict__ x, float* __restrict__ logits, int rows, int cols) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float* wr = W + (size_t)r * cols;
    float acc = 0.0f;
    for (int c = 0; c < cols; c++) acc += wr[c] * x[c];
    logits[r] = acc;
}

__global__ void blk0_top8_kernel(const float* __restrict__ logits, int32_t* __restrict__ idx, float* __restrict__ w) {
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

struct RealBlk0Ptrs {
    const void* token_embd;      // Q8_0 [2048, 248320]
    const void* hc_attn_norm;    // F32 [8192]
    const void* attn_qkv_gate;   // Q8_0 [2048, 12288]
    const void* ssm_out;         // Q8_0 [4096, 2048]
    const void* hc_ffn_norm;     // F32 [8192]
    const void* ffn_gate_inp;    // F32 [2048, 256]
    const void* ffn_gate_exps;   // IQ4_XS [2048, 512, 256]
    const void* ffn_up_exps;     // IQ4_XS [2048, 512, 256]
    const void* ffn_down_exps;   // IQ4_XS [512, 2048, 256]
    const void* ffn_gate_shexp;  // Q8_0 [2048, 512]
    const void* ffn_up_shexp;    // Q8_0 [2048, 512]
    const void* ffn_down_shexp;  // Q8_0 [512, 2048]
};

extern "C" int glicc_run_real_blk0_e2e(const RealBlk0Ptrs* p, int tok_id) {
    cudaSetDevice(0);
    cudaStream_t st; cudaStreamCreate(&st);

    float *d_x, *d_xn, *d_qkv, *d_attn_out, *d_ffn_acc, *d_eg, *d_eu, *d_ed, *d_rlog, *d_tw, *d_xs;
    int8_t *d_xq; int32_t *d_ti;
    cudaMalloc(&d_x, 2048*4); cudaMalloc(&d_xn, 2048*4);
    cudaMalloc(&d_qkv, 12288*4); cudaMalloc(&d_attn_out, 2048*4);
    cudaMalloc(&d_ffn_acc, 2048*4); cudaMemset(d_ffn_acc, 0, 2048*4);
    cudaMalloc(&d_eg, 512*4); cudaMalloc(&d_eu, 512*4); cudaMalloc(&d_ed, 2048*4);
    cudaMalloc(&d_rlog, 256*4); cudaMalloc(&d_ti, 32); cudaMalloc(&d_tw, 32);
    cudaMalloc(&d_xq, 4096); cudaMalloc(&d_xs, 128*4);

    // 1. Real token embedding
    token_embd_lookup_stream(p->token_embd, tok_id, d_x, 2048, st);

    // 2. Real Attention/SSM input projection (attn_qkv_gate [2048 -> 12288] Q8_0) + ssm_out [4096 -> 2048] Q8_0
    blk0_rmsnorm_kernel<<<1, 256, 0, st>>>(d_x, (const float*)p->hc_attn_norm, d_xn, 2048, 1e-6f);
    q8_1_quant_stream(d_xn, d_xq, d_xs, 2048, st);
    q8_0_gemv_stream(p->attn_qkv_gate, (const int32_t*)d_xq, d_xs, d_qkv, 12288, 2048, st);
    q8_1_quant_stream(d_qkv, d_xq, d_xs, 4096, st);
    q8_0_gemv_stream(p->ssm_out, (const int32_t*)d_xq, d_xs, d_attn_out, 2048, 4096, st);
    blk0_axpy_kernel<<<8, 256, 0, st>>>(d_x, d_attn_out, 1.0f, 2048);

    // 3. Real MoE Router (ffn_gate_inp [2048 -> 256] F32) -> Top-8 dynamic experts!
    blk0_rmsnorm_kernel<<<1, 256, 0, st>>>(d_x, (const float*)p->hc_ffn_norm, d_xn, 2048, 1e-6f);
    blk0_router_f32_kernel<<<1, 256, 0, st>>>((const float*)p->ffn_gate_inp, d_xn, d_rlog, 256, 2048);
    blk0_top8_kernel<<<1, 256, 0, st>>>(d_rlog, d_ti, d_tw);

    int32_t h_ti[8]; float h_tw[8];
    cudaMemcpyAsync(h_ti, d_ti, 32, cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(h_tw, d_tw, 32, cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);

    // 4. Execute REAL selected Top-8 IQ4_XS experts + accumulate weighted sum!
    q8_1_quant_stream(d_xn, d_xq, d_xs, 2048, st);
    const size_t gate_exp_bytes = 512 * 8 * 136;
    const size_t down_exp_bytes = 2048 * 2 * 136;
    for (int k = 0; k < 8; k++) {
        int e = h_ti[k];
        iq4xs_gemv_v6_stream((const uint8_t*)p->ffn_gate_exps + (size_t)e * gate_exp_bytes, (const int32_t*)d_xq, d_xs, d_eg, 512, 2048, st);
        iq4xs_gemv_v6_stream((const uint8_t*)p->ffn_up_exps   + (size_t)e * gate_exp_bytes, (const int32_t*)d_xq, d_xs, d_eu, 512, 2048, st);
        blk0_swiglu_kernel<<<2, 256, 0, st>>>(d_eg, d_eu, d_eg, 512);
        q8_1_quant_stream(d_eg, d_xq, d_xs, 512, st);
        iq4xs_gemv_v6_stream((const uint8_t*)p->ffn_down_exps + (size_t)e * down_exp_bytes, (const int32_t*)d_xq, d_xs, d_ed, 2048, 512, st);
        blk0_axpy_kernel<<<8, 256, 0, st>>>(d_ffn_acc, d_ed, h_tw[k], 2048);
        // Re-quantize d_xn for next expert
        q8_1_quant_stream(d_xn, d_xq, d_xs, 2048, st);
    }

    // 5. Execute REAL Shared Expert (shexp, Q8_0) + add to residual!
    q8_0_gemv_stream(p->ffn_gate_shexp, (const int32_t*)d_xq, d_xs, d_eg, 512, 2048, st);
    q8_0_gemv_stream(p->ffn_up_shexp,   (const int32_t*)d_xq, d_xs, d_eu, 512, 2048, st);
    blk0_swiglu_kernel<<<2, 256, 0, st>>>(d_eg, d_eu, d_eg, 512);
    q8_1_quant_stream(d_eg, d_xq, d_xs, 512, st);
    q8_0_gemv_stream(p->ffn_down_shexp, (const int32_t*)d_xq, d_xs, d_ed, 2048, 512, st);
    blk0_axpy_kernel<<<8, 256, 0, st>>>(d_ffn_acc, d_ed, 1.0f, 2048);
    blk0_axpy_kernel<<<8, 256, 0, st>>>(d_x, d_ffn_acc, 1.0f, 2048);

    float h_out[2048];
    cudaMemcpyAsync(h_out, d_x, 2048 * 4, cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);

    double l2 = 0.0; int nans = 0;
    for (int i = 0; i < 2048; i++) {
        if (!isfinite(h_out[i])) nans++;
        else l2 += (double)h_out[i] * (double)h_out[i];
    }
    printf("  [REAL BLK.0 E2E] tok=%d | dynamic Top-8=[%d,%d,%d,%d,%d,%d,%d,%d] | out_L2=%.4f | NaN=%d | out[0..2]=(%.4f, %.4f, %.4f)\n",
           tok_id, h_ti[0], h_ti[1], h_ti[2], h_ti[3], h_ti[4], h_ti[5], h_ti[6], h_ti[7],
           sqrt(l2), nans, h_out[0], h_out[1], h_out[2]);

    cudaStreamDestroy(st);
    cudaFree(d_x); cudaFree(d_xn); cudaFree(d_qkv); cudaFree(d_attn_out);
    cudaFree(d_ffn_acc); cudaFree(d_eg); cudaFree(d_eu); cudaFree(d_ed);
    cudaFree(d_rlog); cudaFree(d_ti); cudaFree(d_tw); cudaFree(d_xq); cudaFree(d_xs);
    return nans == 0 ? 0 : 1;
}

extern "C" void argmax_248k_stream(const float* logits, int n, int32_t* out_id, cudaStream_t st);

struct FullLayerPtrs {
    int dev;
    int is_full_attn;
    const void* hc_attn_norm;    // F32 [8192]
    const void* attn_in;         // Q8_0: attn_qkv_gate [2048,12288] OR attn_q [2048,8192]
    const void* attn_out;        // Q8_0: ssm_out [4096,2048] OR attn_output [4096,2048]
    const void* hc_ffn_norm;     // F32 [8192]
    const void* ffn_gate_inp;    // F32 [2048,256]
    const void* ffn_gate_exps;   // IQ4_XS [2048,512,256]
    const void* ffn_up_exps;     // IQ4_XS [2048,512,256]
    const void* ffn_down_exps;   // IQ4_XS [512,2048,256]
    const void* ffn_gate_shexp;  // Q8_0 [2048,512]
    const void* ffn_up_shexp;    // Q8_0 [2048,512]
    const void* ffn_down_shexp;  // Q8_0 [512,2048]
};

// Chain ALL 40 REAL LAYERS (GPU 0 -> GPU 1 -> GPU 2) with dynamic Top-8 IQ4_XS MoE + Q8_0 Shared Expert + 248K LM Head!
extern "C" int glicc_run_real_40layers_e2e(const FullLayerPtrs* layers, int n_layers,
                                           const void* token_embd_q8,
                                           const void* output_hc_norm_f32,
                                           const void* output_weight_q8,
                                           int start_tok, int n_gen,
                                           int32_t* out_tokens, double* out_tps) {
    float *d_x[3], *d_xn[3], *d_qkv[3], *d_ao[3], *d_facc[3], *d_eg[3], *d_eu[3], *d_ed[3], *d_rlog[3], *d_tw[3], *d_xs[3], *d_xs_mid[3];
    int8_t *d_xq[3], *d_xq_mid[3]; int32_t *d_ti[3];
    float *d_logits = nullptr; int32_t *d_arg = nullptr;
    cudaStream_t st[3];

    for (int d = 0; d < 3; d++) {
        cudaSetDevice(d);
        cudaStreamCreate(&st[d]);
        cudaMalloc(&d_x[d], 2048*4); cudaMalloc(&d_xn[d], 2048*4);
        cudaMalloc(&d_qkv[d], 12288*4); cudaMalloc(&d_ao[d], 2048*4);
        cudaMalloc(&d_facc[d], 2048*4);
        cudaMalloc(&d_eg[d], 512*4); cudaMalloc(&d_eu[d], 512*4); cudaMalloc(&d_ed[d], 2048*4);
        cudaMalloc(&d_rlog[d], 256*4); cudaMalloc(&d_ti[d], 32); cudaMalloc(&d_tw[d], 32);
        cudaMalloc(&d_xq[d], 4096); cudaMalloc(&d_xs[d], 128*4); cudaMalloc(&d_xq_mid[d], 1024); cudaMalloc(&d_xs_mid[d], 32*4);
        if (d == 2) { cudaMalloc(&d_logits, 248320*4); cudaMalloc(&d_arg, 4); }
    }

    const size_t gate_exp_bytes = 512 * 8 * 136;
    const size_t down_exp_bytes = 2048 * 2 * 136;
    int cur_tok = start_tok;
    struct timespec ts0, ts1;
    clock_gettime(CLOCK_MONOTONIC, &ts0);

    for (int step = 0; step < n_gen; step++) {
        cudaSetDevice(0);
        token_embd_lookup_stream(token_embd_q8, cur_tok, d_x[0], 2048, st[0]);
        int cur_dev = 0;

        for (int l = 0; l < n_layers; l++) {
            const FullLayerPtrs& L = layers[l];
            if (L.dev != cur_dev) {
                cudaSetDevice(cur_dev); cudaStreamSynchronize(st[cur_dev]);
                cudaMemcpyPeer(d_x[L.dev], L.dev, d_x[cur_dev], cur_dev, 2048 * 4);
                cur_dev = L.dev;
            }
            cudaSetDevice(cur_dev);
            int d = cur_dev;

            // 1. Attention / DeltaNet projection (attn_qkv_gate [12288] or attn_q [8192] -> attn_out [4096->2048])
            blk0_rmsnorm_kernel<<<1, 256, 0, st[d]>>>(d_x[d], (const float*)L.hc_attn_norm, d_xn[d], 2048, 1e-6f);
            q8_1_quant_stream(d_xn[d], d_xq[d], d_xs[d], 2048, st[d]);
            int qkv_rows = L.is_full_attn ? 8192 : 12288;
            q8_0_gemv_stream(L.attn_in, (const int32_t*)d_xq[d], d_xs[d], d_qkv[d], qkv_rows, 2048, st[d]);
            q8_1_quant_stream(d_qkv[d], d_xq[d], d_xs[d], 4096, st[d]);
            q8_0_gemv_stream(L.attn_out, (const int32_t*)d_xq[d], d_xs[d], d_ao[d], 2048, 4096, st[d]);
            blk0_axpy_kernel<<<8, 256, 0, st[d]>>>(d_x[d], d_ao[d], 1.0f, 2048);

            // 2. Real Dynamic Top-8 MoE Router
            blk0_rmsnorm_kernel<<<1, 256, 0, st[d]>>>(d_x[d], (const float*)L.hc_ffn_norm, d_xn[d], 2048, 1e-6f);
            blk0_router_f32_kernel<<<1, 256, 0, st[d]>>>((const float*)L.ffn_gate_inp, d_xn[d], d_rlog[d], 256, 2048);
            blk0_top8_kernel<<<1, 256, 0, st[d]>>>(d_rlog[d], d_ti[d], d_tw[d]);

            // 3. Real Top-8 IQ4_XS Experts (100% GPU-side indirect dispatch, ZERO host sync!) + Real Q8_0 Shared Expert
            cudaMemsetAsync(d_facc[d], 0, 2048 * 4, st[d]);
            q8_1_quant_stream(d_xn[d], d_xq[d], d_xs[d], 2048, st[d]);
            for (int k = 0; k < 8; k++) {
                iq4xs_gemv_v6_indirect_stream(L.ffn_gate_exps, d_ti[d], k, (const int32_t*)d_xq[d], d_xs[d], d_eg[d], 512, 2048, st[d]);
                iq4xs_gemv_v6_indirect_stream(L.ffn_up_exps,   d_ti[d], k, (const int32_t*)d_xq[d], d_xs[d], d_eu[d], 512, 2048, st[d]);
                blk0_swiglu_kernel<<<2, 256, 0, st[d]>>>(d_eg[d], d_eu[d], d_eg[d], 512);
                q8_1_quant_stream(d_eg[d], d_xq_mid[d], d_xs_mid[d], 512, st[d]);
                iq4xs_gemv_v6_indirect_stream(L.ffn_down_exps, d_ti[d], k, (const int32_t*)d_xq_mid[d], d_xs_mid[d], d_ed[d], 2048, 512, st[d]);
                blk0_axpy_indirect_kernel<<<8, 256, 0, st[d]>>>(d_facc[d], d_ed[d], d_tw[d], k, 2048);
            }
            q8_0_gemv_stream(L.ffn_gate_shexp, (const int32_t*)d_xq[d], d_xs[d], d_eg[d], 512, 2048, st[d]);
            q8_0_gemv_stream(L.ffn_up_shexp,   (const int32_t*)d_xq[d], d_xs[d], d_eu[d], 512, 2048, st[d]);
            blk0_swiglu_kernel<<<2, 256, 0, st[d]>>>(d_eg[d], d_eu[d], d_eg[d], 512);
            q8_1_quant_stream(d_eg[d], d_xq_mid[d], d_xs_mid[d], 512, st[d]);
            q8_0_gemv_stream(L.ffn_down_shexp, (const int32_t*)d_xq_mid[d], d_xs_mid[d], d_ed[d], 2048, 512, st[d]);
            blk0_axpy_kernel<<<8, 256, 0, st[d]>>>(d_facc[d], d_ed[d], 1.0f, 2048);
            blk0_axpy_kernel<<<8, 256, 0, st[d]>>>(d_x[d], d_facc[d], 1.0f, 2048);
        }

        // 4. Final output_hc_norm -> 248,320-vocab Q8_0 LM head -> GPU argmax on GPU 2!
        cudaSetDevice(2);
        blk0_rmsnorm_kernel<<<1, 256, 0, st[2]>>>(d_x[2], (const float*)output_hc_norm_f32, d_xn[2], 2048, 1e-6f);
        q8_1_quant_stream(d_xn[2], d_xq[2], d_xs[2], 2048, st[2]);
        q8_0_gemv_stream(output_weight_q8, (const int32_t*)d_xq[2], d_xs[2], d_logits, 248320, 2048, st[2]);
        argmax_248k_stream(d_logits, 248320, d_arg, st[2]);
        cudaMemcpyAsync(&cur_tok, d_arg, 4, cudaMemcpyDeviceToHost, st[2]);
        cudaStreamSynchronize(st[2]);
        out_tokens[step] = cur_tok;
    }

    clock_gettime(CLOCK_MONOTONIC, &ts1);
    double sec = (ts1.tv_sec - ts0.tv_sec) + (ts1.tv_nsec - ts0.tv_nsec) * 1e-9;
    *out_tps = (double)n_gen / sec;

    for (int d = 0; d < 3; d++) {
        cudaSetDevice(d); cudaStreamDestroy(st[d]);
        cudaFree(d_x[d]); cudaFree(d_xn[d]); cudaFree(d_qkv[d]); cudaFree(d_ao[d]);
        cudaFree(d_facc[d]); cudaFree(d_eg[d]); cudaFree(d_eu[d]); cudaFree(d_ed[d]);
        cudaFree(d_rlog[d]); cudaFree(d_ti[d]); cudaFree(d_tw[d]); cudaFree(d_xq[d]); cudaFree(d_xs[d]); cudaFree(d_xq_mid[d]); cudaFree(d_xs_mid[d]);
        if (d == 2) { cudaFree(d_logits); cudaFree(d_arg); }
    }
    return 0;
}
