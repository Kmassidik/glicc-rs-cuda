# `glicc-rs-cuda` Technical Architecture

## 0. v2 Production Engine: `Muse-Glimmer-1.5-30B` (`TP=3` + `DFlash-2` + Rust `MiniJinja`)
On three independent 8 GB `sm_86` RTX 3060 Ti GPUs (PCIe 3.0, no NVLink/P2P), `Muse-Glimmer-1.5-30B-Uncensored-IQ4_XS` (52 dense layers: 39 `SWA=2048` RoPE layers + 13 `Global=32768` NoPE layers) + 5-layer `Q8_0` `DFlash-2` block-diffusion drafter runs via 3-way Tensor Parallelism (`TP=3`):
- **Exact 256-weight `IQ4_XS` super-block sharding**: `12 / 10 / 10` Q/Gate/O heads (`6 / 5 / 5` super-blocks), `6656 / 6656 / 6656` SwiGLU FFN shards (`26` super-blocks each), and `67350 / 67350 / 67348` vocab-sharded `Q6_K` LM Head rows (`__byte_perm` register LUT + `mma.sync.aligned.m16n8k32`).
- **`BF16` Async `NCCL` `AllReduce` & On-Device `DFlash-2` Capture**: Uses `NCCL_BFLOAT16` across all `B >= 2` decode/verify and `B=512` cuBLAS Tensor Core prefill steps, keeps the 5 target-layer hidden states (`[2, 14, 26, 38, 50]`) in GPU 0 VRAM (`ncclBroadcast`), and runs direct SMEM `Q6_K` `__dp4a` LM heads (`5.9×` less GDDR6 traffic).
- **GQA-Fused Multi-Token Split-K FlashDecoding**: Groups all local Q heads sharing `kv_h` (`12` warps) and `4` batch tokens per thread block across `32` Global / `8` SWA splits (`6×` fewer GDDR6 KV reads, `94.64 tok/s` 5-language coding SSE, `106.87–155.8 tok/s` `/v1/completions`).
- **8-Slot Pinned Host-RAM KV Snapshot Pool (`42.7 ms` 10K restore)**: `2` immortal system-prompt `<|eot|>` slots + `6` LRU conversation-turn slots in contiguous `cudaHostAllocPortable` slabs stream concurrently across all 3 PCIe DMA engines (`0.83–1.33s` warm 10K OpenCode turns).
- **Rust `MiniJinja` + True 439,802-Merge Llama-4 BPE + `[MUSE-SELF-GUARD]`**: Executes the GGUF's 17 KB Jinja `tokenizer.chat_template` natively in Rust and guards `to=self` → `to=user`/`to=<tool>` recipient transitions on-GPU.

---

## 1. v1 3-GPU Pipeline Memory Layout (`Qwen4-35B-A3B` `PP=3`)
`Qwen4-35B-A3B` (40 layers: 30 Gated DeltaNet + 10 GQA, 256 experts with top-8 routing, `blk.40` native MTP head, plus 20B Per-Layer Embeddings in host RAM) is partitioned across three 8 GB `sm_86` GPUs using Pipeline Parallelism (`PP=3`):
- **GPU 0**: Token embeddings, Layer-1 Engram/PLE projection, Layers `0..13`.
- **GPU 1**: Layers `14..26`.
- **GPU 2**: Layers `27..39`, `blk.40` MTP speculative head, `lm_head` (`248,320 × 2048`), and argmax/sampling.

Only the `2048`-dim hidden state (`8 KB/token`) crosses PCIe between stages. Recurrent DeltaNet states (`d_ssm_S[l]`, `32 × 128 × 128` FP32 = 2 MiB/layer) and speculative rollback snapshots (`d_ssm_S_snap`) remain resident in GPU VRAM.

## 2. Dynamic Paged `Q4_0`/`Q8_0` KV Cache & Pinned Host RAM Spill
- **Page size**: `KV_PAGE_SIZE = 256` tokens (`136 KB/page` for `Q8_0`; half that for `Q4_0`).
- **Lazy 1-page growth**: Pages are allocated on demand as `pos` advances, avoiding speculative upfront OOMs when `max_tokens` is large.
- **Zero-copy spillover (`glicc_kv_alloc_page`)**:
  1. Queries `cudaMemGetInfo()` on the target GPU and enforces a `64 MiB` VRAM headroom guard (protecting CUDA Graphs and scratch buffers).
  2. Allocates in GPU VRAM via `cudaMalloc` while headroom permits (`0..24K` tokens on `AD-IQ4_XS`; `0..39K+` tokens on `Ora-3.5bpw` + `Q4_0` KV).
  3. On overflow, clears any sticky CUDA error with `cudaGetLastError()` and allocates zero-copy mapped host memory (`cudaHostAllocMapped | cudaHostAllocPortable` + `cudaHostGetDevicePointer`).
  4. Tracks residency in `kv_page_is_host[layer][page]` so cleanup dispatches `cudaFreeHost` vs `cudaFree` cleanly.

## 3. SM86 INT8 Tensor Core Prefill & 13 GGML Quant Formats
- **Native INT8 Tensor Core Prefill**: `Q8_0` dense prefill uses `mma.sync.aligned.m16n8k32` directly on `int8` weights and `Q8_1` activations (`0.810 ms` for `12288 × 2048` at `B=256`, zero FP16 HBM dequant scratch).
- **Grouped MoE Prefill**: `IQ4_XS` grouped MoE runs with `< 1 KB` SMEM to preserve `sm_86` occupancy.
- **Supported GGML Quant Formats (13)**: `Q8_0`, `Q6_K`, `Q5_K`, `Q4_K`, `Q4_1`, `Q4_0`, `IQ4_XS`, `IQ4_NL`, `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`/`IQ2_XXS`, `IQ1_M` (plus `BF16`/`FP16` norms and routers).

## 4. `blk.40` Native MTP Speculative Decoding
`Qwen4-35B-A3B` ships a native Multi-Token Prediction head (`blk.40`). `glicc-rs-cuda` drafts candidate tokens on GPU 2, verifies `B=2` tokens in one pass, and rolls back rejected DeltaNet/KV states in VRAM via `d_ssm_S_snap`, sustaining `84–95%` acceptance on code generation.

## 5. 2-Route Rust Gateway (`glicc-gateway-rs`)
- **`/v1/*` (OpenAI SDK Fast Lane)**: Priority semaphore (jumps ahead of queued agentic requests), `300s` timeout, default `max_tokens=4096` if omitted, `X-Gateway-Lane: fast`.
- **`/agentic/v1/*` (Agentic Long Context)**: `1800s` timeout, preserves caller `max_tokens`, full `262K` context + incremental `delta.tool_calls` SSE passthrough (`flush_interval -1`), `X-Gateway-Lane: agentic`.

## 6. Formal Verification (`test.bend`)
Ten machine-checked laws in Bend 2.0.37 prove context clamping bounds, decode-budget non-starvation, `B=16`/`B=64` chunk-split completeness, LRU prefix cache capacity, cross-user tag isolation, exact MTP rollback, and abort-state cleanup.
