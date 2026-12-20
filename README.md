# `glicc-rs-cuda`

**Zero-dependency Rust + CUDA (`sm_86`) inference engine for `Muse-Glimmer-1.5-30B` (`TP=3` + `DFlash-2` block-diffusion) and `Qwen4-35B-A3B` (`PP=3` + `blk.40` MTP) on 3× 8 GB RTX 3060 Ti GPUs without NVLink.**

- **True 3-GPU Tensor Parallelism (`TP=3` + async `NCCL`)** for 30B dense `Muse-Glimmer-1.5-30B-Uncensored-IQ4_XS` (`1,344 GB/s` aggregate GDDR6 bandwidth, zero-conflict `__byte_perm` register LUT, fused `SwiGLU` `mma.sync.aligned.m16n8k32`)
- **Native 5-Layer `Q8_0` `DFlash-2` Block-Diffusion Speculative Drafter** (`B_draft = 16`, on-device GPU0 hidden capture + `BF16` `ncclBroadcast`, direct SMEM `Q6_K` `__dp4a` LM head, 1-pass Top-16 selector lattice + `16K` N-Gram fast-path, **`94.6–155.8 tok/s`** on code generation)
- **8-Slot Pinned Host-RAM KV Prefix Snapshot Pool (`42.7 ms` 10K concurrent DMA restore)** + **GQA-Fused Multi-Token Split-K FlashDecoding (6× fewer KV reads)** + **`B=512` cuBLAS Tensor Core Turbo Prefill** — cuts 10K–20K `opencode`/`omp` warm turns to **`1.33–2.03s`**
- **Native Rust `minijinja` GGUF `tokenizer.chat_template` Engine + True 439,802-merge Llama-4 BPE Tokenizer** + `<atem:function_calls>` / `<tool_call>` parser + CUDA `[MUSE-SELF-GUARD]` + live `delta.reasoning_content` & `delta.tool_calls` SSE streaming
- **`262K` Dynamic Paged `Q4_0`/`Q8_0` KV + Zero-Copy Pinned Host RAM Spill** for `Qwen4-35B-A3B` (`PP=3` + `blk.40` MTP)
- **Verified at scale**: **`199/200 (99.5%) PASS`** across **`1,653,525` tokens** ([`tests/test_muse_prod_200.py`](./tests/test_muse_prod_200.py)), machine-checked invariants in Bend 2.0.37 ([`test.bend`](./test.bend)), and 22-suite harness ([`TEST_SUITE.md`](./TEST_SUITE.md))

---

## Measured Benchmarks (3× RTX 3060 Ti 8 GB, `sm_86`, PCIe 3.0, No NVLink)

### v2: `Muse-Glimmer-1.5-30B` (`IQ4_XS` Dense 30B, `TP=3` + `DFlash-2 Q8_0`, `ctx=32768`)

| Workload / Gate | Measured Result | Details |
| :--- | :--- | :--- |
| **`/v1/completions` Code & Math** | **`103.6–155.8 tok/s`** | `DFlash-2` (`B=16`) + `16K` N-Gram (`106.87 tok/s` on 192-tok Rust ring buffer), VRAM `7.51 / 7.24 / 7.24 GiB` |
| **Live 5-Language Coding SSE (`T183`)** | **`94.64 tok/s`** | GQA-fused Multi-Token Split-K FlashDecoding (`656 ms` TTFT, `3.97s` for `320` tokens) |
| **10K Pinned Host-RAM KV Snapshot Restore** | **`42.7–43.3 ms`** | True concurrent 3-GPU pinned DMA (`cudaHostAllocPortable`, **6.7× faster** than `286–311 ms` pageable) |
| **10K–20K Warm `opencode` / `omp` Turn** | **`0.83–1.33 s`** | Down from `57.9–89.9s` (**68–108× faster**), immune to background summary jobs |
| **10K–20.5K Live Agentic Tool Call** | **`1.62–2.14 s`** | `1.12s` post-tool reply (`minijinja` GGUF `<atem:function_calls>` → OpenAI `tool_calls` + `reasoning_content`) |
| **200-Test / `1.65M`-Token Endurance Suite** | **`199 / 200 PASS (99.5%)`** | `1,653,525` total tokens (`60/60` 20K endurance turns + `5/5` 20K needles, `0` VRAM drift) |

### v1: `Qwen4-35B-A3B` (35B MoE, `PP=3` + `blk.40` MTP, `ctx=262144`)

| Model / Quant | KV Cache | Startup Free VRAM | Decode Speed | Long Context / Peak |
| :--- | :--- | :--- | :--- | :--- |
| **`Ora-3.5bpw`** (`Qwen4-35B-A3B`) | `Q4_0` Dynamic Paged | **8.07 GiB** aggregate (`3.21 / 1.93 / 2.93 GiB`) | **81.46 tok/s** SSE (`1.50–1.66s` cold 1K TTFT) | **0 KV spill at 30K–39K ctx @ `45.51 tok/s`**; **`2.60s`** `2560×1440` Vision OCR |
| **`AD-IQ4_XS`** (`Qwen4-35B-A3B`) | `Q8_0` Dynamic Paged + Pinned RAM Spill | `401–735 MiB` / GPU | **45–54 tok/s** short; **40.13 tok/s** sustained over `16,385` tok (`1.60s` TTFT) | **30.3K ctx** pinned-RAM spill (`0` `[KV-OOM]`); **59.03 tok/s** 10-user gateway peak (`S13`) |

#### Before vs. After (`Ora-3.5bpw` + `Q4_0` KV)

| Metric | Baseline | Optimized |
| :--- | :---: | :---: |
| **B=2 Step Latency** | `52.70 ms` | **`21.26 ms`** (`2.48×`) |
| **Effective Throughput (SSE, incl. MTP)** | `35–39 tok/s` | **`81.46 tok/s`** |
| **Cold 1K-Token TTFT** | `2.65–2.89 s` | **`1.50–1.66 s`** |
| **PLE Page-Fault Overhead** | `5.47 ms` | **`0.07 ms`** (`78×`) |

---

## Architecture

```mermaid
flowchart LR
    SDK["OpenAI SDK / curl"] -->|"/v1/* (300s, priority)"| GW["glicc-gateway-rs"]
    AGENT["omp / opencode"] -->|"/agentic/v1/* (1800s, 262K)"| GW
    GW --> SRV["glicc-serve (Rust HTTP/SSE + ToolLoopGuard)"]
    SRV --> G0["GPU 0 (sm_86 8 GB)<br/>Layers 0..13 + PLE"]
    G0 -->|"8 KB/tok PCIe"| G1["GPU 1 (sm_86 8 GB)<br/>Layers 14..26"]
    G1 -->|"8 KB/tok PCIe"| G2["GPU 2 (sm_86 8 GB)<br/>Layers 27..39 + blk.40 MTP + lm_head"]
    G2 -->|"Overflow > VRAM"| RAM["128 GB Host RAM<br/>Zero-Copy Pinned KV Spill + 20B PLE"]
```

Key subsystems (see [`docs/ARCHITECTURE.md`](./docs/ARCHITECTURE.md) for full technical details):
- **3-GPU Pipeline (`PP=3`)**: Transfers only the `2048`-dim hidden state (`8 KB/token`) across PCIe.
- **Dynamic Paged `Q4_0`/`Q8_0` KV + Zero-Copy Pinned Host RAM Spill**: `KV_PAGE_SIZE=256`, lazy 1-page growth, `64 MiB` VRAM headroom guard (`cudaMemGetInfo`), and `cudaHostAllocMapped | cudaHostAllocPortable` spillover for `25K..262K` context.
- **SM86 INT8 Tensor Core Prefill**: Native `mma.sync.aligned.m16n8k32` for `Q8_0` dense prefill (`0.810 ms` for `12288×2048 B=256`, zero FP16 HBM dequant) + `< 1 KB` SMEM `IQ4_XS` grouped MoE.
- **Native `blk.40` MTP Speculative Decoding**: On-device DeltaNet snapshots (`d_ssm_S_snap`) with `84–95%` acceptance on codegen.
- **Incremental `delta.tool_calls` SSE Streaming**: Streams tool headers/arguments as they generate, sanitizes malformed XML tags (`<fuction=bash>` → `bash`), and breaks exact/period-2 tool loops via `[ToolLoopGuard]`.
- **Formal Verification**: Machine-checked context clamping, chunk-split, LRU prefix cache, MTP rollback, and abort-cleanup proofs in [`test.bend`](./test.bend).

---

## Quick Start

### 1. Build
```bash
cargo build --release
```

### 2. Run the Engine (`Muse-Glimmer-1.5-30B TP=3` + `DFlash-2`)
```bash
GLICC_MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-Uncensored-IQ4_XS.gguf \
GLICC_DFLASH_PATH=/path/to/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf \
GLICC_MAX_CTX=32768 \
GLICC_DRAFT_BLOCK=16 \
./target/release/glicc-rs-cuda --serve
```

### 3. Query via OpenAI SDK (`/v1/chat/completions` & `/v1/completions`) or Agentic Harness (`/agentic/v1`)
See [`docs/API_AND_AGENTS.md`](./docs/API_AND_AGENTS.md) for `curl`, Python `openai`, Node.js, `omp`, and `opencode` configurations.

```bash
curl -N http://127.0.0.1:8084/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "muse-glimmer-1.5",
    "messages": [{"role": "user", "content": "Write a Rust quicksort."}],
    "stream": true
  }'
```

### 4. Run Tests & Formal Proofs
```bash
# 200-test, 1.65M-token Muse-Glimmer-1.5 production E2E & endurance suite
GLICC_DIRECT_URL="http://127.0.0.1:8084" \
GLICC_API_KEY="$GLICC_API_KEY" \
python3 -u tests/test_muse_prod_200.py

# Formal verification (Bend 2.0.37)
bend test.bend --check-only
bend test.bend --verdict
```

---

## Documentation

- [`docs/ARCHITECTURE.md`](./docs/ARCHITECTURE.md) — Deep dive into 3-GPU memory layout, `Q4_0`/`Q8_0` KV paging & pinned-RAM spill, SM86 INT8 Tensor Core prefill, 13 GGML quant formats, and the 2-route Rust gateway.
- [`docs/API_AND_AGENTS.md`](./docs/API_AND_AGENTS.md) — OpenAI SDK (`/v1`) and Agentic (`omp` / `opencode` `/agentic/v1`) integration guide.
- [`TEST_SUITE.md`](./TEST_SUITE.md) — Complete `S01`–`S22` automated test suite specification and measured results.

---

## References & Credits

This project builds on ideas, formats, models, and tools from the open-source community:

- **[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)** — GGUF v3 format, GGML quantization block layouts, and reference CUDA quantization math.
- **[Niko1221/Strata](https://github.com/Niko1221/Strata)** — Inspiration for dynamic paged KV tables, host-RAM KV streaming, INT8 Tensor Core `pgemm`, and fused MoE combine kernels.
- **[oracomputing/Qwen4-35B-A3B-Ora-GGUF](https://huggingface.co/oracomputing/Qwen4-35B-A3B-Ora-GGUF)** — Sensitivity-calibrated `Ora-3.5bpw` GGUF quantization for `Qwen4-35B-A3B`.
- **[ISTA-DASLab](https://huggingface.co/ISTA-DASLab)** — GSQ-RCO mixed-precision quantization research.
- **[HigherOrderCO/Bend](https://github.com/HigherOrderCO/Bend)** — Bend 2 formal verification language used in `test.bend`.
- **[can1357/oh-my-pi (`omp`)](https://github.com/can1357/oh-my-pi)** & **`opencode`** — Agentic coding harnesses used to stress-test multi-turn long-context tool calling.
