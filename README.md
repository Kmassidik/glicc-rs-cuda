# `glicc-rs-cuda`

**Zero-dependency Rust + CUDA (`sm_86`) inference engine for `Qwen4-35B-A3B` with `262K` context, native `blk.40` MTP speculative decoding, and agentic tool calling on 3× 8 GB RTX 3060 Ti GPUs.**

- **262,144-token context** on 24 GB total VRAM via Dynamic Paged `Q4_0`/`Q8_0` KV Cache + zero-copy pinned host RAM spill (`cudaHostAllocMapped`)
- **Native Ampere (`sm_86`) INT8 Tensor Core prefill** (`mma.sync.aligned.m16n8k32`) directly from quantized weights
- **Native `blk.40` Multi-Token Prediction (MTP)** speculative decoding with `84–95%` acceptance on code generation
- **Incremental `delta.tool_calls` SSE streaming** with XML tool-name sanitization and `[ToolLoopGuard]`
- **2-Route Rust Gateway (`glicc-gateway-rs`)** separating interactive OpenAI SDK traffic (`/v1`) from 1800s long-context agentic sessions (`/agentic/v1`)
- **Formally verified invariants** in Bend 2.0.37 ([`test.bend`](./test.bend)) + 22-suite automated test harness ([`TEST_SUITE.md`](./TEST_SUITE.md))

---

## How the Idea Came About

Serving a frontier 35B Mixture-of-Experts model (`Qwen4-35B-A3B`, 8 of 256 experts active, 30 Gated DeltaNet + 10 GQA layers, 20B offloaded Per-Layer Embeddings) with `262K` context and real multi-turn agentic tool calling on **three second-hand 8 GB RTX 3060 Ti GPUs** (no NVLink, ~5 GB/s host-bounced PCIe) pushed existing engines into painful trade-offs: static KV pre-allocation starved prefill, `fp16` HBM dequantization bottlenecked prompt processing, and single-queue gateways stalled interactive API users behind 15-minute coding-agent turns.

`glicc-rs-cuda` started as a 29.1 GB/s `IQ4_XS` GEMV micro-experiment and grew into a full end-to-end Rust + CUDA engine designed specifically around consumer 8 GB Ampere silicon.

---

## Measured Benchmarks (3× RTX 3060 Ti 8 GB, `sm_86`)

| Model / Quant | KV Cache | Startup Free VRAM | Decode Speed | Long Context / Peak |
| :--- | :--- | :--- | :--- | :--- |
| **`Ora-3.5bpw`** (`Qwen4-35B-A3B`) | `Q4_0` Dynamic Paged | **8.07 GiB** aggregate (`3.21 / 1.93 / 2.93 GiB`) | **81.46 tok/s** SSE (`1.50–1.66s` cold 1K TTFT) | **0 KV spill at 30K–39K ctx @ `45.51 tok/s`**; **`2.60s`** `2560×1440` Vision OCR |
| **`AD-IQ4_XS`** (`Qwen4-35B-A3B`) | `Q8_0` Dynamic Paged + Pinned RAM Spill | `401–735 MiB` / GPU | **45–54 tok/s** short; **40.13 tok/s** sustained over `16,385` tok (`1.60s` TTFT) | **30.3K ctx** pinned-RAM spill (`0` `[KV-OOM]`); **59.03 tok/s** 10-user gateway peak (`S13`) |

### Before vs. After (`Ora-3.5bpw` + `Q4_0` KV)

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

### 2. Run the Engine
```bash
./target/release/glicc-rs-cuda serve \
  --model /path/to/Qwen4-35B-A3B.gguf \
  --host 127.0.0.1 \
  --port 8084
```

### 3. Query via OpenAI SDK (`/v1`) or Agentic Harness (`/agentic/v1`)
See [`docs/API_AND_AGENTS.md`](./docs/API_AND_AGENTS.md) for `curl`, Python `openai`, Node.js, `omp`, and `opencode` configurations.

```bash
curl -s http://127.0.0.1:8084/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $GLICC_API_KEY" \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "Write a Rust quicksort."}],
    "stream": true
  }'
```

### 4. Run Tests & Formal Proofs
```bash
# Formal verification (Bend 2.0.37)
bend test.bend --check-only
bend test.bend --verdict

# Fast integration suite (S01-S19)
python3 -u tests/run_suite.py --fast

# Production Release Gate (S22: Live Earth 8K + 12K Turn 1 + 26K/30K KV-Spill Turn 2)
python3 -u tests/run_suite.py --suite S22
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
