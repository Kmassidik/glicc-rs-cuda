# glicc-rs-cuda — Master Roadmap (Audited v2, M1 → M6)

**Goal:** Build a purpose-built Rust + `sm_86` CUDA engine for **Qwen4-35B-A3B (`IQ4_XS`)** on `3× RTX 3060 Ti (24.0 GiB VRAM) + 128 GB Dual-Xeon ECC RAM` with strict per-milestone numerical and performance gates.

## Measured Hardware & Model Budget (`glicc`)
- **GPUs:** `3× RTX 3060 Ti 8.0 GiB` (`sm_86`, 38 SMs, `448 GB/s` spec / `413 GB/s` real peak in `R23`)
- **Measured `IQ4_XS` VRAM @ 128K (`q4_0` KV, RAM Vision + RAM Engram):** `21.05 / 24.0 GiB` (`GPU 0: 7,317 MiB`, `GPU 1: 6,817 MiB`, `GPU 2: 7,425 MiB` — `~2.95 GiB` headroom)
- **Exact GGUF Tensor-Type Histogram (`OpenUncensored_Qwen4-35B-A3B-Uncensored-IQ4_XS.gguf`, 912 tensors):**
  - `Q8_0`: `384` | `F32`: `365` | `IQ4_XS`: `120` | `BF16`: `24` | `Q4_0`: `17` | `IQ4_NL`: `1` (`per_layer_token_embd`) | `F16`: `1`

---

## M1 — Foundation & Micro-Kernel Roofline *(DONE — EXIT GATE PASSED)*
- [x] Rust + `nvcc -arch=sm_86 -O3` FFI build pipeline (`build.rs`, `0.75s` release compile)
- [x] Zero-dependency Rust GGUF v3 parser (`src/gguf.rs`, 912 tensors in `68 ms`)
- [x] `sm_86` `IQ4_XS` `v6` (`331.9 GB/s`, `80.4%` real peak) & Planar `v7` (`380.9 GB/s`, `92.2%` real peak)
- [x] **M1 Exit Gate PASSED:** CPU `f32` numerical check (`v6 IQ4_XS err=1.83e-4`, `Q8_0 err=1.91e-6`) + `Q8_0` `sm_86` GEMV hitting **`386.6 GB/s` (`93.6%` real peak)**

## M2 — Zero-Copy Loader, Tokenizer & Real `blk.0..3` Weights *(SUBSYSTEMS DONE)*
- [x] Full Qwen4 metadata parsed (`layers=41`, `embd=2048`, `experts=256`, `top_k=8`, `hc=4`, `indexer_top_k=2048`, `ple.layers=[1]`)
- [x] `Q8_1` activation quantizer + real `blk.0..3` `Q8_0` (`8.91 MB`) & `IQ4_XS` MoE Expert 0 (`557 KB`) verified (`err=5.32e-5..3.37e-4`)
- [x] Engram 16-row pinned H2D async DMA benchmarked on GPU 0: **`3.22–3.30 µs / token`**
- [x] Zero-dependency `248,320`-vocab Rust BPE tokenizer (`src/tokenizer.rs`, `158.8 ms` load, exact roundtrip)
- [ ] Full 4-layer `blk.0..3` chained hidden-state diff vs `llama.cpp`

## M3 — Core Qwen4-35B-A3B `sm_86` CUDA Kernels *(7 CORE KERNELS VERIFIED)*
- [x] **4-stream gated residual mixing** (`hc_4stream_mix_kernel`, `4.42 µs/layer`, `PASS`)
- [x] **MoE Top-8 Router + SwiGLU** (`moe_top8_router_kernel`, `24.64 µs/layer`, `PASS`)
- [x] **Gated DeltaNet v2** (coalesced `float4` `LDG.E.128/STG.E.128`, **`15.51 µs/layer`, `270.4 GB/s` = `65.5%` real peak, `5.65×` over `v1`**, `PASS`)
- [x] **Partial RoPE** (`dim=64, theta=10M`, `4.37 µs/layer`, `PASS`)
- [x] **Sparse-Attention MQA Indexer** (`best_group=42`, `PASS`) + **Sparse GQA Decode** (`16Q/2KV dim=256`, `PASS`)
- [ ] Chunkwise parallel Gated DeltaNet prefill kernel

## M4 — 3-GPU Pipeline & CUDA Graphs *(PIPELINE SUBSYSTEMS VERIFIED)*
- [x] P2P topology probe (`0/0/0`) + **3-GPU 4-stream PCIe handoff** (`2× 32 KB`, `27.1–32.3 µs/token`, bit-exact `PASS`)
- [x] **40-layer CUDA Graph capture & replay** (`55.9 µs` vs `164.9 µs` eager — **`2.95–3.25×` faster launch**, `PASS`)
- [ ] Full 41-layer end-to-end greedy text generation & token-for-token match vs `llama.cpp`

## M5 — Native `blk.40` MTP & `glicc-serve` *(ROLLBACK + HTTP VERIFIED)*
- [x] **Gated DeltaNet 2 MB state snapshot & rollback** (`42.0 µs`, bit-exact `0x3F3F3F3F`, `PASS`)
- [x] Zero-dependency Rust HTTP `/health` loopback (`src/server.rs`, `PASS`)
- [x] Fair engine showdown report (`lab/benchmarks/engine-showdown/REPORT.md`)
- [ ] Wire full 41-layer `/v1/chat/completions` SSE loop + `blk.40` MTP depth 1–2 end-to-end `tok/s` benchmark

## M6 — Production Agent Stack *(SUBSYSTEMS VERIFIED)*
- [x] **`BasinKV`** 256K bounded hot-slab (`32` blocks = `2,048` tokens in VRAM + cold RAM pool, `src/basinkv.rs`, `PASS`)
- [x] **`PrefixCache`** exact-match with DeltaNet state checkpoints (`src/prefix_cache.rs`, `PASS`)
- [x] **`ReasoningGuard`** (`--reasoning-budget 4096` wrap-up guard, `PASS`)
- [ ] Integrate **XGrammar** C++ mask engine + optional on-demand Vision (`mmproj-BF16.gguf`)
