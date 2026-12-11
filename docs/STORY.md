# The Story Behind `glicc-rs-cuda`

## 1. Starting From First Principles (`v1` → `v7`)
The project began with a simple hardware constraint: **three 8 GB NVIDIA RTX 3060 Ti (`sm_86`, Ampere) GPUs** connected over PCIe (no NVLink, ~5 GB/s host-bounced peer copy) and a non-AVX2 host CPU.

To understand where GDDR6 bandwidth was actually going on 4-bit `IQ4_XS` weights (`136 bytes / 256 weights`), we wrote a zero-dependency Rust + CUDA kernel lab (`kernels/qwen4_sm86.cu`):
- **v1 (`29.1 GB/s`)**: Naive 1-warp/row left 75% of warp lanes idle on 8-block rows.
- **v2 (`32.4 GB/s`)**: Full warp occupancy, still stalled ~16× by `__constant__` LUT broadcast serialization.
- **v3 (`181.5 GB/s`)**: Shared-memory LUT + `int8` `__dp4a` (4 MACs/cycle).
- **v4 (`245.6 GB/s`)**: Register LUT + 8-byte-aligned `uint2` (`LDG.E.64`) matching 136-byte block alignment (`136 % 16 == 8`).
- **v5–v6 (`331.9 GB/s`, 80.4% real GDDR6 peak)**: 1-cycle `__shfl_sync` warp-register LUT + 4 rows/warp ILP.
- **v7 (`380.9 GB/s`, 92.2% real GDDR6 peak)**: 16-byte-aligned planar 4-bit `uint4` (`LDG.E.128`) with pure `INT32` bitmasking.

## 2. Studying `Niko1221/Strata`
Once the single-token GEMV was fast, end-to-end serving revealed four system-level bottlenecks:
1. Static upfront `MAX_CTX` KV allocation burned ~760 MiB–1.5 GiB at boot and OOM'd GPU 2 on long turns.
2. `fp16` HBM dequantization + cuBLAS wasted 2–4× memory bandwidth during prefill.
3. Unfused MoE reduction / shared-expert gating added dozens of tiny kernel launches per token.
4. Single-queue serving let 15-minute coding-agent turns block interactive API calls.

A line-by-line study of [`Niko1221/Strata`](https://github.com/Niko1221/Strata) gave us the blueprint for dynamic paged KV, host-RAM KV streaming, and native Ampere INT8 Tensor Core prefill (`mma.sync.aligned.m16n8k32`).

## 3. Dynamic Paged `Q4_0`/`Q8_0` KV + Zero-Copy Pinned Host RAM Spill
Replacing static `cudaMalloc` with lazy 1-page-at-a-time (`KV_PAGE_SIZE = 256`) allocation cut startup KV memory to `~11 MiB` and eliminated sticky `cudaErrorMemoryAllocation` errors (`!!!!!!!!` degeneration).

Adding a `64 MiB` VRAM headroom guard (`cudaMemGetInfo`) with automatic fallback to zero-copy pinned host RAM (`cudaHostAllocMapped | cudaHostAllocPortable` + `cudaHostGetDevicePointer`) made **`25K..262K` context 100% OOM-proof** while keeping `0..24K` tokens in fast GDDR6 VRAM.

## 4. `Ora-3.5bpw` + `Q4_0` Paged KV
Combining [`oracomputing/Qwen4-35B-A3B-Ora-GGUF`](https://huggingface.co/oracomputing/Qwen4-35B-A3B-Ora-GGUF) (`Ora-3.5bpw`) with `Q4_0` dynamic paged KV freed **8.13 GiB of VRAM at boot** across the 3 cards — allowing a **39.2K-token** context to run with **zero host-RAM KV spill at `25.57 tok/s`** (`27–37 tok/s` normal).

## 5. Production Agentic Hardening & Incremental `delta.tool_calls`
Real multi-turn stress tests with `omp` (`Live Earth` 3D globe, `14,848`-token HTML generation + `26K+` Turn 2 edits) drove the final layer of reliability:
- Incremental `delta.tool_calls` SSE streaming so coding harnesses never hit idle timeouts on long `write` calls.
- Malformed XML tag sanitization (`<fuction=bash>` → `bash`) validated against declared `tools`.
- `[ToolLoopGuard]` catching both exact 2× repeats and period-2 ≥3× near-duplicate tool loops.
- Clean `HTTP 400 context_length_exceeded` responses triggering harness auto-compaction.
- Formal verification of core invariants in Bend 2 (`test.bend`) and the `S01`–`S22` automated test suite.
