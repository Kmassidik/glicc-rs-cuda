# glicc-rs-cuda

Custom **Rust + NVIDIA Ampere (`sm_86`) CUDA** inference kernel lab for running **Qwen4-35B-A3B (`IQ4_XS`)** on `3× RTX 3060 Ti (24 GB VRAM) + 128 GB Dual-Xeon ECC RAM`.

## What's Built So Far
1. **Zero-dependency Rust GGUF v3 Parser (`src/gguf.rs`):**
   - Parses all 912 tensors of `OpenUncensored_Qwen4-35B-A3B-Uncensored-IQ4_XS.gguf` (`30.01 GiB`) in **~68–72 ms**.
   - Auto-detects the `11.5 GB` Engram table (`per_layer_token_embd.weight`) for NUMA host RAM and confirms the native **`blk.40` MTP** draft head is present.
2. **Hand-written `sm_86` `IQ4_XS` Fused Dequant-GEMV Kernel (`kernels/qwen4_sm86.cu`):**
   - Measured on a `16384 × 4096` (`35.6 MB`, larger than 4 MB L2 cache) matrix across all 3× RTX 3060 Ti (`448 GB/s` theoretical GDDR6 ceiling):

| Version | What Changed | Measured VRAM Bandwidth | % of 448 GB/s | Speedup |
| :--- | :--- | ---: | ---: | ---: |
| `v1` | Naive 1-warp/row (75% idle threads on 8 blocks) | `29.1 GB/s` | `6.5%` | `1.0×` |
| `v2` | 100% warp active, but `__constant__` LUT serialized warp ~16× | `32.4 GB/s` | `7.2%` | `1.1×` |
| `v3` | `__shared__` `int8` LUT + `int8` **`__dp4a`** (4 MACs/cycle) | `181.5 GB/s` | `40.5%` | `6.2×` |
| `v4` | Register-only `4× uint32` LUT (0 bank conflicts) + 8-byte-aligned `uint2` (`LDG.E.64`) + shared `Q8_1` activations + 8 warps/block | `245.6 GB/s` | `54.8%` | `8.4×` |
| `v5` | `__shfl_sync` 1-instruction warp-register LUT + 2 rows/warp (reusing shared `Q8_1`) + `__ldg` `uint2` + `__dp4a` | `329.4 GB/s` | `73.5%` | `11.3×` |
| **`v6`** | **`4` rows/warp + pre-issued `__ldg` `uint2` ILP latency hiding + `__launch_bounds__(128, 4)` + `__shfl_sync` warp LUT + `__dp4a`** | **`331.9 GB/s`** | **`74.1%` (`80.4%` of `413 GB/s` real peak)** | **`11.4×`** |

## Build & Run (on an `sm_86` CUDA Linux box)
```bash
cargo run --release
```
`build.rs` automatically invokes `nvcc -arch=sm_86 -O3` on `kernels/qwen4_sm86.cu` and links it statically into the Rust binary.
