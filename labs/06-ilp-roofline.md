# Lab 06 — 4 Rows/Warp ILP & The GDDR6 Roofline (`v6`: `331.9 GB/s`, `80.4%` Real Peak)

## 1. The Theory (ASCII)
In `R23`, we measured the RTX 3060 Ti's absolute peak raw `cudaMemcpy` GDDR6 bandwidth at **`413 GB/s`** (out of `448 GB/s` theoretical spec).
In `v6`, we scaled to **4 rows per warp** and **pre-issued all 4 rows' `__ldg` `uint2` loads together** before running `__shfl_sync` + `__dp4a`, hiding GDDR6 memory latency behind ALU (Instruction-Level Parallelism):

```text
Time --->
  [ Issue LDG.E.64 row0 ][ LDG row1 ][ LDG row2 ][ LDG row3 ]   <-- 4 loads in flight
                          [ shfl+dp4a row0 ][ row1 ][ row2 ][ row3 ] <-- latency hidden!
```

## 2. Measured on `glicc` (`3× RTX 3060 Ti`, `35.6 MB` GDDR6 Matrix)
- **Result:** **`331.9 GB/s`** (`74.1%` of `448 GB/s` spec, **`80.4%` of `413 GB/s` real GDDR6 peak** — **`11.4×` over `v1`**!)
- **What `331.9 GB/s` means for Qwen4-35B-A3B (`~1.85 GB/tok`):**
  - Raw kernel roofline: `331.9 / 1.85 ≈ 179 tok/s` single-token ceiling (before attention/PCIe), and **`120–150+ tok/s`** once paired with your GGUF's built-in `blk.40` **MTP** draft head!
