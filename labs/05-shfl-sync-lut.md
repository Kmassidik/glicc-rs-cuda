# Lab 05 — 1-Cycle Warp-Register LUT via `__shfl_sync` (`v5`: `329.4 GB/s`)

## 1. The Theory (ASCII)
Instead of 6 ALU instructions per nibble to decode a register LUT, **store the 16-entry LUT across lanes `0..15` of every warp** in a single register `lut_reg`.
Then ANY thread in the warp can look up any index `0..15` in **1 hardware shuffle instruction (`__shfl_sync`)**!

```text
Warp Registers:
  Lane 0: -127 | Lane 1: -104 | Lane 2: -83 | ... | Lane 15: +113
         \_______________________|_______________________/
                                 |
      Any lane calls: __shfl_sync(0xffffffff, lut_reg, nibble)
      => 1 hardware instruction, 0 memory traffic, 0 bank conflicts!
```

We also switched to **2 rows per warp** so each thread reads `x_q8` from shared memory once and reuses it across 2 rows of `W`.

## 2. The Key Code (`v5`)
```cuda
int32_t lut_reg = (int32_t)init[lane & 15];
uint32_t b0 = (uint32_t)(uint8_t)__shfl_sync(0xffffffff, lut_reg, (p >> 0) & 0xFu);
```

## 3. Measured on `glicc` (`3× RTX 3060 Ti`)
- **Result:** **`329.4 GB/s`** (`73.5%` of `448 GB/s` — **`11.3×` over `v1`**, beating `R23`'s `57%` `llama.cpp` MBU!)
- **Lesson:** Warp-shuffle LUTs (`__shfl_sync`) are one of the cleanest PTX/CUDA superpowers for 4-bit non-linear quants (`IQ4_XS` / `IQ4_NL`).
