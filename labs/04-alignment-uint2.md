# Lab 04 — 136-Byte Alignment (`uint2` `LDG.E.64`) + Register LUT (`v4`: `245.6 GB/s`)

## 1. The Theory (ASCII)
In `v3`, `__shared__ int8_t lut[16]` still caused shared-memory bank conflicts, and `q32[w]` issued 4 separate 32-bit loads.
When we tried 128-bit `uint4`, CUDA threw a **misaligned address** crash! Why?

```text
sizeof(block_iq4_xs) = 136 bytes
  136 % 16 = 8   --> NOT 16-byte aligned (uint4 CRASHES!)
  136 %  8 = 0   --> 100% 8-byte aligned (uint2 / LDG.E.64 WORKS!)
```

We also packed all 16 `int8` LUT values into **4 `uint32_t` registers** (zero shared-memory bank conflicts) and cached `x_q8` in `__shared__` memory across 8 warps/block.

## 2. The Key Code (`v4`)
```cuda
const uint2* q2 = reinterpret_cast<const uint2*>(blk->qs + ib * 16);
uint2 q0 = q2[0], q1 = q2[1]; // Two 64-bit aligned LDG.E.64 loads
```

## 3. Measured on `glicc` (`3× RTX 3060 Ti`)
- **Result:** **`245.6 GB/s`** (`54.8%` of `448 GB/s` — **`8.4×` over `v1`**)
- **Lesson:** Always check struct byte alignment (`% 16` vs `% 8`) before vectorizing CUDA loads.
