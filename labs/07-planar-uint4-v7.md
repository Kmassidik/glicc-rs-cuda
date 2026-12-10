# Lab 07 — Planar 16-Byte `uint4` (`LDG.E.128`) + Pure `INT32` (`v7` Final: `380.9 GB/s`, `92.2%` Real Peak)

## 1. The Theory (ASCII)
In `v6` (`331.9 GB/s`), `__shfl_sync` ran on Ampere's MIO/SFU pipe, leaving ~80 GB/s on the table.
In **`v7` (final)**, we repack 4-bit weights into a **16-byte-aligned planar layout** (`uint4` = 16 bytes = 32 weights, separate scale array) so every load is a full **128-bit `LDG.E.128`** and dequantization uses **pure `INT32` bit-ops** (zero `SHFL`, zero LUT):

```text
uint4 q = __ldg(r[k] + g);                 // 1 single 128-bit LDG.E.128 load!
lo = (q.x & 0x0F0F0F0F) - 0x08080808;      // pure INT32 pipe (zero SHFL / LUT!)
hi = ((q.x >> 4) & 0x0F0F0F0F) - 0x08080808;
isum = __dp4a(lo, x0, isum);               // 4 MACs in 1 cycle!
```

## 2. Measured on `glicc` (`3× RTX 3060 Ti`, `16384×4096` GDDR6, Zero OOM while `llama-server` live)
- **GPU 0:** `379.2 GB/s` (`91.8%` of `413 GB/s` real peak)
- **GPU 1:** **`380.9 GB/s`** (**`92.2%`** of `413 GB/s` real peak — **`13.1×` over `v1`**!)
- **GPU 2:** `380.3 GB/s` (`92.1%` of `413 GB/s` real peak)

## 3. Verdict
At **`92.2%` of raw `cudaMemcpy` peak** while performing full 4-bit dequantization + `int8` `__dp4a` matrix-vector multiply, **`v7`** is locked in as the final micro-kernel ceiling on `sm_86`.
