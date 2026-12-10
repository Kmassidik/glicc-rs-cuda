# Lab 02 — The `__constant__` Memory Trap (`v2`: `32.4 GB/s`, `7.2%` of `448 GB/s`)

## 1. The Theory (ASCII)
In `v2`, we fixed warp occupancy (`4` lanes per 256-weight block → 100% of 32 lanes active). Yet speed barely moved (`29.1 → 32.4 GB/s`). Why?

**`__constant__` memory on Ampere (`sm_86`) is broadcast-only** — it serves **1 unique address per cycle per warp**. When 32 threads look up random 4-bit indices (`0..15`), the hardware replays the instruction up to **16 times sequentially**:

```text
32 threads request 16 different LUT indices from __constant__ memory:
Cycle 1: serve idx=0   | Cycle 2: serve idx=1   | ... | Cycle 16: serve idx=15
=> Effective bandwidth = 448 GB/s / ~14x replay ≈ 32 GB/s!
```

## 2. The Code Trap (`v2`)
```cuda
__device__ __constant__ float KVALUES_IQ4NL_F[16] = { -127.f, -104.f, ... };
// Every lane indexes a different nibble -> 16x warp serialization!
sub += KVALUES_IQ4NL_F[byte & 0xF] * xb[idx];
```

## 3. Measured on `glicc` (`3× RTX 3060 Ti`)
- **Result:** `32.4 GB/s` (`7.2%` of `448 GB/s`)
- **Lesson:** Never put a divergent per-thread lookup table in `__constant__` memory.
