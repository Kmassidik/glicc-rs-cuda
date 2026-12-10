# Lab 01 — Warp Occupancy (`v1`: `29.1 GB/s`, `6.5%` of `448 GB/s`)

## 1. The Theory (ASCII)
An NVIDIA GPU executes threads in lockstep groups of **32 threads** called a **warp**.
For `IQ4_XS` (`256` weights per `136`-byte block), a `2048`-column row has only **`8` blocks** (`2048 / 256 = 8`).

```text
1 Warp = 32 Lanes (0..31)
[ L0 ][ L1 ][ L2 ][ L3 ][ L4 ][ L5 ][ L6 ][ L7 ]  <-- 8 active lanes (25%)
[ L8 .. L31: 24 lanes doing NOTHING! ]            <-- 75% wasted silicon!
```

## 2. The Naive Code (`v1`)
```cuda
int lane = threadIdx.x & 31;
for (int b = lane; b < nb_per_row; b += 32) { // nb_per_row = 8 -> lanes 8..31 idle!
    const block_iq4_xs blk = row_ptr[b];
    // ... dequant 256 weights ...
}
```

## 3. Measured on `glicc` (`3× RTX 3060 Ti`)
- **Result:** `29.1 GB/s` (`6.5%` of `448 GB/s`)
- **Lesson:** Always map all 32 warp lanes to useful work (e.g., `4 lanes/block × 8 blocks = 32 active lanes`).
