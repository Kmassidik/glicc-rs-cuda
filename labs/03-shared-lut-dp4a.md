# Lab 03 — `__shared__` LUT + `int8` `__dp4a` (`v3`: `181.5 GB/s`, `5.6×` Jump!)

## 1. The Theory (ASCII)
Two simultaneous wins broke the `32 GB/s` wall:
1. **Move LUT out of `__constant__` into `__shared__` `int8_t lut[16]`** → eliminates 16× constant-cache replay.
2. **Quantize input `x` to `int8` (`Q8_1`) and use `__dp4a(a, b, c)`** → computes **4 int8 multiply-adds in 1 single clock cycle** instead of 4 `float32` FMAs:

```text
w4 = [ w3 | w2 | w1 | w0 ]  (4 x int8 packed in 1 int32)
x4 = [ x3 | x2 | x1 | x0 ]  (4 x int8 packed in 1 int32)
          |
          v  __dp4a(w4, x4, acc)   [1 hardware instruction!]
acc += w0*x0 + w1*x1 + w2*x2 + w3*x3
```

## 2. The Key Code (`v3`)
```cuda
int32_t lo = ((uint32_t)(uint8_t)lut[(p >>  0) & 0xF])
           | ((uint32_t)(uint8_t)lut[(p >>  8) & 0xF] << 8)
           | ((uint32_t)(uint8_t)lut[(p >> 16) & 0xF] << 16)
           | ((uint32_t)(uint8_t)lut[(p >> 24) & 0xF] << 24);
isum = __dp4a(lo, xq[w], isum);
```

## 3. Measured on `glicc` (`3× RTX 3060 Ti`, `16384×4096` = `35.6 MB` > 4 MB L2)
- **Result:** **`181.5 GB/s`** (`40.5%` of `448 GB/s` — **`5.6×` jump** over `v2`!)
- **Lesson:** On Ampere (`sm_86`), `int8` `__dp4a` + non-serialized LUT is the foundation of fast 4-bit GEMV.
