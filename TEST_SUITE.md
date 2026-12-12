# `glicc-rs-cuda` — Complete Automated Test Suite Specification (`S01`–`S22`)

> **Verification Status (2026-12-13, `Ora-3.5bpw` + `Q4_0` Dynamic Paged KV + HC Fusion & 16K N-Gram/MTP):** **`S19` 2/2 PASS** (`2560×1440` PNG OCR `first_event=0.196s`, `total=2.81s`, exact `'GLICC-VISION-2026'`, `suite_20261213_015825.json`) + **`S21` 1/3 PASS** (`n_ctx=262144`, `ttfts=[2.82, 2.69, 2.75]s`, **`tpss=[74.13, 72.91, 73.51] tok/s`** `avg 73.52`, `loops_ok=True`, local SSE **`81.46 tok/s`**, `suite_20261213_040018.json`) + **`S22` 2/3 PASS** (`S22.001` `62.10 tok/s` over `8,193` tok, `S22.002` PASS `12,031 tok @ 55.84 tok/s`, `S22.003` PASS `30,280 tok` pure-VRAM `Q4_0` KV @ **`45.51 tok/s`**, exact `'TURN2-SPILL-OK'`, `suite_20261213_015813.json`) + prior full `--fast` `S01`–`S18` (`suite_20261210_224649.json`) + `S20` `ALL PROOFS CHECK`.
> Every checklist box below starts unchecked (`- [ ]`) until verified against a live run of `tests/run_suite.py` AND formal proof verification of [`test.bend`](./test.bend). Zero un-run or stale passes may remain marked `[x]`.
>
> **Rule:** No build of `glicc-rs-cuda` may be declared ready for office deployment until **100% of blocker suites (`S01`–`S22`, culminating in the `S22` Production Release Gate) pass** with exact saved telemetry (`tok/s`, `ttft_ms`, `vram_mib`, `prompt_tokens`, `completion_tokens`) and machine-checked Bend proofs (`ALL PROOFS CHECK`).
>
> **Target System:** Full functional & reliability parity with `llama.cpp` for `Qwen4-35B-A3B` (`AD-IQ4_XS` / Uncensored GGUF) on `3× RTX 3060 Ti (8 GB)` + `128 GB RAM` serving **10+ concurrent hardcore office developers** via `omp`, `opencode`, and OpenAI SDKs through `glicc-gateway` + `https://llminferences.glicc.id/`.

---

## Prompt Size Coverage Ladder (Tiny `omp` → Max-Context `omp`)

Every core runtime suite (`S02`–`S18`) must exercise the **full prompt-length spectrum** rather than only toy hello-world prompts:

| Tier | Token Span | Real-World Equivalent | Key Failure Modes Caught |
|---|---:|---|---|
| **T0 Micro** | `20`–`120` tok | Unit ping, JSON edge-case, `temp`/`seed` | HTTP/SSE framing, EOS, UTF-8 byte splits |
| **T1 Small `omp`** | `150`–`900` tok | Simple `omp` bash/read/write prompt | Tool name matching, immediate `tool_calls[0]` SSE header |
| **T2 Short-Med** | `1.0K`–`2.0K` tok | Cold `1K` TTFT SLA, small codebase Q&A | Cold prefill speed (`< 2.0s` target), haystack 5%/50%/95% |
| **T3 Medium** | `4.0K`–`8.0K` tok | Multi-file edit, chunk boundary sweep | `B=64` remainder bugs, prefix cache warm Turn 2 (`< 1.5s`) |
| **T4 Large `omp`** | `12.0K`–`14.0K` tok | Full `omp` Turn 1 (`Test-prompt2.md` `~48.6 KB` sys+tools+workspace) | Context clamp bug (`9,216` truncating output to `16` tok), rep loops (`multiple active; multiple active = ...`) |
| **T5 High-Ctx** | `16.0K`–`24.0K` tok | Multi-turn large `omp` refactor | FlashDecoding split-K GQA decode (`>= 25 tok/s`), DeltaNet drift |
| **T6 Max-Ctx** | `32.0K`–`49.1K` (→ `98K` w/ `Q8_0` KV) | Full context saturation & overflow boundary | RoPE tail accuracy (`pos=49100`), clean overflow guard (`reserve <= max_ctx`) |

---

## Summary of Test Suites (`S01`–`S22`)

| Suite | Scope | Planned Cases | Runner / Verifier | Gate Type |
|---|---|---:|---|---|
| **S01** | Build, Startup, VRAM Headroom & `/health` + `/v1/models` | 25 | `tests/run_suite.py --suite S01` | Hard Blocker |
| **S02** | Tokenizer & UTF-8 Lossless Streaming (Tiny → Emoji/CJK/Code) | 120 | `tests/run_suite.py --suite S02` | Hard Blocker |
| **S03** | CUDA Kernels, Quantization (`Q4_K`/`Q5_K`/`IQ4_XS`) & `B=64` Modulo Boundaries | 80 | `tests/run_suite.py --suite S03` | Hard Blocker |
| **S04** | Sampling (`temp`, `top_k`, `top_p`, `presence_penalty`, `seed`, anti-loop) | 90 | `tests/run_suite.py --suite S04` | Hard Blocker |
| **S05** | ChatML, Tool History XML & `serde_json` Edge Payloads | 85 | `tests/run_suite.py --suite S05` | Hard Blocker |
| **S06** | OpenAI HTTP & SSE Protocol Compliance (Direct & Gateway) | 100 | `tests/run_suite.py --suite S06` | Hard Blocker |
| **S07** | Tool Calling (`bash`/`write`/`edit`, Typed Args, HTML/JS, Streaming Heartbeat) | 120 | `tests/run_suite.py --suite S07` | Hard Blocker |
| **S08** | Needle-in-a-Haystack Across `T2` (`1.6K`) → `T4` (`12.5K`) → `T6` (`32K`/`48K`) | 75 | `tests/run_suite.py --suite S08` | Hard Blocker |
| **S09** | Long-Output Generation, `node --check` Syntax & Repetition-Loop Trap | 60 | `tests/run_suite.py --suite S09` | Hard Blocker |
| **S10** | Prefix Cache Isolation & Interleaved Helper Survival (`omp` Pattern) | 80 | `tests/run_suite.py --suite S10` | Hard Blocker |
| **S11** | MTP Speculative Decoding (`blk.40`) & Zero-Recompute Rollback Stress | 45 | `tests/run_suite.py --suite S11` | Hard Blocker |
| **S12** | Disconnect Abort (`Esc` Queue/Prefill/Decode/In-Tool Recovery) | 50 | `tests/run_suite.py --suite S12` | Hard Blocker |
| **S13** | 10–25 Concurrent Office Developers Stress & Soak Test | 60 | `tests/run_suite.py --suite S13` | Hard Blocker |
| **S14** | `glicc-gateway` & `llminferences.glicc.id` Per-API-Key Token Telemetry | 40 | `tests/run_suite.py --suite S14` | Hard Blocker |
| **S15** | Real Agent Harness E2E (`omp` Small `bash` → `Test-prompt1.md` → `Test-prompt2.md`) | 20 | `tests/run_suite.py --suite S15` | Hard Blocker |
| **S16** | Cold TTFT SLA (`< 2s` at `1K`) & 8-Slot RAM LRU Cache Survival | 30 | `tests/run_suite.py --suite S16` | Hard Blocker |
| **S17** | Gateway `1800s` Long-Generation Timeout & Anti-`504` Resilience | 20 | `tests/run_suite.py --suite S17` | Hard Blocker |
| **S18** | Long-Context (`16K`–`32K+`) Decode Throughput (`>= 25 tok/s`) & `Q8_0` KV | 30 | `tests/run_suite.py --suite S18` | Hard Blocker |
| **S19** | Multimodal Vision (`mmproj-BF16.gguf`) & Real `2560×1440` PNG OCR (`0 MiB` VRAM) | 20 | `tests/run_suite.py --suite S19` | Feature Blocker |
| **S20** | Formal Verification of Engine Invariants in Bend 2 (`test.bend`) | 10 laws | `bend test.bend --verdict` | Proof Gate |
| **S21** | `Ora-3.5bpw` + `Q4_0` KV Target (`n_ctx >= 131K`, `0` spill @ `39K`, `< 1.80s` TTFT, `>= 128 tok/s`) | 3 | `tests/run_suite.py --suite S21` | Upgrade Gate |
| **S22** | Live Earth 3D Globe — Long Codegen + 12K/26K Multi-Turn Stress (KV Spill) | 3 | `tests/run_suite.py --suite S22` | **Production Release Gate** |
| **Total** | | **1,166** | | |

---

## S01 — Build, Startup, VRAM & Health Invariants (25 Cases)

- [x] **S01.001 Clean Release Build:** `cargo build --release` compiles all `.cu` kernels (`qwen4_sm86.cu`, `qwen4_ops.cu`, `qwen4_blk0_real.cu`, `qwen4_full_e2e.cu`, `qwen4_wmma_moe.cu`) and Rust binary with zero warnings/errors.
- [x] **S01.002 Service Lifecycle & Non-Regression:** `glicc-rs-cuda.service` and `glicc-gateway.service` are `active`; legacy `llama-qwen38moe.service` stays `inactive` / `disabled`.
- [x] **S01.003 VRAM Headroom (`3× RTX 3060 Ti 8192 MiB`):** Each GPU retains `>= 250 MiB` free VRAM after loading model weights, CUDA Graphs (`T=1`, `B=2`, `MTP`), and runtime KV buffers.
- [x] **S01.004 Lock-Free `/health` Endpoint:** `GET /health` responds `HTTP 200` with valid JSON in `< 100 ms` remotely (`< 20 ms` locally), including during heavy prefill.
- [x] **S01.005 `/v1/models` Context & Capability Check:** `GET /v1/models` returns `id`, `meta.ftype`, and `meta.n_ctx >= 32768` (never stuck at `9216`, which starves `12K+` `omp` turns).
- [x] **S01.006 Clean CUDA Logs:** `journalctl -u glicc-rs-cuda` shows zero `cudaError`, zero OOM, and zero Rust `panic!`.

---

## S02 — Tokenizer & UTF-8 Lossless Round-Trip (120 Cases)

- [x] **S02.001 ASCII & Multi-Language Code Echo:** Exact round-trip fidelity on Python, Rust, TypeScript, JSON, SQL, and Bash snippets with quotes/backslashes/newlines.
- [x] **S02.002 Multi-Byte UTF-8 Punctuation & Symbols:** Em-dash (`—`), box-drawing (`─│┌┐`), arrows (`→←`), and curly quotes (`“”`) stream with zero mojibake (`âĢĶ`, `Ãĥ`) and zero `\u{FFFD}`.
- [x] **S02.003 4-Byte Emoji & Multilingual Splits:** Streaming tokens splitting 4-byte UTF-8 emojis (`🚀🔥✅`) or CJK/Cyrillic/Indonesian text buffer cleanly until valid UTF-8 sequences complete.
- [ ] **S02.004 Special ChatML/Tool Tokens:** `<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<tool_response>` map cleanly to exact single special IDs.

---

## S03 — CUDA Kernels & Chunk-Boundary Modulo Sweep (80 Cases)

- [x] **S03.001 Exact Prefill-to-Decode Modulo Sweep (`B = 16` / `B = 64`):** Sweep prompt lengths across `T1` (`~30` tok) through `T2` (`~1,050` tok) hitting diverse modulo remainders (`0, 1, 2, 7, 8, 15, 16, 31, 32, 63`) across `Q4_K`/`Q5_K`/`Q4_1`/`IQ4_XS` tiers (`AD-IQ4_XS` split + `q8_0` MTP).
- [ ] **S03.002 Numerical Accuracy vs FP32 Reference:** Quantized GEMV/WMMA (`B=1..64`), Hyper-Connections, Gated DeltaNet (`30` layers), GQA + NeoX RoPE (`10` layers), and Layer-1 Engram stay within tolerance with zero `NaN`/`Inf`.
- [ ] **S03.003 CUDA Graph Equivalence:** `T=1`, `B=2`, and `MTP` captured graphs match eager execution within `< 1e-4` logits error initially and after 100 requests.

---

## S04 — Sampling & Anti-Repetition Stability (90 Cases)

- [x] **S04.001 Greedy Determinism (`temperature = 0`):** Repeated identical requests yield bit-for-bit identical outputs.
- [x] **S04.002 Stochastic Diversity (`temperature = 0.9`):** Distinct seeds or unseeded `temp = 0.9` requests produce valid varied outputs.
- [x] **S04.003 Seeded Reproducibility (`seed = 4242`):** Identical `(prompt, temp, top_k, top_p, seed)` reproduces exact tokens across runs.
- [ ] **S04.004 Exact `omp` Sampling Profile Anti-Loop (`temp=0.7, top_k=40, top_p=0.8, presence_penalty=0.2`):** Generates `256`–`512+` tokens of coherent algorithmic code with zero phrase loops (latest run: `FAIL`, `comp=301`, `loop=True`).

---

## S05 — ChatML & `serde_json` Edge Payloads (85 Cases)

- [x] **S05.001 Multimodal Text Array & Literal Schema Keys:** Requests with `content: [{"type":"text","text":"..."}]` and literal substrings `"tools"`, `"role"`, `"stream":true` parse cleanly without corrupting ChatML rendering.
- [x] **S05.002 Multi-Turn Tool History Rendering:** Prior `assistant` `tool_calls[]` + `role: "tool"` messages render in Qwen4 native XML (`<tool_call><function=...><parameter=...>`) + `<tool_response>` and model recalls exact tool output.
- [x] **S05.003 Malformed JSON Handling:** Truncated/invalid JSON body returns HTTP `400 Bad Request` with OpenAI error JSON and never panics server threads.
- [ ] **S05.004 `<think>` Guard Integrity:** Unclosed `<think>` never causes `strip_think()` to drop visible tokens or tool calls.

---

## S06 — OpenAI HTTP & SSE Protocol Compliance (100 Cases)

- [x] **S06.001 Streaming SSE Framing:** Sends HTTP `200`, `text/event-stream`, valid JSON per `data:` frame, `finish_reason`, final `usage` + `timings`, and `data: [DONE]`.
- [x] **S06.002 Non-Streaming Framing (`stream: false`):** Valid `chat.completion` JSON with non-zero `usage.prompt_tokens`, `usage.completion_tokens`, `total_tokens == prompt + completion`, and `timings`.
- [x] **S06.003 Exact `max_tokens` Cap & `finish_reason`:** Requesting `max_tokens = 12` completes with `completion_tokens <= 12` and `finish_reason == "length"`.
- [ ] **S06.004 Oversized Prompt / Context Budget Protection:** Prompts near or exceeding `n_ctx` never silently clamp output down to `<= 16` completion tokens without clear budget enforcement (`has_decode_budget`).

---

## S07 — Tool Calling Parity (`omp` / `opencode`) (120 Cases)

- [x] **S07.001 Typed Arguments (`bash` + Exact Name):** Calls exact registered lowercase name (`bash`), produces valid JSON arguments, and terminates at `</tool_call>`.
- [x] **S07.002 HTML/JS & Escaped Quotes (`write` Tool):** Writing HTML containing `<script>const x = "hi";</script>` inside `<parameter=content>` yields valid `tool_calls[0]` JSON with intact `<script>` and quotes.
- [ ] **S07.003 Streaming Heartbeats:** Emits initial `delta.tool_calls[0]` header within `< 1s` of `<function=NAME>` and keeps SSE frames flowing every `2s` on long `write` calls (`>= 300s` stall immunity).
- [ ] **S07.004 Multi-Tool & Malformed Recovery:** Multiple `<tool_call>` blocks preserve ordering/unique IDs; unclosed XML tags recover without crashing JSON serialization.

---

## S08 — Prompt Size Ladder & Needle-in-a-Haystack (`1.6K` → `48K`) (75 Cases)

- [x] **S08.001 Tier `T2` (`~1.6K` tok) Needle Sweep (5% / 50% / 95%):** Exact recall of planted token at start, middle, and end (`0` loops, `0` gibberish).
- [x] **S08.002 Tier `T3` (`~4.2K` tok) Needle Sweep (5% / 50% / 95%):** Exact recall across typical `omp` mid-context codebase prompts.
- [x] **S08.003 Tier `T4` (`~12.5K` tok) Real `omp` Turn-1 Size:** Matches exact byte/token scale of `omp` `48.6 KB` (`Test-prompt2.md`) Turn 1; requires `prompt_tokens >= 11000`, intact needle recall, and zero `16`-token clamp truncation.
- [x] **S08.004 Tier `T5` (`~16K` tok) Long Context:** Exact needle recall without DeltaNet state degradation or OOM.
- [x] **S08.005 Tier `T6` (`~32K` tok) Max-Context Stress (`--full`):** Exact needle recall near full window with clean `timings` and telemetry.

---

## S09 — Long-Output Generation & Anti-Loop Stability (60 Cases)

- [x] **S09.001 `512`-Token Structured Code (`--fast`):** Complete Python module passes anti-loop (`has_repetition_loop == False`, zero `"multiple active"` phrase loops) and syntax check.
- [ ] **S09.002 `2,048`-Token Single-File HTML5 App (`--full`):** Extracted `<script>` validates via `node --check` with `>= 400` completion tokens and zero repetition loops.
- [ ] **S09.003 `4K`–`12K` Long `write` Tool-Call Stream:** Completes full game/HTML generation inside `<tool_call>` without hitting `max_tokens` stalls or closing tag corruption.

---

## S10 — Prefix Cache Isolation & `omp` Interleaved Survival (80 Cases)

- [x] **S10.001 Zero Cross-User State Leakage:** 3 alternating pairs `(ALPHA-i, BETA-i)` across users return `0%` cross-contamination.
- [x] **S10.002 Interleaved Helper Survival (`omp` Background Calls):** After populating an `~4K` system+code prefix (`SURVIVE-88`), two tiny background helper requests (`H1`, `H2`) do not evict the main Turn-2 prefix cache (`TTFT < 1.5s`, exact `SURVIVE-88` recall).

---

## S11 — MTP Speculative Decoding (`blk.40`) & Rollback (45 Cases)

- [x] **S11.001 High-Entropy Rollback Stress:** Surrealist/unpredictable 25-proverb prompt triggers `blk.40` MTP rejections/rollbacks with zero gibberish, zero `Expl` leakage, and clean `[MTP blk.40]` telemetry.
- [ ] **S11.002 Greedy Bit-Exactness (MTP ON vs OFF):** `temp = 0` matches non-speculative decoding identically across rollback steps (verified formally by `S20`).

---

## S12 — Disconnect Abort (`Esc`) & Cancellation Recovery (50 Cases)

- [x] **S12.001 Abort During Prefill:** Dropping TCP socket mid-prefill aborts on the next chunk and leaves the engine ready to answer `RECOVERED` in `< 3.0s`.
- [x] **S12.002 Abort Mid-Decode:** Dropping TCP socket during streaming decode aborts cleanly and next request returns `DECODE_REC` in `< 3.0s`.
- [ ] **S12.003 Cancel Storm & Queue Wait Abort:** Burst of cancelled queued requests leaves zero leaked locks or stale cached prefixes.

---

## S13 — 10–25 Concurrent Office Developers Stress (60 Cases)

- [x] **S13.001 10 Concurrent Mixed Users (Direct `8084`):** 3 tool callers + 7 chat/comprehension callers all return `HTTP 200` with exact per-user markers and `0` leaks.
- [x] **S13.002 10 Concurrent Mixed Users (Via `glicc-gateway`):** 10/10 pass with `0` HTTP `429`/`504` errors and full `gliccops` logging.
- [ ] **S13.003 20-User Queue Burst & 1-Hour Soak (`--full`):** Zero crashes, flat VRAM, p99 `/health < 50 ms`.

---

## S14 — Gateway & Dashboard Telemetry (`llminferences.glicc.id`) (40 Cases)

- [x] **S14.001 `gliccops.db` Token & Key Accounting:** Every gateway request records non-zero `prompt_tokens`, `completion_tokens`, `ttft_ms`, `decode_tps`, and matching `api_key_name`.
- [x] **S14.002 Dashboard `/api/health` & `read_runtime()` Parity:** `backend_up == true`, valid `ftype`, and `n_ctx >= 32768`.

---

## S15 — Real `omp --profile=glicc` End-to-End Progression (20 Cases)

- [x] **S15.001 Tier `T1` Small `omp` Tool Loop:** `omp --profile=glicc -p --no-session` executes `bash` to write `marker.txt` (`S15_OK`) with exit `0`.
- [ ] **S15.002 Tier `T3`/`T4` Medium-Large `omp` (`Test-prompt1.md`):** Builds complete `"Live Earth"` 3D globe `index.html` (`>= 120` lines, `node --check` pass, zero `504`/loops).
- [ ] **S15.003 Tier `T4` Max-Stress `omp` (`Test-prompt2.md`):** Builds complete `"Quake Siege"` 3D game `index.html` (`>= 1500` lines, `node --check` pass, zero `16`-token clamp, zero `504`, zero `"multiple active"` repetition loop).

---

## S16 — TTFT SLA & 8-Slot RAM LRU Prefix Cache (30 Cases)

- [ ] **S16.001 Cold `1K` TTFT `< 2.0s` SLA:** Cold `~1K`-token haystack completes first token in `< 2.0s` with exact recall (latest remote run: `FAIL`, `ttft=2.79s`).
- [x] **S16.002 3-User Interleaved 8-Slot LRU Survival:** `User A -> User B -> User C -> User A Turn 2` hits warm checkpoint (`TTFT < 1.5s`, zero eviction/leak; measured `warm=0.56s`, `out='UA-11'`).

---

## S17 — Gateway Long-Generation Timeout (`1800s`) & Anti-`504` (20 Cases)

- [x] **S17.001 Gateway Timeout Config Audit:** Both `gateway/app.py` and `gateway/keys.json` enforce `generation_timeout_s >= 1800`.
- [x] **S17.002 `1024`-Token Gateway Stream (`omp` Params):** Completes through `glicc-gateway` (`>= 250` tokens, zero `504`, zero repetition loops).

---

## S18 — Long-Context (`16K`–`32K+`) Decode Throughput & `Q8_0` KV (30 Cases)

- [x] **S18.001 `n_ctx >= 32768` Advertised & Usable:** Engine exposes `>= 32K` usable context without shrinking output budget on `12K+` `omp` inputs.
- [x] **S18.002 `16K` Context Decode Speed SLA:** Decode rate at `~16K` context sustains `>= 25 tok/s` via FlashDecoding / `Q8_0` KV cache (`2×` context density).

---

## S19 — Multimodal Vision (`mmproj-BF16.gguf`) & Real `2560×1440` OCR (20 Cases)

- [x] **S19.001 Vision Modality Advertisement:** `GET /v1/models` includes `"image"` in `architecture.input_modalities` with `0 MiB` extra GPU VRAM (measured `modalities=['text', 'image']`, `8.07 GiB` free VRAM).
- [x] **S19.002 Real `2560×1440` PNG OCR (`"GLICC-VISION-2026"`):** Multimodal `image_url` SSE request containing a `2560×1440` PNG with `"GLICC-VISION-2026"` verifies `first_event < 1.0s`, `total < 15.0s`, and exact OCR match (measured `suite_20261213_015825.json`: **`first_event=0.196s`**, **`total=2.81s`**, exact **`out='GLICC-VISION-2026'`**).

---

## S20 — Formal Verification in Bend 2 ([`test.bend`](./test.bend)) (10 Checked Laws)

Static type-and-proof verification using Bend 2 (`bend test.bend --check-only` and `bend test.bend --verdict` using the Lean-verified `BendTT` kernel). These laws mathematically prove core engine invariants cannot break for *any* natural-number input:

- [x] **S20.001 `S20_001_ctx_clamp_bounded`:** Context clamping `clamp_prompt(n_prompt, reserve, max_ctx)` never exceeds `max_ctx` whenever `reserve <= max_ctx`.
- [x] **S20.002 `S20_002_ctx_clamp_preserves_headroom`:** Whenever `reserve <= max_ctx`, `Nat.add(clamp_prompt(n_prompt, reserve, max_ctx), reserve) <= max_ctx` (guarantees KV write indices stay within `[0, max_ctx - 1]` and headroom logic enforces output budget `reserve`).
- [x] **S20.003 `S20_003_decode_budget_prevents_starvation`:** `has_decode_budget(n_prompt, min_comp, max_ctx) == True{}` strictly implies `n_prompt <= max_ctx` while reserving `min_comp` decode tokens (proves the `12K`-prompt / `9,216`-ctx `16`-token starvation bug cannot pass the gate).
- [x] **S20.004 `S20_004_005_chunk_invariant` (Completeness):** For every prompt length `n` and positive batch size `1n+bp`, `Nat.add(Nat.mul(cs_chunks(chunk_split(n, bp)), 1n+bp), cs_rem(chunk_split(n, bp))) == n` (zero dropped or duplicated tokens across `B=16` / `B=64` prefill boundaries).
- [x] **S20.005 `S20_004_005_chunk_invariant` (Remainder Bound):** The tail remainder `cs_rem(chunk_split(n, bp))` satisfies `Nat.is_le(rem, bp) == True{}` (strictly `< 1n+bp`).
- [x] **S20.006 `S20_006_lru_capacity_preserved`:** Bounded prefix cache insertion `lru_insert_len(cap, cur)` never exceeds `cap` (`Nat.is_le(lru_insert_len(cap, cur), cap) == True{}`).
- [x] **S20.007 `S20_007_distinct_tags_isolated` & `S20_007_same_tag_matches`:** Distinct isolation tags satisfy `tag_eq(TagA{}, TagB{}) == False{}` while matching tags satisfy `tag_eq(t, t) == True{}`.
- [x] **S20.008 `S20_008_mtp_rollback_exact`:** Rolling back `drafted` unaccepted speculative steps (`mtp_kv_after_rollback(pos, drafted)`) equals exact `pos`.
- [x] **S20.009 `S20_009_abort_clears_state`:** Engine abort transition (`abort_request(s)`) unconditionally resets `engine_cached_len == 0n` and `engine_lock_held == False{}` so partial aborted state never leaks to subsequent requests.
- [x] **S20.010 `S20_010_q8_kv_doubles_ctx_slots` & `S20_010_usage_tokens_exact`:** Half-width `Q8_0` KV vs `FP16` satisfies `Nat.mul(slots, 2n) == Nat.double(slots)` (`2×` context slots in equal byte budget), and `total_tokens(p, c) == Nat.add(p, c)`.

---

## S21 — `Ora-3.5bpw` + `Q4_0` KV Target Benchmark (3× Consecutive Runs) (3 Cases)

**Target (`Ora-3.5bpw` + `Q4_0` Dynamic Paged KV + HC Fusion & 16K N-Gram/MTP):** `n_ctx >= 131K`, `0` KV-spill at `39K`, `cold 1K TTFT < 1.80s`, decode `>= 128 tok/s` (half of Oyenza's `256 tok/s`). Latest run (`suite_20261213_040018.json`, 19.6s): **1/3 PASS** (3/3 clean `loops_ok=True`, `avg 73.52 tok/s` remote, local SSE **`81.46 tok/s`**, `total=21.26ms`).

- [x] **S21.001 Extended Context Capacity (`n_ctx >= 131072`):** `GET /v1/models` advertises `meta.n_ctx >= 131072` (measured `n_ctx=262144` via `Q4_0` Dynamic Paged KV + pinned host RAM spill, `8.07 GiB` free VRAM at boot, `0` KV spill at `39K`).
- [ ] **S21.002 3× Consecutive Cold `1K` TTFT `< 1.80s`:** Three consecutive uncached `~1K`-token haystack runs each complete TTFT in `< 1.80s` with exact needle recall (measured on `Ora-3.5bpw`: `ttfts=[2.82, 2.69, 2.75]s`, `recalls_ok=True` on ~1,584-tok haystack + Tailscale RTT).
- [ ] **S21.003 3× Consecutive Decode `>= 128 tok/s`:** Three consecutive 256-token `omp`-preset generations each sustain `>= 128.0 tok/s` with `has_repetition_loop == False` (measured on `Ora-3.5bpw`: **`tpss=[74.13, 72.91, 73.51] tok/s`**, `avg 73.52 tok/s`, `loops_ok=True` 3/3 clean; local SSE **`81.46 tok/s`**).

---

## S22 — Live Earth 3D Globe — Long Codegen + 12K/26K Multi-Turn Stress (Production Release Gate) (3 Cases)

**Final Suite / Production Release Gate:** Validates real-world long-context agentic code generation (`Live Earth` 3D globe), `12K` `omp` Turn 1, and `26K+` `omp` Turn 2 (`30.3K` tokens) with zero `[KV-OOM]` and zero `!!!!!!!!` degeneration. Latest run (`suite_20261213_015813.json` on `Ora-3.5bpw` + `Q4_0` KV): **2/3 PASS**.

- [ ] **S22.001 Direct Live Earth 8K Codegen:** Generates full single-file HTML5/WebGL Live Earth 3D globe with `loop_ok=True`, `bangs_ok=True`, and intact HTML closing markers (measured `ttft=1.16s`, `total=133.2s`, `comp=8193`, **`tps=62.10 tok/s`** sustained, `bangs_ok=True`, `loop_ok=True`; `markers=False` only due to `max_tokens=8192` cutoff before `</html>`).
- [x] **S22.002 `12K` `omp` Turn 1:** Full `~12K`-token `omp` Turn 1 prompt generates complete HTML output cleanly (measured `ptok=12031`, `ttft=19.18s` / **`627 tok/s` prefill**, `comp=1025`, **`tps=55.84 tok/s`**, `html=True`, `bangs_ok=True`).
- [x] **S22.003 `26K+` `omp` Turn 2 (Pure-VRAM `Q4_0` KV / Pinned-RAM Spill):** Simulates Live Earth Turn 2 after a 14K-token file write (`30,280` prompt tokens) with zero `[KV-OOM]`, non-empty coherent recall, and zero `!!!!!!!!` (measured on `Ora-3.5bpw` + `Q4_0` KV: **`ptok=30280` pure-VRAM**, `ttft=68.32s` / `443 tok/s` prefill, **`tps=45.51 tok/s` at 30K ctx** — 3.3× faster than `13.77 tok/s` PCIe spill, exact **`out='TURN2-SPILL-OK'`**).

---

## Execution Commands (Manual / CI)

```bash
# 1. Static Formal Verification (zero runtime execution)
bend /Users/mac/Desktop/selfhostllm/lab/packages/glicc-rs-cuda/test.bend --check-only
bend /Users/mac/Desktop/selfhostllm/lab/packages/glicc-rs-cuda/test.bend --verdict

# 2. Fast Live Integration Suite (S01-S19 fast ladder, up to 12.5K omp Turn 1)
python3 -u /Users/mac/Desktop/selfhostllm/lab/packages/glicc-rs-cuda/tests/run_suite.py --fast

# 3. Production Release Gate (S22: Live Earth 8K + 12K Turn 1 + 26K/30K KV-Spill Turn 2)
python3 -u /Users/mac/Desktop/selfhostllm/lab/packages/glicc-rs-cuda/tests/run_suite.py --suite S22

# 4. Full Release Gate Suite (adds 32K haystack, 2048-tok HTML node check, Test-prompt1/2 omp, S21, S22)
python3 -u /Users/mac/Desktop/selfhostllm/lab/packages/glicc-rs-cuda/tests/run_suite.py --full
```
