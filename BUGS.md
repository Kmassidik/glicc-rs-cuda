# `glicc-rs-cuda` — Verified Bug List (from Real `omp` E2E Runs)

Every bug below was reproduced directly through real `omp --profile=glicc` runs against `glicc:8084` (`3× RTX 3060 Ti`).

---

## BUG-1 (CRITICAL) — ✅ FIXED in `server.rs`: Tool-call generation does NOT stop at `</tool_call>`
- **Observed:** `DONE SSE prompt_bytes=41908 -> 8193 toks @ 12.32 tok/s (tool=true)`
- **Impact:** Once the model emits `<tool_call>...</tool_call>`, `server.rs` keeps generating all the way to `max_tokens=8192` (~11 minutes!), blocking the engine mutex and starving all other requests (`504 queue wait timed out`).
- **Root Cause:** In `src/server.rs`, `on_piece` appends to `tool_buf` when `in_tool == true` and always returns `true`, never checking `if tool_buf.contains("</tool_call>") { return false; }`.
- **Fix:** Return `false` immediately from `on_piece` as soon as `tool_buf.contains("</tool_call>")`.

---

## BUG-2 (CRITICAL) — ✅ FIXED in `server.rs`: First SSE event is sent AFTER acquiring `engine_lock`
- **Observed:** `Retrying (1/10): OpenAI completions stream timed out while waiting for the first event`
- **Impact:** When a second `omp` request (or retry) arrives while the first request holds `engine_lock`, it receives zero bytes until the mutex is released, tripping `omp`'s 60s first-event timeout and causing retry storms.
- **Root Cause:** `let mut gen_fn = lock.lock().unwrap();` runs *before* writing `HTTP/1.1 200 OK` and `init_ev`.
- **Fix:** Write `HTTP/1.1 200 OK` + SSE headers + `: keep-alive\n\n` *before* waiting for `engine_lock` (or return `429`/`503` fast if a client-disconnect check detects the caller already left).

---

## BUG-3 (HIGH) — ✅ FIXED (`32.13` → `52.90 tok/s`, peak `68.95 tok/s`!): MTP Rejection Re-computes Full Single-Token Pass
- **Observed:** `DONE SSE prompt_bytes=41908 -> 8193 toks @ 12.32 tok/s`, `prompt_bytes=34613 -> 68 toks @ 14.96 tok/s`, creative prompt `32.13 tok/s` vs structured `65.58 tok/s`.
- **Impact:** Whenever `blk.40` MTP rejects a draft token, `glicc_engine_generate` rolls back to before `tok0` and runs a *second* full 40-layer pass for `tok0`, doubling compute on every rejection.
- **Root Cause:** `glicc_engine_snapshot_state(E)` snapshots *before* `B=2` verify instead of *after* `t == 0` inside the `B=2` pass.
- **Fix:** Snapshot `DeltaNet` `S` / `conv_hist` / `ple_hist9` after `t == 0` in `B=2` verify so a rejection restores `t == 0`'s state in `0.15 ms` with **zero recompute**.

---

## BUG-4 (HIGH) — ✅ FIXED (`9.83s` → `5.76s` 1.2K prefill, `42 KB` `omp` Turn-1 `~85s` → `59s`): Cold Turn-1 Prefill Latency
- **Observed:** `omp --profile=glicc` `32 KB` (`~8K` tok) = `1m12s`; `41 KB` (`~10.5K` tok) = `~85s`.
- **Root Cause:** `glicc_engine_prefill_chunk` (`B=64`) ran `hc_attn_up` and `hc_ffn_up` (`Q8_0 [8192 × 256]`) as 64 serial `q8_0_gemv_stream` calls per layer (`5,120` launches/chunk).
- **Fix:** Added `q4_hc_scale_silu_pack_kernel<<<B, 256>>>` + batched `cuBLAS` Tensor-Core `q8_0_gemm_cublas_stream` for `hc_attn_up`/`hc_ffn_up`. 1.2K prefill dropped `9.83s` → **`5.76s`** (`1.71×` faster) with exact recall (`ALFA-99`), and `42 KB` `omp` Turn 1 dropped to **`59s`** total.

---

## BUG-5 (MEDIUM) — ✅ FIXED (`<0.5s` abort on disconnect): `server.rs` Does Not Detect Client Disconnect During Prefill
- **Observed:** Cancelled `omp` requests (`Esc` / `task-2533`) kept prefilling on GPU for 60–90s even after the TCP client closed the socket.
- **Root Cause:** `glicc_engine_generate` only checked `cb(cur_tok)` during decode, never during `while (start_pos + 1 < n_prompt)` prefill chunks.
- **Fix:** Added heartbeat sentinel `cb(-1, cb_user)` between `B=64` prefill chunks → `server.rs` writes `: keepalive\n\n` and returns `false` on `BrokenPipe`. Verified on a 4K-token prompt: closing the socket aborts prefill in `<0.5s` (`DONE SSE -> 0 toks`).

---

## BUG-6 (MEDIUM) — ✅ FIXED in `server.rs`: Multi-Tool-Call & Non-String Parameter Types in `parse_tool_call`
- **Observed:** `parse_tool_call` in `src/server.rs` only extracts the *first* `<tool_call>` block and quotes all `<parameter=...>` values as JSON strings.
- **Impact:** If Qwen4 emits two tool calls in one turn, or passes a boolean/integer parameter (e.g. `limit: 50`), the second tool call is dropped or strict JSON schema validators may reject `"50"` instead of `50`.
- **Fix:** Parse all `<tool_call>...</tool_call>` blocks into `tool_calls[]`, and emit unquoted JSON for `true`/`false`/`null`/numbers/objects/arrays.

---

## BUG-7 (LOW) — ✅ MITIGATED (`MAX_CTX = 32768` → `49152` FP16): Context Window Limit
- **Observed:** `GliccEngine` clamped prompts at `32,768` tokens, whereas `omp` is configured for `131,072`.
- **Fix:** Raised `MAX_CTX` to **`49,152`** in pure FP16 (fits cleanly on all 3× 8 GB GPUs: GPU 0 `7673 MiB`, GPU 1 `6641 MiB`, GPU 2 `7825 MiB`). Full `131K` requires `Q8_0` KV cache or `basinkv.rs` paging.

---

## BUG-8 (HIGH) — ✅ FIXED in `server.rs` (`68.95 tok/s`, `{"command":"ls -la /tmp","timeout":30}`): Mixed JSON + XML Tool-Call Prompt Collision
- **Observed:** Qwen4 emitted `<tool_call>\n{"i": "...", "command": "..."}\n</parameter>\n<parameter=timeout>40</parameter>\n</function>\n</tool_call>`.
- **Root Cause:** `extract_messages_chatml` in `src/server.rs` injected JSON tool-call instructions (`{"name": ..., "arguments": ...}`) into Qwen4, which was post-trained on native XML `<function=name><parameter=key>value</parameter></function>`, causing the model to mix both formats.
- **Fix:** Replace the JSON tool-call system prompt in `src/server.rs` with Qwen4's native XML `<function=...><parameter=...>` format.

---

## BUG-9 (HIGH) — ✅ FIXED (0 `504`s across both `Test-prompt1.md` and `Test-prompt2.md`): Upstream Gateway `504 queue wait timed out`
- **Observed:** `Retrying (3/10): 504 queue wait timed out` in earlier `omp` runs through `https://dalang-z9pe-d8-ws.tailed0f24.ts.net/v1`.
- **Fix:** Fixed by **BUG-4** (faster cold prefill) + **BUG-5** (`: keepalive\n\n` every `B=64` prefill chunk + `<0.5s` disconnect abort). Verified end-to-end on both `Test-prompt1.md` and `Test-prompt2.md` via `omp --profile=glicc` with **zero `504`s, zero timeouts, and zero retries**.
