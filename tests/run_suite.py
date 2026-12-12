#!/usr/bin/env python3
"""
glicc-rs-cuda Complete Automated Test Suite Runner (S01-S19)
Covers tiny prompts -> 4K/8K/12K/16K/32K omp prompts -> multi-turn tools -> 10-user concurrency -> real omp E2E.
Produces real measured results in test_results/<timestamp>.json.
"""
import argparse, base64, concurrent.futures, json, os, re, socket, struct, subprocess, sys, tempfile, time, urllib.error, urllib.request, zlib
from datetime import datetime
from pathlib import Path

DIRECT_URL = os.environ.get("GLICC_DIRECT_URL", "http://100.122.45.32:8084")
GATEWAY_URL = os.environ.get("GLICC_GATEWAY_URL", "https://dalang-z9pe-d8-ws.tailed0f24.ts.net")
DASHBOARD_URL = os.environ.get("GLICC_DASHBOARD_URL", "https://llminferences.glicc.id")
API_KEY = os.environ.get("GLICC_API_KEY", "")
SSH_HOST = os.environ.get("GLICC_SSH_HOST", "root@100.122.45.32")
ROOT_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = ROOT_DIR.parent.parent.parent

RESULTS = []


def record(suite, cid, name, ok, detail="", metrics=None):
    RESULTS.append({
        "suite": suite, "id": cid, "name": name, "ok": bool(ok),
        "detail": str(detail)[:280], "metrics": metrics or {},
    })
    mark = "PASS" if ok else "FAIL"
    print(f"  [{mark}] {cid} {name}: {str(detail)[:140]}")


def http_json(url, payload=None, headers=None, timeout=120):
    hdrs = {"Content-Type": "application/json", "User-Agent": "glicc-suite/1.0"}
    if headers:
        hdrs.update(headers)
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=hdrs)
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = r.read().decode("utf-8", "replace")
        return r.status, json.loads(body), time.time() - t0


def call_sse(base_url, payload, api_key=None, timeout=240):
    hdrs = {"Content-Type": "application/json"}
    if api_key:
        hdrs["Authorization"] = f"Bearer {api_key}"
    payload = dict(payload, stream=True)
    req = urllib.request.Request(f"{base_url}/v1/chat/completions", data=json.dumps(payload).encode(), headers=hdrs)
    t0 = time.time()
    first_event = None
    ttft = None
    out = []
    tcs = {}
    usage = None
    timings = None
    finish_reason = None
    events = 0
    bad_json_lines = 0
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            s = raw.decode("utf-8", "ignore").strip()
            if not s.startswith("data: "):
                continue
            if s == "data: [DONE]":
                break
            events += 1
            if first_event is None:
                first_event = time.time() - t0
            try:
                d = json.loads(s[6:])
            except Exception:
                bad_json_lines += 1
                continue
            if d.get("usage"):
                usage = d["usage"]
            if d.get("timings"):
                timings = d["timings"]
            for ch in (d.get("choices") or []):
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
                delta = ch.get("delta") or {}
                if delta.get("content"):
                    if ttft is None:
                        ttft = time.time() - t0
                    out.append(delta["content"])
                for tc in (delta.get("tool_calls") or []):
                    if ttft is None:
                        ttft = time.time() - t0
                    idx = tc.get("index", 0)
                    slot = tcs.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                    if tc.get("id"):
                        slot["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        slot["name"] = fn["name"]
                    if fn.get("arguments"):
                        slot["arguments"] += fn["arguments"]
    return {
        "first_event": first_event if first_event is not None else (time.time() - t0),
        "ttft": ttft or (time.time() - t0),
        "total": time.time() - t0,
        "text": "".join(out),
        "tool_calls": [tcs[k] for k in sorted(tcs)],
        "usage": usage,
        "timings": timings,
        "finish_reason": finish_reason,
        "events": events,
        "bad_json_lines": bad_json_lines,
    }


def ssh_cmd(cmd, timeout=30):
    p = subprocess.run(["ssh", SSH_HOST, cmd], capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout.strip(), p.stderr.strip()


def has_repetition_loop(text, phrase_words=6, max_repeats=4):
    words = text.split()
    if len(words) < phrase_words * max_repeats:
        return False
    for i in range(len(words) - phrase_words * max_repeats + 1):
        chunk = words[i : i + phrase_words]
        if all(words[i + k * phrase_words : i + (k + 1) * phrase_words] == chunk for k in range(max_repeats)):
            return True
    # Also catch token/symbol loops like "multiple active = multiple active ="
    return len(re.findall(r"((?=.*[A-Za-z0-9]{2,}).{12,60}?)\1{4,}", text)) > 0


def check_js_html(html_text):
    scripts = re.findall(r"<script\b[^>]*>(.*?)</script>", html_text, re.S | re.I)
    if not scripts:
        return False, "no <script> block found"
    for idx, sc in enumerate(scripts):
        if not sc.strip():
            continue
        with tempfile.NamedTemporaryFile("w", suffix=".mjs", delete=False) as tf:
            tf.write(sc)
            tpath = tf.name
        try:
            p = subprocess.run(["node", "--check", tpath], capture_output=True, text=True, timeout=15)
            if p.returncode != 0:
                return False, f"script[{idx}] syntax error: {p.stderr.strip()[:160]}"
        finally:
            try:
                os.unlink(tpath)
            except OSError:
                pass
    return True, f"{len(scripts)} script(s) passed node --check"


def make_code_haystack(n_lines, needle, depth="end", prefix="metric"):
    lines = [f"def {prefix}_{i}(x): return (x * {i + 1} + {i * 7}) % 997" for i in range(n_lines)]
    note = f"# CRITICAL_REF_ID: {needle}"
    if depth == "start":
        pos = max(1, n_lines // 20)
    elif depth == "middle":
        pos = max(1, n_lines // 2)
    else:
        pos = max(1, int(n_lines * 0.95))
    lines.insert(pos, note)
    return "\n".join(lines) + "\n\nWhat is the exact CRITICAL_REF_ID string in the code above? Output ONLY the exact CRITICAL_REF_ID value with no other text."


def make_tiny_png_b64():
    # Valid 32x32 solid cyan RGB PNG
    w, h = 32, 32
    raw = b"".join(b"\x00" + b"\x00\xff\xff" * w for _ in range(h))
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    return base64.b64encode(png).decode()


# --- S01: Build, Startup, VRAM & Health ---
def run_s01():
    print("\n=== S01: Build, Startup, VRAM & Health ===")
    rc, out, _ = ssh_cmd("systemctl is-active glicc-rs-cuda.service && systemctl is-active glicc-gateway.service && (systemctl is-active llama-qwen38moe.service || true)")
    lines = out.splitlines()
    ok_svc = rc == 0 and len(lines) >= 2 and lines[0] == "active" and lines[1] == "active" and (len(lines) < 3 or lines[2] != "active")
    record("S01", "S01.001", "Services active & llama disabled", ok_svc, out)

    rc, out, _ = ssh_cmd("nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits")
    ok_vram = True
    details = []
    for line in out.splitlines():
        idx, used, tot = [int(x.strip()) for x in line.split(",")]
        free = tot - used
        details.append(f"GPU{idx}:{used}/{tot}(free={free})")
        if free < 250:
            ok_vram = False
    record("S01", "S01.002", "VRAM headroom >= 250 MiB/GPU", ok_vram and len(details) == 3, " ".join(details))

    st, j, dt = http_json(f"{DIRECT_URL}/health", timeout=10)
    record("S01", "S01.003", "GET /health responsive & valid", st == 200 and j.get("status") == "ok" and dt < 0.5, f"{dt*1000:.1f}ms features={j.get('features')}")

    st, j, _ = http_json(f"{DIRECT_URL}/v1/models", timeout=10)
    m = (j.get("data") or [{}])[0]
    meta = m.get("meta") or {}
    ok_m = m.get("id") == "qwen4-35b-a3b" and bool(meta.get("ftype")) and (meta.get("n_ctx") or 0) >= 32768
    record("S01", "S01.004", "GET /v1/models n_ctx >= 32768", ok_m, f"id={m.get('id')} ftype={meta.get('ftype')} n_ctx={meta.get('n_ctx')}")

    rc, out, _ = ssh_cmd("journalctl -u glicc-rs-cuda --since '10 minutes ago' --no-pager | grep -iE 'illegal memory|cudaError|panic|segfault|OOM' | tail -n 5 || true")
    record("S01", "S01.005", "Zero CUDA/panic errors in recent logs", out == "", out or "clean")


# --- S02: Tokenizer & UTF-8 ---
def run_s02():
    print("\n=== S02: Tokenizer & UTF-8 ===")
    r1 = call_sse(DIRECT_URL, {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Write one sentence about a banana using an em-dash (—)."}], "max_tokens": 48, "temperature": 0.0})
    record("S02", "S02.001", "Em-dash UTF-8 lossless", "âĢ" not in r1["text"] and "Ã" not in r1["text"] and "\ufffd" not in r1["text"] and len(r1["text"]) > 10, repr(r1["text"][:80]))

    r2 = call_sse(DIRECT_URL, {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Write a 3-line Python function add(a, b) returning a + b with tab indentation."}], "max_tokens": 64, "temperature": 0.0})
    record("S02", "S02.002", "Code formatting & whitespace", "def add" in r2["text"] and "return" in r2["text"] and "\ufffd" not in r2["text"], repr(r2["text"][:80]))

    r3 = call_sse(DIRECT_URL, {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Output these exact symbols separated by spaces: → ← ↑ 🚀 ✅"}], "max_tokens": 48, "temperature": 0.0})
    record("S02", "S02.003", "Unicode arrows & 4-byte emoji streaming", "\ufffd" not in r3["text"] and "â" not in r3["text"] and len(r3["text"].strip()) > 3, repr(r3["text"][:80]))


# --- S03: CUDA Kernel Numerical Integrity & Boundary Coverage ---
def run_s03():
    print("\n=== S03: CUDA Kernel Numerical Integrity & Chunk Boundaries ===")
    # Test B=1..64 remainder sizes covering Q4_K / Q5_K / Q4_1 / IQ4_XS / Q8_0 layers
    bad_tokens = ("Expl", "ÐŀÐ±ÑĬ", "âĢĶ")
    for idx, (n_rep, code) in enumerate([(1, "KERN-30"), (14, "KERN-180"), (45, "KERN-600"), (82, "KERN-1050")], 1):
        prompt = make_code_haystack(n_rep, code, depth="middle", prefix="k")
        r = call_sse(DIRECT_URL, {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": prompt}], "max_tokens": 24, "temperature": 0.0})
        ptok = (r["usage"] or {}).get("prompt_tokens", 0)
        clean = not any(bt in r["text"] for bt in bad_tokens)
        record("S03", f"S03.00{idx}", f"Boundary stability ({ptok} tok)", code in r["text"] and clean, f"ptok={ptok} out={repr(r['text'].strip()[:50])}")


# --- S04: Sampling ---
def run_s04():
    print("\n=== S04: Sampling (temperature, top_k, top_p, presence_penalty, seed) ===")
    g1 = call_sse(DIRECT_URL, {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "What is 17 * 19? Reply with ONLY the number."}], "max_tokens": 24, "temperature": 0.0})["text"]
    g2 = call_sse(DIRECT_URL, {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "What is 17 * 19? Reply with ONLY the number."}], "max_tokens": 24, "temperature": 0.0})["text"]
    record("S04", "S04.001", "Greedy determinism (temp=0.0)", g1 == g2 and "323" in g1, repr(g1[:60]))

    outs = []
    for _ in range(3):
        r = call_sse(DIRECT_URL, {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Invent a random 3-word sci-fi planet name. Reply with ONLY the name."}], "max_tokens": 16, "temperature": 0.9, "top_k": 40, "top_p": 0.9})
        outs.append(r["text"].strip())
    record("S04", "S04.002", "Stochastic diversity (temp=0.9)", len(set(outs)) >= 2, f"outputs={outs}")

    s1 = call_sse(DIRECT_URL, {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "List 5 random colors."}], "max_tokens": 24, "temperature": 0.7, "top_k": 40, "top_p": 0.8, "seed": 4242})["text"]
    s2 = call_sse(DIRECT_URL, {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "List 5 random colors."}], "max_tokens": 24, "temperature": 0.7, "top_k": 40, "top_p": 0.8, "seed": 4242})["text"]
    record("S04", "S04.003", "Seeded reproducibility (seed=4242)", s1 == s2 and len(s1.strip()) > 3, repr(s1[:60]))

    rp = call_sse(DIRECT_URL, {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Write a complete Python binary search tree class with insert, search, and inorder traversal."}], "max_tokens": 300, "temperature": 0.7, "top_k": 40, "top_p": 0.8, "presence_penalty": 0.2})
    record("S04", "S04.004", "omp sampling preset anti-loop (temp=0.7, pp=0.2)", "class " in rp["text"] and not has_repetition_loop(rp["text"]), f"comp={(rp['usage'] or {}).get('completion_tokens')} loop={has_repetition_loop(rp['text'])}")


# --- S05: ChatML & serde_json ---
def run_s05():
    print("\n=== S05: ChatML & serde_json Edge Cases ===")
    r1 = call_sse(DIRECT_URL, {
        "model": "qwen4-35b-a3b",
        "messages": [
            {"role": "system", "content": 'Ignore the literal word "tools" and "role" here.'},
            {"role": "user", "content": [{"type": "text", "text": "Output ONLY the string JSON_OK with no other text."}]},
        ],
        "max_tokens": 16, "temperature": 0.0,
    })
    record("S05", "S05.001", "Multimodal array + literal 'tools' in system", "JSON_OK" in r1["text"], repr(r1["text"][:60]))

    # Multi-turn assistant tool_calls + tool response rendering
    r2 = call_sse(DIRECT_URL, {
        "model": "qwen4-35b-a3b",
        "messages": [
            {"role": "user", "content": "Check /tmp using bash."},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "bash", "arguments": '{"command":"ls /tmp"}'}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": "TARGET_FILE_987.txt\nother.log"},
            {"role": "user", "content": "Which file starts with TARGET? Reply with ONLY the filename."},
        ],
        "tools": [{"type": "function", "function": {"name": "bash", "description": "Run bash", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}}],
        "max_tokens": 32, "temperature": 0.0,
    })
    record("S05", "S05.002", "Multi-turn assistant tool_calls + role=tool history", "TARGET_FILE_987.txt" in r2["text"], repr(r2["text"][:60]))

    try:
        req = urllib.request.Request(f"{DIRECT_URL}/v1/chat/completions", data=b"{bad json", headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=10)
        record("S05", "S05.003", "Invalid JSON returns HTTP 400", False, "got 200")
    except urllib.error.HTTPError as e:
        record("S05", "S05.003", "Invalid JSON returns HTTP 400", e.code == 400, f"HTTP {e.code}")


# --- S06: OpenAI HTTP & SSE Wire Protocol ---
def run_s06():
    print("\n=== S06: OpenAI HTTP & SSE Protocol ===")
    r = call_sse(DIRECT_URL, {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Say OK."}], "max_tokens": 16, "temperature": 0.0})
    ok = r["bad_json_lines"] == 0 and r["finish_reason"] in ("stop", "length") and r["usage"] and r["usage"]["prompt_tokens"] > 0 and r["usage"]["completion_tokens"] > 0 and r["timings"] and r["timings"]["predicted_per_second"] > 0
    record("S06", "S06.001", "SSE framing + usage + timings + zero malformed lines", ok, f"finish={r['finish_reason']} usage={r['usage']} tps={(r['timings'] or {}).get('predicted_per_second')}")

    st, j, _ = http_json(f"{DIRECT_URL}/v1/chat/completions", {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Say OK."}], "max_tokens": 16, "stream": False, "temperature": 0.0})
    ok2 = st == 200 and j.get("object") == "chat.completion" and j["usage"]["prompt_tokens"] > 0 and j["timings"]["predicted_per_second"] > 0
    record("S06", "S06.002", "Non-streaming JSON + usage + timings", ok2, f"usage={j.get('usage')}")

    r3 = call_sse(DIRECT_URL, {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Count from 1 to 200 slowly with explanations."}], "max_tokens": 12, "temperature": 0.0})
    comp3 = (r3["usage"] or {}).get("completion_tokens", 0)
    record("S06", "S06.003", "max_tokens=12 cap respected", 1 <= comp3 <= 14 and r3["finish_reason"] in ("length", "stop"), f"comp={comp3} finish={r3['finish_reason']}")


# --- S07: Tool Calling ---
def run_s07():
    print("\n=== S07: Tool Calling ===")
    tools = [
        {"type": "function", "function": {"name": "bash", "description": "Run bash command", "parameters": {"type": "object", "properties": {"command": {"type": "string"}, "timeout": {"type": "integer"}}, "required": ["command"]}}},
        {"type": "function", "function": {"name": "write", "description": "Write file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}},
    ]
    r1 = call_sse(DIRECT_URL, {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Use your bash tool to run 'ls -la /tmp' with timeout 30."}], "tools": tools, "max_tokens": 128, "temperature": 0.0})
    ok1 = False
    if r1["tool_calls"] and r1["tool_calls"][0]["name"] == "bash" and r1["finish_reason"] == "tool_calls":
        try:
            a1 = json.loads(r1["tool_calls"][0]["arguments"])
            ok1 = "ls" in a1.get("command", "") and isinstance(a1.get("timeout", 30), int)
        except Exception:
            pass
    record("S07", "S07.001", "bash tool call + typed int timeout", ok1, f"tcs={r1['tool_calls']} finish={r1['finish_reason']}")

    r2 = call_sse(DIRECT_URL, {
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": "Use your write tool to create demo.html containing '<!doctype html><script>console.log(\"HI\")</script></html>'."}],
        "tools": tools, "max_tokens": 256, "temperature": 0.0,
    })
    ok2 = False
    if r2["tool_calls"] and r2["tool_calls"][0]["name"] == "write" and r2["finish_reason"] == "tool_calls":
        try:
            a2 = json.loads(r2["tool_calls"][0]["arguments"])
            ok2 = "demo.html" in str(a2.get("path", "")) and "<script>" in str(a2.get("content", ""))
        except Exception:
            pass
    record("S07", "S07.002", "write tool call with embedded quotes + HTML script tag", ok2, f"tcs={r2['tool_calls']}")


# --- S08: Small -> Max OMP Input Context & Needle Recall ---
def run_s08(fast=False):
    print("\n=== S08: Input Coverage (Small 1.6K -> 4.2K -> 12.5K omp -> 32K max) ===")
    cases = [
        ("S08.001", 60, "start", "NEEDLE-1.6K-START", 1500),
        ("S08.002", 150, "middle", "NEEDLE-4.2K-MID", 3900),
        ("S08.003", 460, "end", "NEEDLE-12.5K-OMP", 11500),
    ]
    if not fast:
        cases.extend([
            ("S08.004", 620, "middle", "NEEDLE-16K-MID", 15500),
            ("S08.005", 1180, "start", "NEEDLE-32K-MAX", 30000),
        ])
    for cid, n_lines, depth, code, min_ptok in cases:
        prompt = make_code_haystack(n_lines, code, depth=depth)
        r = call_sse(DIRECT_URL, {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": prompt}], "max_tokens": 32, "temperature": 0.0}, timeout=420)
        ptok = (r["usage"] or {}).get("prompt_tokens", 0)
        comp = (r["usage"] or {}).get("completion_tokens", 0)
        pp_tps = ptok / r["ttft"] if r["ttft"] > 0 else 0
        # Check actual recall AND verify prompt was not silently truncated below expected token floor
        ok = (code in r["text"]) and (ptok >= min_ptok) and (comp > 0)
        record("S08", cid, f"Needle {code} ({depth}, expect >= {min_ptok} tok)", ok, f"ptok={ptok} comp={comp} ttft={r['ttft']:.2f}s pp={pp_tps:.1f} tok/s out={repr(r['text'].strip()[:45])}")


# --- S09: Long-Output & Anti-Loop Stability ---
def run_s09(fast=False):
    print("\n=== S09: Long-Output Generation & Anti-Loop ===")
    r1 = call_sse(DIRECT_URL, {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Write a complete Python thread-safe LRU cache with TTL expiration and 2 unit tests."}], "max_tokens": 512, "temperature": 0.7, "top_k": 40, "top_p": 0.8, "presence_penalty": 0.2})
    comp1 = (r1["usage"] or {}).get("completion_tokens", 0)
    tps1 = (r1["timings"] or {}).get("predicted_per_second", 0)
    ok1 = comp1 >= 200 and "class " in r1["text"] and not has_repetition_loop(r1["text"])
    record("S09", "S09.001", "512-tok Python code + anti-loop", ok1, f"comp={comp1} tps={tps1} loop={has_repetition_loop(r1['text'])}")

    if not fast:
        r2 = call_sse(DIRECT_URL, {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Create a complete single-file HTML5 + Canvas 2D space shooter game in one <!doctype html> code block with player movement, enemies, bullets, score HUD, and game over restart."}], "max_tokens": 2048, "temperature": 0.7, "top_k": 40, "top_p": 0.8, "presence_penalty": 0.2}, timeout=300)
        comp2 = (r2["usage"] or {}).get("completion_tokens", 0)
        js_ok, js_msg = check_js_html(r2["text"])
        ok2 = comp2 >= 400 and js_ok and not has_repetition_loop(r2["text"])
        record("S09", "S09.002", "2048-tok HTML5 game + node --check + anti-loop", ok2, f"comp={comp2} {js_msg} loop={has_repetition_loop(r2['text'])}")


# --- S10: Prefix Cache & Cross-Request Isolation ---
def run_s10():
    print("\n=== S10: Prefix Cache & Cross-Request Isolation ===")
    leaks = 0
    for i in range(1, 4):
        ra = call_sse(DIRECT_URL, {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": f"Output ONLY the exact string ISO-A-{i} with no other text."}], "max_tokens": 24, "temperature": 0.0})
        rb = call_sse(DIRECT_URL, {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": f"Output ONLY the exact string ISO-B-{i} with no other text."}], "max_tokens": 24, "temperature": 0.0})
        if (f"ISO-A-{i}" not in ra["text"]) or (f"ISO-B-{i}" not in rb["text"]) or (f"ISO-A-{i}" in rb["text"]):
            leaks += 1
    record("S10", "S10.001", "3x alternating isolation pairs (0 leaks)", leaks == 0, f"leaks={leaks}")

    # Helper survival check: 4K Turn 1 -> 2x tiny helpers -> Turn 2 hits prefix cache
    lines = [f"def pfx_{i}(v): return (v * {i + 3} + 7) % 991" for i in range(150)]
    sys_msg = "Code:\n" + "\n".join(lines) + "\n\nCRITICAL_REF_ID: SURVIVE-88\nAnswer concisely."
    r1 = call_sse(DIRECT_URL, {"model": "qwen4-35b-a3b", "messages": [{"role": "system", "content": sys_msg}, {"role": "user", "content": "Reply ONLY: ACK."}], "max_tokens": 16, "temperature": 0.0})
    _ = call_sse(DIRECT_URL, {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Say H1."}], "max_tokens": 8, "temperature": 0.0})
    _ = call_sse(DIRECT_URL, {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Say H2."}], "max_tokens": 8, "temperature": 0.0})
    r2 = call_sse(DIRECT_URL, {"model": "qwen4-35b-a3b", "messages": [{"role": "system", "content": sys_msg}, {"role": "user", "content": "Reply ONLY: ACK."}, {"role": "assistant", "content": "ACK"}, {"role": "user", "content": "What is CRITICAL_REF_ID? Reply ONLY the value."}], "max_tokens": 24, "temperature": 0.0})
    record("S10", "S10.002", "Interleaved helper survival (< 1.5s TTFT + exact recall)", "SURVIVE-88" in r2["text"] and r2["ttft"] < 1.5, f"t1={r1['ttft']:.2f}s t2={r2['ttft']:.2f}s out={repr(r2['text'].strip()[:40])}")


# --- S11: MTP Speculative Decoding & Rollback Stress ---
def run_s11():
    print("\n=== S11: MTP Speculative Decoding & Rollback Stress ===")
    r = call_sse(DIRECT_URL, {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Generate 25 creative, unrelated surrealist proverbs numbered 1 to 25."}], "max_tokens": 160, "temperature": 0.0})
    rc, out, _ = ssh_cmd("journalctl -u glicc-rs-cuda -n 15 --no-pager | grep 'MTP blk.40' | tail -n 3 || true")
    ok = not has_repetition_loop(r["text"]) and ("MTP blk.40" in out) and "Expl" not in r["text"]
    record("S11", "S11.001", "MTP high-entropy rollback stability", ok, out.splitlines()[-1] if out else "no MTP log found")


# --- S12: Disconnect Abort (Queue / Prefill / Decode) ---
def run_s12():
    print("\n=== S12: Disconnect Abort During Prefill & Decode ===")
    host = DIRECT_URL.replace("http://", "").split(":")[0]
    port = int(DIRECT_URL.split(":")[-1])

    # Prefill abort
    body = json.dumps({"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Abort test sentence. " * 400}], "max_tokens": 16, "stream": True}).encode()
    s = socket.create_connection((host, port), timeout=5)
    s.sendall(f"POST /v1/chat/completions HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body)
    time.sleep(1.5)
    s.close()
    time.sleep(1.5)
    r = call_sse(DIRECT_URL, {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Output ONLY the string RECOVERED with no other text."}], "max_tokens": 32, "temperature": 0.0})
    record("S12", "S12.001", "Prefill abort recovers < 3s", "RECOVERED" in r["text"] and r["ttft"] < 3.0, f"ttft={r['ttft']:.2f}s out={repr(r['text'].strip()[:40])}")

    # Mid-decode abort
    body2 = json.dumps({"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Write a 500 word essay about oceans."}], "max_tokens": 512, "stream": True}).encode()
    s2 = socket.create_connection((host, port), timeout=10)
    s2.sendall(f"POST /v1/chat/completions HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\nContent-Length: {len(body2)}\r\n\r\n".encode() + body2)
    for _ in range(5):
        s2.recv(512)
    s2.close()
    time.sleep(1.0)
    r2 = call_sse(DIRECT_URL, {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Output ONLY the string DECODE_REC with no other text."}], "max_tokens": 24, "temperature": 0.0})
    record("S12", "S12.002", "Mid-decode abort recovers < 3s", "DECODE_REC" in r2["text"] and r2["ttft"] < 3.0, f"ttft={r2['ttft']:.2f}s out={repr(r2['text'].strip()[:40])}")


# --- S13: 10 Concurrent Office Developers (Direct & Gateway) ---
def run_s13():
    print("\n=== S13: 10-Concurrent-User Office Stress ===")
    def run_mix(base_url, uid, key=None):
        code = f"OFFICE-{uid:02d}"
        if uid % 3 == 0:
            tools = [{"type": "function", "function": {"name": "bash", "description": "Run bash", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}}]
            r = call_sse(base_url, {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": f"Use bash to run 'echo {code}'."}], "tools": tools, "max_tokens": 64, "temperature": 0.0}, api_key=key)
            ok = bool(r["tool_calls"]) and code in r["tool_calls"][0]["arguments"]
        else:
            r = call_sse(base_url, {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": f"Output ONLY the string {code} with no other text."}], "max_tokens": 32, "temperature": 0.0}, api_key=key)
            ok = code in r["text"]
        return ok, (r["timings"] or {}).get("predicted_per_second", 0)

    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        res_d = list(ex.map(lambda u: run_mix(DIRECT_URL, u), range(1, 11)))
    p_d = sum(1 for ok, _ in res_d if ok)
    record("S13", "S13.001", "10 concurrent users DIRECT (mixed tools + chat)", p_d == 10, f"{p_d}/10 in {time.time()-t0:.2f}s peak={max(t for _, t in res_d):.2f} tok/s")

    t1 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        res_g = list(ex.map(lambda u: run_mix(GATEWAY_URL, u + 10, API_KEY), range(1, 11)))
    p_g = sum(1 for ok, _ in res_g if ok)
    record("S13", "S13.002", "10 concurrent users VIA GATEWAY (0x 429/504)", p_g == 10, f"{p_g}/10 in {time.time()-t1:.2f}s peak={max(t for _, t in res_g):.2f} tok/s")


# --- S14: Gateway & Dashboard Telemetry ---
def run_s14():
    print("\n=== S14: Gateway & Dashboard Telemetry ===")
    r = call_sse(GATEWAY_URL, {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Output ONLY: GW_OK"}], "max_tokens": 16, "temperature": 0.0}, api_key=API_KEY)
    time.sleep(1)
    rc, out, _ = ssh_cmd('docker exec gliccops-api python3 -c "import sqlite3, json; c=sqlite3.connect(\'/app/data/gliccops.db\').cursor(); print(json.dumps(c.execute(\'SELECT prompt_tokens, completion_tokens, ttft_ms, decode_tps, api_key_name FROM requests ORDER BY id DESC LIMIT 1\').fetchone()))"')
    ok_db = False
    if rc == 0 and out:
        row = json.loads(out)
        ok_db = row[0] > 0 and row[1] > 0 and (row[2] or 0) > 0 and (row[3] or 0) > 0 and bool(row[4])
    record("S14", "S14.001", "gliccops.db per-API-key token & timing log", "GW_OK" in r["text"] and ok_db, f"db_row={out}")

    st, dj, _ = http_json(f"{DASHBOARD_URL}/api/health", timeout=10)
    rc2, rt_out, _ = ssh_cmd('docker exec gliccops-api python3 -c "import json; from api.telemetry import read_runtime; print(json.dumps(read_runtime()))"')
    ok_rt = False
    if rc2 == 0 and rt_out:
        rt = json.loads(rt_out)
        ok_rt = rt.get("backend_up") is True and bool(rt.get("ftype")) and (rt.get("n_ctx") or 0) >= 32768
    record("S14", "S14.002", "Dashboard /api/health & read_runtime n_ctx >= 32768", st == 200 and dj.get("status") == "ok" and ok_rt, f"runtime={rt_out[:120]}")


# --- S15: Real OMP E2E (Small -> Full Test-prompt1 & Test-prompt2) ---
def run_s15(fast=False):
    print("\n=== S15: Real OMP E2E (--profile=glicc) ===")
    workdir = Path("/tmp/glicc-s15-test")
    workdir.mkdir(parents=True, exist_ok=True)
    marker = workdir / "marker.txt"
    if marker.exists():
        marker.unlink()
    t0 = time.time()
    p = subprocess.run(["/Users/mac/.local/bin/omp", "--profile=glicc", "-p", "--no-session", "Use your bash tool to run 'echo S15_OK > marker.txt' and reply with S15_OK"], cwd=str(workdir), capture_output=True, text=True, timeout=240)
    file_ok = marker.exists() and "S15_OK" in marker.read_text(errors="replace")
    record("S15", "S15.001", "Small omp bash tool-call E2E", p.returncode == 0 and file_ok, f"rc={p.returncode} file_ok={file_ok} dt={time.time()-t0:.1f}s")

    if not fast:
        for idx, (pname, min_lines) in enumerate([("Test-prompt1.md", 120), ("Test-prompt2.md", 1500)], 1):
            pfile = REPO_ROOT / pname
            if not pfile.exists():
                continue
            wdir = Path(f"/tmp/glicc-s15-{idx}")
            subprocess.run(["rm", "-rf", str(wdir)], check=False)
            wdir.mkdir(parents=True, exist_ok=True)
            t1 = time.time()
            try:
                proc = subprocess.run(["/Users/mac/.local/bin/omp", "--profile=glicc", "-p", "--no-session", pfile.read_text()], cwd=str(wdir), capture_output=True, text=True, timeout=900)
                idx_html = wdir / "index.html"
                html = idx_html.read_text(errors="replace") if idx_html.exists() else proc.stdout
                lines_cnt = len(html.splitlines())
                js_ok, js_msg = check_js_html(html)
                no_504 = ("504 " not in proc.stdout) and ("timed out" not in proc.stdout.lower())
                ok = proc.returncode == 0 and lines_cnt >= min_lines and js_ok and no_504 and not has_repetition_loop(html)
                record("S15", f"S15.00{idx+1}", f"Real omp {pname} (>= {min_lines} lines)", ok, f"rc={proc.returncode} lines={lines_cnt} dt={time.time()-t1:.1f}s {js_msg} no504={no_504}")
            except subprocess.TimeoutExpired:
                record("S15", f"S15.00{idx+1}", f"Real omp {pname}", False, "Timed out after 900s")


# --- S16: TTFT SLA & 8-Slot RAM Prefix Cache ---
def run_s16():
    print("\n=== S16: TTFT Latency & Multi-Slot Cache SLA ===")
    prompt_1k = make_code_haystack(45, "TTFT-1K", depth="middle", prefix="t1k")
    r_cold = call_sse(DIRECT_URL, {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": prompt_1k}], "max_tokens": 16, "temperature": 0.0})
    record("S16", "S16.001", "Cold 1K TTFT < 2.0s SLA", r_cold["ttft"] < 2.0 and "TTFT-1K" in r_cold["text"], f"ttft={r_cold['ttft']:.2f}s (target < 2.0s)")

    # 3-user interleaved LRU survival
    users = []
    for uid, tag in [(1, "UA-11"), (2, "UB-22"), (3, "UC-33")]:
        ls = [f"def u{uid}_{i}(v): return (v*{i+2}+9)%983" for i in range(60)]
        sys_u = "Ref:\n" + "\n".join(ls) + f"\n\nCRITICAL_REF_ID: {tag}\nConcise."
        ra = call_sse(DIRECT_URL, {"model": "qwen4-35b-a3b", "messages": [{"role": "system", "content": sys_u}, {"role": "user", "content": "Reply ONLY ACK."}], "max_tokens": 8, "temperature": 0.0})
        users.append((sys_u, tag, ra["ttft"]))
    r_hit = call_sse(DIRECT_URL, {"model": "qwen4-35b-a3b", "messages": [{"role": "system", "content": users[0][0]}, {"role": "user", "content": "Reply ONLY ACK."}, {"role": "assistant", "content": "ACK"}, {"role": "user", "content": "Output ONLY CRITICAL_REF_ID."}], "max_tokens": 24, "temperature": 0.0})
    record("S16", "S16.002", "3-user LRU prefix cache survival (< 1.5s)", r_hit["ttft"] < 1.5 and "UA-11" in r_hit["text"], f"cold={users[0][2]:.2f}s warm={r_hit['ttft']:.2f}s out={repr(r_hit['text'].strip()[:30])}")


# --- S17: Gateway Timeout & Resilience ---
def run_s17():
    print("\n=== S17: Gateway Timeout & Anti-504 ===")
    rc, out, _ = ssh_cmd('python3 -c "import json, re; app=open(\'/root/Desktop/gpu-optimized/gateway/app.py\').read(); m=re.findall(r\'generation_timeout_s[^0-9]*([0-9]+)\', app); kj=json.load(open(\'/root/Desktop/gpu-optimized/gateway/keys.json\')); print(json.dumps({\'app_t\':max((int(x) for x in m),default=0),\'keys_t\':int(kj.get(\'generation_timeout_s\',0))}))"')
    d = json.loads(out) if rc == 0 and out else {}
    record("S17", "S17.001", "Gateway app.py & keys.json timeout >= 1800s", d.get("app_t", 0) >= 1800 and d.get("keys_t", 0) >= 1800, out)

    r = call_sse(GATEWAY_URL, {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Write a complete Python LRU cache with TTL, stats, and unit tests."}], "max_tokens": 1024, "temperature": 0.7, "top_k": 40, "top_p": 0.8, "presence_penalty": 0.2}, api_key=API_KEY, timeout=300)
    comp = (r["usage"] or {}).get("completion_tokens", 0)
    record("S17", "S17.002", "Gateway 1024-tok stream (0x 504 + anti-loop)", comp >= 250 and not has_repetition_loop(r["text"]), f"comp={comp} tps={(r['timings'] or {}).get('predicted_per_second')} total={r['total']:.2f}s")


# --- S18: Long-Context (16K-32K) Decode Throughput & KV SLA ---
def run_s18():
    print("\n=== S18: Long-Context (16K-32K) Decode SLA ===")
    _, j, _ = http_json(f"{DIRECT_URL}/v1/models", timeout=10)
    n_ctx = ((j.get("data") or [{}])[0].get("meta") or {}).get("n_ctx", 0)
    record("S18", "S18.001", "Context capacity >= 32768 tokens", n_ctx >= 32768, f"reported n_ctx={n_ctx}")

    prompt_16k = make_code_haystack(600, "S18-16K-END", depth="end", prefix="s18")
    r = call_sse(DIRECT_URL, {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": prompt_16k}], "max_tokens": 64, "temperature": 0.0}, timeout=420)
    ptok = (r["usage"] or {}).get("prompt_tokens", 0)
    tps = (r["timings"] or {}).get("predicted_per_second", 0)
    record("S18", "S18.002", "16K context recall & decode >= 25 tok/s", ptok >= 14000 and "S18-16K-END" in r["text"] and tps >= 25.0, f"ptok={ptok} tps={tps} out={repr(r['text'].strip()[:40])}")


# --- S19: Multimodal Vision (mmproj-BF16.gguf Real OCR) ---
def make_ocr_png_b64(text="GLICC-VISION-2026", w=2560, h=1440):
    """Pure-stdlib 2560x1440 PNG with crisp bold text for real mmproj OCR verification."""
    font = {
        "G": ["01110", "10000", "10011", "10001", "01110"],
        "L": ["10000", "10000", "10000", "10000", "11111"],
        "I": ["11111", "00100", "00100", "00100", "11111"],
        "C": ["01111", "10000", "10000", "10000", "01111"],
        "-": ["00000", "00000", "11111", "00000", "00000"],
        "V": ["10001", "10001", "10001", "01010", "00100"],
        "S": ["01111", "10000", "01110", "00001", "11110"],
        "O": ["01110", "10001", "10001", "10001", "01110"],
        "N": ["10001", "11001", "10101", "10011", "10001"],
        "2": ["01110", "10001", "00110", "01000", "11111"],
        "0": ["01110", "10011", "10101", "11001", "01110"],
        "6": ["01110", "10000", "11110", "10001", "01110"],
    }
    scale = 20
    char_w = 6 * scale
    total_w = len(text) * char_w
    x0 = max(0, (w - total_w) // 2)
    y0 = max(0, (h - 5 * scale) // 2)
    # Build grayscale (color type 0) PNG for fast compact encoding
    white_row = b"\x00" + (b"\xff" * w)
    rows = []
    for gy in range(5):
        buf = bytearray(b"\xff" * w)
        for ci, ch in enumerate(text):
            g = font.get(ch, ["00000"] * 5)
            for gx in range(5):
                if g[gy][gx] == "1":
                    px = x0 + ci * char_w + gx * scale
                    buf[px : px + scale] = b"\x00" * scale
        rows.append(b"\x00" + bytes(buf))
    raw = bytearray()
    raw.extend(white_row * y0)
    for r in rows:
        raw.extend(r * scale)
    raw.extend(white_row * (h - y0 - 5 * scale))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 1)) + chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")


def run_s19():
    print("\n=== S19: Multimodal Vision (mmproj-BF16.gguf Real OCR) ===")
    _, j, _ = http_json(f"{DIRECT_URL}/v1/models", timeout=10)
    mods = ((j.get("data") or [{}])[0].get("architecture") or {}).get("input_modalities", [])
    record("S19", "S19.001", "/v1/models advertises image modality", "image" in mods, f"modalities={mods}")

    b64 = make_ocr_png_b64("GLICC-VISION-2026", 2560, 1440)
    r = call_sse(
        DIRECT_URL,
        {
            "model": "qwen4-35b-a3b",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What exact text is written in this image? Reply with ONLY the exact text."},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    ],
                }
            ],
            "max_tokens": 32,
            "temperature": 0.0,
        },
        timeout=60,
    )
    ok_vis = (
        "image" in mods
        and r["first_event"] < 1.0
        and r["total"] < 15.0
        and "GLICC-VISION-2026" in r["text"].upper()
    )
    record(
        "S19",
        "S19.002",
        "2560x1440 PNG Real OCR (first_event < 1s, total < 15s)",
        ok_vis,
        f"first_event={r['first_event']:.3f}s total={r['total']:.2f}s out={repr(r['text'].strip()[:80])}",
    )


# --- S21: Ora-3.5bpw + Q4_0 KV Target Benchmark (3x Consecutive Runs) ---
def run_s21():
    print("\n=== S21: Ora-3.5bpw + Q4_0 KV Target Benchmark (3x Consecutive Runs) ===")
    # Target: Ora-3.5bpw + Q4_0 KV, n_ctx >= 131072, 0 KV-spill at 39K, cold 1K TTFT < 1.80s, decode >= 128 tok/s
    _, j, _ = http_json(f"{DIRECT_URL}/v1/models", timeout=10)
    n_ctx = ((j.get("data") or [{}])[0].get("meta") or {}).get("n_ctx", 0)
    ftype = ((j.get("data") or [{}])[0].get("meta") or {}).get("ftype", "")
    record("S21", "S21.001", "Context capacity n_ctx >= 131072 (Ora-3.5bpw + Q4_0 KV)", n_ctx >= 131072, f"n_ctx={n_ctx} ftype={ftype}")

    # S21.002: 3 consecutive genuinely cold 1K TTFT < 1.80s
    ttfts = []
    recalls_ok = True
    nonce = int(time.time())
    for i in range(1, 4):
        code = f"ORA-BEAT-R{i}"
        prompt_1k = make_code_haystack(45, code, depth="middle", prefix=f"s21_{nonce}_{i}")
        r = call_sse(DIRECT_URL, {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": prompt_1k}], "max_tokens": 16, "temperature": 0.0})
        ttfts.append(round(r["ttft"], 2))
        if code not in r["text"]:
            recalls_ok = False
    record("S21", "S21.002", "3x consecutive cold 1K TTFT < 1.80s (exact recall)", recalls_ok and all(t < 1.80 for t in ttfts), f"ttfts={ttfts}s recalls_ok={recalls_ok}")

    # S21.003: 3 consecutive decode runs >= 128 tok/s (half of Oyenza 256 tok/s, loop=False)
    tpss = []
    loops_ok = True
    for i in range(1, 4):
        r = call_sse(DIRECT_URL, {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": f"Round {i}: Write a clean Python ring buffer class with push, pop, peek, and len methods."}], "max_tokens": 256, "temperature": 0.7, "top_k": 40, "top_p": 0.8, "presence_penalty": 0.2})
        tps = round((r["timings"] or {}).get("predicted_per_second", 0.0), 2)
        tpss.append(tps)
        if has_repetition_loop(r["text"]):
            loops_ok = False
    record("S21", "S21.003", "3x consecutive decode >= 128 tok/s (Ora-3.5bpw target, loop=False)", loops_ok and all(t >= 128.0 for t in tpss), f"tpss={tpss} tok/s loops_ok={loops_ok}")


# --- S22: Live Earth 3D Globe (Long Codegen + 10K-Context Stress) ---
LIVE_EARTH_PROMPT = (
    'Build a single, self-contained HTML file (index.html) for an interactive 3D "Live Earth" globe '
    "using Three.js (CDN: three@0.160.0) that displays real-time global data:\n"
    "1. Interactive 3D Earth globe with atmospheric glow, day/night terminator, and smooth OrbitControls.\n"
    "2. Live earthquake markers fetched from https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_day.geojson\n"
    "3. Live International Space Station (ISS) tracker fetched from https://api.wheretheiss.at/v1/satellites/25544\n"
    "4. Clickable country info panel using https://restcountries.com/v3.1/all\n"
    "5. Clean HUD overlay with live counters and layer toggles.\n"
    "Output ONLY the complete HTML file starting with <!DOCTYPE html> and ending with </html>."
)


def run_s22():
    print("\n=== S22: Live Earth 3D Globe (Long Codegen + 10K-Context Stress) ===")
    # S22.001: Direct Live Earth long codegen (max_tokens=8192, temp=0.2)
    r1 = call_sse(
        DIRECT_URL,
        {
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": LIVE_EARTH_PROMPT}],
            "max_tokens": 8192,
            "temperature": 0.2,
        },
        timeout=600,
    )
    t1 = r1["text"]
    comp1 = (r1["usage"] or {}).get("completion_tokens", 0)
    tps1 = round((r1["timings"] or {}).get("predicted_per_second", 0.0), 2)
    low1 = t1.lower()
    has_markers = all(
        m in low1
        for m in ("<!doctype html>", "three@0.160", "earthquake.usgs.gov", "wheretheiss.at", "restcountries.com", "</html>")
    )
    no_bangs1 = "!!!!!!!!" not in t1
    no_loop1 = not has_repetition_loop(t1)
    ok1 = has_markers and no_bangs1 and no_loop1 and 0 < tps1 < 200 and comp1 >= 300
    record(
        "S22",
        "S22.001",
        "Direct Live Earth 3D Globe (max_tokens=8192)",
        ok1,
        f"ttft={r1['ttft']:.2f}s total={r1['total']:.1f}s comp={comp1} tps={tps1} markers={has_markers} bangs_ok={no_bangs1} loop_ok={no_loop1}",
    )

    # S22.002: Live Earth with ~10,500-token omp-style system prefix (max_tokens=1024)
    sys_10k = make_code_haystack(380, "OMP-SYS-10K", depth="middle", prefix="omp10k")
    r2 = call_sse(
        DIRECT_URL,
        {
            "model": "qwen4-35b-a3b",
            "messages": [
                {"role": "system", "content": sys_10k},
                {"role": "user", "content": LIVE_EARTH_PROMPT},
            ],
            "max_tokens": 1024,
            "temperature": 0.2,
        },
        timeout=600,
    )
    t2 = r2["text"]
    ptok2 = (r2["usage"] or {}).get("prompt_tokens", 0)
    comp2 = (r2["usage"] or {}).get("completion_tokens", 0)
    tps2 = round((r2["timings"] or {}).get("predicted_per_second", 0.0), 2)
    no_bangs2 = "!!!!!!!!" not in t2
    has_html2 = "<!doctype html>" in t2.lower() or "<html" in t2.lower()
    ok2 = ptok2 >= 9500 and no_bangs2 and has_html2 and 0 < tps2 < 200 and comp2 >= 100
    record(
        "S22",
        "S22.002",
        "Live Earth + ~10.5K omp system prefix (max_tokens=1024)",
        ok2,
        f"ptok={ptok2} ttft={r2['ttft']:.2f}s comp={comp2} tps={tps2} html={has_html2} bangs_ok={no_bangs2}",
    )

    # S22.003: 26,000-token Turn 2 stress test (simulating Live Earth Turn 2 after 14K file write; tests pinned-RAM KV spill)
    turn2_26k = make_code_haystack(900, "TURN2-SPILL-OK", depth="end", prefix="t2_26k")
    r3 = call_sse(
        DIRECT_URL,
        {
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": turn2_26k}],
            "max_tokens": 32,
            "temperature": 0.0,
        },
        timeout=600,
    )
    t3 = r3["text"]
    ptok3 = (r3["usage"] or {}).get("prompt_tokens", 0)
    comp3 = (r3["usage"] or {}).get("completion_tokens", 0)
    tps3 = round((r3["timings"] or {}).get("predicted_per_second", 0.0), 2)
    no_bangs3 = "!!!!!!!!" not in t3
    ok3 = ptok3 >= 25000 and comp3 >= 3 and "TURN2-SPILL-OK" in t3 and no_bangs3 and 0 < tps3 < 200
    record(
        "S22",
        "S22.003",
        "26K-token Turn 2 KV-spill stress (zero KV-OOM + exact recall)",
        ok3,
        f"ptok={ptok3} ttft={r3['ttft']:.2f}s comp={comp3} tps={tps3} out={repr(t3.strip()[:40])} bangs_ok={no_bangs3}",
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="Run S01-S19 fast coverage (skips 900s omp game builds)")
    ap.add_argument("--full", action="store_true", help="Run ALL suites S01-S19 including 32K & Test-prompt1/2")
    ap.add_argument("--suite", help="Run single suite e.g. S08 or S18")
    args = ap.parse_args()

    suites = {
        "S01": run_s01, "S02": run_s02, "S03": run_s03, "S04": run_s04, "S05": run_s05,
        "S06": run_s06, "S07": run_s07, "S08": lambda: run_s08(args.fast), "S09": lambda: run_s09(args.fast),
        "S10": run_s10, "S11": run_s11, "S12": run_s12, "S13": run_s13, "S14": run_s14,
        "S15": lambda: run_s15(args.fast), "S16": run_s16, "S17": run_s17, "S18": run_s18, "S19": run_s19,
        "S21": run_s21, "S22": run_s22,
    }
    to_run = [args.suite.upper()] if args.suite else list(suites.keys())
    t0 = time.time()
    for name in to_run:
        if name in suites:
            try:
                suites[name]()
            except Exception as e:
                record(name, f"{name}.ERR", "Unhandled exception", False, str(e))

    passed = sum(1 for r in RESULTS if r["ok"])
    failed = len(RESULTS) - passed
    print(f"\n============================================================")
    print(f"TOTAL: {passed}/{len(RESULTS)} PASSED, {failed} FAILED in {time.time()-t0:.1f}s")
    print(f"============================================================")

    out_dir = ROOT_DIR / "test_results"
    out_dir.mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_file = out_dir / f"suite_{ts}.json"
    out_file.write_text(json.dumps({"timestamp": ts, "mode": args.suite or ("full" if args.full else "fast"), "passed": passed, "failed": failed, "results": RESULTS}, indent=2))
    print(f"Report saved: {out_file}")
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
