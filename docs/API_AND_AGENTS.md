# OpenAI SDK & Agentic Harness Integration Guide

`glicc-rs-cuda` (behind `glicc-gateway-rs`) exposes two OpenAI-compatible routes tailored to different workloads:

| Route | Lane | Timeout | Default `max_tokens` | Recommended Clients |
| :--- | :--- | :--- | :--- | :--- |
| `/v1` | **OpenAI SDK Fast Lane** (priority queue) | `300s` | `4096` (if omitted) | `curl`, Python `openai`, Node.js SDK, `/v1/completions` & `/v1/chat/completions` |
| `/agentic/v1` | **Agentic Long Context** (`32K` ctx) | `1800s` | Caller-preserved | `omp` (`oh-my-pi`), `opencode`, multi-turn coding agents |

---

## 1. OpenAI SDK (`/v1`)

### Python (`openai`)
```python
import os
from openai import OpenAI

client = OpenAI(
    base_url=os.environ.get("GLICC_BASE_URL", "http://127.0.0.1:8081/v1"),
    api_key=os.environ["GLICC_API_KEY"],
)

stream = client.chat.completions.create(
    model="muse-glimmer-1.5",
    messages=[{"role": "user", "content": "Explain Split-K FlashDecoding in 3 bullets."}],
    stream=True,
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

### Node.js (`openai`)
```js
import OpenAI from "openai";

const client = new OpenAI({
  baseURL: process.env.GLICC_BASE_URL ?? "http://127.0.0.1:8081/v1",
  apiKey: process.env.GLICC_API_KEY,
});

const res = await client.chat.completions.create({
  model: "muse-glimmer-1.5",
  messages: [{ role: "user", content: "Hello from Node.js!" }],
});
console.log(res.choices[0].message.content);
```

---

## 2. Agentic Coding Harnesses (`/agentic/v1`)

### `opencode` (`~/.config/opencode/opencode.jsonc`)
```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "glicc/muse-glimmer-1.5",
  "provider": {
    "glicc": {
      "npm": "@ai-sdk/openai-compatible",
      "options": {
        "baseURL": "http://127.0.0.1:8081/agentic/v1",
        "apiKey": "{env:GLICC_API_KEY}"
      },
      "models": {
        "muse-glimmer-1.5": {
          "name": "Muse-Glimmer-1.5 30B TP=3 (Glicc)",
          "limit": { "context": 32768, "output": 16384 },
          "reasoning": true,
          "tool_call": true
        }
      }
    }
  }
}
```

### `omp` (`~/.omp/agent/models.yml`)
```yaml
providers:
  glicc:
    baseUrl: "http://127.0.0.1:8081/agentic/v1"
    api: "openai-completions"
    apiKey: "${GLICC_API_KEY}"
    models:
      - id: "muse-glimmer-1.5"
        name: "Muse-Glimmer-1.5 30B TP=3 (Glicc)"
        reasoning: true
        supportsTools: true
        contextWindow: 32768
        maxTokens: 32768
```

### Agentic Safeguards Built Into `glicc-serve`
- **Native Rust `MiniJinja` GGUF `tokenizer.chat_template`**: Compiles and renders the embedded GGUF Jinja template directly in Rust (`minijinja` + `pycompat`), deserializing string `tool_call.function.arguments` into JSON objects and sanitizing broken empty historical turns.
- **On-GPU `[MUSE-SELF-GUARD]`**: Intercepts premature `<|eot|>` inside private `to=self` reasoning and transitions cleanly into `to=user` / `to=<tool>`.
- **8-Slot Pinned Host-RAM KV Snapshots (`42.7 ms` 10K restore)**: Concurrent 3-GPU `cudaHostAllocPortable` DMA protects interactive agent turns from background summary/title jobs (`0.83–1.33s` warm 10K turns).
- **Incremental `delta.reasoning_content` & `delta.tool_calls` SSE streaming**: Streams thoughts and tool arguments live while `[ToolLoopGuard]` breaks duplicate tool loops.
