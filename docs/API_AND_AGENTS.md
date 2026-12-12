# OpenAI SDK & Agentic Harness Integration Guide

`glicc-rs-cuda` (behind `glicc-gateway-rs`) exposes two OpenAI-compatible routes tailored to different workloads:

| Route | Lane | Timeout | Default `max_tokens` | Recommended Clients |
| :--- | :--- | :--- | :--- | :--- |
| `/v1` | **OpenAI SDK Fast Lane** (priority queue) | `300s` | `4096` (if omitted) | `curl`, Python `openai`, Node.js SDK, chatbots |
| `/agentic/v1` | **Agentic Long Context** (`262K` ctx) | `1800s` | Caller-preserved | `omp` (`oh-my-pi`), `opencode`, multi-turn coding agents |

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
    model="qwen4-35b-a3b",
    messages=[{"role": "user", "content": "Explain CUDA __dp4a in 3 bullets."}],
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
  model: "qwen4-35b-a3b",
  messages: [{ role: "user", content: "Hello from Node.js!" }],
});
console.log(res.choices[0].message.content);
```

---

## 2. Agentic Coding Harnesses (`/agentic/v1`)

### `omp` (`~/.omp/agent/models.yml`)
```yaml
providers:
  glicc:
    baseUrl: "http://127.0.0.1:8081/agentic/v1"
    api: "openai-completions"
    apiKey: "${GLICC_API_KEY}"
    models:
      - id: "qwen4-35b-a3b"
        name: "Qwen4-35B-A3B (262K)"
        contextWindow: 262144
        maxTokens: 32768
```

### `opencode` (`opencode.json`)
```json
{
  "provider": {
    "glicc": {
      "npm": "@ai-sdk/openai-compatible",
      "options": {
        "baseURL": "http://127.0.0.1:8081/agentic/v1",
        "apiKey": "{env:GLICC_API_KEY}"
      },
      "models": {
        "qwen4-35b-a3b": {
          "name": "Qwen4-35B-A3B (262K)",
          "limit": { "context": 262144, "output": 32768 }
        }
      }
    }
  }
}
```

### Agentic Safeguards Built Into `glicc-serve`
- **Incremental `delta.tool_calls` SSE streaming**: Emits tool headers immediately and streams arguments continuously so reverse proxies never drop long `write` calls.
- **XML tool-name sanitization**: Automatically repairs minor tag typos (`<fuction=bash>` → `bash`) and validates every tool name against the request's declared `tools` list.
- **`[ToolLoopGuard]`**: Detects exact `2×` and period-2 `>= 3×` near-duplicate tool loops across the last 4 assistant turns and nudges the model to emit the final answer.
- **`HTTP 400 context_length_exceeded`**: Returned cleanly when a prompt exceeds `n_ctx` so `omp` / `opencode` automatically compact conversation history.
