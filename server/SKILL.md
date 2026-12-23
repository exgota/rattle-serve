---
name: rattle-serve
description: Run a local OpenAI-compatible LLM server on CPU with rattle-serve, a proved static binary. Use when the user wants a local model endpoint, wants to point the OpenAI SDK at a GGUF model on this machine, or asks to verify the rattle-serve proof receipt.
---

# rattle-serve

One static x86-64 Linux binary that serves a GGUF model over the OpenAI HTTP API. Release v0.7. The server never runs tools. It returns tool calls and you execute them.

## Install and verify

```sh
command -v rattle-serve || curl -fsSL https://github.com/exgota/rattle-serve/releases/download/v0.7/install.sh | sh
rattle-serve --verify
```

`--verify` must print two `ok sha256` lines and `byte-identical to ... .verdict`. It checks the installed executable and `.verdict` against the local copy of the downloaded `SHA256SUMS` release manifest and compares their bytes. It does not rerun the AnTT proof or independently authenticate the manifest or publisher. If it fails, stop and tell the user.

## Start

Only `llama`, `qwen2` and `qwen3` GGUF architectures can load, using F32, Q4_0, Q4_1, Q8_0, Q4_K, Q5_K or Q6_K tensors (1D vector tensors must be F32; F16 and BF16 models are rejected). For `/v1/chat/completions`, `tokenizer.chat_template` must match one of six exact (byte length, FNV-1a) pairs, two per architecture. The tokenizer markers and special token IDs must also match. An otherwise supported model with a missing or unrecognized template starts normally, but chat returns HTTP 400. `/v1/completions` encodes the prompt directly without a chat template.

```sh
rattle-serve --model /path/to/model.gguf --port 8080 -t 4 -np 1 -c 4096 &
until curl -fsS http://127.0.0.1:8080/health >/dev/null; do sleep 1; done
curl -fsS http://127.0.0.1:8080/v1/models
```

| Flag | Meaning |
|---|---|
| `--model PATH` | GGUF file. The user supplies it. Weights are not bundled. |
| `--port N` | default 8080. |
| `--host ADDRESS` | numeric IP address only, default `127.0.0.1`. Hostnames such as `localhost` are rejected. |
| `-t N` | 1 to 8 threads. Use the physical core count, capped at 8 (values above 8 exit with an error). |
| `-np N` | 1 to 8 parallel slots, one per concurrent request. |
| `-c N` | 1 to 32768 context tokens per slot. |
| `--alias NAME` | model ID in `/v1/models`, 1 to 128 UTF-8 bytes. Read the id from there. |
| `--api-key TOKEN` | require `Authorization: Bearer TOKEN`. |

It has no TLS and no rate limiting. Keep it on loopback unless the user asks otherwise. On Linux x86-64 without AVX-512 VNNI, v3 runs natively using 21 proved AVX2 assembly kernels. On Intel Macs the launcher runs v3 directly in Docker. On Apple Silicon and Linux on ARM it defaults to QEMU, which adds emulation overhead and is much slower than native Linux.

## OpenAI SDK

If omitted, `max_tokens` defaults to `128`, `temperature` defaults to `0`, and `seed` draws from OS entropy when `temperature > 0` (pass an explicit `seed` for repeatable sampling). Supports the `developer` role, text content-part arrays (joined with `\n`), `response_format` (`json_schema`, `json_object`, and `text`), up to 128 tools and 2,048 messages, non-blocking `/health` and `/v1/models` under load, and early cancellation on client disconnect. The parser silently ignores unknown top-level JSON request fields and rejects duplicate keys or unsupported options such as `grammar`.

Python:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="unused")
model = client.models.list().data[0].id
reply = client.chat.completions.create(
    model=model, max_tokens=256,
    messages=[{"role": "user", "content": "Name three prime numbers."}],
)
print(reply.choices[0].message.content)
```

JavaScript:

```js
import OpenAI from "openai";

const client = new OpenAI({ baseURL: "http://127.0.0.1:8080/v1", apiKey: "unused" });
const model = (await client.models.list()).data[0].id;
const stream = await client.chat.completions.create({
  model, max_tokens: 256, stream: true,
  messages: [{ role: "user", content: "Name three prime numbers." }],
});
for await (const chunk of stream) process.stdout.write(chunk.choices[0]?.delta?.content ?? "");
```

## Structured JSON

A grammar mask constrains every sampled token to the schema. Set `max_tokens` high enough for the whole object: a budget the schema cannot fit is rejected.

```python
reply = client.chat.completions.create(
    model=model, max_tokens=128,
    messages=[{"role": "user", "content": "Extract: Ada Lovelace, born 1815."}],
    response_format={"type": "json_schema", "json_schema": {"name": "person", "strict": True, "schema": {
        "type": "object", "additionalProperties": False, "required": ["name", "born"],
        "properties": {"name": {"type": "string"}, "born": {"type": "integer"}}}}},
)
```

## Tool calling

```python
tools = [{"type": "function", "function": {"name": "weather", "description": "Weather by city",
    "parameters": {"type": "object", "required": ["city"], "properties": {"city": {"type": "string"}}}}}]
messages = [{"role": "user", "content": "Weather in Paris?"}]
first = client.chat.completions.create(model=model, messages=messages, tools=tools,
                                       tool_choice="required", parallel_tool_calls=False, max_tokens=96)
call = first.choices[0].message.tool_calls[0]
messages += [first.choices[0].message,
             {"role": "tool", "tool_call_id": call.id, "content": run_weather(call.function.arguments)}]
final = client.chat.completions.create(model=model, messages=messages, tools=tools,
                                       tool_choice="none", max_tokens=128)
```

Validate the arguments before you run anything. Send one `tool` message per call id. `tool_choice` accepts `auto`, `required` and `none`. A small model can pick the wrong tool or stop early: check `finish_reason` and retry with a clearer instruction.
