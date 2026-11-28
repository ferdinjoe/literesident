# LiteResident

For questions or collaboration: [GitHub](https://github.com/ferdinjoe/) · [LinkedIn](https://www.linkedin.com/in/ferdinjoe/) · [Email](mailto:ferdinjoe@gmail.com)

LiteResident is a local-first, CPU-only inference service for Windows. It wraps Ollama or llama.cpp with RAM admission checks, streaming generation, context budgeting, incomplete-answer recovery, telemetry, a bundled chat UI, a CLI, and an OpenAI-compatible API. The default Qwen3.8 27B Q2 profile is tuned for a 32 GB machine.

## Current status

Implemented and verified: Ollama and llama.cpp backends, RAM guardrails, streaming generation, context compaction, bounded continuation, fallback, telemetry, FastAPI/OpenAI-compatible endpoints, a local chat UI, CLI tools, benchmarks, and tests. The experimental `ModelShardManager` adds inventory, SSD/mmap shard accounting, cache/prefetch simulation, and five benchmark strategies; it is disabled by default and is not attached to chat generation.

The verified Qwen3.8 CPU profile is named `qwen38-27b-cpu` and uses the 27B `UD-Q2_K_XL` GGUF. Automatic deep routing remains **disabled**.

## Model files are not included

**The Qwen3.8 CPU weights are not stored in this repository.** A clone contains source code, the bundled UI, configuration, scripts, tests, and shard metadata. You must install Ollama and download or import the model separately; nothing in the repository downloads a model automatically.

| Included in GitHub | Installed separately |
| --- | --- |
| Python source, UI, tests, scripts, and configuration | Ollama application |
| CPU model profile and model-creation script | About 9.95 GB of Qwen3.8 GGUF weights |
| Shard inventory metadata | Local model blobs, caches, logs, and benchmark traces |
| `.env.example` with non-secret defaults | Your private `.env`, if used |

## Requirements

- Windows 10/11 x64 is the verified platform; Python 3.11 or newer is required.
- Install the official Ollama application for the default backend.
- **32 GB RAM is recommended** for the 27B Q2 profile. The measured runtime projection is 11.5 GB plus a 2 GB free-memory reserve.
- On a 16 GB laptop, use a smaller model such as `qwen3.5:4b`; do not assume the 27B model will fit safely.
- Allow roughly 10 GB of disk space for the downloaded weights, plus Ollama's normal cache and runtime overhead.

## Target architecture

```mermaid
flowchart LR
    U[Local UI / OpenAI client] --> API[FastAPI API]
    API --> R[Router]
    R --> C[Semantic skeleton cache]
    C -->|miss| P[Capability pack]
    P --> Q[Retrieval]
    Q --> V[Verification]
    V -->|sufficient| A[Answer + citations]
    V -->|insufficient| D[Optional deep tier]
    D --> A
    P --> M[Resident model]
    M --> O[Ollama]
    M --> L[llama.cpp fallback]
    API --> T[Telemetry and RAM guard]
```

## Project layout

```text
literesident/
├── README.md
├── pyproject.toml
├── MANIFEST.in
├── requirements.txt
├── .env.example
├── .gitignore
├── .gitattributes
├── config/
│   ├── settings.yaml
│   ├── models.yaml
│   ├── routing_rules.yaml
│   └── shard_manifest.yaml
├── data/{documents,indexes,cache,logs}/
├── capability_packs/
├── docs/
│   ├── model_sharding.md
│   └── images/
│       └── qoder-custom-models.png
├── src/literesident/
│   ├── main.py
│   ├── config.py
│   ├── models/
│   │   └── sharding/
│   ├── telemetry/
│   ├── api/
│   └── router/ retrieval/ packs/ verification/ cache/ speculation/ ui/
├── scripts/
│   ├── create_ollama_model.py
│   ├── benchmark.py
│   ├── inventory_shards.py
│   ├── benchmark_shards.py
│   └── launch_chat.py
└── tests/
```

## Windows setup

Run these commands from the repository root in PowerShell. LiteResident discovers `config/settings.yaml` by walking upward from the working directory, so keep the repository layout intact. The editable install below is recommended for development; built packages also include the YAML configuration. Set `LITERESIDENT_SETTINGS` to use a custom settings file.

### 1. Install Python dependencies

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
Copy-Item .env.example .env
```

The included `.env.example` selects `qwen38-27b-cpu`. Edit `.env` if your installed model has a different tag. Never commit `.env`.

### 2. Install Ollama and download the model separately

Install the official Ollama Windows application, then verify it:

```powershell
ollama --version
ollama list
```

The repository was checked with Ollama `0.40.18`. If `qwen38-27b-cpu` is missing, download the verified source artifact first. This is a **separate 9.95 GB download** and is not performed by `pip install` or by cloning the repository:

```powershell
ollama pull hf.co/unsloth/Qwen3.8-27B-GGUF:UD-Q2_K_XL
```

Create the CPU-only alias. The first command is a dry run; the second changes Ollama's local model registry:

```powershell
.\.venv\Scripts\python.exe scripts\create_ollama_model.py `
  --source hf.co/unsloth/Qwen3.8-27B-GGUF:UD-Q2_K_XL `
  --name qwen38-27b-cpu --context 4096 --threads 16 `
  --temperature 0.7 --top-p 0.8 --top-k 20

.\.venv\Scripts\python.exe scripts\create_ollama_model.py `
  --source hf.co/unsloth/Qwen3.8-27B-GGUF:UD-Q2_K_XL `
  --name qwen38-27b-cpu --context 4096 --threads 16 `
  --temperature 0.7 --top-p 0.8 --top-k 20 --apply
```

To import an existing local GGUF instead, use a path inside or outside the repository:

```powershell
.\.venv\Scripts\python.exe scripts\create_ollama_model.py --gguf ".\models\your-model.gguf" --name my-cpu-model
.\.venv\Scripts\python.exe scripts\create_ollama_model.py --gguf ".\models\your-model.gguf" --name my-cpu-model --apply
```

No GGUF is downloaded by this script, and model files are ignored by Git.

### 3. Start the chat

```powershell
.\.venv\Scripts\python.exe scripts\launch_chat.py
```

This starts LiteResident on `http://127.0.0.1:7777/` and opens the browser. Keep the PowerShell window open while using the chat.

### llama.cpp fallback

Start a CPU-only llama.cpp server separately, for example:

```powershell
llama-server -m ".\models\your-model.gguf" -c 4096 -ngl 0 -t 16 --host 127.0.0.1 --port 8080
```

LiteResident uses `http://127.0.0.1:8080/v1` by default. The fallback is used only when the primary backend cannot be reached or a connection fails before any answer text is produced. It never switches backends after partial output. The port-7777 launcher disables this fallback unless you change its environment.

### Verified Qwen3.8 CPU profile

The supplied Qwen3.8 repository lists only `Qwen3.8-27B` and `Qwen3.8-2.4T-A95B`; it does not provide a 1B–4B resident variant. The 2.4T model is excluded. The selected artifact is the Apache-2.0 `unsloth/Qwen3.8-27B-GGUF:UD-Q2_K_XL` conversion, whose published weight file is 9.95 GB. It uses the `qwen35` GGUF architecture despite the Qwen3.8 product name. The GGUF supports 262,144 tokens natively; LiteResident deliberately limits it to 4,096 for CPU RAM safety.

The artifact is installed in Ollama as `qwen38-27b-cpu`. Its Modelfile sets `num_gpu 0`, `num_ctx 4096`, `num_thread 16`, and a non-thinking instruct profile with temperature `0.7`, top-p `0.8`, and top-k `20`. Two clean 64-token runs with 16 threads measured 11.35 GB peak process-tree RSS, so `config/models.yaml` uses a rounded-up 11.5 GB estimate marked as measured. Loading requires that estimate plus the 2 GB free reserve to fit, and loaded models remain capped at 20 GB. Do not add the separate MTP head; it increases memory and speculation remains disabled.

The separate download and alias-creation commands are in [Windows setup](#2-install-ollama-and-download-the-model-separately). Nothing in the repository performs that download automatically.

Benchmark a thread count without changing the saved defaults:

```powershell
.\.venv\Scripts\python.exe scripts\benchmark.py `
  --model qwen38-27b-cpu --threads 16 `
  --repeats 3 --warmup 1 --max-tokens 96 --json
```

Unload other models first and stop the benchmark if Windows becomes unresponsive or memory pressure rises. The first request after unloading can take several minutes because the model must be loaded from disk; warm responses are much faster. LiteResident now preloads a cold Ollama model under the RAM guard, shares that load between concurrent requests, allows 900 seconds for loading or prompt evaluation, and then uses the normal 300-second inter-event timeout. Update the configured projection only after observing peak process-tree RSS in clean runs. The 4B model remains available as a lighter fallback; Qwen3.8-27B is not a small permanent-resident model.

## Run

```powershell
.\.venv\Scripts\literesident.exe status
.\.venv\Scripts\literesident.exe models
.\.venv\Scripts\literesident.exe serve
```

Open:

- Chat UI: `http://127.0.0.1:8000/`
- Health: `http://127.0.0.1:8000/health`
- API docs: `http://127.0.0.1:8000/docs`
- Models: `http://127.0.0.1:8000/v1/models`

### Local chat UI

The chat UI is bundled with LiteResident and needs no frontend build step, CDN, or cloud service. It provides streamed answers, browser-local conversation history, generation settings, light/dark themes, stop/regenerate/copy actions, model selection, explicit CPU model loading, and a RAM-unload control.

Only installed registry models are selectable. The default is `qwen38-27b-cpu`, shown as **Qwen3.8 27B CPU**; `qwen3.5:4b` remains available as a lighter, faster fallback. Normal chat automatically preloads a cold Ollama model under the RAM guard, so a long disk load no longer trips the old 300-second first-token limit. Concurrent chats share one load. You can still select the CPU model and use **Load selected CPU model** beside the RAM status or in the settings drawer to warm it explicitly; the status changes from **Ready · CPU** to **Loaded**. Ollama unloads the model after the configured 30-minute idle keep-alive.

If a normal stop leaves a Markdown code fence open, LiteResident requests up to two automatic continuations on the same backend, within the original output-token budget. Explicit caller stop sequences disable this repair. A token-limit finish is never silently extended, and the UI displays a visible warning for token-limit or unfinished-code endings. **Continue answer** appends a new generation to the saved partial answer and combines its statistics; typing `continue`, `continue answer`, or `keep going` after an incomplete answer triggers the same action. Continuation output is filtered so repeated lines and opening fences already present in the partial answer are not appended again, while new lines and a valid closing fence are preserved. Before generation, LiteResident trims the oldest history to protect the requested answer budget while retaining the latest partial answer; the browser rejects EOF, malformed streams, missing final metadata, and a missing `[DONE]` marker instead of presenting them as complete answers.

A model proven active by a completed generation turn stays classified as loaded during automatic continuation, even if the backend briefly omits it from its loaded-model report. The free-memory reserve and total projected model budget remain enforced.

Use **Setup guide** in the UI to copy the exact Qwen3.8 commands. Before switching between the 27B and 4B models, unload the current model and keep other model clients closed.

Conversations and UI settings are stored in this browser's `localStorage`; they are not uploaded. Clearing site data removes that local history.

### Use with Qoder

For Qoder's full coding-agent workflow, connect Qoder directly to Ollama. LiteResident currently forwards ordinary chat completions but not OpenAI `tools` / `tool_calls`, so the guarded LiteResident endpoint is not yet a substitute for Qoder's complete agent loop.

1. Start Ollama and confirm the model is installed with `ollama list`.
2. In Qoder, open **Settings → Models → Add model → Custom → OpenAI Compatible → Chat Completions API**.
3. Enter:
   - **Base URL:** `http://127.0.0.1:11434/v1`
   - **API key:** `ollama` (a non-empty placeholder; local Ollama does not require authentication)
   - **Model ID:** `qwen38-27b-cpu`
4. Save the model, select it in Qoder, and run a short coding prompt to verify the connection.

The Qoder Desktop **Models** page then lists the custom OpenAI-compatible entries. This example shows both `qwen3.5:4b` and `qwen38-27b-cpu` added and enabled:

![Qoder Desktop Models page with qwen3.5:4b and qwen38-27b-cpu enabled](docs/images/qoder-custom-models.png)

The lighter `qwen3.5:4b` model can be added the same way when faster responses matter more than the 27B model's capacity. A direct Qoder-to-Ollama connection bypasses LiteResident's RAM guard and telemetry; unload other models before selecting the 27B model.

For simple non-tool chat completions through LiteResident, use Base URL `http://127.0.0.1:8000/v1`, any non-empty API key such as `literesident`, and the configured resident model ID. Qoder's full tool loop should continue to use Ollama directly.

One-shot and interactive chat:

```powershell
.\.venv\Scripts\literesident.exe chat --prompt "Explain evaporation in two sentences."
.\.venv\Scripts\literesident.exe chat
.\.venv\Scripts\literesident.exe chat --prompt "List three uses of friction." --json
```

### OpenAI-compatible request

```powershell
curl -sS http://127.0.0.1:8000/v1/chat/completions `
  -H "Content-Type: application/json" `
  -d '{"model":"qwen38-27b-cpu","messages":[{"role":"user","content":"Explain evaporation in two sentences."}],"max_tokens":96,"stream":false}'
```

Use the model name configured in `.env`. Set `"stream": true` for Server-Sent Events. A non-streaming response has this shape:

```json
{
  "id": "chatcmpl-...",
  "object": "chat.completion",
  "model": "qwen38-27b-cpu",
  "choices": [{"index": 0, "message": {"role": "assistant", "content": "..."}, "finish_reason": "stop"}],
  "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
  "literesident": {"backend": "ollama", "cache_hit": false, "verification": "not_run", "stats": {}}
}
```

The token values above illustrate the schema; real values come from the backend or are explicitly marked as estimates.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check src scripts tests
```

The default suite is offline and uses mocked transports. Current verification is **213 passed, 1 skipped**, including deterministic browser SSE protocol tests; Node.js is used only for those tests and is not required to run the app. To run the single live local-model test:

```powershell
$env:LITERESIDENT_RUN_INTEGRATION="1"
.\.venv\Scripts\python.exe -m pytest -q tests/test_integration.py
Remove-Item Env:LITERESIDENT_RUN_INTEGRATION
```

The integration test uses `qwen38-27b-cpu`, applies the RAM guard, and generates at most 48 tokens.

## Benchmark

```powershell
.\.venv\Scripts\python.exe scripts\benchmark.py --repeats 3 --warmup 1 --max-tokens 128
.\.venv\Scripts\python.exe scripts\benchmark.py --model qwen38-27b-cpu --threads 12 --repeats 3 --warmup 1 --max-tokens 96 --json
```

The script reports the selected model, CPU thread count, context size, first-run latency, backend load time, mean latency, tokens/second, time to first token, and peak backend RSS. The first run includes model loading when the model was unloaded beforehand. It does not invent reference results.

Clean Qwen3.8 runs on 2026-11-27 used 4,096 context, one warmup, two measured runs, the same 149-token prompt, and 64-token answers:

| CPU threads | Mean latency | Mean tokens/s | Mean TTFT | Peak process-tree RSS | First request |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 29.98 s | 2.30 | 1.81 s | 11.35 GB | 292.37 s |
| 12 | 27.59 s | 2.54 | 1.92 s | 11.35 GB | 151.23 s |
| 16 | 26.01 s | 2.68 | 1.94 s | 11.35 GB | 142.59 s |

Sixteen threads gave about 16% more throughput than 8 threads and 5% more than 12 threads, with effectively unchanged peak RSS. The 16-thread run reported 109.61 seconds of backend loading; cold-load times varied substantially, so expect the first answer after unloading to take several minutes. These are local observations, not universal benchmarks. The measured 11.5 GB RAM projection is recorded in `config/models.yaml`.

For comparison, an earlier two-run check on this laptop with `qwen3.5:4b`, 4,096 context, 8 threads, and 64-token answers measured **5.61 s mean latency**, **11.79 tokens/s**, **0.44 s mean time to first token**, and **3.62 GB peak process-tree RSS**. The 27B model is much slower on this CPU but offers greater model capacity.

## Shard inventory and simulation

The optional `ModelShardManager` is disabled by default and is not attached to chat generation. It provides RAM-guarded byte/mmap shard leases, LRU plus task-affinity caching, typed-prefix and earlier-layer prefetch, telemetry, and a five-strategy synthetic benchmark. Existing whole-model Ollama inference is unchanged.

With Ollama running and `OLLAMA_MODELS` set:

```powershell
# Read-only inventory; downloads nothing and changes no Ollama settings.
.\.venv\Scripts\python.exe scripts\inventory_shards.py --context 4096

# Default small-model metadata with temporary synthetic shard files.
.\.venv\Scripts\python.exe scripts\benchmark_shards.py --repeats 20 `
  --output .scratch/benchmark-default.json

# Repeat for all unique installed CPU model manifests.
.\.venv\Scripts\python.exe scripts\benchmark_shards.py --all-models --repeats 20 `
  --output .scratch/benchmark-all-models.json

# Stream every shard result as produced; validate before the final completion.
.\.venv\Scripts\python.exe scripts\benchmark_shards.py --repeats 1 `
  --context 8 --token-interval-ms 0 --show-shard-outputs
```

The validated inventory covers 14 installed names in 13 manifests and 566 dense-layer ranges. No installed model exposes measured expert tensors, so expert routing in simulation is explicitly hypothetical. Simulation streams one result for every leased shard, continues after individual shard read or digest failures, and accepts a final completion only after complete delivery is validated; benchmark request failures are recorded without dropping later requests. On 2026-11-27, all 13 model groups and all 1,300 planned responses passed the synthetic completeness gate; resident-plus-retrieval delivered 1.2792x–2.0238x the full-RAM baseline's projected capability per accounted GiB while selected p95 stayed below 85 ms. These are **system simulations, not model-quality or real inference benchmarks**.

Start the service and inspect `http://127.0.0.1:8000/v1/shards/status` for inventory and accounting status. See [the sharding design and measured results](docs/model_sharding.md) for the RAM invariant, validation rules, success criterion, CLI options, and limitations.

## RAM safety and telemetry

- The model budget defaults to 20 GB, with 8 GB reserved for the OS and a 2 GB free-memory floor.
- A model must have a configured RAM estimate or a backend-reported on-disk size. Unknown projections fail closed.
- Context defaults to 4,096 tokens. Oversized prompts are rejected instead of silently losing the system prompt.
- Generation uses async HTTP; no model work runs on the FastAPI event loop.
- Logs rotate under `data/logs/`. Prompts are not recorded unless `telemetry.log_prompts` is explicitly enabled.
- Backend RSS is summed across matching local processes and is an estimate, not a per-model allocator measurement.

## Assumptions and limits

- The checked chat configuration uses Qwen3.8-27B at `UD-Q2_K_XL`; `qwen3.5:4b` remains the lighter fallback.
- CPU thread count, model tags, endpoints, context size, and RAM limits are configurable.
- The local web UI is active. Retrieval, capability packs, verification, semantic caching, automatic deep routing, and speculative decoding remain later milestones and are not active in Milestone 1.
- Qwen3.8-27B has a verified 9.95 GB weight artifact and is installed as a CPU-only Ollama alias. Automatic deep routing stays disabled; the chat selects the model explicitly.
- The full Qwen3.8 family, including the 2.4T-A95B model, cannot run locally on this hardware. The planned fallback is resident-plus-retrieval, with an explicitly configured remote teacher only for optional generation/evaluation—not the default runtime.

## Model references

- [Qwen3.8 repository](https://github.com/QwenLM/Qwen3.8)
- [Official Qwen3.8 collection](https://huggingface.co/collections/Qwen/qwen38)
- [Qwen3.8-27B model card](https://huggingface.co/Qwen/Qwen3.8-27B)
- [Unsloth Qwen3.8-27B GGUF files](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)
- [Unsloth local deployment guide](https://unsloth.ai/docs/models/qwen3.8)
