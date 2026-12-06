<<<<<<< HEAD
# LiteResident

For questions or collaboration: [GitHub](https://github.com/ferdinjoe/) · [LinkedIn](https://www.linkedin.com/in/ferdinjoe/) · Email: ferdinjoe@gmail.com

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
=======
# Qwen CPU

Local-first, CPU-only inference for the Qwen model family on a 32 GB Windows laptop.
A FastAPI service plus a no-build browser UI, Native llama.cpp layer-shard streaming for
local chat, an enforced RAM budget, deterministic document retrieval, a persistent token
ledger, and optional cloud providers that stay off until you add a key.

- **Loopback only.** Binds `127.0.0.1`, default port **7777**.
- **No frontend build.** Plain HTML/CSS/JS served from `src/qwencpu/ui/`; no bundler, no CDN,
  no external fonts.
- **Secrets only in `.env`.** Never committed, never returned by the API, never logged.
- **RAM safety first.** A model whose resident size cannot be established is refused, and so
  is any load that would breach the budget or the free-RAM reserve.
- **Qwen only.** `config/models.yaml` contains the seven Qwen profiles below and nothing else.

---

## Requirements

| Item | Version / note |
| --- | --- |
| OS | Windows 10/11 x64 (primary). No platform-locked logic outside the native sharding backend. |
| Python | 3.12 |
| Inference | The vendored `native/bin/llama-server.exe` build, or one you build from the pinned commit |
| Source weights | Ollama's blob store is the convenient source; the Ollama server is not needed during native inference |
| RAM | 32 GB host assumed by the shipped budget (20 GiB model budget, 2 GiB free after load) |

Python dependencies: FastAPI, uvicorn, pydantic / pydantic-settings, PyYAML, httpx, psutil,
python-dotenv, pypdf, python-multipart. Dev: pytest, ruff.

---

## Quick start (Windows, PowerShell)

```powershell
# 0. From the project root (the directory holding pyproject.toml)
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .

# 1. Settings and secrets
Copy-Item .env.example .env      # edit only if you need overrides or cloud keys

# 2. Install Ollama (if missing) and download every Qwen source in config/models.yaml
.\.venv\Scripts\python.exe scripts\setup_ollama.py
# inspect the plan first:  ... --dry-run
# fetch only some:         ... --models qwen3:14b,qwen3.5:4b

# 2b. Manual alternative: pull and import the sources yourself
ollama list                      # qwen3.5:4b, qwen2.5:14b, qwen2.5-coder:7b/14b, qwen3:14b, ...
$env:OLLAMA_MODELS = "$env:USERPROFILE\.ollama\models"
ollama pull hf.co/unsloth/Qwen3.8-27B-GGUF:UD-Q2_K_XL          # separate 9.95 GB download
.\.venv\Scripts\python.exe scripts\create_ollama_model.py --source hf.co/unsloth/Qwen3.8-27B-GGUF:UD-Q2_K_XL --name qwen38-27b-cpu --context 4096 --threads 16 --temperature 0.7 --top-p 0.8 --top-k 20 --apply

# 3. Inventory sources and generate native runtime shards (writes data/runtime_shards/<model>/)
.\.venv\Scripts\python.exe scripts\inventory_shards.py --context 4096
.\.venv\Scripts\python.exe scripts\generate_runtime_shards.py

# 4. Start the server and open the UI (detects a stale server on the port, verifies assets)
.\.venv\Scripts\python.exe scripts\launch_chat.py
```

`setup_ollama.py` is idempotent and installs through winget on Windows, Homebrew on macOS and
the official Ollama install script on Linux (`python scripts/setup_ollama.py` there). It pulls
all seven registry sources and imports the two Hugging Face GGUFs under the app names
`qwen38-27b-cpu` and `qwen4-35b-a3b-cpu`, which the shard inventory needs. The downloads are
multi-gigabyte and stream Ollama's own progress; `--no-create` pulls without importing, and
`--skip-install` requires an existing `ollama` executable.

Detached server (no browser):

```powershell
.\.venv\Scripts\qwencpu.exe serve --host 127.0.0.1 --port 7777
# or: .\.venv\Scripts\python.exe -m qwencpu.main serve --host 127.0.0.1 --port 7777
```

One-shot CLI chat without the service:

```powershell
.\.venv\Scripts\python.exe -m qwencpu.main chat --prompt "Explain KV-cache growth in two sentences"
.\.venv\Scripts\python.exe -m qwencpu.main chat --prompt "..." --json   # includes peak RSS and tok/s
```

### Rebuilding the native runtime

`native/bin/` ships the pinned, patched build (`windows-native-layer-stream-v1`). To rebuild:

```powershell
git clone https://github.com/ggml-org/llama.cpp .scratch\llama.cpp
git -C .scratch\llama.cpp checkout 115deee8ecfbbacb1ab8a6137b62aac1f2f0724d
.\.venv\Scripts\python.exe scripts\build_sharded_llama_cpp.py --checkout .scratch\llama.cpp --build-dir build
Copy-Item .scratch\llama.cpp\build\bin\Release\* native\bin\ -Force
```

Requires Git, CMake and the Visual Studio C++ build tools. The patch is
`native/llama-cpp-sharding.patch`.

---

## Models

Every profile is a Qwen model. `GB` here means GiB (2^30 bytes), matching Task Manager and
psutil. `context` is the profile's window; every profile except Qwen4 uses 4,096 tokens.

| Model ID | Role | Backend | Source | Quantization | Context | Projected RAM | Estimate |
| --- | --- | --- | --- | --- | ---: | ---: | --- |
| `qwen38-27b-cpu` | resident (default) | native sharded | `hf.co/unsloth/Qwen3.8-27B-GGUF:UD-Q2_K_XL` | UD-Q2_K_XL | 4,096 | 11.5 GB | **measured** |
| `qwen3.5:4b` | resident | native sharded | Ollama tag `qwen3.5:4b` | Q4_K_M | 4,096 | 3.8 GB | **measured** |
| `qwen2.5:14b` | resident | native sharded | Ollama tag `qwen2.5:14b` | Q4_K_M | 4,096 | 12.0 GB | configured |
| `qwen2.5-coder:7b` | resident | native sharded | Ollama tag `qwen2.5-coder:7b` | Q4_K_M | 4,096 | 6.0 GB | configured |
| `qwen2.5-coder:14b` | resident | native sharded | Ollama tag `qwen2.5-coder:14b` | Q4_K_M | 4,096 | 12.0 GB | configured |
| `qwen3:14b` | resident | native sharded | Ollama tag `qwen3:14b` | Q4_K_M | 4,096 | 12.0 GB | configured |
| `qwen4-35b-a3b-cpu` | resident, opt-in | native sharded | `hf.co/unsloth/Qwen4-35B-A3B-GGUF:UD-IQ2_XXS` | UD-IQ2_XXS | 32,768 | 11.0 GB | **measured** |

Per-profile sampling defaults are temperature `0.7`, top-p `0.8`, top-k `20`, max-tokens `512`,
thinking off. `qwen4-35b-a3b-cpu` alone pins `cpu_threads: 10` because its decode is
memory-bandwidth bound (measured: 5.62 tok/s at 10 threads, 5.17 at 12, 4.21 at 16, 3.51 at 20).

**Measured vs estimated — read the `estimate_source` column.**

- `measured`: peak backend process-tree RSS was observed on this machine, rounded up. Measurement
  dates and run shapes are in `config/models.yaml` notes.
- `configured`: a deliberately conservative value typed by hand. It is a budget guard, not a
  measured peak.
- `remote`: a cloud provider runs the model; this machine reserves nothing, so the local RAM
  guard does not apply.

Never treat a configured number as a benchmark. Run `scripts/benchmark.py --model <id>` and copy
the reported peak RSS (rounded up) into `estimated_ram_gb`, then set `estimate_source: measured`.

`qwen4-35b-a3b-cpu` is opt-in: its 256 experts are fused into one tensor per layer, so the native
runtime streams whole layer shards (238-464 MiB each), not individual experts. Prompt processing
is slow (roughly 21-27 tokens/s), so a long prompt costs minutes before the first token. See
[docs/model_sharding.md](docs/model_sharding.md).

---

## API

Base URL `http://127.0.0.1:7777`. No authentication because the bind is loopback-only.

| Method | Path | Purpose |
| --- | --- | --- |
| POST | `/v1/chat/completions` | OpenAI-shaped chat, stream or non-stream |
| GET | `/v1/models` | Selectable models from the registry |
| POST | `/v1/models/load` | Preload a model (RAM guard applies) |
| POST | `/v1/models/unload` | Unload one model, or all |
| GET | `/health` | Backend reachability, RAM snapshot, budget |
| GET | `/v1/status` | Health plus the last request's telemetry |
| GET | `/v1/shards/status` | Native shard capability, counts, bytes, window, hits/misses/evictions/failures |
| GET | `/v1/usage` | Persistent token ledger with rolling periods |
| GET | `/v1/ui/bootstrap` | Model picker, providers, knowledge bases, RAM |
| GET | `/v1/providers` | Built-in and runtime-connected cloud providers (never keys) |
| POST/DELETE | `/v1/providers/external` | Connect or remove a vendor at runtime |
| CRUD | `/v1/knowledge/bases[...]` | Named knowledge bases, sources, links |
| POST/GET/DELETE | `/v1/attachments[...]` | Chat attachments through the same ingestion pipeline |

### Streaming example

```bash
curl -N http://127.0.0.1:7777/v1/chat/completions \
  -H "content-type: application/json" \
  -d '{
    "model": "qwen3.5:4b",
    "messages": [{"role": "user", "content": "Name two uses of a KV cache."}],
    "stream": true,
    "max_tokens": 64
  }'
```

Each token arrives as `data: {chunk}`. The **last** data event carries
`choices[0].finish_reason` (`"stop"` or `"length"`), `usage`, and a `qwencpu` object with
backend-accurate token counts, latency/TTFT/tokens-per-second, RSS and system-RAM telemetry, and
any retrieved `sources` with `[S1]`-style ids. The stream ends with `data: [DONE]`.

Truncated answers are continued automatically for a bounded number of turns; the final event
still reports exactly one completion. Send a new request to abort a stream.

### Non-stream example

```bash
curl -s http://127.0.0.1:7777/v1/chat/completions \
  -H "content-type: application/json" \
  -d '{"model":"qwen3.5:4b","messages":[{"role":"user","content":"Say hello in five words."}]}'
```

### Errors you should expect

- `400 context_overflow` when a single prompt cannot fit even after trimming. The body names both
  the estimated prompt size and the window.
- `409` (or `400` for a remote reference) with a structured RAM decision when the guard refuses a
  load. The decision includes the projection, its source, budget, available RAM and the reason.
- Unknown request fields are ignored, so OpenAI clients that send `tools` or `tool_choice` get a
  normal text answer instead of a validation error. **Tool calls are not forwarded**; the model
  answers in prose. See [Qoder / OpenAI clients](#qoder--openai-clients).

---

## Qoder / OpenAI clients

Point any OpenAI-compatible client at this service:

- **Base URL:** `http://127.0.0.1:7777/v1`
- **API key:** any non-empty placeholder (for example `qwencpu`); there is no auth on loopback
- **Model:** an exact ID from `/v1/models`, such as `qwen38-27b-cpu` or `qwen2.5-coder:7b`

Python:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:7777/v1", api_key="qwencpu")
print(client.chat.completions.create(
    model="qwen2.5-coder:7b",
    messages=[{"role": "user", "content": "Write a Python one-liner that reverses a string."}],
).choices[0].message.content)
```

Qoder (custom model dialog): choose an OpenAI-compatible provider, set the base URL above, the
same placeholder key, and a registered model ID. Qoder's **agent/tool workflow is not supported
through this service** because tool definitions are dropped. For a full Qoder coding-agent loop,
use Qoder's direct Ollama connection instead (outside this app, without sharding or the RAM
guard); use Qwen CPU when you want guarded local inference, citations, telemetry and the usage
ledger.

---

## Knowledge bases and attachments

Ingestion is deterministic: text, Markdown, HTML, PDF (via pypdf) and tabular files are parsed
without any model call. Create a named knowledge base from files or public links, or attach files
to one chat turn; both use the same chunker and retriever. Answers that use retrieval cite the
retrieved chunks as `[S1]`, `[S2]`, ... and the final event lists the matching `sources`.

- Data lives under `data/knowledge/` and `data/indexes/` (git-ignored).
- Upload limits, chunk sizes, top-k and attachment retention are in `config/settings.yaml`
  (`retrieval:`).
- Attachments are pruned on each chat request according to `attachment_retention_hours`.

## Cloud providers (optional)

Anthropic, Gemini and any OpenAI-compatible vendor are supported. Nothing is contacted until a
key exists in `.env`. Models are referenced as `@provider:model-id`, where the id comes from that
provider's own `/v1/providers/<name>/models` list; no vendor model id is assumed.

You can also connect a vendor at runtime from **Connect a model** in the UI: the key is held in
process memory only, and the provider file under `data/` never contains it. Remote models are
exempt from the local RAM guard because nothing is allocated locally.

## Launchers

- `scripts/launch_chat.py` starts the service, adopts or refuses a stale server on the port,
  verifies every asset the page loads, then opens the browser. Default port **7777**.
- Prefer a detached server? Run `qwencpu serve --host 127.0.0.1 --port 7777`.

## Environment overrides

Settings live in `config/settings.yaml` and are validated strictly (unknown keys fail startup).
Two override channels exist:

- `QWENCPU_SETTINGS` — path to an alternative settings file.
- `QWENCPU__<section>__<key>=value` — replace one scalar, from the process environment or `.env`
  (the process environment wins). Example: `QWENCPU__HARDWARE__CPU_THREADS=12`.
  The literal value `none` unsets an optional field.

---

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `could not find config/settings.yaml` | Start from the project root, or set `QWENCPU_SETTINGS`. |
| `Port 7777 is held by a Qwen CPU started before this UI was built` | Stop that server (Ctrl+C) and rerun the launcher; or run on another port. |
| `/health` shows the native backend unreachable | `native/bin/llama-server.exe` is missing or not executable. Copy it from a build (see above) or fix `backends.llama_cpp_sharded.executable`. |
| `unsupported native shard capability` | The binary is not the patched build. Rebuild with `scripts/build_sharded_llama_cpp.py`. |
| `native mmap window mismatch` / `exceeded` | `shard_window_mib` does not match the live server, or a stream is larger than the window. Regenerate shards or raise the window deliberately. |
| Load refused with `RAM use cannot be established` | Add `estimated_ram_gb` to the profile or use a backend that reports installed size. Never bypass this by guessing. |
| Load refused with a budget reason | Another model is loaded, or the projection plus the free-RAM reserve exceeds the budget. Unload or pick a smaller profile. |
| `400 context_overflow` | The single prompt is larger than the window. Shorten it; qwen4's profile has a wider 32,768-token window. |
| Answers stop mid-code / open fence | The server continues automatically up to a bound; if it still truncates, raise `max_tokens`. Completion output is never silently dropped. |
| Ollama pulls fail | Ollama is only a source for blobs here. Ensure `ollama list` works and `OLLAMA_MODELS` points at the real store. |

---

## Performance — measured, not promises

These are **previously measured** numbers from this machine and this native runtime; they are
provenance for the RAM projections, not a guarantee of today's clock state. Details and
withdrawn claims are recorded in [docs/performance_tuning.md](docs/performance_tuning.md).

- **`qwen38-27b-cpu`**: at a 512 MiB window the stream thrashed and decode fell to
  0.20-0.28 tok/s. Holding the stream mapped (9 GiB+ window) measured **0.886 ± 0.063 tok/s**
  over 15 runs, 3.4 s TTFT, 10.18 GiB peak working set. Sustained throughput tracks CPU clock:
  Windows reports roughly 70-78% of nominal during sustained inference.
- **`qwen4-35b-a3b-cpu`**: 5.62 tok/s at 10 threads, a 69.4 s cold load at the old window,
  4.21 tok/s at 16 threads. Prompt processing measured 21-27 tokens/s; a 4,997-token prompt
  returned HTTP 200 but took 186.5 s to first token.
- **`qwen3.5:4b`**: short native smoke runs completed with a 57.67 s cold load and 3.447 GB peak
  process RSS (the 3.8 GB projection rounds that up).

What is **estimated** rather than measured: the five `configured` RAM projections in the model
table; KV-cache bytes per token for profiles other than Qwen4 (the runtime does not report a
measured KV profile); and every number emitted by the simulation subsystem
(`ModelShardManager`). The simulator is labelled synthetic throughout and is never used to answer
chat.

---

## Tests and verification

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check .
node --check src\qwencpu\ui\app.js
```

The suite covers the registry, RAM guard, backends (mocked transports), streaming and
continuation, context trimming/overflow, deterministic ingestion and retrieval, knowledge CRUD,
attachments, the usage ledger, telemetry, providers, the Ollama setup script, shard
inventory/generation and the UI contract. One opt-in live test is gated by `QWENCPU_RUN_INTEGRATION=1`.

Last run on this machine (2026-12-06, Python 3.12): **651 passed, 1 skipped** in 118 s;
`ruff check .` reported no findings; `node --check` passed for the single shipped script
(`src/qwencpu/ui/app.js`).

### Live verification (2026-12-06)

The server ran on `127.0.0.1:7777` against the shipped native binary
(`native/bin/llama-server.exe`, capability `windows-native-layer-stream-v1`) and the installed
Qwen shard artifacts, with `GET /health` reporting the sharded backend reachable as
`sharded-115deee8ecfb` and a 20 GB model budget.

| Check | Observed |
| --- | --- |
| `GET /v1/models` | 7 entries, all Qwen: `qwen2.5-coder:14b`, `qwen2.5-coder:7b`, `qwen2.5:14b`, `qwen3.5:4b`, `qwen38-27b-cpu`, `qwen3:14b`, `qwen4-35b-a3b-cpu` |
| Load `qwen3.5:4b` | 200 in 71.9 s, `num_gpu: 0`, 16 threads, 4096 context |
| Streamed completion | HTTP 200 in 6.6 s; final chunk: 182 prompt tokens, 2 completion tokens, both `*_source: backend`; TTFT 3.11 s; 15.2 tok/s decode; 81.9 prompt tok/s; backend RSS 2.88 GB, peak 3.45 GB |
| Second-model switch to `qwen38-27b-cpu` | 200 in 241.5 s; shard status: 65 stream shards / 8,807,383,040 stream bytes, 64 mapped shards / 8,456,372,224 mapped bytes, 447 hits, 64 misses, 0 evictions, 0 failures, 10.44 GB peak working set |
| RAM guard | With `hardware.max_model_ram_gb` and `sharding.ram_budget_gb` both at 10, loading the 11.5 GB `qwen38-27b-cpu` was refused: HTTP 503 `ram_budget_exceeded`, `projected_ram_gb: 11.5`, `budget_gb: 10.0`, `minimum_free_after_load_gb: 2.0` |
| `GET /v1/usage` | Today/all: 182 input, 2 output, 184 total, 1 request |
| UI | Rendered at 1280×900 and 390×844 with no horizontal overflow on chat, usage and connect views; the phone layout keeps the suggestion titles, composer and RAM footer readable |

See [docs/model_sharding.md](docs/model_sharding.md) for the sharding/architecture record, which
separates verified native behaviour from simulation, and [docs/rolling_memory.md](docs/rolling_memory.md)
for the external-memory library (not wired into the service routes).
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
