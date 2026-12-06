<<<<<<< HEAD
# LiteResident

For questions or collaboration: [GitHub](https://github.com/ferdinjoe/) · [LinkedIn](https://www.linkedin.com/in/ferdinjoe/) · Email: ferdinjoe@gmail.com

LiteResident is a local-first, CPU-only inference service for Windows. Every registered chat model runs through a managed, patched llama.cpp runtime that streams dense transformer-layer GGUF shards through a bounded Windows mmap window. LiteResident adds RAM admission checks, complete streaming generation, context budgeting, incomplete-answer recovery, telemetry, a bundled chat UI, local file and knowledge-base retrieval with cited answers, a CLI, and an OpenAI-compatible API. Optional cloud providers (OpenAI, Anthropic, Google Gemini, Alibaba Cloud Model Studio, DeepSeek, Mistral, Groq, xAI, OpenRouter) are contacted only when their API key exists in `.env`, and a vendor that is not in that list can be connected from the chat UI at runtime. The default Qwen3.8 27B Q2 profile is tuned for a 32 GB machine.

## Current status

Implemented and verified: native dense-layer runtime sharding for all twelve registered profiles (the eleven audited text-and-tool profiles plus the Qwen4 MoE text profile), RAM guardrails, complete streaming generation, context compaction, bounded continuation, telemetry, FastAPI/OpenAI-compatible endpoints, a local chat UI, deterministic multi-format document ingestion (chat attachments and named knowledge bases built from files and public links) with `[S1]`-style citations, optional key-gated cloud models selected as `@provider:model-id`, cloud vendors connected at runtime from the chat UI without editing a config file, CLI tools, benchmarks, and tests. The separate `ModelShardManager` provides inventory, SSD/mmap shard accounting, cache/prefetch simulation, and five synthetic benchmark strategies; it is disabled by default and is not the chat executor.

There is no whole-model inference fallback. Configuration validation rejects whole-model resident, deep-tier, registry, and fallback backend selections, including environment overrides. If the native runtime, sidecar artifacts, RAM projection, or shard-status handshake is unavailable, LiteResident fails closed instead of silently bypassing sharding. Automatic deep routing remains **disabled**.

## Features in this version

Everything below is reachable in this build. `src/literesident/{cache,packs,router,speculation,verification}` are still empty placeholder packages — nothing in this list depends on them.

### Chat UI (bundled, no build step, no CDN)

| Feature | Where |
| --- | --- |
| Multiple saved conversations, date-grouped sidebar, live search, clear-all behind a confirmation modal | sidebar, `#chatSearch`, `#clearChats` |
| Streaming answers with an in-place stop control | `#sendButton`, Esc |
| Copy and **Regenerate** on every answer | message action row |
| Per-answer footer: input/output tokens, tokens/s, latency, peak RAM, and a notice naming the turns dropped when history was trimmed | message footer |
| Model menu grouped into **Local models** and **Cloud models**, with a per-provider row that expands into that vendor's own live catalogue | `#modelMenu` |
| Generation settings drawer: temperature, max tokens, thinking toggle, load / unload | `#settingsDrawer` |
| **Free RAM** action and a live backend/connection indicator | `#freeRam`, `#connectionDot` |
| Dark and light theme, kept in this browser only | `#themeToggle` |
| Attachment picker and tray in the composer; knowledge-base chip and menu | `#attachButton`, `#kbButton` |
| Separate **Usage & models** page, **Knowledge** page, and **Connect a model** page, each deep-linkable (`#usage`, `#knowledge`, `#connect`) | `#openUsage`, `#openKnowledge`, `#openConnect` |
| Setup banner and setup-guide modal that explain an unreachable backend or an unusable saved model instead of blocking the composer | `#setupBanner` |
| A saved model whose key vanished falls back to the configured local model, persists the correction, and says so | bootstrap refresh |
| Conversations, settings, and theme live in this browser's `localStorage` and are never uploaded | — |

### Models, backends, and sharding

- Twelve registered CPU profiles, each pinned to the native sharded backend with its own RAM estimate: `qwen38-27b-cpu`, `qwen3:14b`, `qwen2.5:14b`, `qwen2.5-coder:14b`, `qwen2.5-coder:7b`, `mistral:7b`, `phi4-mini:latest`, `gemma4:e4b`, `llama3.1:8b-instruct-q6`, `qwen3.5:4b`, `mashriram/sarvam-1:latest`, `qwen4-35b-a3b-cpu`.
- A managed, patched `llama.cpp` runtime streams dense transformer-layer GGUF shards through a bounded Windows mmap window, so a 27B Q2 profile answers on a 32 GB machine.
- Native runtime adoption across restarts: startup adopts an already-running shard server for the same artifact set instead of loading a second copy, and reaps a genuinely orphaned one.
- Ollama and a self-started `llama-server` remain selectable backends in `config/settings.yaml`.
- A per-profile context window is reported from the registry, never inferred (4,096 in every profile except Qwen4's 32,768); an unknown window is omitted rather than guessed.

### RAM safety

- Every load and every continuation segment is re-projected against the budget before it is allowed; an over-budget request fails closed with the numbers that produced the decision.
- No whole-model inference fallback exists, and configuration validation rejects whole-model resident, deep-tier, registry, and fallback selections, including environment overrides.
- Cloud models bypass the guard because nothing is allocated locally, and the UI labels them as such.
- Peak backend RSS is measured per generation and shown per answer.

### Complete answers

- Automatic continuation when a response stops for a budget rather than a finish reason, with a segment cap, repeated-text suppression, and a typed **Continue** escape hatch.
- Context fitting, re-fit on a backend overflow error, and bounded history compaction so an over-long conversation is trimmed and reported instead of rejected.
- Streamed output is validated before the final event, so a truncated shard stream surfaces as an error rather than a partial answer presented as complete.

### Local retrieval and grounding

- Ten document formats parsed deterministically on this machine — `csv`, `docx`, `html`, `json`, `jsonl`, `markdown`, `odt`, `pdf`, `text`, `tsv` — never by a model.
- Per-message attachments scoped to the turn that uploaded them, reused by continuations and by **Regenerate**, expiring after 72 hours.
- Named knowledge bases built from files and public links, persisted until deleted, and selectable from the composer.
- Answers grounded in retrieval carry `[S1]`-style citations back to the exact source passage.

### Cloud models (optional, key-gated)

- Nine authored vendors — OpenAI, Anthropic, Google Gemini, Alibaba Cloud Model Studio (`dashscope`), DeepSeek, Mistral, Groq, xAI, OpenRouter — across three wire formats (`openai_compat`, `anthropic`, `gemini`).
- A vendor is contacted only when its key exists in `.env`; no request leaves the machine otherwise.
- Cloud models are named only as `@provider:model-id`, and the picker offers ids taken from the vendor's own catalogue rather than assumed ones.
- **Connect a model → Add an external cloud model** registers a vendor at runtime, with no config edit and no restart; its ids join the picker immediately, its endpoint persists to the Git-ignored `data/external_providers.json`, and its key persists nowhere.
- Catalogue responses are cached for five minutes so opening the menu does not bill a key.

### API, CLI, and scripts

- 28 routes: OpenAI-compatible `POST /v1/chat/completions` (stream and non-stream), `GET /v1/models`, `POST /v1/models/load`, `POST /v1/models/unload`, `/health`, `/v1/status`, `/v1/shards/status`, `/v1/usage`, `/v1/ui/bootstrap`, attachments, knowledge bases, providers, and the external-vendor connect/remove pair.
- Errors use one OpenAI-shaped envelope, including validation failures, so a client never parses two error dialects.
- CLI: `literesident serve`, `chat`, `status`, `models`.
- Scripts: `launch_chat.py` (starts the chat and refuses a stale server on the port), `build_sharded_llama_cpp.py`, `generate_runtime_shards.py`, `inventory_shards.py`, `create_ollama_model.py`, `benchmark.py`, `benchmark_performance.py`, `benchmark_rolling_memory.py`.

### Telemetry

- Structured request logs with redaction, and a persistent per-generation usage ledger at `data/logs/usage_ledger.jsonl` that survives restarts; a failed ledger write never fails the answer.
- Per-token accounting flagged as exact or `~estimated`, and a Usage page with today / 7-day / 30-day / all-time cards, a 30-day chart, and a per-model breakdown.

### Benchmarks and analysis

- `ModelShardManager`: GGUF inventory, SSD/mmap shard accounting, cache and prefetch simulation, and five synthetic strategies, each streamed as produced and validated before completion. It is a separate subsystem and disabled by default.
- A read-only hardware and acceleration profiler, five-run measured prompts, performance-reality checks, and a bounded context optimizer.
- `literesident.memory.rolling_memory`: an append-only session transcript, bounded digest compaction, cited recall of prior turns, and segment regeneration, driven today by its own benchmark rather than the chat route.

### Verification

- **640 passed, 1 skipped** offline by default, with Ruff clean across `src`, `scripts`, and `tests`; provider traffic is mocked, so no test needs a key or reaches a vendor.
- The UI is checked at both 1280×800 and 390×844, and every browser-rendered flow above was driven in a real browser against the running server.

## Model files and generated shards are not included

**Model weights and generated runtime sidecars are not stored in this repository.** A clone contains source code, the native patch, bundled UI, configuration, scripts, tests, and inventory metadata. You must obtain each source GGUF separately and build the pinned native runtime. Cloning, `pip install`, and artifact generation never download a model automatically.

| Included in GitHub | Installed or generated separately |
| --- | --- |
| Python source, UI, tests, scripts, configuration, and native patch | Git, CMake, and Visual Studio C++ build tools |
| CPU model profiles and optional Ollama import helper | Source GGUF weights or an existing Ollama blob store |
| Shard inventory metadata | Local `data/runtime_shards/` core and layer sidecars |
| `.env.example` with non-secret defaults | Your private `.env`, if used |

`data/runtime_shards/`, GGUF files, model caches, logs, and benchmark traces are ignored by Git. A generated sidecar set is approximately the size of its source GGUF, so generate only the profiles you intend to use.

## Requirements

- Windows 10/11 x64 is the verified platform; Python 3.11 or newer is required.
- Install Git, CMake 3.14 or newer, and Visual Studio 2022 or newer with **Desktop development with C++** to build the native runtime.
- Ollama is optional for LiteResident inference. It can supply installed GGUF blobs and remains the documented direct-Qoder backend.
- **32 GB RAM is recommended** for the 27B Q2 profile. The conservative runtime projection remains 11.5 GB plus a 2 GB free-memory reserve.
- On a 16 GB laptop, use a smaller model such as `qwen3.5:4b`; do not assume the 27B model will fit safely.
- Allow roughly 20 GB of local disk for the Qwen3.8 source GGUF plus its generated runtime sidecars. Other profiles need comparable source-plus-sidecar space.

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
    M --> S[Managed llama.cpp]
    S --> G[Core GGUF + streamed dense-layer shards]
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
├── data/{documents,indexes,cache,logs,knowledge}/
├── capability_packs/
├── docs/
│   ├── model_sharding.md
│   └── images/
│       └── qoder-custom-models.png
├── native/
│   └── llama-cpp-sharding.patch
├── src/literesident/
│   ├── main.py
│   ├── config.py
│   ├── chat_templates/
│   ├── models/
│   │   ├── sharded_llama_cpp.py
│   │   └── sharding/
│   ├── telemetry/
│   ├── api/
│   └── router/ retrieval/ packs/ verification/ cache/ speculation/ ui/
├── scripts/
│   ├── create_ollama_model.py
│   ├── build_sharded_llama_cpp.py
│   ├── generate_runtime_shards.py
│   ├── benchmark.py
│   ├── benchmark_performance.py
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

### 2. Obtain source GGUF blobs

Install the official Ollama Windows application to download or import source models, or point `OLLAMA_MODELS` at an existing compatible blob store. LiteResident does not need the Ollama server running during native inference.

```powershell
ollama --version
ollama list
```

The repository was checked with Ollama `0.40.19`. If `qwen38-27b-cpu` is missing, download the verified source artifact first. This is a **separate 9.95 GB download** and is not performed by `pip install` or by cloning the repository:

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

### 3. Build the native sharded runtime

Clone llama.cpp at the exact pinned commit. The patch is checked before it is applied; the build helper refuses a dirty checkout, protected paths, non-CPU backends, and a nonempty build directory.

```powershell
git clone https://github.com/ggml-org/llama.cpp .scratch\llama.cpp
git -C .scratch\llama.cpp checkout 115deee8ecfbbacb1ab8a6137b62aac1f2f0724d
.\.venv\Scripts\python.exe scripts\build_sharded_llama_cpp.py `
  --checkout .scratch\llama.cpp --build-dir build
```

This produces `llama-server.exe` and `llama-gguf-split.exe` under `.scratch\llama.cpp\build\bin\Release\`, matching the default executable path in `config/settings.yaml`.

### 4. Generate native runtime sidecars

Point the generator at the Ollama blob store and generate the default model:

```powershell
$env:OLLAMA_MODELS = "$env:USERPROFILE\.ollama\models"
.\.venv\Scripts\python.exe scripts\generate_runtime_shards.py `
  --models qwen38-27b-cpu
```

Omit `--models` to generate every registered profile, or pass several exact registry IDs. Generation creates a core GGUF plus one padded whole-file sidecar per dense layer, verifies every SHA-256, and writes `data/runtime_shards/<model>/manifest.json`. Existing valid sidecars are reused; `--force` explicitly rebuilds them. Qwen3.5-family text artifacts exclude unsupported `v.*` vision and `mtp.*` tensors. Gemma 4 E4B text artifacts exclude unsupported `a.*` audio, `v.*` vision, and `mm.*` multimodal-projector tensors and use the packaged [official canonical chat template](https://huggingface.co/google/gemma-4-E4B-it/raw/main/chat_template.jinja), whose SHA-256 is verified during artifact reuse and runtime admission. Excluded prefixes and template identity are recorded in each manifest.

The default remains one layer per sidecar. Optional experiments can group layers and select a separate artifact root without modifying the live defaults:

```powershell
.\.venv\Scripts\python.exe scripts\generate_runtime_shards.py `
  --models mistral:7b --split-max-layers 2 `
  --artifacts-root data/runtime_shards_2x --shard-window-mib 512
```

Every stream shard must fit individually inside the configured window. Manifests record `split_max_layers`; artifacts grouped differently are not silently reused.

### 5. Start the chat

```powershell
.\.venv\Scripts\python.exe scripts\launch_chat.py
```

This starts LiteResident on `http://127.0.0.1:7777/` and opens the browser. Keep the PowerShell window open while using the chat.

A server started before the UI gained a file still serves the current `index.html`, because `/` reads
it per request. The browser then fetches an `/app.js` that its own process never registered and the
page appears with no layout and no controls. `launch_chat.py` detects that by requesting every asset
the running page loads and refuses to open a broken URL, naming the missing paths and the restart
command. Restarting costs no model time: startup adopts the `llama-server` already running.

The browser remembers the last model you picked. If that memory points at a cloud model whose key is
no longer configured, the page switches back to the configured local model, saves the correction and
says so in a toast, so the composer works on arrival instead of waiting on a setup modal.

### No whole-model fallback

`resident_model.backend` is `llama_cpp_sharded` and `fallback_backend` is `null`. The launcher also forces the fallback to `none`. An external `llama_cpp` endpoint remains configurable for compatibility, but it is not used to bypass native sharding. Missing artifacts, an unavailable executable, a failed shard-status handshake, or a RAM refusal produces an explicit error.

### Verified Qwen3.8 CPU profile

The supplied Qwen3.8 repository lists only `Qwen3.8-27B` and `Qwen3.8-2.4T-A95B`; it does not provide a 1B–4B resident variant. The 2.4T model is excluded. The selected artifact is the Apache-2.0 `unsloth/Qwen3.8-27B-GGUF:UD-Q2_K_XL` conversion, whose published weight file is 9.95 GB. It uses the `qwen35` GGUF architecture despite the Qwen3.8 product name. The GGUF supports 262,144 tokens natively; LiteResident deliberately limits it to 4,096 for CPU RAM safety.

The source artifact is installed in Ollama as `qwen38-27b-cpu`. Its Modelfile sets `num_gpu 0`, `num_ctx 4096`, `num_thread 16`, and a non-thinking instruct profile with temperature `0.7`, top-p `0.8`, and top-k `20`. The native generator uses the GGUF's embedded Jinja chat template, excludes unsupported `v.*` vision and `mtp.*` tensors, and produces one core plus 65 streamable dense-layer shards. A global mmap window bounds mapped shard bytes while the core remains mapped: the default is 512 MiB, and the shipped settings use 11 GiB so every registered stream stays resident on this 32 GB host — the 8.20 GiB Qwen3.8 stream (all 65 shards) and the 10.46 GiB Qwen4 stream (all 41 shards). [docs/performance_tuning.md](docs/performance_tuning.md) records the measured effect: the 512 MiB window re-mapped the stream for every token (0.20 tokens/s); at 9 GiB shard hits reached 100% and a 15-run baseline decoded **0.886 ± 0.063 tokens/s** at a 10.18 GiB peak working set. Remaining throughput tracks CPU clock state: Windows reports roughly 70-78% of nominal during sustained inference versus 103-170% at idle.

Two clean whole-model 64-token runs with 16 threads measured 11.35 GB peak process-tree RSS, so `config/models.yaml` retains a rounded-up 11.5 GB admission estimate. Native smoke tests do not justify lowering this conservative projection. Loading requires that estimate plus the 2 GB free reserve to fit, and loaded models remain capped at 20 GB. Speculative decoding and the separate MTP head remain disabled.

The separate download and alias-creation commands are in [Windows setup](#2-obtain-source-gguf-blobs). Nothing in the repository performs that download automatically.

Benchmark a thread count without changing the saved defaults:

```powershell
.\.venv\Scripts\python.exe scripts\benchmark.py `
  --model qwen38-27b-cpu --threads 16 `
  --repeats 3 --warmup 1 --max-tokens 96 --json
```

Unload other models first and stop the benchmark if Windows becomes unresponsive or memory pressure rises. The first request after unloading can take several minutes because the native process must start and evaluate the prompt. LiteResident preloads a cold model under the RAM guard, shares that startup between concurrent requests, serializes access to the single native process, allows 900 seconds for startup or prompt evaluation, and then uses the normal 300-second inter-event timeout. Update the configured projection only after observing peak process working set in clean runs. `qwen3.5:4b` remains the lighter option; Qwen3.8-27B is not a small permanent-resident model.

## Supported native-sharded model profiles

The local Ollama capability audit on 2026-11-28 found 14 installed names in 13 unique manifests. Eleven text-chat profiles that expose both completion and tools were registered in `config/models.yaml`; the 2026-11-29 addition of `llama3.1:8b-instruct-q6` brought the local store to 15 installed names in 14 unique manifests, and the 2026-12-06 direct-GGUF import of `qwen4-35b-a3b-cpu` brought it to 16 installed names in 15 unique manifests across twelve registered profiles. Every profile uses a 4,096-token context except `qwen4-35b-a3b-cpu`, whose profile carries 32,768; all use `num_gpu 0`, temperature `0.7`, top-p `0.8`, top-k `20`, a 512-token default answer budget, and thinking disabled. Thread counts come from `hardware.cpu_threads` (16) except `qwen4-35b-a3b-cpu`, whose profile pins 10. The default remains `qwen38-27b-cpu`.

`qwen4-35b-a3b-cpu` is registered from a locally merged GGUF rather than an Ollama model, and its chat-template tool syntax has not been exercised through the native runtime, so it is offered as a text profile only. The other eleven profiles come from the audited Ollama store.

| Model ID | Intended use | Quantization | Projected RAM | Estimate provenance |
| --- | --- | --- | ---: | --- |
| `qwen38-27b-cpu` | Default; largest verified CPU profile | UD-Q2_K_XL | 11.5 GB | Measured |
| `qwen2.5-coder:14b` | Code-specialized | Q4_K_M | 12 GB | Conservative configured |
| `qwen2.5-coder:7b` | Smaller code-specialized | Q4_K_M | 6 GB | Conservative configured |
| `qwen3:14b` | General text and tools | Q4_K_M | 12 GB | Conservative configured |
| `qwen2.5:14b` | General text and tools | Q4_K_M | 12 GB | Conservative configured |
| `mistral:7b` | General text and tools | Q4_K_M | 6 GB | Conservative configured |
| `gemma4:e4b` | General text and tools | Q4_K_M | 13 GB | Conservative configured |
| `phi4-mini:latest` | Smaller general text and tools | Q4_K_M | 4 GB | Conservative configured |
| `qwen3.5:4b` | Lighter, faster option | Q4_K_M | 3.8 GB | Measured |
| `mashriram/sarvam-1:latest` | Multilingual text and tools | Q4_K_M | 3 GB | Conservative configured |
| `llama3.1:8b-instruct-q6` | Meta instruction-tuned general option | Q6_K | 6.5 GB | Measured |
| `qwen4-35b-a3b-cpu` | 256-expert MoE, largest streamed artifact | UD-IQ2_XXS | 11 GB | Measured |

On 2026-12-06 `qwen4-35b-a3b-cpu` completed its own native-sharded verification: a 64-token request through the running app streamed a coherent three-point answer, truncated mid-sentence by the requested 64-token cap with `finish_reason length`, at 4.62 tokens/s, 15.8 s to first token, a 4.1 s warm load, and a 7.79 GiB peak backend working set. `/v1/shards/status` reported `capability=windows-native-layer-stream-v1`, 41 stream shards, 11,226,972,160 stream bytes, an 11,811,160,064-byte window, 10,740,170,752 bytes mapped, 40 misses, 40 maps, **zero evictions and zero failures** — the whole stream stays mapped once and every later shard access is a hit. Its benchmark sweep drove two configuration changes: the native mmap window went from 9,216 to 11,264 MiB (0.88 → 4.21 tokens/s, because Qwen4's 10.46 GiB stream was thrashing), and the profile pins 10 CPU threads, since decode is memory-bandwidth bound (5.62 tokens/s at 10, 5.17 at 12, 4.21 at 16, 3.51 at 20). Every non-Qwen4 stream is at most 8.40 GiB, so the wider window cannot change any other profile's eviction behavior. Qwen4 decodes faster than the `qwen38-27b-cpu` default did in the same native runtime (0.886 ± 0.063 to 1.84 tokens/s), but it is a much larger streamed artifact, so `qwen38-27b-cpu` remains the default.

A third change came from the custom-model path: a client prompt scored at 4,588 tokens was refused by the 4,096-token window, so the Qwen4 profile alone now carries **32,768 tokens** (every other profile keeps 4,096). KV costs 83,968 bytes per token, so the wider window adds 2.24 GiB and the profile records an 11.0 GiB projection. Verified live after a clean restart: `llama-server` spawned with `--ctx-size 32768`, a 4,997-token request returned HTTP 200 (`finish_reason length`, 64 completion tokens) at 26.9 prompt tokens/s, 186.5 s to first token, 3.7 s load, a 9.34 GiB peak working set, and still `evictions=0, failures=0`. A 1,153-token probe measured 21.4 prompt tokens/s. Prefill is the constraint, not a setting: `--threads-batch 20` reached 22.2 tokens/s against 21.4 at 10, so the flag was rejected rather than added. Expect roughly three minutes of prompt processing per 5,000 tokens.

These entries are **not claimed to have equal output quality**. Registration preserves the existing RAM admission, CPU-only request options, context limit, streaming-completeness checks, and bounded continuation behavior. On 2026-11-28, all ten profiles completed a strict native-sharded smoke test with a short prompt, 4,096 context, 16 CPU threads, and the 512 MiB mmap window. Every run required nonempty text, backend token counts, exactly one final completion with `STOP`, the exact native capability and shard-byte handshake, zero failures, positive map/unmap activity, a bounded mapped window, the correct core-model identity, and clean shutdown.

| Model ID | Stream shards | Stream bytes | Peak mapped bytes | Maps / unmaps | Completion tokens | Peak process RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen38-27b-cpu` | 65 | 8,807,383,040 | 535,035,904 | 512 / 509 | 6 | 2.594 GB |
| `qwen2.5-coder:14b` | 48 | 7,906,983,936 | 523,567,104 | 336 / 333 | 6 | 12.015 GB |
| `qwen2.5-coder:7b` | 28 | 3,924,426,752 | 447,479,808 | 196 / 193 | 6 | 5.897 GB |
| `qwen3:14b` | 40 | 8,195,932,160 | 432,799,744 | 280 / 278 | 6 | 11.839 GB |
| `qwen2.5:14b` | 48 | 7,906,918,400 | 523,567,104 | 336 / 333 | 6 | 12.015 GB |
| `mistral:7b` | 32 | 4,188,012,544 | 523,501,568 | 3,104 / 3,101 | 96 | 6.277 GB |
| `gemma4:e4b` | 42 | 2,402,156,544 | 536,870,912 | 378 / 369 | 6 | 3.699 GB |
| `phi4-mini:latest` | 32 | 1,980,760,064 | 521,142,272 | 224 / 216 | 6 | 2.527 GB |
| `qwen3.5:4b` | 32 | 2,115,764,224 | 535,035,904 | 256 / 249 | 6 | 3.447 GB |
| `mashriram/sarvam-1:latest` | 28 | 1,353,318,400 | 534,839,296 | 336 / 325 | 11 | 2.023 GB |

Mistral initially reached the 16-token smoke limit; its successful rerun used a 128-token budget and produced an irrelevant but complete blockchain explanation. Gemma's output began with a literal `<|turn>model` marker, and Sarvam emitted a literal `</s>` token; both completed cleanly. These observations concern output formatting or answer quality, not shard execution. The smoke tests establish runtime compatibility, not a quality ranking or representative throughput benchmark, and they do not justify lowering the conservative RAM projections. Benchmark a model on your own coding prompts before making it a daily default.

`llama3.1:8b-instruct-q6` was verified separately on 2026-11-29 with the shipped 9 GiB window. The live service mapped all 32 layer shards (5,727,322,112 stream bytes; peak mapped bytes equal to the same total), recorded 32 maps, 0 unmaps, 0 failures, and 10,848 cache hits while producing a complete 67-token answer with `STOP`. A clean 16-thread benchmark of two 128-token runs measured 8.81 tokens/s mean throughput (9.40 tokens/s in the live request) and 6.39 GB peak process-tree RSS, so the registry records a measured, rounded-up 6.5 GB.

The installed `hf.co/unsloth/Qwen3.8-27B-GGUF:UD-Q2_K_XL` name points to the same manifest as `qwen38-27b-cpu`; it is not a separate selectable profile. The `llama3.1:8b-instruct-q6` profile was imported from the exact 6,596,011,424-byte bartowski GGUF whose SHA-256 matches the published Hugging Face LFS digest. Restart LiteResident after editing `config/models.yaml`, because the registry is loaded once at startup. The chat UI shows only registered models that are also installed in the selected backend.

### Installed models intentionally not registered

| Installed model | Reason for exclusion |
| --- | --- |
| `nimble:latest` | Exposes decision capability only, not chat completion or tools. |
| `MichelRosselli/bonsai-27b:latest` | Uses Q1_0 quantization and a 262,144-token default context; those defaults do not meet the selected quality and RAM-safety envelope. |
| `qwen2.5vl:3b` | Exposes completion and vision but no tools, so it does not satisfy the selected Qoder text-and-tool path. |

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
- Token usage: `http://127.0.0.1:8000/v1/usage` (also in the UI at **Usage & models**)
- Knowledge bases: `http://127.0.0.1:8000/v1/knowledge/bases` (also in the UI at **Knowledge bases**)
- Attachments: `http://127.0.0.1:8000/v1/attachments`

### Local chat UI

The chat UI is bundled with LiteResident and needs no frontend build step, CDN, or cloud service. It provides streamed answers, browser-local conversation history, generation settings, light/dark themes, stop/regenerate/copy actions, model selection, explicit CPU model loading, a RAM-unload control, file attachments, knowledge bases — see [Attachments and knowledge bases](#attachments-and-knowledge-bases) — and optional provider models — see [Cloud provider models](#cloud-provider-models-optional).

Only installed registry models are selectable. The default is `qwen38-27b-cpu`, shown as **Qwen3.8 27B CPU**; the other ten audited profiles include code-specialized, general, multilingual, and lighter options. Normal chat automatically preloads a cold native model under the RAM guard, so a long disk load no longer trips the old 300-second first-token limit. Concurrent chats share one native process, and different-model requests are serialized so each switch rechecks aggregate RAM after the previous generation. Use **Load selected CPU model** beside the RAM status or in the settings drawer to warm it explicitly; the status changes from **Ready · CPU** to **Loaded**. The managed process stays loaded until a model switch, explicit unload, or service shutdown; Ollama's idle keep-alive does not apply. If the service exits abnormally, the surviving llama-server is recorded under `data/runtime_shards/` and adopted on the next start after its capability, model identity, shard counts, and mmap window are validated — so a restart keeps the model warm instead of failing the free-memory check with RAM that the unseen process is itself holding. A leaked server whose parent is gone and that fails validation is stopped, returning its RAM to the budget.

If a normal stop leaves a Markdown code fence open, LiteResident requests up to two automatic continuations on the same backend, within the original output-token budget. Explicit caller stop sequences disable this repair. The chat UI then keeps generating without a continuation prompt: whenever a streamed segment reaches its token limit or ends with an unclosed code fence, it automatically requests the next segment and appends the result until the model returns `stop` with every fence closed. One Stop control remains active for the whole answer, and pressing the send/stop button aborts the current stream and all remaining continuations. The OpenAI-compatible API still reports each request's own finish reason; multi-request continuation is a UI behavior. Genuine backend, protocol, RAM, or context-limit failures are still shown rather than hidden. Continuation output is filtered so repeated lines and opening fences already present in the partial answer are not appended again, while new lines and a valid closing fence are preserved. Before generation, LiteResident trims the oldest history to protect the requested answer budget while retaining the latest partial answer; if the backend still reports `exceed_context_size_error`, that rejection is re-budgeted with the backend's own token count and retried once on the same backend before anything is reported; the browser rejects EOF, malformed streams, missing final metadata, and a missing `[DONE]` marker instead of presenting them as complete answers.

A model proven active by a completed generation turn stays classified as loaded during automatic continuation, even if the backend briefly omits it from its loaded-model report. The free-memory reserve and total projected model budget remain enforced.

Use **Setup guide** in the UI to copy the native build and artifact-generation commands. Before switching between the 27B and 4B models, unload the current model and keep other model clients closed.

Conversations and UI settings are stored in this browser's `localStorage`; they are not uploaded. Clearing site data removes that local history.

**Connect a model** in the sidebar (also `/#connect`) opens the sample-code guide inside the app: a chip for every model type — GGUF on this machine, Ollama, a llama.cpp server, an OpenAI-compatible vendor, the Anthropic and Gemini formats, a server you host, an adapter you write — each reporting whether this machine already reaches it and jumping to its section, with a copy button on every snippet. It renders `src/literesident/ui/connect-a-model.md` through the same escaping Markdown renderer used for chat answers, so no inline script and no `unsafe-inline` exception is needed.

That page also holds **Add an external cloud model**, which connects a vendor that `config/settings.yaml` does not list without editing a file or restarting. Give it a display name, a base URL, the protocol (`openai_compat`, `anthropic`, or `gemini`), and the model ids your key serves; each id immediately joins the model picker as `@vendor:model-id` and is sent to that endpoint verbatim, so no model name is ever invented. **Test** calls the vendor's own model list, **Use first model** selects it, and **Remove** forgets it. The endpoint, protocol and ids persist to `data/external_providers.json`, which is Git-ignored — **a key is never written there**: a pasted key lives only in the running process and is cleared from the input box the moment the server accepts it, so it appears in no response body, no log, and no file. To keep one across restarts, leave the key box empty and put the proposed `EXTERNAL_<VENDOR>_KEY` variable in `.env`, exactly like the nine authored vendors. `https://` is required for anything that is not this machine, a key embedded in the URL is refused, and up to 8 vendors of 12 model ids each are accepted. Remote models stay outside the RAM guard because nothing is allocated locally.

**Usage & models** in the sidebar (also `/#usage` or the chart icon in the top bar) opens a separate page that lists every registered model with its install, load, and backend status, and counts tokens consumed. Period tabs cover today, the last 7 days, the last 30 days, and all time, with input, output, and total token cards, a 30-day daily chart, and a per-model breakdown. Counts include each automatic continuation segment because every segment is a separate request; estimated tokenizer counts are marked with `~`. The server appends one line per completed generation to `data/logs/usage_ledger.jsonl`, so totals survive restarts. A failed ledger write is logged and never fails the answer.

### Attachments and knowledge bases

Chat can ground answers on local documents instead of model memory alone. Nothing is uploaded: files are parsed on this machine, stored under `data/knowledge/`, and only the retrieved passages are placed in the prompt.

**Attach a file to one question.** Use the paperclip in the composer or drop files onto it. Each upload becomes a content-addressed attachment with a 72-hour expiry and appears as a chip above the composer; the chip stays attached until the answer is sent. Attachments are scoped to the message they were sent with, so a later turn keeps citing the document it was asked about, and automatic continuations and **Regenerate** reuse the original question's attachments rather than the empty composer. A removed or expired attachment ID returns `404`, and a malformed ID returns `422`.

**Build a knowledge base from files and links.** **Knowledge bases** in the sidebar (also `/#knowledge`) creates named libraries. Each library accepts files and public web links, lists its sources with format, size, chunk count and character count, and can be deleted from the same page. Deleting a library removes its stored sources but keeps past chat answers. Links are fetched with redirects and byte caps, and requests that resolve to localhost, private, or otherwise non-global addresses are refused before connecting — `http://127.0.0.1/admin` fails with `invalid_link`.

**Choose a library for the chat.** The library chip beside the paperclip lists every knowledge base, **None** to answer from the model alone, and a link to the management page. The selected library is remembered per conversation, shows as **In use** on its card, and travels with the message the same way attachments do. A chat can use attachments and a knowledge base together.

Grounded answers cite their sources. Retrieved passages are prefixed `[S1]`, `[S2]` … and each answer carries a citation chip naming the source file or link, so every factual claim is traceable back to something you ingested. If a selection yields no retrievable text, the request fails with a `400` that says so rather than answering from memory. Evidence is inserted as untrusted data after the caller's own system prompt, so an existing instruction is never replaced.

Parsing is deterministic — no model is used to read your files:

| Format | Extensions |
| --- | --- |
| Plain text, Markdown | `.txt`, `.md`, `.markdown` |
| Tables | `.csv`, `.tsv` |
| Structured | `.json`, `.jsonl`, `.ndjson` |
| Web | `.html`, `.htm`, public HTTP(S) links |
| Documents | `.pdf`, `.docx`, `.odt` |

Text is chunked with overlap and retrieved by lexical scoring; the limits below are the `retrieval:` block in `config/settings.yaml` and are published by `GET /v1/knowledge/bases` so the UI reports the real numbers:

| Setting | Default |
| --- | --- |
| `chunk_size_tokens` / `chunk_overlap_tokens` | 600 / 100 |
| `top_k` / `min_score` | 8 / 0.35 |
| `max_evidence_tokens` | 1600 |
| `max_file_bytes` / `max_url_bytes` | 25 MiB / 10 MiB |
| `max_pdf_pages` / `max_text_characters` | 500 / 2,000,000 |
| `max_sources_per_kb` | 200 |
| `max_attachments_per_request` | 5 |
| `attachment_retention_hours` | 72 |
| `url_timeout_seconds` / `max_redirects` | 20 / 3 |

Evidence is counted against the same context budget as the rest of the prompt, so an oversized selection returns a `context_overflow` `400` instead of silently dropping your question. Expired attachments are pruned on startup. Knowledge bases persist until you delete them; `data/knowledge/` is git-ignored.

HTTP surface:

```powershell
# upload a file, then pass the returned id in "attachment_ids"
curl -sS http://127.0.0.1:8000/v1/attachments -F "file=@notes.md"
# create a library, ingest a file and a link, then pass the id in "knowledge_base_id"
curl -sS http://127.0.0.1:8000/v1/knowledge/bases `
  -H "Content-Type: application/json" `
  -d '{"name":"Lecture notes"}'
curl -sS http://127.0.0.1:8000/v1/knowledge/bases/<id>/files -F "file=@chapter1.pdf"
curl -sS http://127.0.0.1:8000/v1/knowledge/bases/<id>/links `
  -H "Content-Type: application/json" `
  -d '{"url":"https://example.com/article"}'
```

Add `"attachment_ids": ["<id>"]` and/or `"knowledge_base_id": "<id>"` to a `/v1/chat/completions` body; retrieved sources are returned in `literesident.sources` on the final streamed event and on non-streamed responses.

### Cloud provider models (optional)

Chat stays local-first: with no key in the environment, every provider is listed as `configured: false`, its model rows are disabled in the picker, and no request leaves the machine. Adding a key turns one provider on — nothing else changes.

Nine providers ship in `config/settings.yaml`. Each reads exactly one environment variable:

| Provider | `api_key_env` | Wire format |
| --- | --- | --- |
| OpenAI | `OPENAI_API_KEY` | OpenAI Chat Completions |
| Anthropic | `ANTHROPIC_API_KEY` | Messages API (`x-api-key` header) |
| Google Gemini | `GEMINI_API_KEY` | `generateContent` + SSE stream |
| Alibaba Cloud Model Studio | `DASHSCOPE_API_KEY` | OpenAI-compatible |
| DeepSeek | `DEEPSEEK_API_KEY` | OpenAI-compatible |
| Mistral AI | `MISTRAL_API_KEY` | OpenAI-compatible |
| Groq | `GROQ_API_KEY` | OpenAI-compatible |
| xAI | `XAI_API_KEY` | OpenAI-compatible |
| OpenRouter | `OPENROUTER_API_KEY` | OpenAI-compatible |

```powershell
# .env — never committed, and never read back by the API
OPENAI_API_KEY=sk-...
```

Restart the server after editing `.env`. Keys resolve only from `.env` and the process environment; they are held in a Pydantic `PrivateAttr`, so `model_dump()` cannot serialise one, and no endpoint, log line, or error message echoes a key. Delete the line from `.env` to switch a provider off again.

Rather than hand-typing vendor model identifiers, the UI asks each provider for its own catalogue and offers what that key can actually reach:

```powershell
curl -sS http://127.0.0.1:8000/v1/providers                        # every provider and its key status
curl -sS http://127.0.0.1:8000/v1/providers/openai/models          # refs straight from /models
curl -sS "http://127.0.0.1:8000/v1/providers/openai/models?refresh=true"  # skip the 5-minute cache
curl -sS -X POST http://127.0.0.1:8000/v1/providers/external -H 'Content-Type: application/json' \
  -d '{"display_name":"Acme","base_url":"https://api.acme.test/v1","model_ids":["acme-large-1"]}'  # connect a vendor
curl -sS -X DELETE http://127.0.0.1:8000/v1/providers/external/acme      # forget it, and its key
```

Each entry carries a `ref` of the form `@provider:model-id`. That reference is the `model` value for a request, and it is the only way to name a cloud model — cloud references never enter `config/models.yaml`, so no vendor identifier is assumed:

```powershell
curl -sS http://127.0.0.1:8000/v1/chat/completions `
  -H "Content-Type: application/json" `
  -d '{"model":"@openai:gpt-4o-mini","messages":[{"role":"user","content":"Summarise the RAM guard."}],"stream":false}'
```

In the chat UI, open the model menu → **Cloud models** → a provider row to expand its catalogue, then pick an entry. The header badge reads `Cloud`, the **Load** buttons are disabled, and `POST /v1/models/load` returns `400` for a reference because there are no weights to page in. A cloud request takes exactly one route: it never falls back to the local backend, so a failed call reports the provider's own error instead of quietly answering from another model.

Cloud selections do not touch the local memory budget. `ModelMemoryGuard` records a remote model as `estimate_source: remote` with `projected_ram_gb: 0.0` and allows it, while the free-RAM reserve still governs every local load. Provider backends are cached apart from the local rotation, so a reachable cloud endpoint can never be adopted as the resident runtime, take a llama.cpp process lock, or appear in `/health` backends. Usage is recorded in the same token ledger as local chat.

### Use with Qoder

There are two distinct paths:

1. **LiteResident's native-sharded chat/API path** uses the managed llama.cpp process, RAM guard, per-profile context policy (4,096 tokens, or 32,768 for Qwen4), telemetry, and continuation checks. It currently forwards ordinary chat completions but not OpenAI `tools` / `tool_calls`, so it is not yet a substitute for Qoder's complete agent loop.
2. **Qoder's direct Ollama path** supports the full coding-agent workflow but is **outside LiteResident and does not use model sharding**.

**Important:** a direct Qoder-to-Ollama connection bypasses LiteResident's native runtime, RAM guard, per-profile context policy, CPU request options, telemetry, and continuation checks. The registered profiles do not create new Ollama aliases or rewrite existing Modelfiles. Only `qwen38-27b-cpu` and `llama3.1:8b-instruct-q6` have separately created CPU-only aliases described above; other Model IDs use their existing Ollama defaults when Qoder calls Ollama directly.

1. Start Ollama and confirm the exact model is installed with `ollama list`. Check `ollama ps` and unload other models first; close LiteResident or use its RAM-unload control if necessary.
2. In Qoder, open **Settings → Models → Add model → Custom → OpenAI Compatible → Chat Completions API**.
3. Enter:
   - **Base URL:** `http://127.0.0.1:11434/v1`
   - **API key:** `ollama` (a non-empty placeholder; local Ollama does not require authentication)
4. Set **Model ID** to one exact ID from the [supported-model table](#supported-native-sharded-model-profiles), including its tag and namespace where shown. For example:
   - Default: `qwen38-27b-cpu`
   - Smaller coder: `qwen2.5-coder:7b`
   - Larger coder: `qwen2.5-coder:14b`
   - Lightweight options: `phi4-mini:latest`, `qwen3.5:4b`, or `mashriram/sarvam-1:latest`
   - Largest streamed artifact: `qwen4-35b-a3b-cpu` (256-expert MoE; see the Qwen4 section for its measured speed ceiling)
5. Save the model, select it in Qoder, and run a short coding prompt to verify the connection. Repeat steps 2–5 with another exact Model ID to add another supported profile.

The Qoder Desktop **Models** page then lists the custom OpenAI-compatible entries. This example shows two of the supported entries, `qwen3.5:4b` and `qwen38-27b-cpu`, added and enabled:

![Qoder Desktop Models page with qwen3.5:4b and qwen38-27b-cpu enabled](docs/images/qoder-custom-models.png)

Cold loading can take several minutes. Do not keep multiple large models loaded, and do not assume a direct Qoder session is protected by the 20 GB LiteResident budget. For guarded, native-sharded, non-tool chat through LiteResident, use Base URL `http://127.0.0.1:8000/v1` (or `http://127.0.0.1:7777/v1` when the app was started with `scripts/launch_chat.py`), any non-empty API key such as `literesident`, and a registered model ID. Qoder's full tool loop should continue to use the documented direct Ollama path until tool forwarding is implemented.

Measured against the running API on 2026-12-06, so this is the expected behaviour rather than a guess: an OpenAI body that carries `tools` and `tool_choice` is accepted (HTTP 200, coherent text) because `ChatCompletionRequest` sets `extra="ignore"` — the tool definitions are dropped, so Qoder receives prose instead of `tool_calls` and cannot drive an agent loop. `qwen4-35b-a3b-cpu` carries its own 32,768-token window and accepts prompts past 4,096 tokens, but prompt processing runs at roughly 21-27 tokens per second, so a Qoder-sized prompt costs minutes before the first token (about three minutes per 5,000 tokens, measured). Use it for standalone questions; repository work still belongs on a smaller profile or the direct Ollama path.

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
  "literesident": {
    "backend": "llama_cpp_sharded",
    "cache_hit": false,
    "verification": "not_run",
    "tokens": {
      "input_tokens": 0,
      "output_tokens": 0,
      "total_tokens": 0,
      "input_source": "backend",
      "output_source": "backend"
    },
    "stats": {}
  }
}
```

Every response, streamed or not, carries `literesident.tokens`: `input_tokens` is the prompt consumed by the request and `output_tokens` is the answer emitted. In a streamed reply the flag arrives on the final chunk next to `usage`. Each source is `backend` when the runtime reported that count and `estimated` when LiteResident substituted the tokenizer fallback; the chat UI shows `Input N tok · Output M tok` under every answer and prefixes an estimated number with `~`. For a multi-segment continuation the counts are the sum across segments, because each segment re-processes the prompt it receives.

The token values above illustrate the schema; real values come from the backend or are explicitly marked as estimates.

`GET /v1/usage` returns the persisted accounting and the model list without loading a model:

```json
{
  "generated_at": "2026-11-29T12:00:00Z",
  "today": "2026-11-29",
  "ledger_path": "D:\\QwenCPU\\data\\logs\\usage_ledger.jsonl",
  "periods": {
    "today": {
      "usage": {"input_tokens": 1024, "output_tokens": 256, "total_tokens": 1280, "requests": 1, "estimated_tokens": 0},
      "models": [{"model": "qwen38-27b-cpu", "input_tokens": 1024, "output_tokens": 256, "total_tokens": 1280, "requests": 1, "estimated_tokens": 0}]
    },
    "7d": {"usage": {}, "models": []},
    "30d": {"usage": {}, "models": []},
    "all": {"usage": {}, "models": []}
  },
  "daily": [{"day": "2026-10-31", "input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "requests": 0}],
  "models": [{"id": "qwen38-27b-cpu", "label": "Qwen3.8 27B CPU", "role": "resident", "backend": "llama_cpp_sharded", "context_tokens": 4096, "estimated_ram_gb": 11.5, "quantization": "UD-Q2_K_XL", "installed": true, "available": true, "loaded": false}]
}
```

`periods` always contains `today`, `7d`, `30d`, and `all`; `daily` always covers the last 30 local days with zero-filled gaps. Period boundaries use the machine's local calendar day. Empty `usage`/`models` objects are abbreviated above; a real response fills every field.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check src scripts tests
```

The default suite is offline and uses mocked transports. Current verification is **640 passed, 1 skipped**, including 46 resident orchestration tests, 18 context-budgeting tests, 27 document-extraction and retrieval tests, 22 knowledge/attachment API tests, 59 focused rolling-memory tests, 29 performance-profiling tests, 6 usage-ledger tests, 3 usage-endpoint tests, 10 native-runtime recovery tests, 34 provider tests that cover the `@provider:model-id` grammar, the separation of provider backends from the local rotation, the remote exemption in the RAM guard, preload refusal, and the catalogue endpoint, 16 external-provider tests that connect a vendor through the API and then prove the pasted key reaches no response body, no log, and no byte on disk while the endpoint, protocol and model ids do survive a restart, and 45 deterministic browser-protocol tests that replay attachment and knowledge-base grounding, drive the cloud picker through a Node `vm` harness, and guard the picker, model-menu and Connect-panel geometry inside desktop and phone viewports; the focused sharding, inventory, generator, backend, and registry files measured **189 tests**, and Ruff passed across `src`, `scripts`, and `tests`. Node.js is used only for the browser protocol tests and is not required to run the app. Provider traffic is exercised with `httpx.MockTransport`, so no test sends a request to a vendor or needs a key. To run the single live local-model test:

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

## Performance profiling and performance-reality checks

Phase one adds `literesident.performance`: a five-run decode benchmark, an async CPU/RAM/I/O sampler, a read-only hardware and acceleration report, an evidence-based bottleneck classifier, and a bounded context optimizer. It does not add shards, download models, or change system settings.

```powershell
# Read-only hardware and acceleration report; no inference request.
.\.venv\Scripts\python.exe scripts\benchmark_performance.py --hardware-only

# Five measured runs per fixed prompt, one warmup, temperature 0, seed 42.
.\.venv\Scripts\python.exe scripts\benchmark_performance.py
```

Artifacts are written under `data/logs/performance/<timestamp>/`: `runs.csv`, `report.md`, `report.json`, and answer hashes in `outputs.json`. The report separates decode tokens/second from prompt-processing tokens/second, records per-core CPU, processor performance relative to the nominal clock, backend process RSS and I/O, native shard hit rate and window coverage, then classifies thermal, shard-I/O, shard-window thrash, speculative, context, memory-bandwidth, or CPU-compute pressure with numeric evidence. The first baseline identified window thrash: a 512 MiB window could not hold the 8.8 GiB weight stream, so every token re-mapped it. Raising the window to 9 GiB on this host moved shard hits from 87-92% to 100% and sustained decode from 0.20 to 0.886 ± 0.063 tokens/s across 15 fixed-prompt runs, with a 10.18 GiB peak working set inside the 20 GiB budget. Short boosts still measure up to 1.84 tokens/s, and Windows reports roughly 70-78% of nominal clock during sustained inference, so compare runs only at the same clock state.

KV-cache bytes, speculative acceptance, and native prefetch accuracy are reported as unavailable rather than estimated. Windows exposes no CPU temperature through psutil, so throttling is inferred only from frequency loss, and the reported clock is a static value rather than a live one. Process I/O counters describe the backend process tree, not whole-device SSD throughput; mapped-file page-in does not appear in them at all.

The context optimizer enforces 4,096 active tokens with a 1,024-token output reserve, a 300-token digest, 600 tokens of compressed evidence from at most five chunks, an 800-token recent tail, and 1,200-token document segments sent as separate requests. The JSONL transcript remains permanent external memory; it is never sent to the model in full. The chat route is unchanged in phase one, so existing behavior is preserved.

The native build reports `Available devices: (none)` on this laptop. Integrated Arc graphics and any NPU need a separate controlled load before a speedup can be claimed; without a discrete GPU, software cannot create GPU-class compute. A RAM disk, a larger page file, or a virtual GPU prevents allocation failures but adds neither RAM bandwidth nor GPU compute.

See [the profiling guide, metric definitions, and classification rules](docs/performance_tuning.md).

## Rolling external memory

Milestone 1 adds `literesident.memory.rolling_memory` for long conversations and segmented long-output generation. It keeps an append-only, session-isolated JSONL transcript and builds a **new shorter prompt for every generation segment**. The transcript is permanent external memory; appending to it does not free or reuse the model's internal KV cache.

The controller enforces the 4,096-token context with a 1,200-token output reserve, compacts older turns into a bounded digest, retrieves cited prior evidence, retains the latest instruction and assistant tail, and regenerates rejected segments without deleting their raw transcript records. Compaction uses the local resident model by default; a deterministic extractive compactor is available for tests and offline operation. Retrieval is currently a deterministic lexical bridge, not production embedding search. API routes and UI metrics are later milestones.

See [the rolling-memory design, commands, and limitations](docs/rolling_memory.md), the [example transcript](examples/rolling_memory/transcript.jsonl), and the [before/after context snapshot](examples/rolling_memory/context_before_after.json). Run the deterministic benchmark with:

```powershell
.\.venv\Scripts\python.exe scripts\benchmark_rolling_memory.py
```

KV-cache byte estimates are reported only when a measured bytes-per-token profile is explicitly supplied. Active-context and configured-capacity estimates are separate; neither is presented as a measurement of the native runtime's allocated KV buffer.

### Whole-model Qwen3.8 baseline — before native sharding

Clean Qwen3.8 runs on 2026-11-27 used 4,096 context, one warmup, two measured runs, the same 149-token prompt, and 64-token answers:

| CPU threads | Mean latency | Mean tokens/s | Mean TTFT | Peak process-tree RSS | First request |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 29.98 s | 2.30 | 1.81 s | 11.35 GB | 292.37 s |
| 12 | 27.59 s | 2.54 | 1.92 s | 11.35 GB | 151.23 s |
| 16 | 26.01 s | 2.68 | 1.94 s | 11.35 GB | 142.59 s |

Sixteen threads gave about 16% more throughput than 8 threads and 5% more than 12 threads, with effectively unchanged peak RSS. The 16-thread run reported 109.61 seconds of backend loading; cold-load times varied substantially. These whole-model Ollama measurements are retained as the pre-sharding baseline and as the provenance of the conservative RAM estimate, not as native-runtime performance claims.

For comparison, an earlier two-run whole-model check on this laptop with `qwen3.5:4b`, 4,096 context, 8 threads, and 64-token answers measured **5.61 s mean latency**, **11.79 tokens/s**, **0.44 s mean time to first token**, and **3.62 GB peak process-tree RSS**. The 27B model is much slower on this CPU but offers greater model capacity.

## Native runtime sharding

All twelve registered profiles use `llama_cpp_sharded`. The managed backend starts one CPU-only `llama-server.exe`, maps the core GGUF, and maps each dense-layer sidecar only while the native graph needs it. Windows reserve/placeholder APIs restore fixed virtual-address placeholders after eviction; a global byte-bounded LRU window caps mapped sidecars. Persistent graph leases reuse the current shard set across consecutive nodes, binary-search the sorted region registry, and synchronize extra mapping work only when the mapped set changes. RMS_NORM+MUL fusion leases both fused nodes before execution. Native tokenization, chat templates, sampling, tensor math, and SSE output remain llama.cpp behavior.

This is **dense transformer-layer streaming**, not per-expert/MoE streaming. For a fused-expert model such as `qwen4-35b-a3b-cpu`, the lease unit is still one whole layer shard: the shard's byte range carries that layer's fused `*_exps` tensors for all 256 experts, so leasing the layer streams every expert at once and leasing a single expert is not implemented. The inventory records the expert ranges as measured `moe_expert` shards so the RAM ledger and status API can report those bytes separately. The native `/shards/status` handshake must report `capability=windows-native-layer-stream-v1`, `runtime_attached=true`, the expected stream-shard count and byte total, the exact configured mmap window, zero failures, and the exact loaded core path before startup succeeds. Completion additionally requires positive map activity and peak mapped bytes within that window. `/v1/shards/status` exposes hits, misses, maps, unmaps, evictions, mapped/peak bytes, process working set, stream bytes, and model identity. The Python `ModelShardManager` can additionally expose its synthetic telemetry, but it does not execute chat.

Generation is serialized end-to-end. The backend declares exclusive model residency, and the RAM guard treats its private working set as reclaimable before a model switch. A missing native status fails closed. Generated files are local, hash-verified, 64 KiB aligned, and individually bounded by the configured mmap window (512 MiB default).

Resident-level verification on 2026-11-28 confirmed all ten inventory entries, a Qwen3.5-to-Phi-4 Mini process switch with cleanup of the old native process, serialized concurrent requests, unload to detached status, and RAM refusal without spawning a process. A fresh browser session streamed a complete answer, switched models, and unloaded cleanly; 390×844 and 1280×800 measurements showed no horizontal overflow or clipped composer. The opt-in live Qwen3.8 integration test also passed.

## Shard inventory and simulation

The optional `ModelShardManager` is disabled by default and is not the chat executor. It provides RAM-guarded byte/mmap shard leases, LRU plus task-affinity caching, typed-prefix and earlier-layer prefetch, telemetry, and a five-strategy synthetic benchmark. Its hypothetical experts, adapters, and indexes are simulation overlays; real chat uses the native dense-layer path described above.

With `OLLAMA_MODELS` pointed at an installed blob store:

```powershell
# Read-only inventory; downloads nothing and changes no Ollama settings.
.\.venv\Scripts\python.exe scripts\inventory_shards.py --context 4096

# A local GGUF that is not an Ollama model, e.g. an imported quant. The entry is merged
# into config\shard_manifest.yaml and every other manifest is kept.
.\.venv\Scripts\python.exe scripts\inventory_shards.py --context 4096 `
  --gguf D:\AI\Models\gguf\qwen4-35b-a3b\Qwen4-35B-A3B-UD-IQ2_XXS.gguf `
  --name qwen4-35b-a3b-cpu --quantization UD-IQ2_XXS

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

The validated inventory covers 16 names in 15 manifests and 883 shard ranges over 109,819,243,072 bytes. `qwen4-35b-a3b-cpu` contributes 83 **measured** expert ranges because its GGUF declares `expert_count = 256`; every other installed model still exposes dense blocks only, so expert routing that is not declared by a header stays hypothetical and is marked `synthetic`. Simulation streams one result for every leased shard, continues after individual shard read or digest failures, and accepts a final completion only after complete delivery is validated; benchmark request failures are recorded without dropping later requests. On 2026-11-27, all 13 model groups and all 1,300 planned responses passed the synthetic completeness gate; resident-plus-retrieval delivered 1.2792x–2.0238x the full-RAM baseline's projected capability per accounted GiB while selected p95 stayed below 85 ms. These are **system simulations, not model-quality or real inference benchmarks**.

Start the service and inspect `http://127.0.0.1:8000/v1/shards/status` for inventory and accounting status. See [the sharding design and measured results](docs/model_sharding.md) for the RAM invariant, validation rules, success criterion, CLI options, and limitations.

## RAM safety and telemetry

- The model budget defaults to 20 GB, with 8 GB reserved for the OS and a 2 GB free-memory floor.
- A model must have a configured RAM estimate or a backend-reported on-disk size. Unknown projections fail closed.
- If a native loaded-model inventory or shard-status request fails, admission fails closed; there is no whole-model fallback.
- Different-model native requests are serialized, and each waiting request rechecks aggregate RAM before starting or switching the managed process.
- Context defaults to 4,096 tokens. The tokenizer estimate deliberately errs high, oldest history is trimmed first, and a prompt that still leaves no room for an answer is rejected instead of silently losing the system prompt.
- If the backend rejects a request with its own `exceed_context_size_error`, LiteResident re-budgets that request from the backend's authoritative `n_prompt_tokens`/`n_ctx` and retries it once on the same backend. The retry never widens the configured window, never runs after partial output has been streamed, and never switches backends. An unrecoverable overflow is reported with the backend's real counts and what to shorten (code `context_overflow`, HTTP 400 for non-streaming requests) instead of a raw backend error body.
- Generation uses async HTTP; no model work runs on the FastAPI event loop.
- Logs rotate under `data/logs/`. Prompts are not recorded unless `telemetry.log_prompts` is explicitly enabled.
- Token counts are appended to `data/logs/usage_ledger.jsonl` (model, backend, input/output tokens, source, UTC timestamp, local day). This ledger is separate from the rotating request logs and is never uploaded; deleting it resets the usage page.
- Backend memory comes from the owned native process's working set and private working set; other local backend inventories remain process-tree estimates.

## Security hardening

The service binds to `127.0.0.1`, which is not the whole threat model: any page open in the same
browser can aim requests at loopback, and a DNS record that resolves to `127.0.0.1` makes a remote
site look local. Every guard below is regression-tested in `tests/test_security.py`.

| Guard | Where | What it stops |
| --- | --- | --- |
| `Host` allow-list | `api/hardening.py` | DNS rebinding from a hostile hostname |
| `Origin` / `Referer` / `Sec-Fetch-Site` check | `api/hardening.py` | cross-site and cross-origin requests to a machine that spends RAM per answer |
| Body ceiling + `411` for chunked | `api/hardening.py`, `api.max_request_body_bytes` | an unbounded or undeclared body buffered by the framework |
| Request schema bounds | `api/schemas.py` | one request reserving the whole machine. A conversation past the ceiling is trimmed to its most recent 64 turns / 400k chars — oldest first, system prompt and live turn kept — and the response reports `context_trimmed`, so a long chat answers instead of being refused. A single turn over 100k chars is still rejected, as trimming cannot help there |
| Validation errors in the error envelope | `api/app.py` | FastAPI's default `{"detail": […]}` 422, which the chat page cannot read and showed as a bare "Request failed (422)" |
| Strict CSP, `nosniff`, `X-Frame-Options`, `no-referrer`, `no-store` | `api/hardening.py` | injected inline script, clickjacking, referrer leakage; UI assets are external files, so no `unsafe-inline` is needed |
| Docs UI disabled | `api/app.py` | a CDN-hosted Swagger bundle, which would be a cloud dependency this CSP cannot serve (`/openapi.json` stays) |
| Connect-time SSRF pinning | `retrieval/documents.py` | a link that validates as public and then rebinds to private space, and `unix://` transports |
| Zip/DOCX limits | `retrieval/documents.py` | decompression bombs (declared and actual bytes), encrypted members, XML entity declarations |
| `trust_env=False`, no redirects | `models/http_utils.py` | an inherited `HTTPS_PROXY` being handed an `Authorization` header |
| Scrubbed child environment | `models/sharded_llama_cpp.py` | API keys and proxy variables leaking into the llama.cpp process |
| Bounded provider bodies | `models/http_utils.py` | a lying vendor endpoint exhausting RAM in an error message or catalogue |
| Streamed-output ceiling | `models/resident.py` | a backend that ignores `max_tokens` and streams forever |
| Error redaction in logs | `telemetry/logging.py` | an echoed prompt or transcript persisted when `telemetry.log_prompts` is off |
| Cloud ref path-segment validation | `models/cloud.py` | `@provider:../../x` walking out of the provider's model collection |
| Keyless vendor persistence | `models/external_providers.py` | a runtime-connected vendor written to disk with its API key, so a Git-ignored file could not become a credential store |
| HTTPS-or-loopback base URL, credential-in-URL refused | `api/schemas.py`, `config.py` | a pasted key sent in cleartext, or `https://user:token@host` hiding a key inside a field that gets logged and echoed |
| Runtime vendor name and id caps | `config.py` | a connected name colliding with an authored provider, or an unbounded catalogue bloating every bootstrap |

Keys stay in `.env` (or the process environment), are held in a Pydantic `PrivateAttr`, and are
never serialised into a settings dump, health response, log line, or error message. Inbound
material is defanged before it reaches the model or the page. Nothing here is optional or
flag-gated; a browser tab cannot generate a completion.

## Connecting a model — sample code

`src/literesident/ui/connect-a-model.md` is the reference for every kind of model this build can
reach, and the app serves it so it is readable in the browser: open the chat UI and click
**Connect a model** in the sidebar (or `/#connect`), or fetch it directly.

```powershell
curl -sS http://127.0.0.1:8000/connect-a-model.md
```

It covers a GGUF file on this machine (native sharded llama.cpp), an Ollama tag, a llama.cpp
server you started, an OpenAI-compatible vendor, the Anthropic and Gemini wire formats, a vendor
not in the catalogue, a protocol nobody has written yet (the six-method `InferenceBackend`
protocol and the two registration points), and client code — Python `openai`, `fetch`, the status
contract, and the RAM guard — so a model type can be connected while software is being developed
rather than looked up in a fixed list.

## Assumptions and limits

- The checked chat configuration uses Qwen3.8-27B at `UD-Q2_K_XL`; nine additional audited text-and-tool profiles are registered, with `qwen3.5:4b` retained as the lighter option.
- CPU thread count, model tags, endpoints, context size, and RAM limits are configurable.
- The local web UI is active, and so is local retrieval for chat attachments and knowledge bases. Capability packs, verification, semantic caching, automatic deep routing, and speculative decoding remain later milestones and are not active.
- Retrieval is lexical (BM25-inspired scoring over tokenized chunks), not embeddings or a vector index. It needs some wording from the question to match, so a paraphrase that shares no terms with a source can miss it; no model file, index, or download is required and nothing leaves the machine.
- Qwen3.8-27B has a verified 9.95 GB source artifact. Its native text sidecars exclude unsupported vision and MTP tensors; the full source blob remains unchanged.
- The full Qwen3.8 family, including the 2.4T-A95B model, cannot run locally on this hardware. The planned fallback is resident-plus-retrieval, with an explicitly configured remote teacher only for optional generation/evaluation—not the default runtime.

## Model references

- [Qwen3.8 repository](https://github.com/QwenLM/Qwen3.8)
- [Official Qwen3.8 collection](https://huggingface.co/collections/Qwen/qwen38)
- [Qwen3.8-27B model card](https://huggingface.co/Qwen/Qwen3.8-27B)
- [Unsloth Qwen3.8-27B GGUF files](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)
- [Unsloth local deployment guide](https://unsloth.ai/docs/models/qwen3.8)
<<<<<<< HEAD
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
=======
- [Google Gemma 4 E4B canonical chat template](https://huggingface.co/google/gemma-4-E4B-it/raw/main/chat_template.jinja)
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
