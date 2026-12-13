<!-- This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
     email: ferdinjoe@gmail.com for any enquiry. -->

# LiteResident

For questions or collaboration: [GitHub](https://github.com/ferdinjoe/) · [LinkedIn](https://www.linkedin.com/in/ferdinjoe/) · Email: ferdinjoe@gmail.com

> This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
> email: ferdinjoe@gmail.com for any enquiry.

> Cite this work as follows:
>Joseph, F. J. J. (n.d.). LiteResident: 27B-Class LLM Inference on a 32 GB CPU-Only Laptop via Memory-Bounded GGUF Layer >Streaming. Retrieved from osf.io/preprints/metaarxiv/q83m6_v1

LiteResident is a local-first, CPU-only inference service for Windows, and Windows is the only place it has been run and measured. Every registered chat model runs through a managed, patched llama.cpp runtime that streams dense transformer-layer GGUF shards through a bounded Windows mmap window. LiteResident adds RAM admission checks, complete streaming generation, context budgeting, incomplete-answer recovery, telemetry, a bundled chat UI, local file and knowledge-base retrieval with cited answers, a CLI, and an OpenAI-compatible API. Optional cloud providers (OpenAI, Anthropic, Google Gemini, Alibaba Cloud Model Studio, DeepSeek, Mistral, Groq, xAI, OpenRouter) are contacted only when their API key exists in `.env`, and a vendor that is not in that list can be connected from the chat UI at runtime. The default Qwen3.8 27B Q2 profile is tuned for a 32 GB machine. [`setup_all.bat --apply`](#one-command-for-the-whole-setup) installs Ollama, fetches the registered models, builds the runtime and opens the chat from one command; that section also lists the dry run and every flag. [Installing on Linux and cloud servers](#installing-on-linux-and-cloud-servers) covers the parts of the service that run there unchanged and the native runtime that does not. Every file in the tree opens with [the authorship watermark](#the-authorship-watermark), and the suite refuses a new one that does not.

## Table of contents

- [What makes it different](#what-makes-it-different)
- [New in the 2026-12-12 build: TwIL-8B (webAI, on IBM Granite 4.2)](#new-in-the-2026-12-12-build-twil-8b-webai-on-ibm-granite-42)
- [New in the 2026-12-09 build: Param2-17B-A2.4B-Thinking](#new-in-the-2026-12-09-build-param2-17b-a24b-thinking)
- [New in this build: tooling that can say no (2026-12-08)](#new-in-this-build-tooling-that-can-say-no-2026-12-08)
- [New in the 2026-12-07 build: three more Ollama models (gpt-oss, DeepSeek-R1, Nemotron)](#new-in-the-2026-12-07-build-three-more-ollama-models-gpt-oss-deepseek-r1-nemotron)
- [New in the 2026-12-06 build: Qwen4-35B-A3B](#new-in-the-2026-12-06-build-qwen4-35b-a3b)
- [Current status](#current-status)
- [Features in this version](#features-in-this-version)
  - [Chat UI (bundled, no build step, no CDN)](#chat-ui-bundled-no-build-step-no-cdn)
  - [Models, backends, and sharding](#models-backends-and-sharding)
  - [RAM safety](#ram-safety)
  - [Complete answers](#complete-answers)
  - [Local retrieval and grounding](#local-retrieval-and-grounding)
  - [Cloud models (optional, key-gated)](#cloud-models-optional-key-gated)
  - [API, CLI, and scripts](#api-cli-and-scripts)
  - [Telemetry](#telemetry)
  - [Benchmarks and analysis](#benchmarks-and-analysis)
  - [Verification](#verification)
- [Model files and generated shards are not included](#model-files-and-generated-shards-are-not-included)
- [Requirements](#requirements)
- [Target architecture](#target-architecture)
- [Project layout](#project-layout)
- [Windows setup](#windows-setup)
  - [One command for the whole setup](#one-command-for-the-whole-setup)
  - [1. Install Python dependencies](#1-install-python-dependencies)
  - [2. Obtain source GGUF blobs](#2-obtain-source-gguf-blobs)
  - [3. Build the native sharded runtime](#3-build-the-native-sharded-runtime)
  - [4. Generate native runtime sidecars](#4-generate-native-runtime-sidecars)
  - [5. Start the chat](#5-start-the-chat)
  - [No whole-model fallback](#no-whole-model-fallback)
  - [Verified Qwen3.8 CPU profile](#verified-qwen38-cpu-profile)
- [Installing on Linux and cloud servers](#installing-on-linux-and-cloud-servers)
  - [What runs on Linux, and what refuses](#what-runs-on-linux-and-what-refuses)
  - [1. Install the service](#1-install-the-service)
  - [2. Give it models Linux can serve](#2-give-it-models-linux-can-serve)
  - [3. Replace the RAM figures with this machine's real ones](#3-replace-the-ram-figures-with-this-machines-real-ones)
  - [4. Reach the service from your own machine](#4-reach-the-service-from-your-own-machine)
  - [5. Run it as a service, or in a container](#5-run-it-as-a-service-or-in-a-container)
  - [AWS, Alibaba Cloud and Azure](#aws-alibaba-cloud-and-azure)
  - [What a Linux port of native sharding would need](#what-a-linux-port-of-native-sharding-would-need)
- [Supported native-sharded model profiles](#supported-native-sharded-model-profiles)
  - [Installed models intentionally not registered](#installed-models-intentionally-not-registered)
- [Run](#run)
  - [Local chat UI](#local-chat-ui)
  - [Attachments and knowledge bases](#attachments-and-knowledge-bases)
  - [Cloud provider models (optional)](#cloud-provider-models-optional)
  - [Use with Qoder](#use-with-qoder)
  - [OpenAI-compatible request](#openai-compatible-request)
- [Tests](#tests)
- [Benchmark](#benchmark)
- [Performance profiling and performance-reality checks](#performance-profiling-and-performance-reality-checks)
  - [Cross-engine head-to-head (opt-in, endpoints only)](#cross-engine-head-to-head-opt-in-endpoints-only)
  - [Serving a model from a third-party engine (opt-in, off by default)](#serving-a-model-from-a-third-party-engine-opt-in-off-by-default)
- [Rolling external memory](#rolling-external-memory)
  - [Whole-model Qwen3.8 baseline — before native sharding](#whole-model-qwen38-baseline--before-native-sharding)
- [Native runtime sharding](#native-runtime-sharding)
- [Shard inventory and simulation](#shard-inventory-and-simulation)
- [RAM safety and telemetry](#ram-safety-and-telemetry)
- [Security hardening](#security-hardening)
- [The authorship watermark](#the-authorship-watermark)
- [Connecting a model — sample code](#connecting-a-model--sample-code)
- [Assumptions and limits](#assumptions-and-limits)
- [Model references](#model-references)

## What makes it different

Nothing here is a wrapper around `llama-server`. The value is in what happens when the weights do not fit, when a response stops early, or when a benchmark number looks too good.

| Selling point | How it is actually enforced |
| --- | --- |
| **A 27B model answers on a 32 GB laptop.** | A patched llama.cpp maps only the dense-layer sidecar the current graph needs, inside a global byte-bounded LRU mmap window, and restores a virtual-address placeholder after eviction. Seventeen profiles run this way; the largest streamed set is 10.68 GiB against 11-14 GiB of free RAM. [src/literesident/models/sharded_llama_cpp.py](src/literesident/models/sharded_llama_cpp.py) |
| **It refuses instead of quietly degrading.** | There is no whole-model fallback to configure away: validation rejects resident, deep-tier, registry and fallback selections *including environment overrides*. Missing artifacts, an unavailable binary, a failed shard-status handshake or a RAM projection miss produce an explicit error with the numbers that caused it. [src/literesident/models/guard.py](src/literesident/models/guard.py) |
| **You learn before the five-minute load whether the window can work.** | The window admission rule compares the manifest's real stream bytes against the configured window and returns a verdict — `refused`, `shortfall_bytes`, `over_commit_bytes` — instead of letting you discover thrash at 0.2 tokens/s. [src/literesident/models/shard_admission.py:249](src/literesident/models/shard_admission.py#L249) |
| **Answers finish.** | When a response stops because of a budget rather than a finish reason, generation continues automatically under a segment cap with repeated-text suppression, a typed **Continue** escape hatch, bounded history compaction so an over-long conversation is trimmed and reported rather than rejected, and stream validation before the final event so a truncated shard stream surfaces as an error. |
| **A load reports what it is doing.** | `/v1/shards/status` carries the exact capability string, shard count and byte total, the window, maps/unmaps/evictions/failures, and `load_throughput`; a `warming` state and a sequential warm-up pass distinguish "slow volume" from "hung". A 427 s load labels itself as 41 MiB/s instead of looking broken. |
| **A benchmark cannot hide the page cache.** | Every run is labelled cold or warm by actually probing the shard files, and `--paired` runs two configs alternately on the same prompt. This matters: identical arguments measured 74.49 and 153.05 prompt tokens/s at the two ends of one sweep. [src/literesident/performance/cache_probe.py:144](src/literesident/performance/cache_probe.py#L144), [src/literesident/performance/paired.py:61](src/literesident/performance/paired.py#L61) |
| **The MoE question got answered with evidence, not a guess.** | An env-gated router-trace hook in the fork records the real selected-expert IDs per token per layer, and an offline simulator replays them — or four synthesised routing models where no trace exists — through LRU and LRU+task-affinity expert caches over a 1/2/4/6/8 GiB sweep at measured per-expert byte strides. Verdict: a perfect expert cache shortens gpt-oss's leased byte path by 4.0 % at best, and the answer moves only 0.1-0.5 % across four routing models, because 1,226 MiB/token of non-expert bytes cannot be leased away. Leasing is a footprint feature, not a speed one. [scripts/expert_cache_sim.py](scripts/expert_cache_sim.py) |
| **Grounding without a model in the parse path.** | Ten document formats are parsed by deterministic local code — never by an LLM — with per-message attachments scoped to the turn that uploaded them, named knowledge bases built from files and public links, and `[S1]`-style citations back to the exact passage. [src/literesident/retrieval/documents.py](src/literesident/retrieval/documents.py) |
| **Cloud models, on your terms, with nothing leaked.** | Nine authored vendors across three wire formats, addressed as `@provider:model-id`, offered only from the vendor's own live catalogue. A vendor missing from the list is registered from the UI at runtime with no config edit and no restart; its endpoint persists to a Git-ignored file and its key persists nowhere — not in a response body, a log, or a byte on disk. [src/literesident/models/external_providers.py](src/literesident/models/external_providers.py) |
| **Restart costs no model time.** | Startup adopts an `llama-server` already running for the same artifact set instead of loading a second copy, and reaps a genuinely orphaned one. [src/literesident/models/resident.py](src/literesident/models/resident.py) |
| **Zero-setup front end.** | The chat UI ships with the app: no build step, no CDN, no network fetch. Conversations, settings and theme live in that browser's `localStorage` and are never uploaded. 27 routes, one OpenAI-shaped error envelope, and a usage ledger that survives restarts. |
| **Measured, or explicitly unavailable.** | KV-cache bytes, speculative acceptance and prefetch accuracy are reported as unavailable rather than estimated. Artifact migration is dry-run by default and hash-verified before it claims a copy. Nothing in this README is a number nobody read off this machine. |

And what it deliberately does not claim: no GPU speedup (the native build reports `Available devices: (none)` on this host), no memory pinning, no speculative decoding, no automatic deep routing, and no quality ranking between profiles — registration proves the runtime executes a model, not that it answers well.

## New in the 2026-12-12 build: TwIL-8B (webAI, on IBM Granite 4.2)

**`twil-8b-cpu` was pulled, inventoried, sharded, loaded and measured on 2026-12-12** — the seventeenth registered profile and the first `granite` architecture in the store. It is an instruction-tuned model whose Hugging Face card names `ibm-granite/granite-4.2-8b` as its base, converted by webAI, and it answers at **8.97-9.08 tokens/s warm**, which is the same band as `llama3.1:8b-instruct-q6` (8.81 tokens/s): two 8B dense models, one machine, the same bandwidth ceiling.

| Fact | `twil-8b-cpu` |
| --- | --- |
| Source | `hf.co/webAI-Official/TwIL-8B:Q4_K_M-balanced`, a 5,347,917,568-byte blob, SHA-256 `17bda82d2608ca61b6aca48394f212349ef1515d0d9a2e6edee06619152faa0e` |
| Tag deviation | The requested `:Q4_K_M` does not resolve — Ollama answers `400: The specified tag is not available in the repository`. The repo publishes two Q4_K_M builds, `-balanced` and `-verbose`, so `-balanced` was pulled as the shorter-trace variant |
| Architecture | `granite`, 8,791,592,960 parameters in 40 blocks, 4,096 wide, 32 attention heads over 8 KV heads at 128 rotary, vocab 100,352, 131,072 native context |
| Tensor shape | Nine tensors per block and no bias of any kind — the llama tensor set, which is why granite needed two table entries and not a new shard shape |
| Two block sizes | 20 sidecars of 126,697,472 range bytes and 20 of 112,099,328, at identical element counts. In blocks 0-4, 7, 10, 13 and up, `attn_v` and `ffn_down` cost 210 bytes per 256 weights against 144 everywhere else, and the blob records `quantize.imatrix.file`, so that is imatrix-calibrated precision, not a different layer type |
| Inventory | 41 measured ranges: one 568,410,112-byte resident core and 40 streamable sidecars, 4,775,936,000 range bytes, written as 4,777,574,400 stream bytes (4,556 MiB) against the 11,264 MiB window |
| Native handshake | `windows-native-layer-stream-v1`, 40 maps / 0 unmaps / 0 evictions / 0 failures, 15,560 hits, 40 misses, peak mapped bytes equal to the entire stream |
| Cold load | 60.955 s, 83.7 MiB/s apparent load throughput, 2.88 s to first token, 8.81 tokens/s, 37.7 prompt tokens/s, a complete 129-token answer ending in `stop` |
| Warm load | 7.531 s through the service once the page cache holds the artifact, against 60.955 s cold — 8.1x, which is the storage-volume difference already documented for Qwen4, not a shard-logic one. The harness measured 10.797 s (472.5 MiB/s) for the same artifact on its own spawn |
| Thinking switch | Proven live in both directions. With the profile default `thinking: false` the reply carried 0 characters of reasoning; the same request sent with `"thinking": true` returned 1,330 characters in `reasoning_content` beside 329 in `content` at 8.35 tokens/s — and ended on `length`, because the reasoning block is billed against the same 512-token profile budget, so that answer is a truncated one, not a finished one |
| Warm paired speed | 9.08 and 8.97 tokens/s through the service; six harness runs at 7.88-8.78 tokens/s, every run labelled warm at a 1,590-2,320 MiB/s cache probe. The harness's own prefill figure (8.40-8.82 prompt tokens/s) is an end-to-end rate computed against a latency that includes the spawn and load, so it is not comparable with the 37.7-41.5 prompt tokens/s the service reports for a warm backend |
| RAM | Peak backend working set 7.2197 GiB on all six harness runs and 7.2202 GiB on all four live requests, a 0.05 % spread; cross-checked by an independent 1 Hz sampler at 7.157 GiB of RSS. Steady working set 5.47-5.52 GiB. The registry records the rounded-up **7.3 GB, measured** |
| Admission | `ok`: 4,556 MiB of stream plus the 2,048 MiB free-RAM reserve fits 12,144 MiB of memory free at the handshake, with 6,708 MiB of window headroom |

Three things came out of this import beyond the profile itself.

- **`granite` was already a supported shard shape.** The model's GGUF uses llama's nine-tensor block layout, so support was one entry in `_DENSE_BLOCK_SUFFIXES` plus membership in `_DERIVED_KV_ARCHITECTURES` — granite declares `head_count` and `head_count_kv` but no `attention.key_length`, so the head width has to be derived from `embedding_length / head_count`. Nothing else about the sharding path changed. [scripts/inventory_shards.py](scripts/inventory_shards.py)
- **The RAM guard refused the first request, correctly.** With a 7.0 GB configured projection and only 8.48 GB free, `/v1/chat/completions` answered 503 in 0.32 s: `only 8.48 GB is available; 9.00 GB is required to preserve the configured free-memory reserve`. The hold was an adopted orphaned `llama-server` from a previous session; `POST /v1/models/unload` released it in 2.07 s and free RAM went 8.48 → 16.99 GB. Nothing was killed by hand and no artifact was touched.
- **No CPU knob is warranted, on measurement rather than on assumption.** Mean CPU utilisation across the six warm runs was 36.5-55.5 % with a 100 % shard hit rate, `frequency_drop_fraction` was 0.0 with the processor running at 120-124 % of nominal, and the stream sits 6.7 GiB inside the mmap window, so there is no thrash to relieve and no core starvation to fix. The harness classified the bottleneck `insufficient_evidence` at low confidence and recommended no change, so the profile pins no thread count and no batch flag, exactly like the other non-Qwen4 profiles.

How to use it:

- **Chat UI** — pick **`twil-8b-cpu`** in the model menu. Unlike the two locked reasoning profiles, its Thinking switch really works: the blob's chat template honours `enable_thinking`, so turning reasoning off is served as reasoning-off.
- **API** — send `"model": "twil-8b-cpu"` to `/v1/chat/completions`, streaming or not.
- **CLI** — `literesident chat --model twil-8b-cpu`.
- **Qoder** — base URL `http://127.0.0.1:7777/v1`, any non-empty key, model ID `twil-8b-cpu`. Full steps in [Use with Qoder](#use-with-qoder).

Limits, stated plainly: the licence is **webAI Non-Commercial License ver. 1.0**, read from the same Hugging Face repo the blob came from, over an Apache-2.0 `ibm-granite/granite-4.2-8b` base — §3.3 says the work and its derivatives *"only may be used or intended for use non-commercially"* and defines that as *"for non-commercial research and educational purposes only"*. So this profile is for personal and evaluation use, not for any hosted, SaaS or shipped serving path, and its shard tree under `data/runtime_shards/` inherits that restriction. [docs/licence_review.md](docs/licence_review.md) carries the clause-by-clause record. The 4,096-token window is a RAM choice, not a capability ceiling: the GGUF declares 131,072 native, and at 163,840 KV bytes per token every extra 4,096 tokens costs another 640 MiB. Sampling stays at the project-wide `0.7 / 0.8 / top-k 20` rather than the vendor's declared `1.0 / 0.95`, because those numbers ship with the long-reasoning mode this profile disables; that is a stated deviation, not a measured improvement. `qwen38-27b-cpu` remains the default.

## New in the 2026-12-09 build: Param2-17B-A2.4B-Thinking

**`param2-17b-a2-4b-cpu` was downloaded, verified, inventoried, sharded, loaded and measured on 2026-12-09** — the sixteenth registered profile, the second mixture-of-experts import, and the first profile that answers at chat speed: **21.2 tokens/s warm**, against 1.84 for the Qwen3.8-27B default and 5.62 for Qwen4. It is a 17.41 B-parameter `bailingmoe2` model with 64 routed experts per block and only 6 active plus 2 shared, so about 2.4 B parameters participate in each token, and on a bandwidth-bound machine that is the whole story.

| Fact | `param2-17b-a2-4b-cpu` |
| --- | --- |
| Source | `hf.co/militresearch/Param2-17B-A2.4B-Thinking-GGUF:Q4_K_M`, one 10,543,617,344-byte file, SHA-256 `e84708cc8261f600c8dd8eaadac15395457a12101220e4b3dc364977bb73604a` — byte-for-byte the vendor's digest |
| Architecture | `bailingmoe2`, 21 blocks, 64 routed experts with 6 active plus 2 shared, one leading dense block; registered as a text profile, not a tools profile |
| Inventory | 142 measured ranges: 82 dense-layer, 60 `moe_expert`, 10,535,280,128 bytes |
| Runtime shards | 1 core (370,823,168) + 21 streamable sidecars = 10,173,939,712 stream bytes (9.475 GiB), the third-largest stream in the registry |
| Native handshake | `windows-native-layer-stream-v1`, 21 maps / 0 unmaps / 0 evictions / 0 failures, 19,980 hits, 21 misses, peak mapped bytes equal to the entire stream |
| Cold load | 227.48 s model load, 54.70 s to first token, 56.00 s for the whole reply, 14.51 tokens/s decode, 4.86 prompt tokens/s |
| Warm paired speed | 21.204 ± 0.774 tokens/s at 16 threads against 20.396 ± 3.619 at 8, over nine matched pairs all labelled warm; prefill 38.8-40.3 tokens/s; peak working set identical, so the profile pins no thread count |
| RAM | Peak backend RSS 15.082 GB — every `*_gb` figure here is bytes ÷ 2³⁰, so GiB — reproduced across three measurement passes on 2026-12-09 (15.0819 to 15.0823); system available fell 16.97 GB → 9.49 GB |
| Admission | `degraded`, not refused: 9,703 MiB of stream plus the 2,048 MiB reserve exceeded the 9,709 MiB free at spawn, so some shard pages re-read from disk during decode |
| Complete answer | 68 characters of answer plus 554 characters of reasoning, `finish_reason stop`, 176 completion tokens, from a request that asked for 96 |

Three findings came out of the import, and none of them was the one expected.

- **Its experts are the first on this machine that could actually be leased.** Every per-expert stride is an exact multiple of 4096 (2,359,296 or 3,440,640 bytes) and every expert stack starts at the same 1,856-byte page residue, so isolating one expert costs one extra page — 0.17 % against gpt-oss's 2.1 % — and experts are 95.2 % of the streamed bytes rather than gpt-oss's 88.8 %. That removes the file-level objection to per-expert leasing. It does not overturn the throughput verdict: the runtime still leases whole layer shards, and the layer's non-expert traffic is what sets the per-token byte bill. Recorded in [docs/model_sharding.md](docs/model_sharding.md).
- **A short answer budget silently produced no answer at all.** The chat template opens every reply inside a reasoning block, and that block is billed against the same `max_tokens`. All 18 runs of the paired A/B — capped at 96, 160 and 192 tokens — returned a full chain of thought and zero characters of answer. For a profile marked `thinking_locked`, the profile budget is now a floor rather than a default, so a 96-token request is served at 512 and answers. The UI half of the same rule — a locked profile sends `thinking: true` whatever the toggle says — broke 23 browser-protocol scenarios on contact, because that suite runs `app.js` functions inside a Node `vm` and extracts each one by name: the new `thinkingForModel` helper was never in the list, so it threw before `fetch` and every stream test reported zero request bodies instead of a missing function. [src/literesident/models/resident.py](src/literesident/models/resident.py), [tests/test_ui_stream.py](tests/test_ui_stream.py)
- **The cache-state probe had never run warm.** `--paired` exists to refuse cross-cache averaging, but every probe since it shipped measured a cold volume, where a 2 MiB read takes long enough to time. Windows backs `time.monotonic` with `GetTickCount64` at a 15.6 ms tick, so a cached read of the same bytes reported an elapsed time of exactly zero, classified as `unknown`, and the note formatter crashed on the missing rate. The probe now uses `perf_counter`, labels an untimed read honestly instead of inventing a state, and the first warm samples it produced measured 1,568 and 2,293 MiB/s, with the 18 per-run probes in the paired set spanning 1,194.6-2,518.6 MiB/s — against 16.0-125.0 MiB/s cold. [src/literesident/performance/cache_probe.py](src/literesident/performance/cache_probe.py)

How to use it:

- **Chat UI** — pick **`param2-17b-a2-4b-cpu`** in the model menu. The Thinking switch shows as on and disabled for this profile and for `deepseek-r1:14b`, because neither can be talked out of reasoning; the reasoning arrives in its own collapsible block above the answer.
- **API** — send `"model": "param2-17b-a2-4b-cpu"` to `/v1/chat/completions`, streaming or not. Chain of thought is returned as `delta.reasoning_content` while streaming and as `reasoning_content` on the buffered message.
- **CLI** — `literesident chat --model param2-17b-a2-4b-cpu`.
- **Qoder** — base URL `http://127.0.0.1:7777/v1`, any non-empty key, model ID `param2-17b-a2-4b-cpu`.

Limits, stated plainly: `thinking: false` is refused rather than honoured, because the only thing that flag does to this template is prefill a stub and answer in about sixty characters of junk; the profile keeps a 4,096-token window even though the GGUF declares 32,768 native, because the reasoning block and the answer share it; 15.1 GB of peak RSS makes this the largest RAM projection in the registry, so nothing else should be loaded alongside it; and admission reports `degraded` on a machine with this much already resident, which is page re-reads, not a refusal. `qwen38-27b-cpu` remains the default.

One restart caveat, verified rather than assumed: a service started before this build lists all sixteen models — the registry is read from disk at startup — but its `/v1/ui/bootstrap` still reports `estimated_ram_gb: 14.5` for this profile and omits `thinking_locked` entirely, because both the projection and the field arrive with this code. So an already-running server will shard and answer correctly while quietly serving neither the floor nor the disabled toggle. It takes a restart to pick the profile up as configured.

## New in this build: tooling that can say no (2026-12-08)

Five additions, all of them built to answer a question the earlier build could only guess at. None of them changes how an ordinary chat request is served: warm-up is off by default, the trace hook needs an environment variable, and the migration tool refuses to copy until you say `--apply`.

| Addition | The measured result |
| --- | --- |
| **Window admission rule** | Compares a profile's real stream bytes against the configured mmap window *before* spawning. At the shipped 11,264 MiB: `gpt-oss:20b` admits with a 330 MiB margin, `qwen4-35b-a3b-cpu` with 557 MiB, and no installed profile is refused. The refusal text carries the numbers — the rule exists because a 6,144 MiB window on a 10,934 MiB stream silently decoded at 1.89 instead of 14.40 tokens/s. The GGUF header walk costs 0.05-0.82 s per core, runs in a worker thread, and is cached. [src/literesident/models/shard_admission.py](src/literesident/models/shard_admission.py) |
| **Cache-state probe + paired A/B** | Every run is now labelled cold or warm by sampling the actual sidecars, and `--paired` refuses to average across cache states. This is not pedantry: all 15 profiles probed cold at the time of writing, at 16.0-125.0 MiB/s sample reads against a 450 MiB/s warm threshold, and the first warm run ever taken (Param2, 2026-12-09) measured 1,568-2,293 MiB/s — a 2.5x rate difference on the same profile. That run also found a clock bug: Windows backs `time.monotonic` with `GetTickCount64` at 15.6 ms, so a cached read timed as zero and the probe formatted a `None` rate. The probe now uses `perf_counter` and labels an untimed read instead of inventing a state. [src/literesident/performance/cache_probe.py](src/literesident/performance/cache_probe.py) |
| **Post-load sequential warm-up** (opt-in, off) | The pass exists, reports `warming` in `/v1/shards/status` and the UI, and cancels cleanly — and the honest finding is that its own RAM gate disables it on exactly the profiles that need it: 6.78 GiB free against 10.68 GiB of gpt-oss stream, so it self-skips. All 16 profiles are 90.23 GiB, or 37.8 minutes of reading. [src/literesident/models/shard_warmup.py](src/literesident/models/shard_warmup.py) |
| **Verified artifact migration** (dry-run first) | Ran against the real artifact set: 15 profiles, 117,055,365,748 bytes, destination free 482.93 GiB, `estimated copy time 45 min 42 s at 40.7 MiB/s`, `dry run: nothing was copied`. The estimate is flagged `estimate_is_model: true`; a profile is either complete and hash-verified or not adoptable at all; a source file is never opened for writing. [scripts/migrate_artifacts.py](scripts/migrate_artifacts.py) |
| **Router-trace hook + expert-cache simulator** | Answers whether leasing one expert instead of a whole layer shard pays off. **It does not, for speed.** Across four routing models at an 8 GiB cache, gpt-oss's leased byte path spans 1,231.95-1,238.11 MiB/token — a 0.5 % spread — because 1,226 MiB/token of non-expert bytes cannot be leased away and the top-4 experts are only 50.56 MiB/token. Verdict: no-go on throughput, conditional go only as a RAM-footprint feature. [scripts/expert_cache_sim.py](scripts/expert_cache_sim.py) |

Two things came out of the expert-cache study that are worth stating on the front page.

**The fork's layout had to be measured, not assumed.** Expert stacks are contiguous, so an expert is addressable as `base + id * stride` — but gpt-oss's stride is 4,406,400 bytes and `4,406,400 % 4096 = 3200`, so an expert does not start on a page boundary and Windows can only map pages. qwen4's stride changes with depth (843,776 B for layers 0-31, 1,073,152 for 32-39, 1,769,472 for 40), all page multiples, so a lease table must be per layer rather than per model. The recorder also had to be re-pointed: this fork wires `MUL_MAT_ID` as `(weights, activations, ids)` while upstream uses `(ids, weights, activations)`, and reading `src[1]` produces a header-only trace with no error.

**A missing measurement was turned into a product fact.** The live MoE capture never happened: the tracing server reached a 16.59 GiB working set *during load* with free RAM down to 1.65 GiB, because `load_tensors` maps every stream shard whole and only converts them to windowed placeholders afterwards. So `shard_window_mib` bounds the decode, never the load. The capture driver now enforces a free-RAM floor and terminates its own child, which is how both aborted runs ended. To keep the decision from waiting on that trace, the simulator synthesises routing (`--synthesize doc:temporal`), and the 0.1-0.5 % spread across four models is exactly what makes the answer insensitive to the missing data.

```powershell
# Stream bytes per profile, which is what a window has to cover
.\.venv\Scripts\python.exe scripts\inventory_shards.py --context 4096

# Cold-vs-warm-safe A/B of two configs on one prompt
.\.venv\Scripts\python.exe scripts\benchmark_performance.py --model gpt-oss:20b `
  --paired t10:cpu_threads=10 --paired t16:cpu_threads=16

# Expert geometry read straight off the installed shards, then a capacity sweep
.\.venv\Scripts\python.exe scripts\expert_cache_sim.py --dump-geometry `
  --manifest data\runtime_shards\gpt-oss-20b\manifest.json
.\.venv\Scripts\python.exe scripts\expert_cache_sim.py `
  --manifest data\runtime_shards\gpt-oss-20b\manifest.json `
  --synthesize document-qa:zipf --synthesize lesson-plan:task_affine --page-bytes 4096
```

The full record — geometry tables, the sweep, the five numbered go/no-go reasons, and the commands to capture a real trace once the service is stopped — is in [docs/model_sharding.md](docs/model_sharding.md), sections "Verified artifact migration", "Post-load shard warm-up", "Window admission rule" and "Router trace hook and the expert-cache model".

## New in the 2026-12-07 build: three more Ollama models (gpt-oss, DeepSeek-R1, Nemotron)

**`gpt-oss:20b`, `deepseek-r1:14b`, and `nemotron-mini:4b` were added on 2026-12-07** — pulled into the local Ollama store, inventoried from their real GGUF tensors, sharded, loaded, and measured on this 32 GB machine. `gpt-oss:20b` is the first OpenAI-authored profile in the registry and, at 10.68 GiB, now holds the largest streamed shard set; `deepseek-r1:14b` is the first profile registered with thinking left on; `nemotron-mini:4b` carries the smallest RAM projection in the registry and is the fastest profile measured through the native runtime at 19.3 tokens/s.

| Fact | `gpt-oss:20b` | `deepseek-r1:14b` | `nemotron-mini:4b` |
| --- | --- | --- | --- |
| Ollama source | 13,793,422,816-byte blob, `gpt-oss` arch, 20.9B params, MXFP4 weights | 8,988,109,952-byte blob, `qwen2` arch, 14.8B params, Q4_K_M | 2,697,386,784-byte blob, `nemotron` arch, 4.2B params, Q4_K_M |
| Ollama capabilities | completion, tools, thinking (low/medium/high) | completion, tools, thinking | completion, tools |
| Native → profile context | 131,072 → **4,096** | 131,072 → **4,096** | 4,096 → **4,096** (cannot widen) |
| Runtime shards | one 2,330,310,112-byte core + 24 identical 477,691,904-byte streams | one 1,082,567,744-byte core + 48 streams of 154,927,104-174,522,368 bytes | one 1,093,833,536-byte core + 32 streams of 46,071,808-54,198,272 bytes |
| Streamed bytes | **11,464,605,696** (10.68 GiB) | 7,906,787,328 (7.36 GiB) | 1,604,321,280 (1.49 GiB) |
| Shard lease | 24 maps, 0 unmaps, **0 evictions, 0 failures**, 55,080 hits | 48 maps, 0 unmaps, **0 evictions, 0 failures**, 20,544 hits | 32 maps, 0 unmaps, **0 evictions, 0 failures**, 448 hits |
| Decode (clean 2-run bench) | **14.29-14.50 tok/s** | **5.69-5.80 tok/s** | **19.21-19.31 tok/s** |
| Cold load | 427.35 s isolated, 104.38 s through the app | 236.32 s isolated, 233.54 s through the app | 70.68 s isolated, 3.73 s warm |
| Peak backend RSS | 19.07 GB during load, 12.05 GB steady (9.93 GB of it committed private) | 12.01 GB | 2.68 GB |
| Registry projection | 12.1 GB, measured | 12.1 GB, measured | 2.8 GB, measured |
| Live answer through `/v1/chat/completions` | 102 tokens, `finish_reason stop`, correct three-branch answer with every ChatML marker removed | 77 tokens, `finish_reason stop`, "The capital of France is Paris." | 4 tokens, `finish_reason stop`, "LiteResident" — it names the service from the system prompt |

How to use them:

- **Chat UI** — pick any of the three in the model menu under **Local models**; the app evicts the previous model and loads the new one. `qwen38-27b-cpu` remains the default.
- **API** — send `"model": "gpt-oss:20b"` (or `deepseek-r1:14b`, `nemotron-mini:4b`) to `/v1/chat/completions`.
- **Qoder** — add an OpenAI-compatible custom model with base URL `http://127.0.0.1:7777/v1`, any non-empty API key, and the model ID above. `ollama list` now also carries the three names, so Qoder's direct-Ollama path can reach them too, without LiteResident's guard.
- **Ollama directly** — all three names answer through Ollama's own `/api/generate`, from the same blobs the inventory measured (see the table below). Ollama maps the whole model and does not stream shards, so check `ollama ps` and `ollama stop <model>` between them.

Running the three through Ollama itself, 48-64 tokens, temperature 0.2, Ollama 0.40.21:

| Model | Result |
| --- | --- |
| `nemotron-mini:4b` | 74.5 s total, 70.6 s of it load, `done_reason length`, 48 tokens, correct three-branch answer |
| `deepseek-r1:14b` | 230.5 s total, 219.2 s of it load, `done_reason length`, 64 tokens — all 64 are chain of thought, so no answer text lands in the reply; the same prompt completes through LiteResident |
| `gpt-oss:20b` | **fails on a stock server** with `HTTP 500: timed out waiting for llama-server to start` at 302.2 s, because Ollama's default load timeout is 300 s and this blob takes 331-340 s to map. Started with `OLLAMA_LOAD_TIMEOUT=1800`, the same request returned `done_reason stop` in 343.0 s: `- Executive / - Legislative / - Judicial` |

`POST /api/stop` returns 404 on this Ollama build; `ollama stop <model>` is the way to release a model between runs.

Two findings came out of the live runs. Both are fixed in code, not just recorded:

1. **gpt-oss leaks its reasoning channel into the answer text.** Its reasoning is a ChatML channel, not a switch, and the pinned llama.cpp build leaves the transition tokens in `delta.content` even with `--reasoning off`, so a raw reply arrived as `...analysis...<|end|><|start|>assistant<|channel|>final<|message|>...answer...`. The new per-profile `scrub_chatml_markers` flag removes those markers from the streamed answer — including transitions split across fragments or broken by the newline the template emits — while leaving ordinary prose untouched. A regression test replays that fragmented transition, and the live run above reports no `<|` marker and no stray channel word in the answer.
2. **A narrower mmap window does not save RAM for a model whose stream already fits it.** Re-benchmarking `gpt-oss:20b` at `shard_window_mib: 6144` left the peak working set unchanged at 19.07 GB and cut decode from 14.40 to 1.89 tokens/s, so `config/settings.yaml` keeps 11,264 MiB and the experiment is recorded there instead of being repeated. Its 19.07 GB load-time peak is also not a reservation: only 9.93 GB is committed private memory, and system-available RAM dipped to 0.43 GB during that load before recovering to 7.36 GB.

Limits, stated plainly: `gpt-oss:20b` wants the machine largely to itself, and its thinking text still prefixes the answer because the model emits it as prose; `deepseek-r1:14b` shares one 4,096-token window between chain of thought and answer, so long reasoning crowds out the reply; `nemotron-mini:4b` is capped at 4,096 tokens by its own GGUF. None of the three is a default; `qwen38-27b-cpu` remains the everyday profile and `qwen4-35b-a3b-cpu` remains the largest artifact.

## New in the 2026-12-06 build: Qwen4-35B-A3B

**`qwen4-35b-a3b-cpu` was added on 2026-12-06** — imported, sharded, loaded, and measured, not merely listed. It is the largest artifact this build can run and the first 256-expert mixture-of-experts profile in the registry.

| Fact | Verified value |
| --- | --- |
| Source | `unsloth/Qwen4-35B-A3B-GGUF` `UD-IQ2_XXS`, two split files merged locally into one 23,396,782,240-byte GGUF (SHA-256 `70ea5163…09c346`); the Ollama store is untouched |
| Shape | 41 layers (30 recurrent, 11 full-attention), 256 routed experts with 8 active per token, plus a lazily-read 10.73 GiB per-layer embedding table |
| Runtime | one 11.34 GiB resident core plus 41 stream shards totalling 10.46 GiB, held in an 11,264 MiB mmap window |
| Decode | **5.62 tokens/s** at 10 CPU threads — 0.88 under the old 9,216 MiB window, 4.21 at the global 16 threads |
| Context | **32,768 tokens** (KV 83,968 bytes/token); a 4,997-token request returned HTTP 200 |
| Memory | 9.34 GiB measured peak backend working set at 32,768 tokens (8.05 GiB at 4,096); 11.0 GiB recorded projection, inside the 20 GiB budget |
| Shard lease | 40 maps, **0 evictions, 0 failures** on every verified run |

How to use it:

- **Chat UI** — choose `qwen4-35b-a3b-cpu` in the model menu; it loads on selection and evicts the previous model. `qwen38-27b-cpu` remains the default.
- **API** — send `"model": "qwen4-35b-a3b-cpu"` to `/v1/chat/completions` (the app switches the resident model automatically).
- **Qoder** — add an OpenAI-compatible custom model with base URL `http://127.0.0.1:7777/v1`, any non-empty API key, and model ID `qwen4-35b-a3b-cpu`.

Limits, stated plainly: decode is memory-bandwidth bound, so fewer threads is faster; the routed experts are fused into one tensor per projection per layer, so the lease unit is a whole 238–464 MiB layer shard and a single expert cannot be leased; prompt processing runs at 21–27 tokens/s, so a long prompt takes minutes before the first token; tool calls are not forwarded, so Qoder gets prose, not an agent loop. 5.62 tokens/s suits an occasional long-form answer, not interactive chat. The full measurement record is in [docs/model_sharding.md](docs/model_sharding.md).

## Current status

Implemented and verified: **three more Ollama profiles on this machine — `gpt-oss:20b`, `deepseek-r1:14b`, and `nemotron-mini:4b`** (pulled, inventoried, sharded, loaded, and measured on 2026-12-07), **the Qwen4-35B-A3B 256-expert MoE profile** (imported from a locally merged GGUF, sharded, and measured on this machine), **the Param2-17B-A2.4B-Thinking MoE profile** (downloaded, digest-verified, inventoried, sharded, loaded and measured on 2026-12-09, with its reasoning channel surfaced), native dense-layer runtime sharding for all seventeen registered profiles (the fifteen audited Ollama text-and-tool profiles plus the two direct-GGUF MoE text profiles), RAM guardrails, a pre-spawn window admission rule, cache-state-aware paired benchmarking, dry-run-first verified artifact migration, an offline MoE expert-cache study with an explicit go/no-go, complete streaming generation, context compaction, bounded continuation, telemetry, FastAPI/OpenAI-compatible endpoints, a local chat UI, deterministic multi-format document ingestion (chat attachments and named knowledge bases built from files and public links) with `[S1]`-style citations, optional key-gated cloud models selected as `@provider:model-id`, cloud vendors connected at runtime from the chat UI without editing a config file, CLI tools, benchmarks, and tests. The separate `ModelShardManager` provides inventory, SSD/mmap shard accounting, cache/prefetch simulation, and five synthetic benchmark strategies; it is disabled by default and is not the chat executor.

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

- Sixteen registered CPU profiles, each pinned to the native sharded backend with its own RAM estimate: `qwen38-27b-cpu`, `qwen3:14b`, `qwen2.5:14b`, `qwen2.5-coder:14b`, `qwen2.5-coder:7b`, `mistral:7b`, `phi4-mini:latest`, `gemma4:e4b`, `llama3.1:8b-instruct-q6`, `qwen3.5:4b`, `mashriram/sarvam-1:latest`, **`qwen4-35b-a3b-cpu`** (256-expert MoE, added 2026-12-06 — see [the 2026-12-06 build](#new-in-the-2026-12-06-build-qwen4-35b-a3b)), **`gpt-oss:20b`**, **`deepseek-r1:14b`**, **`nemotron-mini:4b`** (added 2026-12-07 — see [the 2026-12-07 build](#new-in-the-2026-12-07-build-three-more-ollama-models-gpt-oss-deepseek-r1-nemotron)), and **`param2-17b-a2-4b-cpu`** (64-expert MoE, added 2026-12-09 — see [the 2026-12-09 build](#new-in-the-2026-12-09-build-param2-17b-a24b-thinking)).
- A managed, patched `llama.cpp` runtime streams dense transformer-layer GGUF shards through a bounded Windows mmap window, so a 27B Q2 profile answers on a 32 GB machine.
- Native runtime adoption across restarts: startup adopts an already-running shard server for the same artifact set instead of loading a second copy, and reaps a genuinely orphaned one.
- A sequential warm-up pass touches every stream shard after the core loads, and the status API carries a distinct `warming` state, so a cold artifact is not mistaken for a hung one. [src/literesident/models/shard_warmup.py](src/literesident/models/shard_warmup.py)
- Ollama and a self-started `llama-server` remain selectable backends in `config/settings.yaml`.
- A per-profile context window is reported from the registry, never inferred (4,096 in every profile except Qwen4's 32,768); an unknown window is omitted rather than guessed.

### RAM safety

- Every load and every continuation segment is re-projected against the budget before it is allowed; an over-budget request fails closed with the numbers that produced the decision.
- The **window admission rule** additionally checks the configured mmap window against the profile's real stream bytes and reports a shortfall or over-commit as a verdict, so an under-sized window is named before the load rather than as slow decode afterwards. [src/literesident/models/shard_admission.py](src/literesident/models/shard_admission.py)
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

- 27 routes: OpenAI-compatible `POST /v1/chat/completions` (stream and non-stream), `GET /v1/models`, `POST /v1/models/load`, `POST /v1/models/unload`, `/health`, `/v1/status`, `/v1/shards/status`, `/v1/usage`, `/v1/ui/bootstrap`, attachments, knowledge bases, providers, and the external-vendor connect/remove pair.
- Errors use one OpenAI-shaped envelope, including validation failures, so a client never parses two error dialects.
- CLI: `literesident serve`, `chat`, `status`, `models`.
- Scripts: `launch_chat.py` (starts the chat and refuses a stale server on the port), `build_sharded_llama_cpp.py`, `generate_runtime_shards.py`, `inventory_shards.py`, `create_ollama_model.py`, `setup_ollama.py`, `benchmark.py`, `benchmark_performance.py`, `benchmark_shards.py`, `benchmark_rolling_memory.py`, `migrate_artifacts.py` (dry-run by default, hash-verified), `expert_cache_sim.py` (offline expert-cache replay).

### Telemetry

- Structured request logs with redaction, and a persistent per-generation usage ledger at `data/logs/usage_ledger.jsonl` that survives restarts; a failed ledger write never fails the answer.
- Per-token accounting flagged as exact or `~estimated`, and a Usage page with today / 7-day / 30-day / all-time cards, a 30-day chart, and a per-model breakdown.

### Benchmarks and analysis

- `ModelShardManager`: GGUF inventory, SSD/mmap shard accounting, cache and prefetch simulation, and five synthetic strategies, each streamed as produced and validated before completion. It is a separate subsystem and disabled by default.
- A read-only hardware and acceleration profiler, five-run measured prompts, performance-reality checks, and a bounded context optimizer.
- **Cache-state-aware measurement**: a page-cache probe labels each run cold or warm, and `--paired` runs two configs alternately on the same prompt so a result cannot be a cache artifact. `scripts/benchmark_performance.py --paired t10:cpu_threads=10 --paired t16:cpu_threads=16`.
- **An expert-cache study that could say no.** An opt-in router-trace hook in the fork records the real selected-expert IDs per token per layer; `scripts/expert_cache_sim.py` replays traces — or four synthetic routing models when no trace exists — through LRU, LRU+task-affinity, and a learned-hot-set policy that models Colibri's `.coli_usage` pin table, over a 1/2/4/6/8 GiB sweep at measured per-expert byte strides, and returns hit rate, bytes/token, a decode ceiling and an explicit go/no-go. `--lookahead` adds the two ceilings a router predictor would have to beat. Findings and the leasing decision: [docs/expert_cache_model.md](docs/expert_cache_model.md), with the earlier record in [docs/model_sharding.md](docs/model_sharding.md).
- `literesident.memory.rolling_memory`: an append-only session transcript, bounded digest compaction, cited recall of prior turns, and segment regeneration, driven today by its own benchmark rather than the chat route.

### Verification

- **981 passed, 1 skipped in 212.74 s** offline by default, with Ruff clean across `src`, `tests`, `scripts`, and `examples`; provider traffic is mocked, so no test needs a key or reaches a vendor. The 2026-12-08 tooling added 125 of them: 33 window-admission, 21 shard-warm-up, 21 artifact-migration, and 50 expert-cache-simulator tests. Twenty more landed with the 2026-12-09 Param2 build, three of them on the two bugs that build fixed: one resident test that a locked profile's budget is a floor, one performance test that a warm read the clock cannot time is labelled rather than formatted, and one browser scenario that the page sends `thinking: true` for a locked model while the user's toggle stays off. The 2026-12-12 cross-engine work added 37: 13 benchmark-harness tests that mock an OpenAI-compatible endpoint, and 24 opt-in external-engine tests that prove a named engine never joins the local rotation, never inherits the RAM guard's provider exemption, and is refused rather than rerouted when disabled. Twenty-four more landed on the expert-cache simulator with its `lru_hotset` policy and `--lookahead` ceilings, taking that file from 50 tests to 74. The PDF export added 14 more: 12 in [tests/test_pdf_documentation.py](tests/test_pdf_documentation.py) over the deterministic Markdown renderer, the dry-run plan and the browser lookup, and 2 browser scenarios in [tests/test_ui_stream.py](tests/test_ui_stream.py) that drive the print document through a Node `vm` harness to prove model output is escaped and that a still-streaming answer is never exported. Two external-engine tests also stopped depending on how much RAM happened to be free on the machine running them, so the suite is green with a model loaded and with none. One launcher test pins the venv console script per platform, because the Linux commands in this README print that path. Seventeen more cover the one-line setup: 14 in [tests/test_setup_batch.py](tests/test_setup_batch.py) prove the batch keeps the CRLF endings cmd.exe needs, never invokes an interpreter it found on `PATH`, drives only scripts that exist, pins the commit the builder demands, and installs nothing until `--apply`; and 3 in [tests/test_readme_toc.py](tests/test_readme_toc.py) prove every heading is linked exactly once in the table of contents, which caught a 2026-12-09 link whose anchor did not match the heading it named. Fifteen more turn that watermark into a standing rule instead of a one-time edit: [tests/test_watermark.py](tests/test_watermark.py) now holds 18 tests over [scripts/apply_watermark.py](scripts/apply_watermark.py), which walks the whole tree rather than a curated folder list, stamps one file of each comment shape into a temporary tree, proves a lone LF cannot slip into the CRLF batch file or a byte-order mark be dropped, reports an unmapped or exempt type instead of writing it, plans by default, and pins both the [AGENTS.md](AGENTS.md) rule and the `.githooks/pre-commit` check that enforces it. Three in [tests/test_pdf_documentation.py](tests/test_pdf_documentation.py) prove a whole-line HTML comment never reaches a rendered page while an unclosed one stays escaped text. The 2026-12-12 TwIL-8B import added five more: three in [tests/test_shard_inventory.py](tests/test_shard_inventory.py) hold the `granite` block shape (every measured block tensor, the absence of any attention bias, and a KV geometry derived from `head_count` because granite declares no `attention.key_length`), one in [tests/test_registry.py](tests/test_registry.py) proves the profile is registered as a switchable thinking model rather than a locked one, and one that the manifest writer restates the watermark which `yaml.safe_dump` cannot emit — the TwIL inventory run dropped the comment from `config/shard_manifest.yaml` and only the whole-tree test noticed.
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
- A Linux host — physical, VM, or container — runs the service, but not the native sharded runtime. See [Installing on Linux and cloud servers](#installing-on-linux-and-cloud-servers).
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
├── AGENTS.md
├── pyproject.toml
├── MANIFEST.in
├── requirements.txt
├── .env.example
├── .gitignore
├── .gitattributes
├── setup_all.bat
├── .githooks/
│   └── pre-commit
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
│   │   ├── shard_admission.py
│   │   ├── shard_warmup.py
│   │   ├── external_providers.py
│   │   ├── artifact_migration.py
│   │   └── sharding/
│   ├── performance/
│   │   ├── benchmark.py
│   │   ├── cache_probe.py
│   │   ├── paired.py
│   │   └── bottleneck.py
│   ├── memory/rolling_memory.py
│   ├── retrieval/
│   ├── telemetry/
│   ├── api/
│   └── router/ packs/ verification/ cache/ speculation/ ui/
├── scripts/
│   ├── create_ollama_model.py
│   ├── build_sharded_llama_cpp.py
│   ├── generate_runtime_shards.py
│   ├── inventory_shards.py
│   ├── migrate_artifacts.py
│   ├── expert_cache_sim.py
│   ├── benchmark.py
│   ├── benchmark_performance.py
│   ├── benchmark_shards.py
│   ├── apply_watermark.py
│   └── launch_chat.py
└── tests/
```

## Windows setup

Run these commands from the repository root in PowerShell. LiteResident discovers `config/settings.yaml` by walking upward from the working directory, so keep the repository layout intact. The editable install below is recommended for development; built packages also include the YAML configuration. Set `LITERESIDENT_SETTINGS` to use a custom settings file.

Steps 1 to 5 below are the manual route, and each is worth reading once. [`setup_all.bat`](setup_all.bat) runs all five in order from a single command, so a machine can be set up without anyone holding the checklist.

### One command for the whole setup

```powershell
.\setup_all.bat
.\setup_all.bat --apply --yes
.\setup_all.bat --help
```

The first line is the default: a dry run that prints every command it would execute and downloads, installs and writes nothing. The second executes the plan. `--apply` is the approval gate for the steps that touch the machine, so the plan can be read before it is trusted; `--yes` removes the single "type the word apply" prompt that `--apply` otherwise asks. The third prints the flag list from inside the script.

| Flag | Effect |
| --- | --- |
| *(none)* | Print the plan. No writes, no downloads. |
| `--apply` | Execute the plan: install, download, build, generate, launch. |
| `--yes` | Skip the confirmation prompt, for unattended runs. |
| `--skip-native` | Stop before the llama.cpp clone and MSVC build. |
| `--pull "a,b"` | Fetch only these `config/models.yaml` sources. |
| `--shards "a b"` | Generate sidecars only for these profiles. |
| `--port N` | Chat port to open. Default `7777`. |
| `--help` | The same list, printed by the script itself. |

The batch runs five phases, each of which is the manual step of the same name: create `.venv` and install the package, then copy `.env.example` to `.env` when no `.env` exists; `scripts/setup_ollama.py`, which installs Ollama through `winget` when it is absent, starts it, pulls every registered source and imports the two Hugging Face GGUF files; clone llama.cpp at the pinned commit and `scripts/build_sharded_llama_cpp.py`; `scripts/inventory_shards.py` and `scripts/generate_runtime_shards.py`; finally `scripts/launch_chat.py`. It is idempotent by design: an existing virtualenv, `.env`, Ollama blob, checkout or built `llama-server.exe` is reported as `[skip]` and reused, so a run that fails halfway resumes instead of starting over. Missing prerequisites are reported as skips with the reason rather than a crash — no `git`, or no Visual Studio C++ toolset, leaves the service runnable from external engines and cloud profiles, exactly as [What runs on Linux, and what refuses](#what-runs-on-linux-and-what-refuses) describes.

Expect tens of gigabytes on a full `--apply`: the llama.cpp clone is a large repository and the registered model sources together are far larger. `--pull` and `--shards` narrow both. To do any of it by hand instead:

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

Three profiles need no alias at all, because their registry names are the Ollama library names. Pull them only if you want them; together they are about 24 GB of downloads:

```powershell
ollama pull gpt-oss:20b        # 13,793,422,816 bytes, MXFP4, 20.9B MoE
ollama pull deepseek-r1:14b    #  8,988,109,952 bytes, Q4_K_M reasoning distill
ollama pull nemotron-mini:4b   #  2,697,386,784 bytes, Q4_K_M, the smallest fast profile
```

Only LiteResident needs these blobs; Ollama itself does not. Its default load timeout is 300 seconds and `gpt-oss:20b` takes 331-340 seconds to map on this machine, so a raw `ollama run gpt-oss:20b` fails with `HTTP 500: timed out waiting for llama-server to start` until the server is restarted with a larger value:

```powershell
$env:OLLAMA_LOAD_TIMEOUT = "1800"   # read by the ollama serve process, not by ollama run
```

The service is unaffected — it streams 11.46 GiB of layer shards through its own mmap window and loaded the same model in 104.38 s. See [docs/model_sharding.md](docs/model_sharding.md) for the measured direct-Ollama runs.

After pulling, regenerate the inventory and the runtime sidecars, then restart the service so the registry reloads:

```powershell
.\.venv\Scripts\python.exe scripts\inventory_shards.py --context 4096
# With no --models argument this walks every registered profile, generating only the
# artifact sets that are missing or stale.
.\.venv\Scripts\python.exe scripts\generate_runtime_shards.py
```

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

## Installing on Linux and cloud servers

**The service runs on Linux. The native sharded runtime does not, and it refuses instead of answering badly.** Nothing in this section has been measured: no Linux host, container or cloud region has been run from this machine, so every token, byte and second quoted anywhere else in this README belongs to one 32 GB Windows laptop. What follows is what the code does, with the line that decides it, so a Linux deployment can be planned without inheriting a Windows number as if it were a promise.

### What runs on Linux, and what refuses

| Piece | Behaviour on Linux | Decided at |
| --- | --- | --- |
| API, chat UI, CLI, conversations, usage ledger | Runs unchanged. All nine dependencies in `requirements.txt` are pure Python and `requires-python` is `>=3.11`. | [pyproject.toml:10](pyproject.toml#L10) |
| Deterministic document parsing, knowledge bases, retrieval, rolling external memory, RAM guard, shard inventory, shard simulation, the offline test suite | Runs unchanged. The guard reads `psutil.virtual_memory().available`, which is portable, and the memory-file lock takes the `fcntl` branch instead of `msvcrt`. | [src/literesident/models/guard.py:54](src/literesident/models/guard.py#L54), [src/literesident/memory/rolling_memory.py:89](src/literesident/memory/rolling_memory.py#L89) |
| Cloud provider profiles (`@openai:…`, `@dashscope:…`, `@deepseek:…`, seven more) | Runs unchanged - HTTPS plus a key in `.env`. This is the one path that has a vendor-side SLA, so it is the least surprising first answer on a server. | [config/settings.yaml:120](config/settings.yaml#L120) |
| An engine profile (`backend: external:<id>`) serving a Linux `llama-server`, vLLM, or Ollama's `/v1` | Runs unchanged. Only the Windows process-group flag is platformed in the spawn. | [src/literesident/models/external_engine.py:179](src/literesident/models/external_engine.py#L179) |
| The seventeen registered native-sharded GGUF profiles | **Refused.** `ping()` returns `native runtime sharding currently requires Windows x64` before it even looks for the executable, so the resident path fails closed instead of quietly running a whole model. | [src/literesident/models/sharded_llama_cpp.py:344](src/literesident/models/sharded_llama_cpp.py#L344) |
| `scripts/build_sharded_llama_cpp.py` | **Refused** before it touches CMake: "This helper supports Windows with CMake and MSVC only." | [scripts/build_sharded_llama_cpp.py:442](scripts/build_sharded_llama_cpp.py#L442) |
| Windows CIM hardware inventory, the PDH clock, the low-I/O migration priority | Reported unavailable, never emulated. `/v1/status` and the profiling pages carry those fields as unavailable on Linux. | [src/literesident/performance/hardware.py:161](src/literesident/performance/hardware.py#L161), [src/literesident/performance/clock.py:37](src/literesident/performance/clock.py#L37) |

Two declarations fix the shape of a Linux deployment. `resident_model.backend` and `deep_model.backend` are typed `Literal["llama_cpp_sharded"]` ([src/literesident/config.py:555](src/literesident/config.py#L555), [src/literesident/config.py:586](src/literesident/config.py#L586)), so configuration cannot repoint the resident profile at another local runtime; and the registry rejects any model entry that names a local backend other than the sharded one ([src/literesident/models/registry.py:162](src/literesident/models/registry.py#L162)). Startup does not preload, and the only native call made during boot is wrapped so it cannot fail the process ([src/literesident/api/app.py:385](src/literesident/api/app.py#L385)), so the service comes up healthy on Linux and answers from engines and providers, while a request that names a sharded profile returns the refusal above with its `runtime_note`. Choosing an engine or cloud profile in the chat UI is sticky - the browser remembers it - so the composer works without you touching the default.

### 1. Install the service

```bash
git clone https://github.com/ferdinjoe/literesident.git
cd literesident
python3.11 -m venv .venv          # any 3.11+ interpreter your distro ships
. .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

`scripts/launch_chat.py` resolves the venv console script for the running OS ([scripts/launch_chat.py:97](scripts/launch_chat.py#L97)), so `python scripts/launch_chat.py --port 7777` is the same command on both platforms. On a headless server `webbrowser.open()` has no browser to hand and returns quietly; the service still starts, and step 4 gets you a page.

Skip steps 2-4 of [Windows setup](#windows-setup) on Linux. The build helper refuses there, and the sidecar generator exists only to feed it. `.env.example` was written on Windows: it selects `qwen38-27b-cpu`, whose profile is one of the seventeen that refuse, and `backends.llama_cpp_sharded.executable` still names a `.exe`. Either edit them or point `LITERESIDENT_SETTINGS` at a Linux-specific YAML - settings are found by walking up from the working directory, and that variable overrides the walk ([src/literesident/config.py:990](src/literesident/config.py#L990)).

### 2. Give it models Linux can serve

An engine you run yourself, such as a Linux `llama-server` or Ollama's OpenAI-compatible endpoint:

```yaml
# config/settings.yaml
backends:
  external:
    local_llama:
      base_url: http://127.0.0.1:8080/v1
      display_name: Local llama-server
      enabled: true
      process_names: [llama-server]   # so peak working set is measured over the engine's tree
      supports_tools: false           # tool calls stay refused until the engine proves them
      launch:
        command: /usr/local/bin/llama-server   # absolute path to a file that exists
        args: ["-m", "/srv/models/model.gguf", "--host", "127.0.0.1", "--port", "8080"]
        ready_timeout_seconds: 600
```

```yaml
# config/models.yaml
models:
  local-llama-profile:
    backend: "external:local_llama"
    estimated_ram_gb: 12.9            # required in practice: the guard refuses rather than assuming 0
    context_tokens: 4096
```

`launch` is optional; without it the engine must already be running and a request that finds it down fails rather than reaching for another model. The RAM guard treats this path exactly like a native load - tests pin the projected figure, not just the verdict - so the `estimated_ram_gb` you declare is the number that gets enforced.

A cloud vendor needs no engine at all, only a key:

```bash
echo 'DASHSCOPE_API_KEY=sk-…' >> .env      # or OPENAI_/ANTHROPIC_/GEMINI_/DEEPSEEK_/MISTRAL_/GROQ_/XAI_/OPENROUTER_
```

Then add a profile whose `backend` is that provider name, or connect a vendor that is not authored yet from the chat UI's Connect panel, which needs no config edit and no restart ([Cloud provider models (optional)](#cloud-provider-models-optional)).

### 3. Replace the RAM figures with this machine's real ones

`hardware` is static configuration, not detection. The repository default describes the 32 GB laptop it was written on: `total_ram_gb: 32`, `reserved_system_ram_gb: 8`, `max_model_ram_gb: 20`, `cpu_threads: 16`, `min_free_after_load_gb: 2`. On a 4 GB VM that is a budget nobody checked, and the guard's model budget is `min(max_model_ram_gb, total_ram_gb - reserved_system_ram_gb)` ([src/literesident/config.py:144](src/literesident/config.py#L144)), so a wrong `total_ram_gb` makes every admission decision wrong in the same direction. Read the host instead of guessing:

```bash
free -g | awk '/^Mem:/ {print "total_ram_gb: " $2}'
nproc                                   # cpu_threads
```

The validator refuses a budget that does not fit beside the reserve, so an inconsistent block fails at load with both numbers in the message rather than at the first request.

### 4. Reach the service from your own machine

The default bind is `127.0.0.1:8000` (`api.host`, `api.port`). Keep it, and use a tunnel:

```bash
ssh -N -L 8000:127.0.0.1:8000 ubuntu@your-host
```

Opening the port to a network is a different decision, and the app is built to make it deliberate rather than accidental. There is no TLS anywhere in this repository, so a remote client reaches it through your own nginx or Caddy, or through a tunnel, not over a bare public socket. The `Host` check in [src/literesident/api/hardening.py:75](src/literesident/api/hardening.py#L75) accepts loopback and the bind host; a browser that arrives at a machine name or a tunnel hostname is refused `host_not_allowed` until you list it:

```yaml
api:
  host: 0.0.0.0
  allowed_hosts: [litewriter.internal]   # widens the DNS-rebinding surface; keep it to names you own
```

That list is bare hostnames only - `normal_allowed_hosts` rejects a scheme, a path or whitespace in an entry ([src/literesident/config.py:678](src/literesident/config.py#L678)) - and the check runs only on requests carrying browser markers. A client library without them is unaffected, which is why `curl` works and a misnamed browser tab does not.

### 5. Run it as a service, or in a container

No Dockerfile, compose file, systemd unit or CI workflow is tracked in this repository, so both blocks below are starting points to paste, not files you can copy out of the tree.

```ini
# /etc/systemd/system/literesident.service
[Unit]
Description=LiteResident CPU inference service
After=network-online.target

[Service]
User=literesident
WorkingDirectory=/srv/literesident        # settings.yaml is found by walking up from here
Environment=LITERESIDENT_SETTINGS=/srv/literesident/config/settings.yaml
ExecStart=/srv/literesident/.venv/bin/literesident serve --host 127.0.0.1 --port 8000
Restart=on-failure
RestartSec=5
NoNewPrivileges=true
PrivateTmp=true
ReadWritePaths=/srv/literesident/data

[Install]
WantedBy=multi-user.target
```

`data/` is written - indexes, knowledge bases, transcripts, logs, the usage ledger - so the unit needs it on a filesystem that persists and the service account needs write access to it.

```dockerfile
FROM python:3.12-slim
WORKDIR /srv/literesident
COPY . .
RUN pip install --no-cache-dir -e .
EXPOSE 8000
CMD ["literesident", "serve", "--host", "127.0.0.1", "--port", "8000"]
```

A container that must talk to an engine on the host needs the host's loopback: run it with `--network=host`, or move the engine into the same compose service and change `base_url` accordingly. Publish a port only if you also set `api.allowed_hosts` for the hostname browsers will use.

### AWS, Alibaba Cloud and Azure

All three are the same Linux VM with vendor-specific plumbing, and in every one of them the honest plan is: keep `data/` on a durable volume, bind loopback, terminate TLS at your own proxy, and put the API keys in the vendor's secret store rather than in an image or a YAML file.

**AWS EC2 / ECS.** An Ubuntu 24.04 or Amazon Linux 2023 AMI gives you a 3.11+ interpreter (`dnf install python3.11` on AL2023). Size the instance from the model's RAM figure, not from its disk size - and note that no throughput on any instance type has been measured here. On ECS, `data/` cannot live in the task's ephemeral layer: mount EFS on the task and point `paths.*` at it. Inject keys with a `secrets` entry pointing at Secrets Manager or SSM, since `.env` is read from the project root and an image layer is not where a key belongs. A container health check can use `GET /health`, whose `backends` map names each reachable runtime and carries its error text, which is how you can tell a Linux deployment that has lost its engine from one that is merely idle.

**Alibaba Cloud ECS / Container Service.** Same install. Alibaba Cloud Model Studio needs no port, no engine and no disk: `providers.dashscope.base_url` is already `https://dashscope.aliyuncs.com/compatible-mode/v1` and the key variable is `DASHSCOPE_API_KEY` ([config/settings.yaml:136](config/settings.yaml#L136)), so a small ECS instance is enough to front it, and the RAM guard's remote-model path applies to it like any other vendor.

**Azure Virtual Machines / Container Apps.** A DSM Ubuntu or Azure Linux image, same steps. Azure Container Apps gets the image from ACR and the keys from Key Vault as a named-registry/secret volume; keep `ingress.external` off and put APPGateway or a reverse proxy in front so TLS is not terminated on the app process. Container Apps' ephemeral storage is not a home for `data/`; mount an Azure Files volume for it or accept that knowledge bases rebuild on the next start.

**Anywhere else** (Hetzner, GCP, a Raspberry Pi 5, a home server): the constraints are the same three - real `hardware` figures, persistent `data/`, and a proxy you control for TLS.

### What a Linux port of native sharding would need

This is not a configuration change, and nothing below has been attempted or measured. The mechanism is Windows-specific down to the syscall names:

- The patched loader throws on the POSIX branch rather than mapping placeholders: `native/llama-cpp-sharding.patch:413` raises `runtime GGUF sharding is only implemented for Windows placeholders` ([native/llama-cpp-sharding.patch:413](native/llama-cpp-sharding.patch#L413)).
- The counters the shard pages and the UI hang on come from `llama_mmap::shard_stats()`, whose entire body sits inside `#ifdef _WIN32`, so a POSIX build would return zeroes rather than numbers ([native/llama-cpp-sharding.patch:895](native/llama-cpp-sharding.patch#L895)). The fork pads to `GetSystemInfo().dwAllocationGranularity` ([native/llama-cpp-sharding.patch:456](native/llama-cpp-sharding.patch#L456)) while the backend that accepts a sidecar set demands a plain 64 KiB multiple ([src/literesident/models/sharded_llama_cpp.py:655](src/literesident/models/sharded_llama_cpp.py#L655)) - and Python's own `mmap.ALLOCATIONGRANULARITY`, the constant the portable shard reader aligns to, is 4096 on this host ([src/literesident/models/sharding/storage.py:122](src/literesident/models/sharding/storage.py#L122)).
- The runtime is pinned to a capability string the client checks exactly: `windows-native-layer-stream-v1` ([src/literesident/models/sharded_llama_cpp.py:1132](src/literesident/models/sharded_llama_cpp.py#L1132), [src/literesident/ui/app.js:190](src/literesident/ui/app.js#L190)), so a POSIX build needs its own capability, shard-status route and window accounting before the UI would trust it.
- Only Windows `.exe`/`.dll` binaries are tracked under `native/bin/`, and the build helper requires MSVC.

Until that port exists, the Linux deployment described in this section is the supported one: LiteResident's guard, streaming controller, retrieval, memory and UI in front of an engine or a vendor.

## Supported native-sharded model profiles

The local Ollama capability audit on 2026-11-28 found 14 installed names in 13 unique manifests. Eleven text-chat profiles that expose both completion and tools were registered in `config/models.yaml`; the 2026-11-29 addition of `llama3.1:8b-instruct-q6` brought the local store to 15 installed names in 14 unique manifests, the 2026-12-06 direct-GGUF import of `qwen4-35b-a3b-cpu` brought it to 16 installed names in 15 unique manifests across twelve registered profiles, the 2026-12-07 Ollama pulls of `gpt-oss:20b`, `deepseek-r1:14b`, and `nemotron-mini:4b` brought it to 19 installed names in 18 unique manifests across fifteen registered profiles, and the 2026-12-09 direct-GGUF import of `param2-17b-a2-4b-cpu` brought it to 20 installed names in 19 unique manifests across sixteen registered profiles, and the 2026-12-12 `ollama pull` of `hf.co/webAI-Official/TwIL-8B` brought it to **22 installed names in 20 unique manifests across seventeen registered profiles**. Every profile uses a 4,096-token context except `qwen4-35b-a3b-cpu`, whose profile carries 32,768; all use `num_gpu 0`, temperature `0.7`, top-p `0.8`, top-k `20`, a 512-token default answer budget, and thinking disabled, apart from the two reasoning profiles below. Thread counts come from `hardware.cpu_threads` (16) except `qwen4-35b-a3b-cpu`, whose profile pins 10. The default remains `qwen38-27b-cpu`.

Of the three 2026-12-07 profiles, only `deepseek-r1:14b` deviates from the project-wide sampling defaults: it runs temperature `0.6` / top-p `0.95` with `thinking: true`, because the distill reasons before answering and has no switch to turn that off. `gpt-oss:20b` and `nemotron-mini:4b` keep `0.7` / `0.8` / top-k `20` with thinking disabled; `gpt-oss:20b` additionally sets `scrub_chatml_markers`.

`param2-17b-a2-4b-cpu`, imported from a Hugging Face GGUF on 2026-12-09, is the second deviation and the second locked profile: `0.6` / `0.95`, `thinking: true`, and `thinking_locked: true`. That last flag is not decoration. Its chat template opens every reply with a reasoning block, and `enable_thinking false` does not close it — the runtime prefills a literal stub instead and the model answers in about sixty characters of junk. So a request that asks for `thinking: false` is refused at the profile, not silently served a truncated answer, and the chat UI holds the Thinking toggle on and disabled for both locked profiles instead of offering a choice that changes nothing.

`qwen4-35b-a3b-cpu` and `param2-17b-a2-4b-cpu` are registered from downloaded GGUF files rather than an Ollama model. Qwen4's chat-template tool syntax has not been exercised through the native runtime, so it is offered as a text profile only; Param2 is likewise registered as text, since its template writes a reasoning block whose closing marker is a literal ChatML start token, so end-of-turn is never signalled. The other fifteen profiles come from the audited Ollama store.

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
| `gpt-oss:20b` | OpenAI MoE reasoning model, fastest large profile here | MXFP4 | 12.1 GB | Measured |
| `deepseek-r1:14b` | Reasoning distill (thinking stays on) | Q4_K_M | 12.1 GB | Measured |
| `nemotron-mini:4b` | Smallest fast profile in the store | Q4_K_M | 2.8 GB | Measured |
| `param2-17b-a2-4b-cpu` | 64-expert reasoning MoE from a direct GGUF import (thinking stays on) | Q4_K_M | 15.1 GB | Measured |
| `twil-8b-cpu` | webAI instruction-tuned IBM Granite 4.2 base, smallest dense 8B with a working thinking switch | Q4_K_M (imatrix) | 7.3 GB | Measured |

On 2026-12-06 `qwen4-35b-a3b-cpu` completed its own native-sharded verification: a 64-token request through the running app streamed a coherent three-point answer, truncated mid-sentence by the requested 64-token cap with `finish_reason length`, at 4.62 tokens/s, 15.8 s to first token, a 4.1 s warm load, and a 7.79 GiB peak backend working set. `/v1/shards/status` reported `capability=windows-native-layer-stream-v1`, 41 stream shards, 11,226,972,160 stream bytes, an 11,811,160,064-byte window, 10,740,170,752 bytes mapped, 40 misses, 40 maps, **zero evictions and zero failures** — the whole stream stays mapped once and every later shard access is a hit. Its benchmark sweep drove two configuration changes: the native mmap window went from 9,216 to 11,264 MiB (0.88 → 4.21 tokens/s, because Qwen4's 10.46 GiB stream was thrashing), and the profile pins 10 CPU threads, since decode is memory-bandwidth bound (5.62 tokens/s at 10, 5.17 at 12, 4.21 at 16, 3.51 at 20). Every non-Qwen4 stream is at most 8.40 GiB, so the wider window cannot change any other profile's eviction behavior. Qwen4 decodes faster than the `qwen38-27b-cpu` default did in the same native runtime (0.886 ± 0.063 to 1.84 tokens/s), but it is a much larger streamed artifact, so `qwen38-27b-cpu` remains the default.

A third change came from the custom-model path: a client prompt scored at 4,588 tokens was refused by the 4,096-token window, so the Qwen4 profile alone now carries **32,768 tokens** (every other profile keeps 4,096). KV costs 83,968 bytes per token, so the wider window adds 2.24 GiB and the profile records an 11.0 GiB projection. Verified live after a clean restart: `llama-server` spawned with `--ctx-size 32768`, a 4,997-token request returned HTTP 200 (`finish_reason length`, 64 completion tokens) at 26.9 prompt tokens/s, 186.5 s to first token, 3.7 s load, a 9.34 GiB peak working set, and still `evictions=0, failures=0`. A 1,153-token probe measured 21.4 prompt tokens/s. Expect roughly three minutes of prompt processing per 5,000 tokens.

On 2026-12-07 the remaining CPU knobs were measured instead of guessed. A harness spawns `llama-server` with exactly the arguments the backend builds - same core shard, same 11,264 MiB window, same `--no-warmup` - and reads llama.cpp's own `timings` block off `/completion`, so the numbers are the child process's measurement of one prefill and one decode rather than the service's contended end-to-end latency. **None of the batch, attention, affinity, polling or priority flags moved either number out of the baseline band**, which four baseline runs alone span (46.4-53.7 prompt tokens/s, 8.63-12.10 tokens/s decode at a 2,652-token prompt). The only setting outside that band was `-ctk q8_0 -ctv q8_0`, and it is outside it downward: 38.6 prompt tokens/s, 17% slower, for 0.4 GiB less RAM. The full table, including `--mlock`'s two refusal messages from the sharded loader, is in [docs/model_sharding.md](docs/model_sharding.md). No flag is pinned in `config/models.yaml` on the strength of these runs; the knobs stay available so a different host can be tuned with the same harness.

What actually decides how long a load takes is the volume the artifacts live on. Reading 26.13 GiB of shard files took 657.3 s - **40.7 MiB/s** - and a cache-bypassing read of a cold file measured 41.1 MiB/s on that same volume, against 4,586.7 MiB/s on the machine's NVMe drive. The same bytes read a second time, once the page cache holds them, run at 4,880.5 MiB/s. That single ratio explains the cold-versus-warm gap on Qwen4: a cold artifact loaded in 53.37 s and prefilled at 4.8-21.5 prompt tokens/s, the same artifact warm loaded in 2.54-3.83 s and prefilled at 46-54. Prefetching ahead of the load was tried and rejected on the numbers: reading all 21.79 GiB first took 546.97 s and produced an 18.93 s load at 53.13 prompt tokens/s, so the first token arrived after about 615 s instead of the 268 s it takes without the prefetch. Sequential and random access cost the same 25 ms per MiB; only the bytes read matter. `/v1/shards/status` now reports `load_throughput` - artifact bytes divided by the measured load time - so a five-minute load identifies itself as a 41 MiB/s volume instead of looking like a hang, and moving `data/runtime_shards` to faster media is measurable before and after.

These entries are **not claimed to have equal output quality**. Registration preserves the existing RAM admission, CPU-only request options, context limit, streaming-completeness checks, and bounded continuation behavior. On 2026-11-28, ten profiles completed a strict native-sharded smoke test with a short prompt, 4,096 context, 16 CPU threads, and the 512 MiB mmap window; `llama3.1:8b-instruct-q6` followed on 2026-11-29, `qwen4-35b-a3b-cpu` on 2026-12-06, `gpt-oss:20b`, `deepseek-r1:14b` and `nemotron-mini:4b` on 2026-12-07, and `param2-17b-a2-4b-cpu` on 2026-12-09, and `twil-8b-cpu` on 2026-12-12, so the table below lists all seventeen. Every run required nonempty text, backend token counts, exactly one final completion with `STOP`, the exact native capability and shard-byte handshake, zero failures, positive map/unmap activity, a bounded mapped window, the correct core-model identity, and clean shutdown. Param2 is the row that proves the nonempty-text gate earns its keep: its reasoning block is billed against the same output budget, so every cap below the profile's 512 tokens produced a full chain of thought and an empty answer, and the run recorded here is the profile floor applied to a request that asked for 96.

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
| `llama3.1:8b-instruct-q6` | 32 | 5,727,322,112 | 5,727,322,112 | 32 / 0 | 67 | 6.39 GB |
| `qwen4-35b-a3b-cpu` | 41 | 11,226,972,160 | 10,740,170,752 | 40 / 0 | 64 | 7.79 GB |
| `gpt-oss:20b` | 24 | 11,464,605,696 | 11,464,605,696 | 24 / 0 | 102 | 19.07 GB |
| `deepseek-r1:14b` | 48 | 7,906,787,328 | 7,906,787,328 | 48 / 0 | 77 | 12.01 GB |
| `nemotron-mini:4b` | 32 | 1,604,321,280 | 1,604,321,280 | 32 / 0 | 4 | 2.68 GB |
| `param2-17b-a2-4b-cpu` | 21 | 10,173,939,712 | 10,173,939,712 | 21 / 0 | 176 | 15.08 GB |
| `twil-8b-cpu` | 40 | 4,777,574,400 | 4,777,574,400 | 40 / 0 | 129 | 7.22 GB |

Mistral initially reached the 16-token smoke limit; its successful rerun used a 128-token budget and produced an irrelevant but complete blockchain explanation. Gemma's output began with a literal `<|turn>model` marker, and Sarvam emitted a literal `</s>` token; both completed cleanly. These observations concern output formatting or answer quality, not shard execution. The smoke tests establish runtime compatibility, not a quality ranking or representative throughput benchmark, and they do not justify lowering the conservative RAM projections. Benchmark a model on your own coding prompts before making it a daily default.

`llama3.1:8b-instruct-q6` was verified separately on 2026-11-29 with the shipped 9 GiB window. The live service mapped all 32 layer shards (5,727,322,112 stream bytes; peak mapped bytes equal to the same total), recorded 32 maps, 0 unmaps, 0 failures, and 10,848 cache hits while producing a complete 67-token answer with `STOP`. A clean 16-thread benchmark of two 128-token runs measured 8.81 tokens/s mean throughput (9.40 tokens/s in the live request) and 6.39 GB peak process-tree RSS, so the registry records a measured, rounded-up 6.5 GB.

The three 2026-12-07 profiles were verified the same way against the shipped 11,264 MiB window, and each mapped its whole stream once: `gpt-oss:20b` 24 shards / 11,464,605,696 bytes with 55,080 hits, `deepseek-r1:14b` 48 shards / 7,906,787,328 bytes with 20,544 hits, `nemotron-mini:4b` 32 shards / 1,604,321,280 bytes with 448 hits — in every case `maps = stream shards`, `unmaps = 0`, `evictions = 0`, `failures = 0`. Clean two-run benchmarks at 4,096 context and 16 threads measured 14.29-14.50, 5.69-5.80, and 19.21-19.31 tokens/s with peak process-tree RSS of 19.07 (load spike; 12.05 GB steady), 12.01, and 2.68 GB, so the registry records measured, rounded-up projections of 12.1, 12.1, and 2.8 GB. `gpt-oss:20b` also needed an output fix: the pinned runtime returned its ChatML channel transitions inside `delta.content`, so `scrub_chatml_markers` now strips them from the streamed answer, and the live request above completed with `STOP`, 102 tokens, and no marker text.

`twil-8b-cpu` was verified the same way on 2026-12-12 against the shipped 11,264 MiB window, and it too mapped its whole stream once: 40 shards / 4,777,574,400 bytes, 40 maps, 0 unmaps, 0 evictions, 0 failures, 15,560 hits, and a complete 129-token answer ending in `stop` rather than the token cap. Cold it loaded in 60.955 s at 83.7 MiB/s apparent throughput and decoded 8.81 tokens/s; warm, two identical repeats measured 9.08 and 8.97 tokens/s at 0.40-0.42 s to first token, and six harness runs at 4,096 context and 16 threads spanned 7.88-8.78 tokens/s with mean CPU of 36.5-55.5 % and zero frequency drop. Peak process working set was 7.2197 GiB on each of the six harness runs and 7.2202 GiB on each of the four live requests, cross-checked at 7.157 GiB of RSS by an independent 1 Hz sampler, so the registry records a measured, rounded-up 7.3 GB. Because that rate matches `llama3.1:8b-instruct-q6` on the same host and the window has 6.7 GiB of headroom, no thread count or batch flag is pinned for this profile either.

The installed `hf.co/unsloth/Qwen3.8-27B-GGUF:UD-Q2_K_XL` name points to the same manifest as `qwen38-27b-cpu`; it is not a separate selectable profile. `twil-8b-cpu` is the reverse case: an Ollama alias created with `ollama create twil-8b-cpu -f <Modelfile>` whose `FROM` names the `sha256-17bda82d…` blob directly, so the alias and the upstream `hf.co/webAI-Official/TwIL-8B:Q4_K_M-balanced` name resolve to one manifest and both appear as installed names. Ollama reports that alias as `parent_model hf.co/webAI-Official/TwIL-8B:Q4_K_M-balanced`, `family granite`, `8.79B`, `Q4_K_M`. Note which template is which: the alias carries the GGUF's chat template inherited at create time — `ollama show` labels it `template_source: gguf_chat_template` — plus the `SYSTEM` prompt and the six `PARAMETER` lines that `scripts/create_ollama_model.py` writes, while the native sharded path ignores both and reads `tokenizer.chat_template` from the GGUF itself. The thinking switch documented above is that template's behavior. One difference matters on the direct-Ollama route: the alias also stores `stop` tokens for `<|im_start|>`, `<|im_end|>`, `<think>` and `<|im_start|>user`, so an Ollama runner stops at the `<think>` marker, whereas the LiteResident native path has no such stop list and returns `reasoning_content` in its own stream field. The `llama3.1:8b-instruct-q6` profile was imported from the exact 6,596,011,424-byte bartowski GGUF whose SHA-256 matches the published Hugging Face LFS digest. Restart LiteResident after editing `config/models.yaml`, because the registry is loaded once at startup. The chat UI shows only registered models that are also installed in the selected backend.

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

Only installed registry models are selectable. The default is `qwen38-27b-cpu`, shown as **Qwen3.8 27B CPU**; of the other sixteen, fourteen are the remaining code-specialized, general, multilingual and lighter audited profiles, and two are MoE text options imported straight from GGUF files, `qwen4-35b-a3b-cpu` and `param2-17b-a2-4b-cpu`. Every one of those seventeen rows is served by the same sharded CPU runtime, so each reads **Ready · CPU** with its own quantization, context window and RAM projection (`Native layer shards · CPU only · Q4_K_M · 4,096 context · ~12 GB`), and the header **CPU** badge follows the current selection. Neither claim is keyed off a display name: before this, only the profile whose label happened to contain "CPU" advertised it, so `qwen4-35b-a3b-cpu` and the other fifteen showed a bare **Ready** while running on exactly the same hardware. A row whose weights are missing still reads **Not installed** and is disabled. Normal chat automatically preloads a cold native model under the RAM guard, so a long disk load no longer trips the old 300-second first-token limit. Concurrent chats share one native process, and different-model requests are serialized so each switch rechecks aggregate RAM after the previous generation. Use **Load selected CPU model** beside the RAM status or in the settings drawer to warm it explicitly; the status changes from **Ready · CPU** to **Loaded**. The managed process stays loaded until a model switch, explicit unload, or service shutdown; Ollama's idle keep-alive does not apply. If the service exits abnormally, the surviving llama-server is recorded under `data/runtime_shards/` and adopted on the next start after its capability, model identity, shard counts, and mmap window are validated — so a restart keeps the model warm instead of failing the free-memory check with RAM that the unseen process is itself holding. A leaked server whose parent is gone and that fails validation is stopped, returning its RAM to the budget.

If a normal stop leaves a Markdown code fence open, LiteResident requests up to two automatic continuations on the same backend, within the original output-token budget. Explicit caller stop sequences disable this repair. The chat UI then keeps generating without a continuation prompt: whenever a streamed segment reaches its token limit or ends with an unclosed code fence, it automatically requests the next segment and appends the result until the model returns `stop` with every fence closed. One Stop control remains active for the whole answer, and pressing the send/stop button aborts the current stream and all remaining continuations. The OpenAI-compatible API still reports each request's own finish reason; multi-request continuation is a UI behavior. Genuine backend, protocol, RAM, or context-limit failures are still shown rather than hidden. Continuation output is filtered so repeated lines and opening fences already present in the partial answer are not appended again, while new lines and a valid closing fence are preserved. Before generation, LiteResident trims the oldest history to protect the requested answer budget while retaining the latest partial answer; if the backend still reports `exceed_context_size_error`, that rejection is re-budgeted with the backend's own token count and retried once on the same backend before anything is reported; the browser rejects EOF, malformed streams, missing final metadata, and a missing `[DONE]` marker instead of presenting them as complete answers.

A model proven active by a completed generation turn stays classified as loaded during automatic continuation, even if the backend briefly omits it from its loaded-model report. The free-memory reserve and total projected model budget remain enforced.

Use **Setup guide** in the UI to copy the native build and artifact-generation commands. Before switching between the 27B and 4B models, unload the current model and keep other model clients closed.

Conversations and UI settings are stored in this browser's `localStorage`; they are not uploaded. Clearing site data removes that local history.

**Connect a model** in the sidebar (also `/#connect`) opens the sample-code guide inside the app: a chip for every model type — GGUF on this machine, Ollama, a llama.cpp server, an OpenAI-compatible vendor, the Anthropic and Gemini formats, a server you host, an adapter you write — each reporting whether this machine already reaches it and jumping to its section, with a copy button on every snippet. It renders `src/literesident/ui/connect-a-model.md` through the same escaping Markdown renderer used for chat answers, so no inline script and no `unsafe-inline` exception is needed.

That page also holds **Add an external cloud model**, which connects a vendor that `config/settings.yaml` does not list without editing a file or restarting. Give it a display name, a base URL, the protocol (`openai_compat`, `anthropic`, or `gemini`), and the model ids your key serves; each id immediately joins the model picker as `@vendor:model-id` and is sent to that endpoint verbatim, so no model name is ever invented. **Test** calls the vendor's own model list, **Use first model** selects it, and **Remove** forgets it. The endpoint, protocol and ids persist to `data/external_providers.json`, which is Git-ignored — **a key is never written there**: a pasted key lives only in the running process and is cleared from the input box the moment the server accepts it, so it appears in no response body, no log, and no file. To keep one across restarts, leave the key box empty and put the proposed `EXTERNAL_<VENDOR>_KEY` variable in `.env`, exactly like the nine authored vendors. `https://` is required for anything that is not this machine, a key embedded in the URL is refused, and up to 8 vendors of 12 model ids each are accepted. Remote models stay outside the RAM guard because nothing is allocated locally.

**Usage & models** in the sidebar (also `/#usage` or the chart icon in the top bar) opens a separate page that lists every registered model with its install, load, and backend status, and counts tokens consumed. Period tabs cover today, the last 7 days, the last 30 days, and all time, with input, output, and total token cards, a 30-day daily chart, and a per-model breakdown. Counts include each automatic continuation segment because every segment is a separate request; estimated tokenizer counts are marked with `~`. The server appends one line per completed generation to `data/logs/usage_ledger.jsonl`, so totals survive restarts. A failed ledger write is logged and never fails the answer.

**Save as PDF** is the third icon under every assistant answer, beside copy and regenerate. It opens the browser's own **Save as PDF** in a print view built for one page of A4: the answer, the question it answers, the model label, the token/tok-per-second/RAM footer, any reasoning the model exposed, and the cited sources. Nothing is uploaded and no library is added — the document is rendered in the page from the same escaping Markdown renderer used to display the answer, so model output can never arrive as markup, and the browser does the PDF encoding. A partial or still-streaming answer is refused with a toast instead of exported half-written.

The whole repository documentation prints the same way through `scripts\build_pdf_documentation.py`, which renders `README.md` plus every `docs\*.md` into one chaptered PDF with a cover and contents, using only a browser already installed (Edge, Chrome or Chromium, found by absolute Windows, Linux or macOS path, never downloaded). Dry run is the default and prints the chapters, the rendered size, and the exact browser command; `--build` is what writes the file. Markdown is parsed by local deterministic rules and every byte is escaped before it reaches HTML, so the pipeline has no dependency, no network step, and no model in it. On Linux, run it as `.venv/bin/python scripts/build_pdf_documentation.py --build`; the rendering side is the same pure Python.

```powershell
scripts\build_pdf_documentation.py                                  # plan only, writes nothing
scripts\build_pdf_documentation.py --build --output docs\LiteResident-documentation.pdf
```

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

**Important:** a direct Qoder-to-Ollama connection bypasses LiteResident's native runtime, RAM guard, per-profile context policy, CPU request options, telemetry, and continuation checks. The registered profiles do not create new Ollama aliases or rewrite existing Modelfiles. Only `qwen38-27b-cpu`, `llama3.1:8b-instruct-q6`, and `twil-8b-cpu` have separately created CPU-only aliases described above; other Model IDs use their existing Ollama defaults when Qoder calls Ollama directly.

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
   - Reasoning model with a working switch: `twil-8b-cpu` (webAI on an IBM Granite 4.2 base, 8.97-9.08 tokens/s warm, 7.3 GB measured)
5. Save the model, select it in Qoder, and run a short coding prompt to verify the connection. Repeat steps 2–5 with another exact Model ID to add another supported profile.

Adding **`twil-8b-cpu`** specifically, in the order that was actually run on this machine:

```powershell
# 1. Pull the blob. The plain :Q4_K_M tag does not exist in this repository - Ollama
#    answers 400 "The specified tag is not available in the repository" - so pick one of
#    the two published Q4_K_M builds. -balanced is the shorter-trace variant.
ollama pull hf.co/webAI-Official/TwIL-8B:Q4_K_M-balanced

# 2. Give it a CPU-only alias with a name LiteResident can register. Dry run first: the
#    same command without --apply prints the Modelfile and the command instead of running
#    it. The Modelfile points FROM the downloaded blob and pins num_gpu 0, num_ctx 4096,
#    num_thread 16, temperature 0.7, top_p 0.8, top_k 20. This step writes no model file.
#    After it, `ollama show twil-8b-cpu` reports family granite, 8.79B, Q4_K_M and
#    parent_model hf.co/webAI-Official/TwIL-8B:Q4_K_M-balanced.
.\.venv\Scripts\python.exe scripts\create_ollama_model.py `
  --source hf.co/webAI-Official/TwIL-8B:Q4_K_M-balanced --name twil-8b-cpu `
  --context 4096 --threads 16 --apply

# 3. Register the profile in config/models.yaml (already committed as twil-8b-cpu),
#    then inventory it against the running Ollama store and generate the sidecars.
#    Inventory merges into config/shard_manifest.yaml and re-measures ranges from the
#    blob; generation is additive and reuses existing valid sidecars.
.\.venv\Scripts\python.exe scripts\inventory_shards.py --context 4096
.\.venv\Scripts\python.exe scripts\generate_runtime_shards.py --models twil-8b-cpu

# 4. Restart the service so the registry is re-read, then select the model.
```

Then in Qoder, either route it through LiteResident - **Settings → Models → Add model → Custom → OpenAI Compatible**, Base URL `http://127.0.0.1:7777/v1`, API key `literesident`, Model ID `twil-8b-cpu` - which keeps the RAM guard, the 4,096-token profile window, telemetry and the streamed-completeness checks but forwards no `tools`; or point Qoder straight at Ollama with Base URL `http://127.0.0.1:11434/v1` and Model ID `twil-8b-cpu`, which gets the full agent loop but none of those guards. Expect about 61 s before the first token on a cold native load and about 7.5 s once the page cache holds the artifact, at roughly 9 tokens per second.

The Qoder Desktop **Models** page then lists the custom OpenAI-compatible entries. This example shows three of the supported entries, `qwen3.5:4b`, `qwen38-27b-cpu`, and `qwen4-35b-a3b-cpu`, added and enabled:

![Qoder Desktop Models page with qwen3.5:4b, qwen38-27b-cpu, and qwen4-35b-a3b-cpu enabled](docs/images/qoder-custom-models.png)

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

Use the model name configured in `.env`. Set `"stream": true` for Server-Sent Events.

The body is OpenAI-shaped and the parts real clients send are accepted: `content` may be a string or a list of parts (text parts are joined, non-text parts are dropped because every backend here is text-only), an assistant turn may carry `content: null` beside tool calls, and the `developer` role is read as `system`. Roles stop at `system`, `user`, `assistant` and `tool`, and the conversation must end on a `user` turn — this API answers a question, it does not continue a prefix. Anything outside those bounds is a `422` whose `error.message` names the bound, and the same reason lands in `data/logs/requests.jsonl` as `event: "rejected"` so it can be read after the client has forgotten it.

A non-streaming response has this shape:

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

The default suite is offline and uses mocked transports. Current verification is **981 passed, 1 skipped in 212.74 s**, including 55 resident orchestration tests, 18 context-budgeting tests, 27 document-extraction and retrieval tests, 22 knowledge/attachment API tests, 59 focused rolling-memory tests, 47 performance-profiling tests that cover the cache-state probe, the paired planner and scorer, the bottleneck classifier and the context optimizer, 13 cross-engine benchmark tests that mock an OpenAI-compatible endpoint and prove the cold/warm filter and the alternating order, 6 usage-ledger tests, 3 usage-endpoint tests, 10 native-runtime recovery tests, 34 provider tests that cover the `@provider:model-id` grammar, the separation of provider backends from the local rotation, the remote exemption in the RAM guard, preload refusal, and the catalogue endpoint, 16 external-provider tests that connect a vendor through the API and then prove the pasted key reaches no response body, no log, and no byte on disk while the endpoint, protocol and model ids do survive a restart, 51 deterministic browser-protocol tests that replay attachment and knowledge-base grounding, drive the cloud picker through a Node `vm` harness, hold a locked-thinking profile's request flag against the user's toggle, build the per-answer print document through the same escaping renderer, and guard the picker, model-menu and Connect-panel geometry inside desktop and phone viewports, 12 PDF-documentation tests over the local Markdown renderer, the dry-run plan and the installed-browser lookup across Windows, Linux and macOS paths, one launcher test that the venv console script a documented command prints is the one this platform writes, 14 setup-batch tests that hold `setup_all.bat` to CRLF line endings, interpreter resolution before invocation, existing script references, the pinned builder commit, a plan-by-default runner and the absence of any delete verb, and 3 contents tests that link every README heading exactly once, 18 watermark tests that walk the whole tree for the attribution comment, stamp each comment shape into a temporary tree, keep the comment out of the Jinja chat templates, and hold the stamping tool to a plan-by-default run, and 3 renderer tests that keep a whole-line HTML comment off the page but an unclosed one escaped, and the 2026-12-08 tooling measured file by file: 33 window-admission tests, 21 shard-warm-up tests, 21 artifact-migration tests, and 74 expert-cache-simulator tests — 50 of those from 2026-12-08, with 24 more for the `lru_hotset` pin policy and the `--lookahead` ceilings — plus 24 external-engine tests that keep a named engine out of the local rotation, charge it the RAM guard the native path pays, and refuse a profile whose engine is disabled instead of silently rerouting it. The focused sharding, inventory, generator, native-backend, and registry files measured **200 tests**, or **221** counting the sharding simulation and integration files, and Ruff passed across `src`, `tests`, `scripts`, and `examples`. Per-file counts above come from `pytest --collect-only -q tests/<file>`; parametrised cases are included, so a per-file list will not sum to the headline total. Node.js is used only for the browser protocol tests and is not required to run the app. Provider traffic is exercised with `httpx.MockTransport`, so no test sends a request to a vendor or needs a key. To run the single live local-model test:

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

### Cross-engine head-to-head (opt-in, endpoints only)

`scripts\benchmark_performance.py --engine LABEL=URL[,...]` runs the same fixed prompt suite against
two or more OpenAI-compatible endpoints - LiteResident, a `coli serve` instance, Magnitude's local
server - and reuses the paired A/B arithmetic: order alternates every round, and a pair whose two
runs carry different cache labels is dropped rather than averaged. `--list-workloads` prints the
four-workload contract. The harness never launches, installs, downloads or restarts an engine, and
it leaves load throughput and shard hit rate as `n/a` for an engine that publishes no status
document. [docs/engine_benchmark_plan.md](docs/engine_benchmark_plan.md) holds the environment
measurements, the field-by-field coverage table, the download plan with RAM and disk arithmetic, and
the two unresolved vendor-documentation contradictions that block any install.

### Serving a model from a third-party engine (opt-in, off by default)

A profile can name an engine that runs on this machine instead of the patched fork by setting
`backend: external:<id>` in [config/models.yaml](config/models.yaml), with the endpoint, absolute launch
command and process names declared under `external:` in [config/settings.yaml](config/settings.yaml).
Nothing is on by default: unless the `external:` block enables that id, a profile naming the engine fails
`ModelRegistry.load` rather than falling through to another runtime, so "disabled" means unreachable.
`src/literesident/models/external_engine.py` keeps such an engine out of the local backend rotation -
`select_backend()` and `/health` cannot adopt it, so an offline engine produces an error, never an
answer from a different model - while staying outside `is_provider_backend()`, which means the RAM
admission guard charges it exactly as it charges a native load. An unreachable engine is refused rather
than downloaded, installed, or searched for on `PATH`, and `preload` refuses instead of pretending.
Every answer made this way carries `runtime_note` in the API metadata and an **External** badge plus an
"External engine (…)" line in the model menu, so a response can never be mistaken for a native-sharded
one; a profile registered with `supports_tools: false` gets a 400 instead of having its tool definitions
silently dropped. Twenty-four tests in [tests/test_external_engine_backend.py](tests/test_external_engine_backend.py)
hold those invariants. The walkthrough is §3b of the in-app Connect guide
([src/literesident/ui/connect-a-model.md](src/literesident/ui/connect-a-model.md)).

Two companion reviews set the ground rules for any comparison. [docs/licence_review.md](docs/licence_review.md)
records what the licences actually say at the pinned commits - both candidate engines are Apache-2.0, the
fork is MIT, and the real exposure is elsewhere: LiteResident has no licence file of its own, and the
Sarvam-1 and nemotron weight trees carry non-commercial or unidentified terms - so running an unmodified
engine against it is safe, copying its code into this repo is not, and reimplementing a documented idea
is. [docs/model_defaults_review.md](docs/model_defaults_review.md) tabulates every registered profile
against what this laptop has actually measured, marks the eight profiles with no decode benchmark as
`unavailable`, and changes no default.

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

All seventeen registered profiles use `llama_cpp_sharded`. The managed backend starts one CPU-only `llama-server.exe`, maps the core GGUF, and maps each dense-layer sidecar only while the native graph needs it. Windows reserve/placeholder APIs restore fixed virtual-address placeholders after eviction; a global byte-bounded LRU window caps mapped sidecars. Persistent graph leases reuse the current shard set across consecutive nodes, binary-search the sorted region registry, and synchronize extra mapping work only when the mapped set changes. RMS_NORM+MUL fusion leases both fused nodes before execution. Native tokenization, chat templates, sampling, tensor math, and SSE output remain llama.cpp behavior.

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

The validated inventory covers 22 names in 20 manifests and 1,272 shard ranges over 152,590,837,312 bytes, of which 1,081 ranges are dense-layer and 191 are measured expert ranges. `twil-8b-cpu` adds 41 of the dense ranges - one resident core and 40 layer sidecars over 5,344,346,112 tensor bytes. `qwen4-35b-a3b-cpu` contributes 83 of those because its GGUF declares `expert_count = 256`, `gpt-oss:20b` contributes 48 because its GGUF declares 32 routed experts in each of 24 blocks, and `param2-17b-a2-4b-cpu` contributes 60 because its GGUF declares 64 routed experts in each of 21 blocks; every other installed model still exposes dense blocks only, so expert routing that is not declared by a header stays hypothetical and is marked `synthetic`. Simulation streams one result for every leased shard, continues after individual shard read or digest failures, and accepts a final completion only after complete delivery is validated; benchmark request failures are recorded without dropping later requests. On 2026-11-27, all 13 model groups and all 1,300 planned responses passed the synthetic completeness gate; resident-plus-retrieval delivered 1.2792x–2.0238x the full-RAM baseline's projected capability per accounted GiB while selected p95 stayed below 85 ms. These are **system simulations, not model-quality or real inference benchmarks**.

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
| Rejected bodies in telemetry | `api/app.py`, `telemetry/logging.py` | a 422 that leaves no trace: the request ID, the model asked for and the bound tripped are written to `data/logs/requests.jsonl` as `event: "rejected"` |
| OpenAI request shapes | `models/base.py` | nothing, deliberately: a `content` part list, `content: null` on an assistant turn that only carries tool calls, and the `developer` role are the way real OpenAI clients send a body, so they are coerced to the text they carry (non-text parts dropped, every backend here is text-only) instead of refused as malformed. A conversation ending on an assistant turn is still a 422 — this API completes a user turn, it does not continue a prefix |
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

## The authorship watermark

Every file in this repository opens with the same two lines, written in the comment syntax that
file type uses:

```text
This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
email: ferdinjoe@gmail.com for any enquiry.
```

It is a standing rule, not a one-time edit. [`scripts/apply_watermark.py`](scripts/apply_watermark.py)
holds the rule and stamps it, and it plans before it writes:

```powershell
.venv\Scripts\python.exe scripts\apply_watermark.py            # print the plan, change nothing
.venv\Scripts\python.exe scripts\apply_watermark.py --apply    # stamp what is missing
.venv\Scripts\python.exe scripts\apply_watermark.py --check    # exit 1 if anything lacks it
```

[tests/test_watermark.py](tests/test_watermark.py) walks the whole tree — not a curated list of
folders — and fails on any file that neither carries the comment nor falls on the exemption list
inside the tool, so a new file added without it cannot be committed unnoticed. A file type the tool
has no comment syntax for is reported as `unmapped` rather than force-stamped, because guessing the
token of an unknown format corrupts it. The same sentence sits on the PDF cover, where
[`scripts/build_pdf_documentation.py`](scripts/build_pdf_documentation.py) also drops whole-line
HTML comments so the source form of the watermark never prints as text on a page.

Three places stay free of it on purpose, and the suite pins that too. `src/literesident/chat_templates/`
is tokenised and sent to the model verbatim, so an attribution line there would be prompt text.
JSON, JSONL, CSV and log files have no comment syntax at all. `data/` and `native/bin/` hold
downloaded models, shard sidecars and third-party binaries, where rewriting a byte invalidates a
checksum or ships code that is not this project's to claim.

`.githooks/pre-commit` runs `--check` on every commit. Git does not read that folder until you point
it there, once per clone, and that line is yours to run:

```powershell
git config core.hooksPath .githooks
```

[AGENTS.md](AGENTS.md) carries the same rule for anyone — person or agent — working in the tree, so
new files are written with the watermark instead of needing a pass afterwards.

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

- The checked chat configuration uses Qwen3.8-27B at `UD-Q2_K_XL`; fourteen additional audited text-and-tool profiles are registered, plus the `qwen4-35b-a3b-cpu` and `param2-17b-a2-4b-cpu` MoE text profiles, with `qwen3.5:4b` retained as the lighter option.
- CPU thread count, model tags, endpoints, context size, and RAM limits are configurable.
- The local web UI is active, and so is local retrieval for chat attachments and knowledge bases. Capability packs, verification, semantic caching, automatic deep routing, and speculative decoding remain later milestones and are not active.
- Retrieval is lexical (BM25-inspired scoring over tokenized chunks), not embeddings or a vector index. It needs some wording from the question to match, so a paraphrase that shares no terms with a source can miss it; no model file, index, or download is required and nothing leaves the machine.
- Qwen3.8-27B has a verified 9.95 GB source artifact. Its native text sidecars exclude unsupported vision and MTP tensors; the full source blob remains unchanged.
- The full Qwen3.8 family, including the 2.4T-A95B model, cannot run locally on this hardware. The planned fallback is resident-plus-retrieval, with an explicitly configured remote teacher only for optional generation/evaluation—not the default runtime.
- **`shard_window_mib` bounds the decode, never the load.** `load_tensors` maps every stream shard whole and only converts them to windowed placeholders once the tensors exist, so a MoE model's load-time peak sits above the window (gpt-oss reached a 16.59 GiB working set while still loading). That is why a live MoE router trace has not been captured on this host: with qwen4 served, the gpt-oss artifact has no room to load. The expert-cache conclusions are therefore synthesised-routing models over measured bytes, labelled as models rather than measurements.
- Throughput here is limited by the byte path, not by CPU flags. The artifacts sit on a volume that reads at 40.7 MiB/s against 4,586.7 MiB/s on NVMe, and batch, attention, affinity, polling and priority settings all measured inside the baseline band. Moving `data/runtime_shards` to faster media is the only change with a large ceiling available.

## Model references

- [Qwen3.8 repository](https://github.com/QwenLM/Qwen3.8)
- [Official Qwen3.8 collection](https://huggingface.co/collections/Qwen/qwen38)
- [Qwen3.8-27B model card](https://huggingface.co/Qwen/Qwen3.8-27B)
- [Unsloth Qwen3.8-27B GGUF files](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)
- [Unsloth local deployment guide](https://unsloth.ai/docs/models/qwen3.8)
