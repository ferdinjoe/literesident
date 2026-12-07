# ModelShardManager design and implementation plan

## Status and safety boundary

LiteResident now has two separate sharding subsystems:

- **Native dense-layer streaming is the real chat path.** A pinned llama.cpp patch maps a resident core GGUF and streams whole dense-layer GGUF sidecars through a bounded Windows mmap window. Every registered model uses this path, with no whole-model fallback. Settings and registry validation reject whole-model backend selections and fallback overrides.
- **`ModelShardManager` remains a simulation/inventory subsystem.** It does not download models, change Windows or Ollama settings, or claim real MoE expert routing. Its hypothetical expert, adapter, and index workloads are explicitly synthetic.

The native path does not execute individual MoE experts. It streams whole dense transformer-layer groups, and a layer group may contain fused expert tensors. The installed inventory contains 19 names grouped into 18 unique source manifests covering 1,087 validated, byte-addressed shards (956 dense-layer, 131 expert) and 136,711,211,072 bytes. Of those, 131 shards are measured `moe_expert` ranges: 83 belong to `qwen4-35b-a3b-cpu`, whose GGUF header declares `expert_count = 256`, and 48 belong to `gpt-oss:20b`, whose header declares 32 routed experts per block across 24 blocks. Because the count is declared, each expert shard records that id range instead of a guessed row count. Every other installed model still reports dense blocks only, and hypothetical experts used by the simulator remain explicitly marked `synthetic`.

Because Qwen4's routed experts are fused into one tensor per projection per layer, the native lease unit for that model is still a whole layer shard (238-464 MiB) that carries all 256 experts inside it. Selecting a single expert without page-ing the surrounding fused tensor is **not implemented**. The inventory does separate the byte ranges so that the RAM ledger, the simulation, and `/v1/shards/status` can report expert bytes honestly.

Qwen4 also ships a 10.73 GiB (11,520,258,048-byte) `per_layer_token_embd.weight` table that llama.cpp reads lazily (`TENSOR_READ_LAZY`). The inventory breaks a core run at that tensor's boundary, so the embedding tables stay `resident` while the lazy table is its own evictable `stream` run rather than being pinned.

Inventory regeneration on 2026-11-27 preserved every installed name and every previously measured shard byte. The range count changed from 701 to 566 because vision/audio blocks are now grouped by modality rather than incorrectly split by their internal block numbers. The 2026-12-06 Qwen4 entry was produced by the `--gguf` route below, which inventories a local GGUF file directly and merges into the manifest without touching the Ollama store. The 2026-12-07 regeneration added `gpt-oss:20b`, `deepseek-r1:14b`, and `nemotron-mini:4b` from the Ollama store and grew the manifest to 18 unique sources, 1,087 ranges and 136,711,211,072 bytes; supporting them needed two inventory additions, the `gpt-oss` architecture (fused `ffn_*_exps` tensors across 32 declared experts per block, MXFP4 weights with no `general.quantization` string, so the label falls back to `general.file_type`) and the `nemotron` architecture.

On 2026-11-28, runtime sidecars were generated for all ten registered profiles and every profile passed a strict native dense-layer smoke test. Resident-level switching, serialization, unload, RAM refusal, the live Qwen3.8 integration test, and fresh browser/API checks also passed. The detailed native matrix and its limitations are recorded below. On 2026-12-06 the twelfth profile, `qwen4-35b-a3b-cpu`, passed the same native handshake, and the mmap window grew to 11,264 MiB to stop that model's 10.46 GiB stream from thrashing (see the measured result below). On 2026-12-07 the thirteenth through fifteenth profiles — `gpt-oss:20b`, `deepseek-r1:14b`, and `nemotron-mini:4b` — generated their own sidecar sets (25, 49, and 33 files) and passed the same handshake with zero evictions and zero failures. `gpt-oss:20b` now holds the largest stream at 10.68 GiB, so it is the profile that depends on the 11,264 MiB window being kept; a measured A/B at 6,144 MiB left its peak working set unchanged at 19.07 GB and cut decode from 14.40 to 1.89 tokens/s.

## Goals

1. Represent dense layers, MoE experts, adapters, and knowledge indexes as stable, separately addressable shards.
2. Enforce one hard RAM ledger for active shards, mmap-resident bytes, KV cache, scratch space, and external loaded models.
3. Stream on-demand expert and adapter shards from SSD without blocking the event loop.
4. Cache active shards with LRU eviction plus task-affinity protection.
5. Prefetch asynchronously from typed-prefix and earlier-layer predictions, under byte and deadline limits.
6. Record shard and generation telemetry without logging prompt text unless request logging is enabled.
7. Benchmark five strategies and report capability per GiB alongside p95 latency.

## Non-goals

- Training or fine-tuning any model.
- Loading the Qwen3.8 2.4T model.
- Claiming real expert routing from the inventory manager or Ollama, which exposes only aggregate generation statistics.
- Treating dense-layer streaming as per-expert/MoE streaming.
- Treating file size as mmap RSS or simulated capability as measured model quality.

## Architecture

```text
Registered model -> ResidentModel -> ShardedLlamaCppBackend
                                      |-> managed CPU llama-server
                                      |-> core GGUF + dense-layer sidecars
                                      |-> native mmap window + /shards/status
                                      `-> RAM guard + complete-stream validation

manifest.yaml -> ShardCatalog -> ModelShardManager
                                  |-> RAM ledger / admission
                                  |-> SSD or mmap storage
                                  |-> LRU + task-affinity cache
                                  |-> async prefetch planner
                                  `-> synthetic telemetry snapshot

request/router -> ShardRequestPlan -> SimulationExecutor (hypothetical trace)
```

### Manifest contract

`ShardManifest` is versioned and contains:

- Model identity, architecture, parameter count, quantization, context length, source digest, and provenance.
- `ShardSpec` entries with stable IDs, kind, byte range, byte size, dependencies, residency policy, evictability, task tags, and metadata.
- Kinds: `dense_layer`, `moe_expert`, `adapter`, and `knowledge_index`.
- Real dense shards are derived from local GGUF tensor names and byte sizes. A shard can address a contiguous tensor range in the source blob.
- Real expert shards are emitted only when expert tensors are present. Names alone are not used to infer MoE structure.
- Adapter and index shards use the same schema and are loaded only when selected.
- `KVCacheProfile` stores a configured upper-bound bytes/token value, fixed bytes, concurrency, and provenance. Unknown KV profiles fail closed.

Inventory accepts only schema version 1 and rejects distinct normalized-name/alias collisions, even when digests match or are absent. GGUF parsing honors `general.alignment`, validates dimensions and quantized row alignment, and rejects out-of-bounds, unaligned, or overlapping tensor ranges. Blob digests must be lowercase `sha256:[0-9a-f]{64}` values whose resolved paths remain inside the Ollama blob directory.

Block tensors must match an explicit architecture-specific dense suffix allowlist; unrecognized or fused-expert names require an explicit range manifest. Missing KV geometry fails closed except for standard head-count/head-dimension derivation on the supported dense `llama`, `phi3`, `qwen2`, and `qwen25vl` architectures. Hybrid per-layer KV head lists must be complete, and the largest positive head count gives the conservative bound.

`source_size_bytes` and `source_digest` identify the primary model blob. Multi-layer models separately record `inference_layer_size_bytes`, `source_blob_size_bytes`, and `aggregate_inference_layer_size_bytes`; projector or auxiliary layers are never silently attributed to the primary blob.

### RAM admission invariant

For every admitted request:

```text
active shard bytes
+ mmap-resident bytes
+ reserved KV bytes
+ scratch bytes
+ external loaded-model bytes
<= sharding RAM budget
```

The manager also preserves `hardware.min_free_after_load_gb`. Capacity is reserved atomically before disk I/O. Cancellation, checksum failure, and storage errors release reservations. A request that cannot be projected safely is rejected rather than guessed.

The KV estimate is a conservative configured upper bound, not a measurement. Hybrid-attention architectures can use less. The ledger intentionally overestimates until a measured profile is supplied.

### Cache and affinity

- Each acquired shard has a lease. Active leases are pinned and cannot be evicted.
- Completed leases enter an LRU list.
- Task tags receive an affinity quota so repeated code, retrieval, or multilingual work does not always evict the same working set.
- Concurrent loads of one shard are single-flight.
- Eviction chooses the least-affine, least-recently-used evictable shard first.
- Prefetched but unused shards remain ordinary evictable cache entries.

### Prefetch

Two planners are supported:

1. `TypedPrefixPlanner`: maps a prompt-prefix length and SHA-256 hash to previously selected shard IDs. The longest matching registered prefix wins; plaintext prefixes are not stored.
2. `EarlierLayerPlanner`: asks the executor for the next likely shard plan while earlier layers run.

Prefetch has a byte ceiling and deadline. It never pins a shard, never evicts an active lease, and is cancelled when its deadline expires. When the projected request context is supplied, prefetch also preserves KV headroom for that request. Accuracy is `used prefetched shards / prefetched shards`, with request-level hit rate reported separately. The benchmark starts typed-prefix prefetch and request execution concurrently.

### Telemetry

`ShardTelemetry` records:

- hits, cold misses, eviction misses, and dependency misses;
- load count, load latency, logical bytes, and actual bytes read;
- prefetch attempts, useful prefetches, precision, and request hit rate;
- active/resident bytes, KV bytes, scratch bytes, external bytes, and peak accounted RAM;
- RAM-pressure events and duration;
- evictions, affinity evictions, and rejected admissions;
- tokens/s and p50/p95 request latency when generation statistics are available.

Snapshots contain no prompt text. Simulation records carry `hypothetical: true`, a seed, and prompt hashes.

## Native dense-layer runtime

`ShardedLlamaCppBackend` owns one CPU-only `llama-server.exe` at a time. Requests are serialized end-to-end, so a model cannot switch underneath an active generation. The executable is built from `native/llama-cpp-sharding.patch` at commit `115deee8ecfbbacb1ab8a6137b62aac1f2f0724d`.

The generator uses the patched `llama-gguf-split` tool to create:

- one core GGUF containing non-block tensors and embedded chat-template metadata;
- one whole-file sidecar per dense `blk.N.*` layer group;
- 64 KiB padding on every stream shard so its file size exactly matches the reserved Windows view;
- a sidecar manifest with source digest, pinned splitter commit, file sizes, SHA-256 values, layer ranges, excluded tensor prefixes, and the maximum layers per sidecar.
- an optional packaged Jinja template plus its SHA-256 when the source GGUF has no suitable embedded template.

Qwen3.5-family text artifacts exclude `v.*` and `mtp.*` because the pinned text runtime does not implement the vision tower and disables MTP for this artifact. Gemma 4 E4B text artifacts exclude `a.*`, `v.*`, and `mm.*` because the pinned text runtime loads the 720 language tensors rather than the audio, vision, and multimodal-projector tensors. Its installed GGUF has no embedded chat template, so generation copies the packaged official [Google Gemma 4 canonical template](https://huggingface.co/google/gemma-4-E4B-it/raw/main/chat_template.jinja) into the artifact directory and passes it through `--chat-template-file`. The template has SHA-256 `0a2c8073c878ab1da004bee933a998606537bbb62016310352c7285c3f01c5b5`; reuse and runtime admission both verify those bytes. The source blob is not modified, and the exclusion policy and template identity are recorded for provenance and cache invalidation.

The native server reserves stable virtual-address placeholders. `MapViewOfFile3(..., MEM_REPLACE_PLACEHOLDER, PAGE_READONLY, ...)` maps a whole sidecar at its fixed base; `UnmapViewOfFile2(..., MEM_PRESERVE_PLACEHOLDER)` returns it to a placeholder. CPU graph workers keep a persistent lease for the current shard set, so consecutive nodes reuse mappings without another registry lock or callback. Only thread 0 applies mapping changes, and an extra synchronization barrier is required only when the non-empty mapped-shard set changes. Region lookup uses binary search over the sorted registry. RMS_NORM+MUL fusion remains enabled: the lease covers both fused nodes before either executes. Leases are released after the final graph barrier, including failure paths. A global byte-bounded LRU window evicts inactive mapped shards.

Metadata-only model probes use `no_alloc=true` and `LLAMA_LOAD_MODE_NONE`. The loader and mmap guards explicitly permit those probes, skip stream-region initialization for them, and avoid the mmap host-pointer branch because no tensor storage is allocated. This keeps startup memory fitting from requiring a second full sharded load.

Startup requires all of the following:

```text
capability == windows-native-layer-stream-v1
runtime_attached == true
stream_shards == manifest stream-shard count
stream_bytes == sum of manifest stream-shard sizes
window_bytes == configured mmap window
mapped_bytes <= window_bytes
peak_mapped_bytes <= window_bytes
failures == 0
native model_path == selected sidecar core path
```

A terminal completion additionally requires `maps > 0` and `peak_mapped_bytes > 0`. Native activation rejects disabled mmap, preflights every sidecar against the window, and rolls back all activated regions if any registration fails. Worker abort uses the next node index so every thread reaches the barrier after a shard-acquisition failure. Capability is advertised only while regions are active, router processes do not expose instance-local shard status, and final deactivation clears model identity.

Native telemetry includes hits, misses, map/unmap/eviction counts, mapped and peak mapped bytes, resident core/boundary bytes, total stream bytes, process working set, peak working set, private working set, and model identity. Missing status makes loaded-model inventory unavailable and fails admission closed. Only processes started and owned by the backend are terminated.

The separate Python manager may be enabled for inventory/simulation telemetry, but it is not consulted to execute native chat.

## Qwen4-35B-A3B import

`qwen4-35b-a3b-cpu` is the first MoE artifact in the registry. It came from the two-part
`UD-IQ2_XXS` split in `unsloth/Qwen4-35B-A3B-GGUF`, merged locally with the patched
`llama-gguf-split --merge` into one 23,396,782,240-byte GGUF (SHA-256
`70ea5163251383104e2010cfbc793bbf0fd6ab0a27df834a2925f9472109c346`), and inventoried through
`scripts/inventory_shards.py --gguf`, which leaves the Ollama store untouched. The merged file
reports 912 tensors, 41 blocks, 256 routed experts with 8 active per token, 30 recurrent and 11
full-attention layers, and no `general.parameter_count`; the inventory therefore derives
`parameter_count` 56,376,690,560 from the tensor element sums rather than trusting metadata.

Two things about that layout change the shard contract:

- **The per-layer embedding table is not core.** `per_layer_token_embd.weight` is 11,520,258,048
  bytes read lazily, and it sits physically between ordinary core tensors in the merged file.
  `scripts/inventory_shards.py` now ends a pinned core run at a lazily-read tensor, so
  `token_embd` and `output` stay resident and the 10.7 GiB table becomes streamable instead of
  dragging gigabytes of resident weight beside it. Without that rule the merged file pinned an
  11.6 GiB "core" that no 32 GB machine could admit.
- **Experts are fused, so a lease unit is a whole layer.** `blk.N.ffn_*_exs` carries all 256
  experts in one tensor, so each streamed layer shard is 238-464 MiB and single-expert leasing is
  not implemented. Runtime shards are one 11.34 GiB core plus 41 stream shards totalling 10.46
  GiB; only per-shard size is contract-validated, so the configured window has to exceed that total
  or the LRU cycles the stream on every token.

The pinned checkout was the one gap that blocked loading. llama.cpp `115deee` knows the
`qwen4exp` architecture, its tensors and its Vulkan kernels, but its pre-tokenizer table stops at
`LLAMA_VOCAB_PRE_TYPE_QWEN35`, so the model's `tokenizer.ggml.pre = "qwen4"` failed with
`unknown pre-tokenizer type: 'qwen4'`. `native/llama-cpp-sharding.patch` accepts `"qwen4"` in the
`"qwen35"` branch instead of rewriting model metadata. That mapping is evidence-based, not a guess:
the official `Qwen/Qwen4-35B-A3B` `tokenizer_config.json` declares a `pretokenize_regex` whose
value is byte-identical to the Qwen3.5 expression in `src/llama-vocab.cpp`, so the same split rules
apply. Editing the 23.4 GB GGUF was rejected because it would shift the 64 KiB-aligned data section
and modify a model file the project promises to leave untouched.

### Measured result — 2026-12-06

Under the previous 9,216 MiB window the load succeeded but decode measured **0.88 tokens/s** at
16 threads, with a 69.4 s cold load. Holding the whole 10.46 GiB stream mapped (window 11,264 MiB)
raised that to **4.21 tokens/s**, and pinning 10 threads rather than the global 16 raised it again to
**5.62 tokens/s** — the model is memory-bandwidth bound, so extra cores cost throughput (12 threads:
5.17, 16: 4.21, 20: 3.51). Through the running app a 210-token prompt produced 64 tokens at
4.62 tokens/s with a 7.79 GiB peak working set, and `/v1/shards/status` reported 41 stream shards,
11,226,972,160 stream bytes, 10,740,170,752 mapped, 40 misses, 40 maps, zero evictions, zero
failures. Peak working set across four measured runs was 8.05 GiB at 4,096 tokens, recorded as
9.0 GiB at the time; the 32,768-token profile now records 11.0 GiB (the context change below).

5.6 tokens/s is usable for an occasional long-form answer, not for interactive chat; `qwen38-27b-cpu`
remains the default and the profile's 512-token answer budget costs about 90 seconds. Closing the
remaining gap needs expert-level leasing inside `blk.N.ffn_*_exps` in llama.cpp itself, which this
project does not have.

### Context widening — 2026-12-06

The profile originally used the project-wide 4,096-token window, and a client prompt the estimator
scored at 4,588 tokens came back `400 context_overflow` before reaching the backend. `ModelSpec`
already carried a per-profile `context_tokens`, so only `qwen4-35b-a3b-cpu` was widened to
**32,768**; every other profile still resolves to 4,096, and the global `resident_model.context_tokens`
does not change. KV costs 83,968 bytes per token, so 32,768 tokens adds 2.24 GiB of KV over the
4,096-token measurement; the profile now records `estimated_ram_gb: 11.0` (8.05 GiB measured peak plus
that growth, rounded up), still inside the 20 GiB budget with `min_free_after_load_gb` at 2.

Verified after a clean restart rather than by re-reading the config: `llama-server` spawned with
`--ctx-size 32768`, `/slots` reported `n_ctx = 32768`, and a request carrying **4,997 real prompt
tokens** returned HTTP 200 with `finish_reason: length`. The run measured 26.9 prompt tokens/s,
186.5 s to first token, a 3.7 s load, a 9.34 GiB peak working set, and `/v1/shards/status` still
reported `evictions=0, failures=0`. A 1,153-token probe measured 21.4 prompt tokens/s.

Prefill, not policy, is now the constraint, and it is not thread-limited: a manual backend started
with `--threads-batch 20` reached 22.2 prompt tokens/s against 21.4 with the default batch threads, a
4% difference inside run-to-run noise, so `--threads-batch` was not added to the spawn arguments.
Budget roughly three minutes of prompt processing per 5,000 prompt tokens; a 32,768-token prompt
would therefore take about twenty minutes before its first token. The window removes the refusal; it
does not make long prompts interactive.

## gpt-oss, DeepSeek-R1, and Nemotron import — 2026-12-07

Three more profiles came from the Ollama library rather than a downloaded GGUF, so the whole
pipeline ran against blobs already inside `OLLAMA_MODELS` (`D:\AI\Models\Ollama\blobs` on this
host):

| Model | Blob | Arch / quantization label | Inventory result | Runtime sidecars |
| --- | ---: | --- | --- | --- |
| `gpt-oss:20b` | 13,793,422,816 | `gpt-oss` / `MXFP4` | 121 ranges: 73 dense-layer, 48 measured `moe_expert` (32 declared expert ids each) | 1 core (2,330,310,112) + 24 identical 477,691,904-byte streams |
| `deepseek-r1:14b` | 8,988,109,952 | `qwen2` / `Q4_K_M` | 49 dense-layer ranges | 1 core (1,082,567,744) + 48 streams of 154,927,104-174,522,368 bytes |
| `nemotron-mini:4b` | 2,697,386,784 | `nemotron` / `Q4_K_M` | 34 dense-layer ranges | 1 core (1,093,833,536) + 32 streams of 46,071,808-54,198,272 bytes |

Two architecture gaps had to be closed first. `gpt-oss` and `nemotron` were absent from the
inventory's known-architecture tables, so `scripts/inventory_shards.py` now carries both, measured
from the blobs (gpt-oss: 24 blocks, 32 routed experts, MXFP4 `ffn_*_exps` tensors plus BF16
attention; nemotron: 32 blocks, 24 heads with 8 KV heads). `nemotron` also joins
`_DERIVED_KV_ARCHITECTURES`, so its KV profile is derived from the header rather than guessed.
gpt-oss is additionally the first artifact whose GGUF carries **no `general.quantization` string**:
the label is derived as `quantization or general.quantization or f"gguf-file-type-{general.file_type}"`,
so an unconfigured inventory of this blob reports `gguf-file-type-4`, and the registry entry pins the
real `MXFP4` label. Both behaviors are asserted by tests rather than assumed.

Fused experts are recorded but not leased. gpt-oss's 48 `moe_expert` ranges carry 10,178,887,680
bytes of expert tensors inside 24 layer groups, and the native runtime still leases a whole layer
shard, so routing a single expert remains unimplemented — the same limitation documented for Qwen4.

### Measured result — 2026-12-07

Each profile completed a live request through the running service at 4,096 context, 16 CPU threads,
and the shipped 11,264 MiB window, and each mapped its entire stream exactly once:

| Model | Load s | Stream shards | Stream bytes | Peak mapped bytes | Maps / unmaps / evictions / failures | Hits | Completion tokens | Peak process RSS |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `gpt-oss:20b` | 104.38 | 24 | 11,464,605,696 | 11,464,605,696 | 24 / 0 / 0 / 0 | 55,080 | 102 | 19.07 GB (12.05 GB steady) |
| `deepseek-r1:14b` | 233.54 | 48 | 7,906,787,328 | 7,906,787,328 | 48 / 0 / 0 / 0 | 20,544 | 77 | 12.01 GB |
| `nemotron-mini:4b` | 3.73 | 32 | 1,604,321,280 | 1,604,321,280 | 32 / 0 / 0 / 0 | 448 | 4 | 2.68 GB |

Isolated `scripts/benchmark.py --json` runs (2 measured runs, 1 warmup, 64 max tokens) measured
14.29-14.50 tokens/s for gpt-oss after a 427.35 s cold load, 5.69-5.80 tokens/s for DeepSeek-R1
after 236.32 s, and 19.21-19.31 tokens/s for Nemotron after 70.68 s, with 5.87-5.94 prompt tokens/s
on DeepSeek-R1 and 17.7-18.9 on Nemotron. gpt-oss's 19.07 GB peak is a load-time working-set spike,
not a committed reservation: `process_private_working_set_bytes` held at 9.93 GB and available RAM
recovered from 0.43 GB to 7.36 GB once the load finished.

Narrowing the window does not buy that RAM back. At `shard_window_mib: 6144` the gpt-oss peak was
still 19.07 GB, steady RSS fell only from 12.05 to 11.48 GB, and decode collapsed from 14.40 to 1.89
tokens/s, because 24 × 477,691,904-byte layer shards no longer fit together and every token re-faults
the weight set. The setting was reverted byte-for-byte and the window stays at 11,264 MiB, which is
now sized by gpt-oss rather than Qwen4.

### ChatML channel scrubbing — 2026-12-07

gpt-oss writes its reasoning into a ChatML channel, and the pinned llama.cpp build leaves the
transition tokens in `delta.content` even with `--reasoning off`, so a reply reached the API as
`...analysis...<|end|><|start|>assistant<|channel|>final<|message|>...answer...`. A per-profile
`scrub_chatml_markers` flag removes those tokens in `_ChatMLScrubber`: a transition is matched as one
unit (tolerating the newline the chat template emits inside it), stray single tokens are matched
separately, and a tail made only of marker characters is held back until it can neither grow into a
marker nor be flushed at the end of the stream. Ordinary prose is never delayed. Tests feed the
transition as separate fragments — one marker token per piece, with the template newline between the
role and the channel, which is exactly what the live stream emitted — and assert that no other
profile opts in.

## Direct-Ollama check — 2026-12-07

Because all three blobs live in the Ollama store, each was also driven through Ollama's own
`/api/generate` (0.40.21, `OLLAMA_MODELS=D:\AI\Models\Ollama`, 48-64 tokens, temperature 0.2) with
LiteResident's backend unloaded, to confirm the names resolve and generate outside this service:

| Model | Wall | Load | Outcome |
| --- | ---: | ---: | --- |
| `nemotron-mini:4b` | 74.5 s | 70.6 s | `done_reason length`, 48 tokens, correct three-branch answer |
| `deepseek-r1:14b` | 230.5 s | 219.2 s | `done_reason length`, 64 tokens, every one of them chain of thought — no answer text in `response`; with 48 tokens the field was empty |
| `gpt-oss:20b` (default server) | 302.2 s | — | `HTTP 500: timed out waiting for llama-server to start` |
| `gpt-oss:20b` (`OLLAMA_LOAD_TIMEOUT=1800`) | 343.0 s | 340.3 s | `done_reason stop`, 22 tokens, `- Executive / - Legislative / - Judicial` |

The gpt-oss failure is Ollama's 300-second default load timeout, not a broken import: the same
13,793,422,816-byte blob needs 331-340 s to map on this host, which is longer than the default and
shorter than the override. Measured through the native runtime the same model loads in 104.38 s
because the shard stream pages in only 11.46 GiB of layer weights instead of mapping the whole
blob. Set `OLLAMA_LOAD_TIMEOUT` in the environment the `ollama serve` process inherits, restart the
server, and the raw path works.

`deepseek-r1:14b` shows the other half of the same trade. Its `think: false` request still returned
`<think>`-prefixed reasoning inside `response` — the option does not suppress what the model writes
into the text itself — so a 64-token budget spends everything on reasoning. LiteResident gives the
profile a 4,096-token window and continuation checks, which is why the identical prompt produces
"The capital of France is Paris." through `/v1/chat/completions`.

Two smaller notes for anyone scripting against Ollama directly: `POST /api/stop` returns 404 on
0.40.21, so release a model with the `ollama stop <model>` CLI; and the server logs an Intel Arc
iGPU through Vulkan reporting `total="18.0 GiB"`, which is shared system RAM, so `ollama ps`
placement is not a GPU/CPU decision this machine can actually make.

## Native runtime verification — 2026-11-28

Each registered profile generated a core plus dense-layer sidecars and completed a final successful native smoke run with a short prompt, 4,096 context, 16 CPU threads, and a 512 MiB global mmap window. Every accepted run required nonempty text, positive backend completion-token count, exactly one final completion event, `FinishReason.STOP`, backend token counts, exact capability and manifest shard/byte totals, the configured window, zero native failures, positive map/unmap counts, bounded peak mapped bytes, exact core-model identity, and clean shutdown.

| Model ID | Load s | Stream shards | Stream bytes | Peak mapped bytes | Maps / unmaps | Completion tokens | Peak process RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen38-27b-cpu` | 242.13 | 65 | 8,807,383,040 | 535,035,904 | 512 / 509 | 6 | 2.594 GB |
| `qwen2.5-coder:14b` | 236.20 | 48 | 7,906,983,936 | 523,567,104 | 336 / 333 | 6 | 12.015 GB |
| `qwen2.5-coder:7b` | 121.88 | 28 | 3,924,426,752 | 447,479,808 | 196 / 193 | 6 | 5.897 GB |
| `qwen3:14b` | 241.63 | 40 | 8,195,932,160 | 432,799,744 | 280 / 278 | 6 | 11.839 GB |
| `qwen2.5:14b` | 234.55 | 48 | 7,906,918,400 | 523,567,104 | 336 / 333 | 6 | 12.015 GB |
| `mistral:7b` | 113.87 | 32 | 4,188,012,544 | 523,501,568 | 3,104 / 3,101 | 96 | 6.277 GB |
| `gemma4:e4b` | 4.14 | 42 | 2,402,156,544 | 536,870,912 | 378 / 369 | 6 | 3.699 GB |
| `phi4-mini:latest` | 66.07 | 32 | 1,980,760,064 | 521,142,272 | 224 / 216 | 6 | 2.527 GB |
| `qwen3.5:4b` | 57.67 | 32 | 2,115,764,224 | 535,035,904 | 256 / 249 | 6 | 3.447 GB |
| `mashriram/sarvam-1:latest` | 41.48 | 28 | 1,353,318,400 | 534,839,296 | 336 / 325 | 11 | 2.023 GB |

All ten runs reported `capability=windows-native-layer-stream-v1`, `runtime_attached=true`, and `failures=0`. Mistral first reached a 16-token answer limit; the successful rerun used 128 tokens and produced an irrelevant but complete blockchain explanation. Gemma's answer began with a literal `<|turn>model` marker, and Sarvam's answer contained a literal `</s>` token; both completed normally. Qwen3.8's six-token run included a 242.13-second cold load and severe per-token streaming overhead, so its 0.31 tokens/s is not a general throughput benchmark.

These results establish native runtime compatibility, not comparative answer quality, warm-start latency, or long-context performance. Mapped bytes describe the bounded sidecar window, while process RSS also includes the resident core, runtime, KV cache, and other process memory. None of these short runs justifies lowering the configured RAM projections.

Additional live checks passed:

- The resident registry exposed exactly the ten registered profiles.
- A Qwen3.5-to-Phi-4 Mini switch replaced the owned native process and removed the old PID.
- Concurrent requests entered the backend only after the preceding completion.
- Unload removed the active model and returned `runtime_attached=false`, `capability=null`, and an empty loaded inventory.
- A deliberately reduced 0.01 GB budget rejected a 3.8 GB projection without spawning a native process.
- The opt-in live Qwen3.8 integration test generated a complete nonempty answer through `llama_cpp_sharded` and closed cleanly.
- A fresh browser session listed all ten models, streamed `Native sharding works.`, switched from Qwen3.5 to Phi-4 Mini, and unloaded to detached status.
- At 390×844 and 1280×800, document/body widths matched the viewport with no horizontal overflow; the composer and disclaimer remained inside the viewport. The native-status pill was visible at desktop width and intentionally hidden at phone width.

## Simulation mode

The default simulation target is the installed `qwen3.5:4b` GGUF, selected because it is the smallest practical installed model. A live-small run may use an external whole-model backend for a separate baseline trace. Expert, adapter, and index selections in simulation are deterministic synthetic overlays; they are not observed MoE routes.

The simulator exercises real manager code, real file reads, real mmap behavior, cancellation, admission, cache eviction, and prefetch. Synthetic shard files are small and temporary. Model metadata and RAM projections come from the verified manifest.

`SimulationExecutor.stream` emits one `ShardOutput` for every leased shard in acquisition order, followed by exactly one `SimulationTrace` completion. Each shard output contains its ID, kind, byte count, digest, verification status, and an optional read error; raw shard bytes are never emitted. A digest mismatch or per-shard read exception marks that shard and the final completion incorrect but does not suppress later shard outputs.

`execute` and `run` drain the same stream, invoke an optional live output callback, close the iterator on early exit, and return the final trace only after validating this invariant:

```text
delivered shard IDs == loaded shard IDs
delivered sequences == 1..N
sum(delivered bytes_read) == bytes_hashed
exactly one final completion, with no output after it
```

A missing completion, duplicate completion, post-completion output, mismatched final output list, or incomplete leased-shard coverage raises an error instead of returning a partial success.

## Benchmark

The benchmark reports every installed model name, groups aliases by source digest, and never silently omits a model. Real generation is opt-in and limited to one model at a time. The default run is simulation-only.

| Strategy | What is measured |
| --- | --- |
| Full in-RAM | All required shards admitted before work; no demand-load latency |
| mmap | File-backed shard access and accounted mmap working set |
| Expert SSD streaming | Dense core resident; selected experts read on demand |
| Semantic prefetch | Same expert workload with typed-prefix prefetch |
| Resident + retrieval | Small resident working set plus a local knowledge-index shard |

Reported metrics include cold/warm load time, p50/p95 latency, TTFT when available, tokens/s, peak accounted GiB, bytes read, cache/prefetch metrics, pressure, and capability per GiB. Every trace includes its complete `shard_outputs` list and `all_shard_outputs_delivered` validation result. Reports distinguish expected, attempted, completed, and failed requests; count expected, delivered, and incomplete shard-output responses; and expose `all_responses_complete`.

A failed request is recorded without stopping later requests. With `--show-shard-outputs`, each shard result is printed as it is produced, and the delivery/completion line is printed only after `execute` validates the whole response. The gate fails on errors, requires every planned request to be attempted, and separately requires every response to be complete.

### Success criterion

Define:

```text
effective capability per GiB = capability score / peak accounted GiB
```

The fixed capability suite returns a deterministic **0-1** fraction of passed shard-plan, blob-integrity, complete shard-output delivery, synthetic-completion, and prompt-free-trace checks. A candidate passes only when all are true:

- capability per GiB is at least **1.25x** the full in-RAM baseline;
- p95 request latency is at or below configurable `sharding.max_p95_latency_s` (default 30 seconds; the benchmark CLI exposes `--max-p95-ms`);
- there are zero RAM-budget violations and zero active-lease evictions;
- prefetch precision is at least 0.60 when prefetch is evaluated;
- the selected candidate has RAM pressure on less than 5% of requests;
- every planned request is attempted, even if an earlier request fails;
- every planned response is complete, with one output per leased shard and a validated final completion;
- every strategy has zero errors.

High-pressure strategies that are not selected remain visible in the report; pressure does not automatically fail an otherwise safe nonselected strategy. Budget violations, active-lease evictions, and errors fail the gate across every strategy.

Simulation may report a projected capability-per-GiB result under a baseline-quality-preserved assumption. It cannot report measured model capability. A live run must measure the capability suite and real latency before claiming the improvement.

## Reproduce

From the repository root in PowerShell, with `OLLAMA_MODELS` pointed at an installed blob store:

```powershell
# Read-only inventory of installed models; downloads nothing.
.\.venv\Scripts\python.exe scripts\inventory_shards.py --context 4096

# Inventory one local GGUF that Ollama does not know about. A split download must be
# merged first (llama-gguf-split --merge); the new entry is merged into the existing
# manifest file and every other model entry is preserved.
.\.venv\Scripts\python.exe scripts\inventory_shards.py --context 4096 `
  --gguf D:\AI\models\gguf\qwen4-35b-a3b\Qwen4-35B-A3B-UD-IQ2_XXS.gguf `
  --name qwen4-35b-a3b-cpu --quantization UD-IQ2_XXS

# Default qwen3.5:4b metadata with a real temporary synthetic file corpus.
.\.venv\Scripts\python.exe scripts\benchmark_shards.py `
  --repeats 20 --context 64 --seed 7 --max-p95-ms 30000 `
  --output .scratch/benchmark-default.json

# Same five strategies for every unique installed source manifest (18 since 2026-12-07).
.\.venv\Scripts\python.exe scripts\benchmark_shards.py --all-models `
  --repeats 20 --context 64 --seed 7 --max-p95-ms 30000 `
  --output .scratch/benchmark-all-models.json

# Stream every shard result as produced; print the final completion after validation.
.\.venv\Scripts\python.exe scripts\benchmark_shards.py --repeats 1 `
  --context 8 --token-interval-ms 0 --show-shard-outputs
```

The read-only status endpoint is available with sharding either disabled or enabled:

```powershell
.\.venv\Scripts\literesident.exe serve
curl.exe http://127.0.0.1:8000/v1/shards/status
```

`--live-small` is a separate opt-in whole-model baseline trace and is not part of the native chat path. Enabling the Python manager attaches its inventory and simulation telemetry but does not attach it to chat generation. The status endpoint's `runtime_attached` field describes the native executor, not the synthetic manager.

## Measured simulation results — 2026-11-27

These are local **synthetic system measurements**, not Qwen inference latency or model-quality results. The corpus contains 37 real temporary files totaling 12,976,128 bytes (12.375 MiB): a 2 MiB core, four 512 KiB dense layers, 24 hypothetical 256 KiB experts, three 128 KiB adapters, and four 512 KiB knowledge indexes. Base KV bytes/token come from the installed `qwen3.5:4b` GGUF metadata. The run used 20 requests, context 64, seed 7, a 1 ms synthetic token interval, and a 30,000 ms p95 ceiling.

| Strategy | p95 ms | tokens/s | Peak accounted GiB | Capability/GiB | Pressure request rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full in-RAM | 80.06 | 816.6 | 0.015991 | 62.5344 | 0.00% |
| mmap | 85.64 | 806.0 | 0.015991 | 62.5344 | 0.00% |
| Expert SSD streaming | 86.54 | 809.2 | 0.015259 | 65.5360 | 85.71% |
| Semantic prefetch | 93.54 | 795.2 | 0.015259 | 65.5360 | 90.48% |
| Resident + retrieval | **79.78** | **821.6** | **0.010742** | **93.0909** | **0.00%** |

The required efficiency threshold was 78.1679 capability/GiB. `resident_retrieval` passed at **1.4886x** the full-RAM baseline. Every strategy had zero errors, zero budget violations, and zero active-lease evictions. All 100 planned responses were complete: 655 shard outputs in total, with 157 for each full/dense strategy and 27 for resident-plus-retrieval. Overlapping semantic prefetch achieved 99.3631% precision and a 100% request hit rate; its high pressure rate is reported but does not affect selection because it was not the selected candidate.

### All-model coverage

The all-model run covered all 14 installed names through 13 unique manifests. Every model selected `resident_retrieval` and every gate passed. All 1,300 planned responses were complete, covering 8,515 shard outputs. Selected p95 stayed between 78.90 and 84.28 ms, selected efficiency ranged from 1.2792x to 2.0238x full RAM, and semantic-prefetch precision ranged from 98.0892% to 100%.

| Base manifest | Selected p95 ms | Selected peak GiB | Efficiency vs full RAM |
| --- | ---: | ---: | ---: |
| `qwen38-27b-cpu:latest` | 84.28 | 0.018799 | 1.2792x |
| `qwen2.5-coder:14b` | 78.91 | 0.014648 | 1.3583x |
| `qwen2.5-coder:7b` | 79.17 | 0.006348 | 1.8269x |
| `nimble:latest` | 78.90 | 0.010742 | 1.4886x |
| `mashriram/sarvam-1:latest` | 79.08 | 0.009766 | 1.5375x |
| `MichelRosselli/bonsai-27b:latest` | 79.06 | 0.018555 | 1.2829x |
| `mistral:7b` | 79.47 | 0.010742 | 1.4886x |
| `gemma4:e4b` | 79.70 | 0.013184 | 1.3981x |
| `qwen3:14b` | 79.92 | 0.012695 | 1.4135x |
| `phi4-mini:latest` | 79.78 | 0.010742 | 1.4886x |
| `qwen3.5:4b` | 79.65 | 0.010742 | 1.4886x |
| `qwen2.5vl:3b` | 79.65 | 0.005127 | 2.0238x |
| `qwen2.5:14b` | 79.71 | 0.014648 | 1.3583x |

Local traces are written to `.scratch/benchmark-default.json` and `.scratch/benchmark-all-models.json`; `.scratch/` is ignored by Git and is not part of the repository. Final verification on 2026-11-28 passed **270 tests**, with one opt-in live-backend test skipped; the focused sharding, inventory, generator, backend, and registry subset passed **141 tests**. Ruff passed across `src`, `scripts`, and `tests`, the native checkout passed `git diff --check`, and the live Qwen3.8 integration test passed separately.

## Implementation plan

All four increments below were completed and verified on 2026-11-27. Native dense-layer execution was subsequently implemented, hardened, and verified for every registered model on 2026-11-28; real per-expert execution remains outside both subsystems.

1. **Contracts and inventory**
   - Add Pydantic manifest, KV, telemetry, and snapshot models.
   - Add a read-only GGUF/Ollama inventory script.
   - Generate `config/shard_manifest.yaml` for every installed CPU model.
2. **Manager core**
   - Add file and mmap storage adapters with bounded async reads.
   - Add atomic RAM admission, leases, single-flight loads, LRU/affinity eviction, and prefetch.
   - Add telemetry snapshots and cancellation-safe cleanup.
3. **Simulation and benchmark**
   - Add a deterministic hypothetical expert router and small synthetic SSD corpus.
   - Add the five benchmark strategies, all-model inventory coverage, percentile metrics, and pass/fail gates.
   - Add an opt-in real `qwen3.5:4b` trace recorder.
4. **Integration and verification**
   - Add disabled-by-default settings and a read-only shard status API.
   - Add unit tests for manifests, exact-budget admission, over-budget rejection, unknown KV, concurrency, cancellation, eviction, affinity, prefetch, telemetry, and benchmark coverage.
   - Run Ruff, the full suite, and the simulation benchmark. Record measured results and limitations in this document.

## Risks and mitigations

- **Unowned or stale native processes:** require exact model identity and native status; terminate only backend-owned processes.
- **Missing or modified chat templates:** package canonical assets, record their hashes, verify them during reuse and admission, and pass them explicitly to the native server.
- **Hybrid KV estimates:** use conservative upper bounds and require measured provenance before tightening.
- **mmap RSS differs from file size:** account observed resident bytes where available and keep synthetic mmap tests deterministic.
- **SSD/page-cache warmth:** separate cold and warm runs and report bytes read.
- **Affinity starvation:** enforce per-task quotas and report affinity evictions.
- **Alias double counting:** group by digest while preserving every model name in reports.
- **Capability-score transfer:** use a fixed local suite and never equate projected simulated capability with measured quality.
