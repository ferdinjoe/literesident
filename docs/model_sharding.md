<!-- This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
     email: ferdinjoe@gmail.com for any enquiry. -->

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

Prefill, not policy, is now the constraint. A thread-count comparison for this profile was started on
2026-12-07 and abandoned as unmeasurable in that form: `llama-server` on the 10.67 GiB artifact does
not answer `/health` inside the harness's 240 s budget when the artifact is cold on `D:` (the same
volume reads at 40.7 MiB/s, so a full load needs 53-427 s), which is what happened to the first
attempt. A second pass, warm and repeated in strict alternation so every thread count sees the same
page-cache state, is described in "CPU tuning sweep — 2026-12-07" below; no thread pin was added on
the strength of any run recorded here, and `qwen4-35b-a3b-cpu` keeps the `cpu_threads: 10` measured on
2026-12-06.

Budget roughly three minutes of prompt processing per 5,000 prompt tokens; a 32,768-token prompt would
therefore take about twenty minutes before its first token. The window removes the refusal; it does not
make long prompts interactive.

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

## Param2-17B-A2.4B-Thinking import — 2026-12-09

The fourth MoE-shaped artifact on this machine and the sixteenth registered profile, taken from
`hf.co/militresearch/Param2-17B-A2.4B-Thinking-GGUF` at `Q4_K_M`. It arrived as one
10,543,617,344-byte file whose SHA-256 is
`e84708cc8261f600c8dd8eaadac15395457a12101220e4b3dc364977bb73604a` — byte-for-byte the vendor's
published digest — and it was inventoried through the `--gguf` route, so the Ollama store is
untouched and the profile registers as its own installed name.

`bailingmoe2` was not in the inventory's architecture tables, so it was measured from the tensor
list rather than transcribed from a model card: 17.41 B parameters over 21 blocks, 64 routed
experts with 6 active per token plus 2 shared experts, and one leading dense block before the
routed stack. The header walk gives 142 ranges, all `measured`: 82 dense-layer and 60
`moe_expert`, totalling 10,535,280,128 bytes. The runtime split writes 22 files — one resident
core of 370,823,168 bytes and 21 streamable per-layer sidecars carrying 10,173,939,712 bytes
(9.475 GiB), which makes this the third-largest stream in the registry behind gpt-oss's 10.68 GiB
and Qwen4's 10.46 GiB, and it still sits 1,561 MiB inside the shipped 11,264 MiB window.

### The first profile whose experts are actually leaseable

The expert-cache study ruled out leasing on gpt-oss because its fused expert tensor is not
page-aligned: leasing one expert dragged in a partial 4 KiB page at either end, and a layer's
non-expert bytes were so large that expert traffic never dominated. Param2 is the opposite on both
counts, and that is a measured property of the file rather than a hope:

| Property | Param2-17B | gpt-oss-20b |
| --- | ---: | ---: |
| Expert bytes as a share of streamed bytes | 95.2 % (9,682,550,784 of 10,173,939,712) | 88.8 % |
| Per-expert stride | 2,359,296 or 3,440,640 bytes, both exact multiples of 4096 | not page-multiples |
| Page residue of every expert stack | 1,856 B, the same for every stack | misaligned per tensor |
| Cost of leasing one isolated expert | 1 extra page, 0.17 % | 2.1 % |

So the byte arithmetic that killed leasing for gpt-oss does not apply here: an expert can be
resolved inside a leased region with almost no read amplification. That is a statement about the
file, not about inference. The runtime still leases a whole layer shard, per-expert leasing remains
unimplemented, and the router trace this machine can produce covers only a few tokens — the
measured go/no-go in the expert-cache section still stands, and this artifact changes its premise
without changing its conclusion.

### Chat template behaviour

Two properties had to be measured from the template text because neither is on the model card, and
both change what the app can promise:

- Every answer opens inside a think-tagged reasoning block, and `enable_thinking false` does not
  close it — the runtime prefills a literal stub and the model returns about sixty characters of
  junk. Thinking is therefore profile-locked (below).
- The block closes with a literal ChatML start marker and `eos_token_id 3` names a different marker
  entirely, so end-of-turn is not signalled by the token id. The run below shows what that costs:
  the marker path does reach a natural `stop`, but only when the budget leaves room after the
  reasoning block, which is why the profile stays budgeted at 4,096 context tokens rather than the
  32,768 the GGUF declares.

KV is 43,008 bytes per token, so the 4,096 window costs 168 MiB and the model's own 32,768 would
cost 1,344 MiB — affordable on this machine, and still not worth widening while the answer competes
with the chain of thought for the same token budget.

### Profile-locked thinking, and the budget floor it exposed

`thinking_locked: true` was already the flag that clamps the caller's `thinking` argument up to the
profile default, so `thinking: false` cannot buy back the junk-stub answer. That flag then had to
carry a second meaning, because the first paired A/B on this profile returned 18 empty answers in a
row: `text_chars: 0`, one distinct `text_sha256` across all of them, and `finish_reason: length` in
every row.

The cause is in `_build_request`. The template bills the reasoning block against the same
`max_tokens` as the answer, and it emits the block first, so a request capped below the profile
budget can end with a complete chain of thought and nothing after it — while `emitted_chars` counts
`event.reasoning_text`, so the service saw 96-192 tokens of output and had no reason to continue.
For a locked profile the caller cannot be trusted with that budget, so `spec.thinking_locked` now
makes the profile's `max_tokens` a floor: `max_tokens = max(max_tokens, default_max_tokens)`. An
unlocked profile still honours an explicit cap, and a locked profile asked for more than its budget
still gets the larger number.

Proved live at `max_tokens: 96` against the running service: 68 characters of answer ("The two
rivers that meet at Prayagraj are the Ganges and the Yamuna."), 554 characters of reasoning reported
on its own channel rather than scrubbed — the marker scrubber strips tags but keeps the prose
between them, which would have left the chain of thought inline — and `finish_reason: stop` after 176
of the profile's 512 tokens. `tests/test_resident.py` covers the clamp in both directions.

The UI half of the clamp travels through a second test surface: `tests/test_ui_stream.py` runs
`app.js` functions in a `vm` context, extracting each one by name, so a helper added to the page but
not to that extraction list is a `ReferenceError` at request-build time. The 23 stream scenarios each
then reported zero request bodies rather than the missing function. The list now carries
`thinkingForModel`, the harness stubs `state.bootstrap.models`, and a `locked_thinking_profile`
scenario asserts `thinking: true` in the request body while `state.settings.thinking` stays `false`.

### Measured result — 2026-12-09

A cold load through the running service, from the live clamp-proof run above (single request, 202
prompt tokens, 512-token budget, 16 threads, shipped 11,264 MiB window):

| Load s | TTFT s | Total s | Decode tok/s | Prefill tok/s | Maps / unmaps / evictions / failures | Hits / misses | Peak mapped | Peak backend RSS | Steady RSS | Free RAM before → after |
| ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | --- |
| 227.48 | 54.70 | 56.00 | 14.51 | 4.86 | 21 / 0 / 0 / 0 | 19,980 / 21 | 10,173,939,712 | 15.08 GiB | 9.95 GiB | 16.97 → 9.49 GB |

Every one of the 21 sidecars mapped exactly once, nothing was evicted or re-read, and the peak mapped
region equals the whole stream, so the profile is admitted `degraded` for RAM rather than for the
window: 9,703 MiB of stream plus the 2,048 MiB free-RAM reserve needs 11,751 MiB while only 9,709 MiB
was free at admission time. That over-commit moved between 2.86 and 4.69 GiB across the paired runs
below, and it costs re-reads of already-mapped pages under memory pressure, not shard churn — the 18
measured runs after the cold one re-mapped nothing (0 maps, 0 misses, 0 evictions) while serving
10,848-21,696 shard hits each.

Thread count was the one knob left to settle. `scripts/benchmark_performance.py --paired` ran t8
(`cpu_threads: 8`) against t16 (`cpu_threads: 16`, i.e. `hardware.cpu_threads`) over 3 rounds × 3
prompts × 2 configs, after a discarded warm-up round, every run labelled warm by the cache probe
(1,194.6-2,518.6 MiB/s sampled before each). Those 18 runs predate the budget clamp, so each one
answered empty inside a 96/160/192-token reasoning block; the tokens-per-second comparison still
holds, because it measures the decode path and not which channel the tokens landed in.

| Metric | Pairs | Mean delta (t8−t16) | Median | Stdev | Better in pairs | Ahead |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| decode_tokens_per_second | 9 | −0.808 | +0.077 | 3.519 | 6 / 3 | t16 |
| prompt_tokens_per_second | 9 | −1.548 | +1.743 | 7.375 | 5 / 4 | t16 |
| total_latency_s | 9 | +0.580 | +0.158 | 1.820 | 3 / 6 | t16 |
| peak_working_set_gib | 9 | 0.000 | 0.000 | 0.000 | 0 / 0 | tie |

Per-config means: t8 20.396 ± 3.619 tok/s, t16 21.204 ± 0.774 tok/s. t16 is ahead on every mean, and
its spread is about a fifth of t8's, because one t8 pair collapsed to 10.945 tok/s while its t16
partner held 20.956. That single pair is why `Consistent` reads `no`: t8 took 6 of the 9 decode pairs.
The decision is still t16 — the median delta is 0.4 % of throughput and the peak working set is
identical to four decimals at 15.0819 GiB — so this profile pins no thread count and follows
`hardware.cpu_threads`, which is the same conclusion the Qwen4 paired run reached from the other
direction, and a second datum against the old "fewer threads is faster" pin.

Steady-state cost across those 18 runs: working set 9.998-10.016 GiB, private working set
7.939-7.957 GiB, peak CPU 49.7-90.3 %, free RAM 7.29-8.90 GB before a run and 7.07-8.89 GB after, so
generation itself moves the machine by well under a gigabyte once the weights are resident.

## TwIL-8B import — 2026-12-12

The seventeenth registered profile and the first `granite` architecture in the store:
`hf.co/webAI-Official/TwIL-8B:Q4_K_M-balanced`, a 5,347,917,568-byte blob whose SHA-256
(`17bda82d2608ca61b6aca48394f212349ef1515d0d9a2e6edee06619152faa0e`) is byte-for-byte the Hugging Face
LFS digest for `TwIL-8B-Q4_K_M-balanced.gguf`. The plain `:Q4_K_M` tag does not resolve — Ollama answers
`400: The specified tag is not available in the repository` — because the repo publishes two Q4_K_M
builds, `-balanced` (5,347,917,568 B) and `-verbose` (5,347,917,248 B, a different digest).

Unlike Qwen4 and Param2, TwIL arrived through Ollama, so the inventory read it from the content-addressed
blob rather than from a file path, and the alias `twil-8b-cpu` resolves to the same manifest.

### Granite needed two table entries, not a new shard shape

`scripts/inventory_shards.py` refused the architecture before this import. It now knows `granite`, and the
reason is small: the GGUF holds **nine tensors per block and no bias of any kind**, which is llama's tensor
set, so the block layout is already expressible as a `dense_layer` range. Two changes were needed:

- `granite` added to `_DENSE_BLOCK_SUFFIXES`, and
- `granite` added to `_DERIVED_KV_ARCHITECTURES`. The second one is the non-obvious part. Granite declares
  `attention.head_count` and `attention.head_count_kv` but **no `attention.key_length`**, so the per-head
  width has to be derived as `embedding_length / head_count` = 4,096 / 32 = 128. Without that entry the
  inventory cannot size the KV tensors and refuses the model.

Measured from the header: 8,791,592,960 parameters in 40 blocks, 4,096 wide, 32 attention heads over 8 KV
heads at 128 rotary, vocab 100,352, `general.file_type` 15 (Q4_K_M), `general.quantization_version` 2,
131,072 native context.

### One model, two sidecar sizes, and why that is a precision fact

The 41 ranges split into one resident core of 568,410,112 bytes (both embedding tables, 3 tensors) and 40
streamable sidecars — but the sidecars are **not** uniform: 20 of 126,697,472 bytes and 20 of 112,099,328,
a 13 % difference. Comparing block 0 with block 5 tensor by tensor settles what that is. The element counts
are identical; only two tensors differ in width — `attn_v` at 3,440,640 vs 2,359,296 bytes and `ffn_down`
at 43,008,000 vs 29,491,200 — i.e. **210 bytes per 256 weights against 144**, which is the Q4_K_M super
block at a different sub-scale. The blob records `quantize.imatrix.file`
(`/home/nvidia/MiniMe/artifacts/imatrix/granite8b/twil-domains-bf16.imatrix.gguf`, 281 entries over 435
chunks), so the wider class is imatrix-calibrated precision, not a different layer type. The larger class
is blocks 0-4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34-39; the smaller is the rest.

Total 4,775,936,000 range bytes, which the splitter writes as **4,777,574,400 stream bytes** across 40
sidecars — 4,556 MiB, the second-smallest dense stream in the registry after Nemotron.

### Measured result — 2026-12-12

The first chat request answered **503 in 0.32 s**: `only 8.48 GB is available; 9.00 GB is required to
preserve the configured free-memory reserve`. The guard was right and nothing was wrong with the profile —
an adopted orphan `llama-server` from a previous session held the difference. `POST /v1/models/unload`
released it in 2.07 s and free RAM went 8.48 → 16.99 GB; no process was killed by hand and no artifact was
touched. That is the unload control doing its job as the fix path for a true admission refusal.

Cold, single request through the running service (58-token prompt, 128-token budget):

| Field | Value |
| --- | --- |
| `load_latency_s` | 60.955 |
| `time_to_first_token_s` | 2.881 |
| `total_latency_s` | 17.475 |
| decode / prefill | 8.812 / 37.72 tokens/s |
| completion | 129 tokens, 634 chars, `finish_reason stop`, 0 reasoning chars |
| `peak_backend_rss_gb` | 7.2202 |
| system available | 16.882 GB before → 11.845 GB after |

`/v1/shards/status` after that request: capability `windows-native-layer-stream-v1`, 40 stream shards /
4,777,574,400 bytes, 40 mapped shards with `mapped_bytes == peak_mapped_bytes == stream_bytes`, an
11,811,160,064-byte window, 15,560 hits, 40 misses, **0 unmaps, 0 evictions, 0 failures**, admission
`ok` / `dense` with 12,734,562,304 bytes free against a 2,147,483,648-byte reserve, and
`load_throughput` 5,349,534,592 artifact bytes at 83.7 MiB/s (12.23 s per GiB).

Warm, same process: two repeats decoded at 9.076 and 8.974 tokens/s at 0.42 and 0.40 s to first token, both
`finish_reason stop`, both peaking at 7.2202 GiB. A third request with `"thinking": true` reloaded the
artifact in **7.531 s** against 60.955 s cold — the 8.1× page-cache ratio already recorded for Qwen4 — and
returned 1,330 characters of `reasoning_content` beside 329 of `content` at 8.354 tokens/s, ending on
`length` because the reasoning block is billed against the same 512-token budget.

Six harness runs at 4,096 context and 16 threads, all labelled warm by the cache probe (1,590.7-2,320.4
MiB/s), spanned 7.875-8.779 tokens/s decode at a constant 7.219707 GiB peak, mean CPU 36.5-55.5 % (44.0 %
overall), peak CPU 85.0-88.4 %, `frequency_drop_fraction` 0.0 with the processor at 119.9-123.7 % of
nominal, `shard_hit_rate` 1.0 and `read_bytes_per_generated_token` 0.0. An independent 1 Hz RSS sampler run
alongside the cold load (`powershell -File .scratch/rss_sampler.ps1`, 420 ticks over 441 s, archived as
`.scratch/twil_rss_cold.csv`) put the `llama-server` peak at 7,328.4 MiB (7.157 GiB), so the app's
7.22 GiB is a process-tree figure, not an invented one. The registry records **7.3 GB, measured**.

`benchmark_performance.py` classified the bottleneck `insufficient_evidence` at low confidence and
recommended no configuration change, which is the honest answer here: 4,556 MiB of stream inside an
11,264 MiB window leaves 6,708 MiB of headroom and zero evictions to relieve, and 8.97-9.08 tokens/s
against 8.81 for `llama3.1:8b-instruct-q6` — another 8B dense Q4/Q6 model on the same RAM — says the
profile is sitting on the memory-bandwidth ceiling, not on a shard-limiting one. **No thread count and no
batch flag is pinned.**

## CPU tuning sweep — 2026-12-07

The registry already plumbs four per-profile knobs (`batch_size`, `ubatch_size`, `batch_threads`,
`flash_attn`) into the native spawn through `native_tuning_flags()`, and `native_tuning_signature()`
forces a respawn when a pin changes. Until 2026-12-07 none of them had been measured, and no profile
in `config/models.yaml` sets one — the only thread pin in the registry is `cpu_threads: 10` on
`qwen4-35b-a3b-cpu`, taken from a service-level run. The sweep exists to decide whether any of these
deserves a pin.

`.scratch/tuning_probe.py` spawns `llama-server` with exactly the arguments and environment the
backend builds — same core shard, same `LLAMA_LITERESIDENT_SHARD_WINDOW_MIB=11264`, same
`--no-warmup` — posts to `/completion` with `cache_prompt: false` at temperature 0, and reads the
`timings` block llama.cpp reports for the child itself. That last part matters: the service wraps
requests in a continuation loop, so its wall-clock numbers fold several prefills together. Every row
is 48 completion tokens.

### Qwen4 at 10 threads, 2,652-token prompt

Four no-flag runs bracket the sweep, and every tuning variant falls inside the band they define.

| Config | Flags | Load s | Prefill tok/s | Decode tok/s | Peak RSS GB |
| --- | --- | ---: | ---: | ---: | ---: |
| baseline | — | 2.61 | 46.39 | 8.63 | 8.97 |
| baseline repeat | — | 3.09 | 47.37 | 11.13 | 8.97 |
| affinity baseline | — | 3.83 | 53.70 | 12.10 | 8.97 |
| affinity baseline repeat | — | 2.60 | 47.24 | 11.17 | 8.97 |
| `--flash-attn on` | | 3.11 | 45.39 | 11.06 | 8.97 |
| `--batch-size 4096 --ubatch-size 1024` | | 2.57 | 49.73 | 8.95 | 9.10 |
| `-ctk q8_0 -ctv q8_0` | | 2.54 | **38.56** | 8.68 | **8.57** |
| `--cpu-mask FFC03 --cpu-strict 1` | | 2.57 | 48.42 | 12.40 | 8.97 |
| `--poll 100` | | 3.10 | 47.01 | 10.98 | 8.97 |
| `--poll 0` | | 3.11 | 47.11 | 11.08 | 8.97 |
| `--prio 2` | | 2.57 | 47.49 | 11.26 | 8.97 |

Prefill baselines alone span 46.39-53.70, so the 45.39 from `--flash-attn on` and the 49.73 from the
larger batch are inside the noise the baselines generate. Decode spans 8.63-12.40 across all twelve
runs with no ordering by config. The only value outside the prefill band is `-ctk q8_0 -ctv q8_0` at
38.56 — 17% **slower** — and it is the only row that changes RAM (8.57 against 8.97 GB), which is the
KV quantization buying 0.4 GiB by spending compute it does not have. `--cpu-mask FFC03` restricts the
process to the measured performance cores (logical 0 and 10-19 run a loop benchmark at 14.4-15.9
Mops/s, 2-9 at 7.1-7.4, 20-21 at 6.0), and 48.42 sits inside the baseline band, so core selection is
not the limiter either.

**No flag is pinned on the strength of these runs.** The knobs stay available so a different host can
be tuned with the same harness. Note what the sweep says about the default itself: this build's
`--flash-attn` default is `auto`, and since no profile passes the flag, `auto` is what every sharded
server already runs with — the `--flash-attn on` row above differs from the baselines by less than
their own spread, so `auto` needs no override either way.

### The confound the sweep exposed

The same harness run against a small profile makes the reason for the null result obvious. Ten configs
were swept in order; the no-flag baseline row opened and closed it.

| Row | Flags | Load s | Prefill tok/s | Decode tok/s |
| --- | --- | ---: | ---: | ---: |
| first baseline | — | 4.13 | 74.49 / 80.47 | 11.74 / 11.94 |
| mid-sweep variants | various | 3.57-4.10 | 83.89-108.81 | 7.42-16.73 |
| final baseline | — | 2.07 | **147.55-153.05** | **25.56-30.33** |

Identical arguments, and the second baseline is roughly twice the first. What changed between them is
that the page cache now holds the artifact. Every "winning" variant in the middle of that sweep sits
between the two baselines, which is why the Qwen4 table above only compares runs taken after the same
warm-up. Any tuning claim made from a single cold-versus-warm pair is a page-cache measurement
wearing a flag's name.

### Load-mode and page-lock results

`--mlock` is not a flag in this build; the argument table rejects it outright
(`error: invalid argument: --mlock`) and the equivalents are refused by the sharded loader itself:

- `-lm mlock` → `llama_model_load: error loading model: runtime GGUF sharding requires mmap-backed model files`
- `-lm mmap+mlock` → `llama_model_load: error loading model: runtime GGUF sharding is incompatible with mlock`

So pinning weights is architecture-level, not a Windows gap: the lease model needs the OS to be able
to drop shard pages, and `mlock` forbids exactly that. A separate check confirms the alternative
route is also closed on this host — `VirtualLock` of 1, 2 or 4 GiB from one process returns error
1453 (`ERROR_NOT_ENOUGH_QUOTA`); 4 KiB succeeds. The working-set lock quota is a few hundred
megabytes, orders below any artifact here.

### What actually sets load time

Reading 26.13 GiB of shard files off `D:` took 657.3 s — **40.7 MiB/s**. A `FILE_FLAG_NO_BUFFERING`
read of a cold file on the same volume measured 41.1 MiB/s, so the 40.7 is the device, not the
runtime. The same bytes read a second time, cached, run at 4,880.5 MiB/s, and the machine's NVMe
volume measures 4,586.7 MiB/s unbuffered. Sequential and random access cost the same ~25 ms per MiB;
only the byte count matters.

That ratio is the cold/warm split on Qwen4: cold artifact loads in 53.37 s and prefills at 4.80-21.5
prompt tokens/s, warm loads in 2.54-3.83 s and prefills at 45.39-53.70.

Prefetching the artifact before the load was tried and rejected on the numbers. Reading all 21.79 GiB
first took 546.97 s and produced an 18.93 s load at 53.13 prompt tokens/s — first token at about
615 s instead of the 268 s the same request takes without the prefetch. Warming the cache in a
background process costs more than the load it accelerates.

`/v1/shards/status` now reports `load_throughput` (`src/literesident/models/sharded_llama_cpp.py`:
artifact bytes divided by the measured load time, with `apparent_mib_per_s` and `seconds_per_gib`), so
a five-minute load identifies itself as a 41 MiB/s volume instead of looking like a hang. The rate is
apparent rather than a device benchmark — a load maps shards and never touches pages it does not
need — but it separates the two cases an operator cannot otherwise tell apart, and it is the number
that makes moving `data/runtime_shards` to faster media measurable before and after.

The same status now also carries `manifest_file`, the absolute path of the manifest the attached
runtime read. Benchmark tooling uses it to sample the real sidecars for a page-cache label
(`src/literesident/performance/cache_probe.py`); nothing on the chat path reads it.

## Verified artifact migration — 2026-12-08

Because the whole artifact set lives on a volume that reads at 40.7 MiB/s, moving it to faster media
is the only change with a 100x ceiling available, and a full move takes long enough to be
interrupted. `scripts/migrate_artifacts.py` is the tool for it; it **defaults to a dry run**.

```
./.venv/Scripts/python.exe scripts/migrate_artifacts.py --dest E:/runtime_shards --all-profiles
```

That printed, against the real 109.02 GiB set: 15 profiles, `117,055,365,748 bytes`, destination
free 482.93 GiB, `space check: ok`, `estimated copy time 45 min 42 s at 40.7 MiB/s`, and
`dry run: nothing was copied. Add --apply to run the migration.` The estimate is arithmetic on a
measured read rate, and the report carries `estimate_is_model: true` so nobody quotes it as a
measured copy.

Three invariants make the tool safe, each covered by a test in `tests/test_artifact_migration.py`
(21 tests):

- **It cannot destroy a source.** A source file is only ever opened for reading; there is no unlink
  of a source path anywhere in `src/literesident/models/artifact_migration.py`. The only files it
  deletes are its own `.part` outputs after a hash mismatch.
- **A profile is either complete or invisible.** `manifest.json` is the last file written and only
  after every other file in that profile verifies against its manifest SHA-256, so an interrupted
  profile is not adoptable by the runtime instead of being half-present.
- **It never writes configuration.** It prints the one line to change
  (`    artifacts_root: <dest>`) and says the service must be restarted, because
  `data/runtime_shards/.native-runtime.json` stores an absolute `core` path.

`--apply` copies to `<name>.part`, `os.replace`s it into place, and resumes an interrupted file from
the bytes already present — `tests/test_shard_warmup` sibling
`test_resume_does_not_reread_the_bytes_already_on_disk` counts source reads to prove a resumed
128 KiB file re-reads only the missing half. The whole `.part` is hashed afterwards, so resumed
bytes are still verified. Copies run at thread I/O priority LOW where the host supports it; class 1
and value 1 were proven on this machine by reading the value back (class 8 and `VERY_LOW` both
return `ERROR_INVALID_PARAMETER`), and an unsupported host says so instead of failing.

## Post-load shard warm-up — 2026-12-08

Task 3 adds an **opt-in, off-by-default** sequential read of a profile's stream sidecars
(`src/literesident/models/shard_warmup.py`, `backends.llama_cpp_sharded.warmup`). It runs inside
`preload()` after the native server is ready and before the first request streams, in a worker
thread, and it is the pass the pre-load prefetch experiment rejected — so its position, not its
idea, is the change. `ShardedLlamaCppBackend.preload` records `_load_latency_s` *before* the pass so
`load_throughput` still describes only the load, and the pass runs *outside* `_process_lock` so
`unload_model`/`close` can reach the event its thread polls; holding the lock across it deadlocks
the stop path, which the cancellation test caught.

`/v1/shards/status` now carries `warming`, `warmup` (state, bytes, files, fraction, seconds, probe
rate, reason/error) and `warmup_label`; the UI shows `Warming…` on the model row, keeps polling while
the pass runs, and the load button is disabled during it. `ShardSnapshot` records
`warmup_state/seconds/bytes` so a paired benchmark can say afterwards which arm actually warmed.

**The benefit is not measured, and one measured fact says it may be unreachable on this host.** The
gate that makes the pass safe also disables it here. With the service loaded, free RAM measured
**6.78 GiB** of 31.50 GiB, and the profiles whose streams are large enough to need warming are all
bigger than that:

| profile | stream sidecars | cold pass at 40.7 MiB/s | with `require_free_ram` at 6.78 GiB free |
| --- | --- | --- | --- |
| gpt-oss-20b | 10.68 GiB | 269 s | self-skips |
| qwen4-35b-a3b-cpu | 10.46 GiB | 263 s | self-skips |
| qwen38-27b-cpu | 8.20 GiB | 206 s | self-skips |
| qwen3-14b | 7.63 GiB | 192 s | self-skips |
| deepseek-r1-14b / qwen2.5-14b / qwen2.5-coder-14b | 7.36 GiB | 185 s | self-skips |
| mistral-7b | 3.90 GiB | 98 s | runs |
| gemma4-e4b | 2.24 GiB | 56 s | runs |

Every one of the 15 profiles probed **cold** at the time of writing (16.0-125.0 MiB/s sample reads,
all below the 450 MiB/s warm threshold), so the skip above is the RAM gate, not the cache probe.
All 15 together are 80.76 GiB of stream bytes — 33.9 min of reading.

The pass only ever runs for the profiles that already fit comfortably, which is the opposite of the
set the bandwidth problem is about. That is the honest reason `enabled` stays `false`, and the
reason the first-request A/B has not been run: it needs a config change plus a restart of the live
service, and a cold cache cannot be forced on demand without a privileged page-cache flush. To
measure it on a profile the gate does allow:

```
# config/settings.yaml -> backends.llama_cpp_sharded.warmup.enabled: true, then restart the service
./.venv/Scripts/python.exe scripts/benchmark_performance.py --model mistral:7b --repeats 3 \
    --paired warm:cpu_threads=10 --paired cold:cpu_threads=10
```

The `runs.csv` columns `warmup_state`, `warmup_seconds` and `cache_state` distinguish the arms;
`paired.py` refuses to average across cache states.

## Window admission rule — 2026-12-08

A bounded window is only safe while it is at least as wide as the stream it has to page through.
The evidence is the gpt-oss narrowing recorded above: 6,144 MiB against a 10,934 MiB stream left
the peak working set unchanged at 19.07 GB and dropped decode from 14.40 to 1.89 tokens/s. That
failure is silent — the model loads, answers, and crawls — so the runtime now decides it before
spawning instead of after measuring it.

`src/literesident/models/shard_admission.py` reads the decision inputs from the artifact rather
than from a label:

- the **stream total** is summed from the manifest's `streamable` entries (no disk reads);
- the **expert count** is read out of the GGUF core the server is about to load, by walking only
  the metadata section (`read_gguf_experts`) — the same `<arch>.expert_count` the inventory
  script uses, so a profile cannot be mis-declared as dense by an edited config.

Measured from the installed cores on 2026-12-08, with the shipped `shard_window_mib: 11264`:

| profile | experts (from core) | stream MiB | window verdict |
| --- | --- | --- | --- |
| gpt-oss:20b | 32 (4 used) | 10,934 | admitted, 330 MiB margin |
| qwen4-35b-a3b-cpu | 256 (8 used) | 10,707 | admitted, 557 MiB margin |
| 13 other profiles | not declared | 1,291 – 8,399 | dense, never refused |

No profile is refused by the current configuration, which is what makes the rule safe to ship on
by default (`backends.llama_cpp_sharded.admission.refuse_moe_under_window: true`). A refusal
happens before `_stop_process_locked`, so lowering the window under a running model rejects the
new config instead of killing the server that is answering. The message is the numbers:

```
a 6,144 MiB mmap window cannot stream the 10,934 MiB of layer shards this 32-expert model
reads through (short by 4,790 MiB); the gpt-oss window experiment measured 1.89 tokens/s below
the stream against 14.40 tokens/s with the window at or above it. Raise shard_window_mib to at
least 10,934 MiB, or set backends.llama_cpp_sharded.admission.refuse_moe_under_window to false
to load it anyway.
```

The second half of the rule never blocks. Free RAM moves while the service runs and the RAM
guard owns admission, so page pressure is only reported — as `admission_state`,
`admission_label` and the full `admission` numbers in `/v1/shards/status`, the chat UI's model
row and the connection label. Measured while the service held gpt-oss, free RAM was 4,317 MiB:

```
stream 10,934 MiB + reserve 2,048 MiB above 4,317 MiB free
```

That is the same collapse seen from the RAM side, and 11 of the 15 profiles read degraded at that
instant for exactly this reason. It is a label with numbers, not a claim that the load is wrong.

Cost and safety notes: the header walk measured 0.05–0.82 s per core (5.91 s for all 15) and runs
in a worker thread, so it never blocks the loop; it is cached per core path + size + mtime, so a
polled `/v1/shards/status` pays it once and a replaced artifact invalidates it. A core whose
metadata cannot be walked reports `profile_kind: unknown`, skips the MoE refusal — an unreadable
header must not cost a working model — and says so in the label. `runs.csv` gained
`admission_state`, `admission_shortfall_bytes`, `admission_over_commit_bytes` and `expert_count`
so a benchmark run can show afterwards which window it measured.

Verified by `tests/test_shard_admission.py` (33 tests): the reader against real GGUF bytes built
in a temp directory (declared, absent, zero, wrong magic, wrong version, truncated, implausible
count, missing file); the rule at the boundaries (window == stream admits, stream + reserve ==
free RAM is not degraded); MoE refusal, dense warning, and the knobs switched off; the backend
refusing before it spawns and before it stops anything; the cache and its mtime invalidation; and
that a healthy running server is not re-admitted by an ordinary request.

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

## Router trace hook and the expert-cache model — 2026-12-08

Task 5 asks whether leasing the byte range of a *selected expert*, instead of a whole layer shard,
would pay for itself. Two pieces answer it: an opt-in recorder inside the patched fork, and an
offline replay of what a byte-budgeted cache would have done with the routing it records.

### The recorder is off unless you name a file

`.scratch/llama.cpp/src/llama-expert-trace.{h,cpp}` adds `llama_expert_trace`, created in
`llama_context` only when `LLAMA_LITERESIDENT_EXPERT_TRACE` names a path - `create()` returns
`nullptr` otherwise, so the only cost on the serving path is a pointer test. It records after
`graph_compute` returns and never writes back into the graph, so it cannot move a number the model
produced. `LLAMA_LITERESIDENT_EXPERT_TRACE_TASK` tags the file so several tasks can be replayed
together.

Two properties of this fork had to be measured rather than assumed:

- `MUL_MAT_ID` is wired as `(weights, activations, ids)` here - `ggml_mul_mat_id_ext` in
  `ggml/src/ggml.c` and `ggml_compute_forward_mul_mat_id` in `ggml/src/ggml-cpu/ggml-cpu.c` both
  read it in that order, while upstream uses `(ids, weights, activations)`. Reading `src[1]` for
  the weights yields the activations, whose name never matches `blk.%d.`, and the trace silently
  holds zero records.
- `selected_experts` is an un-evaluated graph node at build time (`llama-graph.cpp:2481`), the
  backend copy callback only fires behind `ggml_backend_sched_is_host_weight`
  (`ggml-backend.cpp:2425`, never true CPU-only), and the MCT1 path needs a constructed MoE cache.
  The only place the ids are readable CPU-only is after the compute, which is why the hook lives in
  `llama-context.cpp`.

A diagnostic must never abort a generation, so an id outside `[0, ne[2])` is logged once with the
full `ne`/`nb` of the ids tensor and the record is skipped rather than written wrong.

Records are `u16` ids: `kind 1` geometry (layer, name, ggml type, expert count, per-expert stride,
tensor bytes) once per tensor, then `kind 2` routing (layer, step, token count, picks per token,
the ids). 24 tokens of gpt-oss routing is about 46 KB.

### Expert tensors are stacked and contiguous, and their stride is not uniform

Measured from the installed layer shards on 2026-12-08 with
`scripts/expert_cache_sim.py --dump-geometry --manifest ...`:

| profile | layers | experts | top-k | bytes per expert | k across layers | share of the stream |
| --- | --- | --- | --- | --- | --- | --- |
| gpt-oss:20b | 24 | 32 | 4 | 13,253,760 (4,406,400 per tensor) | 1,213 MiB | 11.10 % |
| qwen4-35b-a3b-cpu | 41 | 256 | 8 | varies per layer | 291 MiB | 2.72 % |

- gpt-oss stacks `blk.N.{gate,up,down}_exps.weight` as `(2880, 2880, 32)` in MXFP4 (ggml type 39),
  span 141,004,800 B, plus `(2880, 32)` f32 biases. The stride is uniform and `nb[2]` is exactly one
  expert. 4,406,400 % 4096 = 3200, so **an expert does not start on a page boundary**.
- qwen4's per-expert stride changes with depth: 843,776 B for layers 0-31, 1,073,152 B for 32-39,
  1,769,472 B for layer 40. Every one of those is a whole multiple of 4096. Nothing in the
  architecture names a single expert size, so any lease table has to be per layer, not per model.
- `general.alignment` is absent from both installed cores, so the GGUF default of 32 bytes is what
  the tensor offsets honour. Stacks sit back to back with no per-expert padding.

### The model, and what it says

`scripts/expert_cache_sim.py` replays routing against an LRU of byte-budgeted expert blocks
(`lru`, and `lru_affinity`, which prefers to evict a block belonging to another task). It rounds
each lease up with `--page-bytes 4096` and adds the bytes no expert cache can avoid - attention,
router, norms - read from the same GGUF tables.

**A live MoE capture is not available on this host, and that is now measured, not assumed.** Two
attempts to trace gpt-oss were ended by the driver's own RAM floor: the server reached a 16.59 GiB
working set *during load* (`/health` still 503) with free RAM at 1.98 GiB and then 1.65 GiB, against
the service's own telemetry of `backend_rss_gb: 12.05` for that profile. `load_tensors` maps every
stream shard whole and only converts them to windowed placeholders after the tensors exist, so the
window bounds the decode, never the load. With qwen4 already served from this machine, the 13.16
GiB gpt-oss artifact has no room to load.

What *did* run is the dense profile `qwen3.5:4b`, which is small enough to load twice. Tracing
against it is a real live-server proof of the two properties the recorder promises:

- the file it wrote is 26 bytes - exactly the header (magic, version, task length, `dense-noop`,
  flags) with no geometry and no routing records, which is right for a model with no `MUL_MAT_ID`
  node, and the reader reports it as "no geometry records, the trace captured no MoE layer";
- 24 tokens at seed 42, temperature 0, came back **byte-identical** from the tracing build and the
  stock build, with `predicted_ms` 1559.7 against 1555.7 and `prompt_ms` 451.0 against 455.9 - one
  graph step of pointer tests is inside the noise of a 68-second load.

So the hook is proven live on a dense model and proven parseable on the byte layout; it is *not*
proven to emit routing records from a live MoE run, because that load has nowhere to go on this
host. The synthetic sweep below is what stands in for it.

So the sweep below is generated routing (`--synthesize`, seed 0, 64 tokens, `--page-bytes 4096`) over
measured bytes; `--shared-cache` was run separately. The hit rates are properties of the routing
model, not of these routers. To rebuild either table:

```
./.venv/Scripts/python.exe scripts/expert_cache_sim.py \
    --manifest data/runtime_shards/gpt-oss-20b/manifest.json --page-bytes 4096 \
    --synthesize document-qa:uniform --synthesize lesson-plan:zipf \
    --synthesize tamil-qa:task_affine --synthesize code-help:temporal
```

| profile | capacity | uniform | zipf | task_affine | temporal | MiB/token range |
| --- | --- | --- | --- | --- | --- | --- |
| gpt-oss:20b | 1 GiB | 0.0 % | 0.0 % | 0.0 % | 0.0 % | 1276.7 |
| gpt-oss:20b | 2 GiB | 12.5 % | 32.5 % | 31.2 % | 62.7 % | 1245 - 1270 |
| gpt-oss:20b | 4 GiB | 38.8 % | 61.8 % | 71.4 % | 78.0 % | 1237 - 1257 |
| gpt-oss:20b | 8 GiB | 76.4 % | 85.7 % | 86.7 % | 88.5 % | 1232 - 1238 |
| qwen4-35b-a3b-cpu | 1 GiB | 9.0 % | 40.5 % | 19.7 % | 67.0 % | 1397 - 1401 |
| qwen4-35b-a3b-cpu | 8 GiB | 56.6 % | 70.0 % | 68.9 % | 78.4 % | 1396 - 1398 |

The table above replays each trace against its own cache, which is why `lru` and `lru_affinity` tie.
Run with `--shared-cache`, four task-tagged traces contend for one resident set, and the eviction
rule still barely matters: at 8 GiB the affinity policy lands within 0.5 percentage points of plain
LRU on every routing model (zipf 92.04 % against 92.46 %, task_affine 93.77 % against 93.72 %,
temporal 95.49 % against 95.56 %), because a byte budget large enough to hold four tasks' expert
sets makes the eviction *order* irrelevant. What the cache is doing under contention is visible
across the two arms at 1 GiB versus 8 GiB: at 8 GiB the shared cache hits 92-96 % where the 1 GiB
cache hits 0 %, i.e. the whole effect is capacity, not policy.

The decisive column is not the hit rate. It is what the cache *cannot* remove:

- gpt-oss streams 10,934 MiB of layer shards per token; 1,226 MiB/token is non-expert, and the top-4
  experts are only 50.56 MiB/token. A perfect expert cache changes the leased per-token byte path
  from 1,276.7 MiB to 1,226.2 MiB - 4.0 %.
- Across four routing assumptions at 8 GiB, gpt-oss's leased byte path lands between 1,231.95 and
  1,238.11 MiB/token: a **0.5 % spread**. qwen4's spans 1,396.4-1,398.0 MiB: **0.1 %**.
- The byte path is not what limits this host either. 14.40 tokens/s over 10,934 MiB/token would
  demand 157 GiB/s; the measured device does 4,586.7 MiB/s. Today's stream is served from resident
  RAM, and leasing cannot make a cached byte faster to read.

### Go / no-go

**No-go on throughput. Conditional go only as a memory-footprint feature, and not yet.**

The reasoning, with the assumptions attached:

1. Leasing cannot raise tokens/s while the window already covers the stream, which is the admitted
   configuration for both MoE profiles (330 MiB and 557 MiB of margin). It would raise it only in
   the regime where the window is *below* the stream, and the admission rule now refuses that.
   *Assumption:* one MoE model stays resident at a time.
2. What leasing does buy is a smaller required resident set: 1,226 MiB of unavoidable bytes plus a
   cache, against the 11,264 MiB window both profiles need today. That is a real product gain -
   headroom for a second profile, or for KV cache - but it is a RAM feature, not a speed feature,
   and the stated problem is speed.
3. The value is insensitive to the missing capture. Four routing models spanning "no locality" to
   "strong task locality" move the answer by 0.1-0.5 %, because the non-leaseable floor dominates. A
   real trace would sharpen a number that cannot change the decision. The same run says the
   task-affinity half of the design is not where the money is either: it changes the hit rate by at
   most half a point once the cache is big enough to matter.
4. Implementation cost is not trivial and one profile blocks it: gpt-oss experts are 4,406,400 B and
   not page aligned, so a lease cannot be expressed as a page-aligned mapping of one expert. Windows
   maps pages, so leasing expert *k* also pulls in the tail of *k-1* and the head of *k+1*. At 4 KiB
   granularity that is 2.1 % of extra bytes on an already 4 %-of-the-path saving; at 2 MiB huge pages
   the whole layer arrives in one lease, which is the behaviour today. qwen4's strides are page
   aligned and would lease cleanly.
5. The recorder is worth keeping regardless: it is the only instrument that can show whether a real
   router's expert set is small enough to cache, and it costs nothing while the env var is unset.

To get the missing measurement, free the load: stop the service (or use a host with more than 20 GiB
free) and then

```
./.venv/Scripts/python.exe .scratch/capture_expert_trace.py --which trace --port 60011 \
    --task document-qa --trace-name gpt-oss-document-qa.lret --result .scratch/capture-trace.json
./.venv/Scripts/python.exe .scratch/capture_expert_trace.py --which stock --port 60012 \
    --result .scratch/capture-stock.json          # same prompt, seed 42, temp 0: output must match
./.venv/Scripts/python.exe scripts/expert_cache_sim.py \
    --manifest data/runtime_shards/gpt-oss-20b/manifest.json \
    --trace data/expert_traces/gpt-oss-document-qa.lret --page-bytes 4096
```

The driver refuses to start under `--min-free-gib` (16.0 by default) and terminates its own server
the moment free RAM falls under `--floor-gib` (3.0), which is how both aborted runs ended.
