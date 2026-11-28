# ModelShardManager design and implementation plan

## Status and safety boundary

This is a simulation-first subsystem. It does not download models, change Windows or Ollama settings, or claim that Ollama can execute individual transformer layers or MoE experts. Existing whole-model inference remains the default.

The installed inventory contains 14 Ollama entries grouped into 13 unique source manifests. Their GGUF metadata reports dense transformer blocks and no expert tensors. The manifest therefore creates 566 validated, byte-addressed dense-layer shards covering 81,284,444,224 bytes and leaves real MoE expert lists empty. Hypothetical experts used by the simulator are explicitly marked `synthetic`.

Inventory regeneration on 2026-11-27 preserved every installed name and every previously measured shard byte. The range count changed from 701 to 566 because vision/audio blocks are now grouped by modality rather than incorrectly split by their internal block numbers.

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
- Claiming real expert routing from Ollama, which exposes only aggregate generation statistics.
- Replacing the existing backend protocol before a real layer/expert executor exists.
- Treating file size as mmap RSS or simulated capability as measured model quality.

## Architecture

```text
manifest.yaml -> ShardCatalog -> ModelShardManager
                                  |-> RAM ledger / admission
                                  |-> SSD or mmap storage
                                  |-> LRU + task-affinity cache
                                  |-> async prefetch planner
                                  |-> telemetry snapshot

request/router -> ShardRequestPlan -> executor boundary
                                      |-> WholeModelExecutor (real Ollama)
                                      `-> SimulationExecutor (hypothetical trace)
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

## Simulation mode

The default simulation target is the installed `qwen3.5:4b` GGUF, selected because it is the smallest practical installed model. A live-small run may use it for a real whole-model baseline. Expert, adapter, and index selections in simulation are deterministic synthetic overlays; they are not observed MoE routes.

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

From the repository root in PowerShell, with Ollama running and `OLLAMA_MODELS` set:

```powershell
# Read-only inventory of installed models; downloads nothing.
.\.venv\Scripts\python.exe scripts\inventory_shards.py --context 4096

# Default qwen3.5:4b metadata with a real temporary synthetic file corpus.
.\.venv\Scripts\python.exe scripts\benchmark_shards.py `
  --repeats 20 --context 64 --seed 7 --max-p95-ms 30000 `
  --output .scratch/benchmark-default.json

# Same five strategies for all 13 unique installed source manifests.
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

`--live-small` is a separate opt-in Ollama trace. It was **not run** for these results. Enabling sharding attaches the manager and status telemetry but does not attach it to chat generation; `runtime_attached` remains false.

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

Local traces are written to `.scratch/benchmark-default.json` and `.scratch/benchmark-all-models.json`; `.scratch/` is ignored by Git and is not part of the repository. Verification passed **213 tests**, with one opt-in live-backend test skipped; the sharding and inventory subset passed **93 tests**, and Ruff passed across `src`, `scripts`, and `tests`.

## Implementation plan

All four increments below were completed and verified on 2026-11-27. Real layer/expert execution remains outside this subsystem until an executor exposes routing.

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

- **Ollama cannot execute shards:** keep real execution behind `WholeModelExecutor`; label simulation explicitly.
- **Hybrid KV estimates:** use conservative upper bounds and require measured provenance before tightening.
- **mmap RSS differs from file size:** account observed resident bytes where available and keep synthetic mmap tests deterministic.
- **SSD/page-cache warmth:** separate cold and warm runs and report bytes read.
- **Affinity starvation:** enforce per-task quotas and report affinity evictions.
- **Alias double counting:** group by digest while preserving every model name in reports.
- **Capability-score transfer:** use a fixed local suite and never equate projected simulated capability with measured quality.
