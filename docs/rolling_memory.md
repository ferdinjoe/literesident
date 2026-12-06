# Rolling external memory — Milestone 1

## Status and safety boundary

<<<<<<< HEAD
`src/qwencpu/memory/rolling_memory.py` implements persistent external memory for long conversations and segmented long-output generation. It is a library module at this milestone; the FastAPI routes and browser metrics described in the larger design are **not wired into the service yet**.
=======
`src/literesident/memory/rolling_memory.py` implements persistent external memory for long conversations and segmented long-output generation. It is a library module at this milestone; the FastAPI routes and browser metrics described in the larger design are **not wired into the service yet**.
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)

The central invariant is:

```text
JSONL transcript = permanent external memory
next segment   = a newly constructed, shorter active prompt
```

Appending text to JSONL does not free, resize, or reuse the LLM's internal KV cache. Each call to `resident.generate()` is a new backend request. The controller reduces the tokens in that request; whether the backend allocates a fresh KV buffer or retains a configured-capacity buffer is a backend implementation detail.

No cloud service is required. The default compactor calls the configured local resident model. Tests and offline benchmarks can inject the deterministic `ExtractiveCompactor`. Retrieval is a deterministic lexical bridge in Milestone 1, not a production embedding index.

## Configuration

The defaults are in `config/settings.yaml`:

| Setting | Default | Meaning |
| --- | ---: | --- |
| `context_tokens` | 4096 | Hard context limit for the rolling controller |
| `output_reserve_tokens` | 1200 | Tokens kept available for each new answer segment |
| `recent_window_tokens` | 1200 | Soft limit for recent transcript text |
| `digest_token_limit` | 400 | Hard limit for the merged memory digest |
| `retrieval_token_limit` | 800 | Hard limit for retrieved evidence |
| `compaction_trigger_ratio` | 0.80 | Compact when the prompt reaches 80% of its budget |
| `max_transcript_file_mb` | 500 | Rotate before a JSONL segment exceeds this size |
| `embedding_batch_size` | 32 | Reserved for the later embedding milestone |
| `summarizer` | `local_resident` | `local_resident` or deterministic `extractive` |
| `summarizer_model` | `null` | Optional local model override |

The output reserve is 29.3% of the default context. Validation rejects a reserve below 25% of the rolling context, a reserve at or above the full context, and a rolling context larger than `resident_model.context_tokens`.

<<<<<<< HEAD
Environment overrides use the existing Qwen CPU convention, for example:

```powershell
$env:QWENCPU__ROLLING_MEMORY__DIGEST_TOKEN_LIMIT="300"
=======
Environment overrides use the existing LiteResident convention, for example:

```powershell
$env:LITERESIDENT__ROLLING_MEMORY__DIGEST_TOKEN_LIMIT="300"
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
```

## Why JSONL

The transcript is append-only JSONL rather than SQLite:

- Every raw user instruction, assistant segment, tool result, rejected attempt, and summary remains directly inspectable.
- A segment is portable and can be copied or archived without a database dump.
- Entries are immutable once appended. Corrections are new records, not updates.
- Per-session SHA-256-derived filenames avoid using untrusted session IDs as paths.
- Records are appended under a thread lock and an OS file lock, then flushed and `fsync`ed.
- Files rotate before crossing the configured limit; old segments are never deleted by the module.

The tradeoff is that JSONL has no secondary index. Milestone 1 therefore streams records and uses a bounded lexical candidate heap. A future embedding milestone can add a separate rebuildable index without changing the raw transcript contract.

A transcript record contains:

```text
id, session_id, role, type, text, token_count, created_at,
parent_ids, embedding_id, metadata
```

`metadata.accepted=false` preserves a rejected generation without placing it in active context. `metadata.essential=true` or `metadata.constraint=true` protects a record during normal window selection. Metadata is recursively frozen after validation and thawed only for serialization. Digest records carry `kind=digest` and `covered_entry_ids` so a restarted controller can restore the compacted state.

Malformed JSON, a session mismatch, duplicate IDs, blank records, an invalid final JSON record, and an incomplete final record fail closed. Append refuses to extend a segment whose final record is torn or whose new record cannot fit within the configured segment size rather than hiding corruption or creating an unreadable oversized record.

## Token budgeting

`TokenBudgetManager` derives:

```text
prompt budget       = context limit - output reserve
compaction trigger  = floor(prompt budget * compaction_trigger_ratio)
```

With defaults, the prompt budget is 2,896 tokens and the compaction trigger is 2,316 tokens.

`TokenizerTokenCounter` uses a local Hugging Face-style tokenizer when supplied, including the rendered chat template and generation-prompt overhead. Otherwise `ConservativeTokenCounter` estimates ASCII, non-ASCII, text, message, and chat overhead. Estimates are deliberately conservative and are not presented as backend tokenizer measurements.

`ContextBuilder` counts the complete rendered message list. Its seven sections are always returned, including empty sections:

1. System prompt
2. Task instructions
3. Memory digest
4. Retrieved evidence
5. Recent transcript
6. Current user request
7. Output-format instructions

The builder first fits fixed sections, then cited evidence, then recent transcript. If exact template accounting still exceeds the prompt budget, it shrinks the recent transcript, drops evidence that was not included, and fails explicitly if the fixed sections cannot fit. Digest overruns and oversized current instructions are errors, not silent truncations.

Retrieved evidence is inserted as a **user-role data message** with an explicit untrusted-data header. Cross-session evidence is rejected. Evidence omitted from the final prompt is not passed to citation validation.

## Rolling window and compaction

`RollingWindow` keeps a bounded recent suffix and a lazy queue of older entry IDs. It protects essential constraints and the latest user instruction during ordinary selection. The latest assistant is retained as a tail excerpt when the full answer cannot fit.

If mandatory protected context still cannot fit, the controller compacts older protected entries into the digest and retries. It never silently drops an active constraint. If the current instruction alone cannot fit, generation fails with `ProtectedContextOverflowError` or `ContextBudgetError`.

`MemoryCompactor` merges queued entries with the previous digest. `LocalResidentCompactor` uses bounded local calls and carries each batch's resulting digest into the next batch. `ExtractiveCompactor` is deterministic and preserves constraint-bearing sentences where they fit. Both enforce `digest_token_limit`; an impossible essential digest fails instead of being truncated.

Compacted entries are removed from the in-memory active window but remain in JSONL. A controller restart reconstructs the digest, compacted IDs, recent suffix, and pending queue by streaming the transcript.

## Long-generation sequence

For every accepted segment, `LongGenerationController` performs this sequence:

```text
build fresh bounded context
  -> generate one segment
  -> quality check
  -> append accepted or rejected raw record
  -> update retrieval index
  -> update rolling window and digest
  -> decide continue, pause, or stop
```

A rejected segment is retained with its quality issues and only that segment is retried. The repair instruction is added to the next attempt's current request. If no segment is accepted after the retry budget, the controller raises `QualityRejectedError`; rejected text remains in the transcript.

Continuation selects the newest accepted user instruction marked with `rolling_generation=true`, even when that task's first generation failed or was cancelled. Custom task and output-format instructions are stored on that instruction and restored unless explicitly overridden. Continuation reconstructs the existing answer from all accepted `generated_chunk` records in that instruction's lineage, including chunks already compacted out of the active window. The **model prompt** still receives only the digest, selected evidence, and recent tail—not the full prior document. Segment indexes continue after existing accepted segments.

By default the returned result includes the full prior document plus `new_text`. Pass `include_existing_text=False` to avoid assembling or returning prior text; `text_scope` then reports `new_only`. Target-token accounting uses persisted backend `completion_tokens` metadata for accepted segments. A continuation already at its target returns a completed no-op without another model call.

Quality checks are heuristics for empty output, repeated lines or n-grams, changed numeric claims, task-term focus loss, and citation validity. They are not semantic proof of contradiction or factual correctness.

## Concurrency and crash behavior

Public controller operations take a per-session lease:

- An event-loop-local striped lock serializes controllers in one process.
- The same `<session>.lock` OS lock used by direct transcript operations serializes processes.
- State is refreshed from disk while the lease is held, preventing two controllers from mutating stale windows.
- The controller's session-state cache is bounded to 32 sessions by default and can be configured with `max_cached_sessions`.

Transcript appends and reads use that same per-session lock. Nested synchronous store calls made while a controller lease is active reuse the lease instead of deadlocking on a second lock acquisition. A process crash can leave a torn final JSONL record after a partial write; the next append or read reports `TranscriptCorruptError` rather than treating the partial record as valid. Recovery is intentionally explicit: archive or repair the damaged local segment before resuming. The module does not delete or rewrite raw history automatically.

## KV-cache semantics and telemetry

`MemoryStatus` and `LongGenerationResult` expose:

- active context tokens and output reserve;
- transcript entries/bytes/segments;
- active-window entries/tokens and queued entries;
- digest tokens and retrieved chunks;
- compaction events and quality retries;
- observed tokens/second when backend statistics are available;
- peak projected active context tokens;
- active-token and configured-capacity KV estimates.

KV byte estimates are `None` unless `kv_bytes_per_token` is explicitly supplied from a measured profile:

```text
active KV estimate    = ceil(peak active tokens * measured bytes/token)
capacity KV estimate  = ceil(configured context tokens * measured bytes/token)
```

These are arithmetic projections, not measurements of llama.cpp's allocated KV buffer. A shorter active prompt reduces the tokens the backend must process for the new request. It does not prove that an already allocated backend KV reservation shrank, nor does JSONL provide prefix-cache reuse.

## Use from Python

Inject the same guarded local `ResidentModel` used by the application. The controller does not create a backend, download a model, or change Ollama settings.

```python
import asyncio

<<<<<<< HEAD
from qwencpu.config import load_settings
from qwencpu.memory import ExtractiveCompactor, LongGenerationController
=======
from literesident.config import load_settings
from literesident.memory import ExtractiveCompactor, LongGenerationController
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)


def make_controller(resident, settings):
    return LongGenerationController(
        settings,
        resident,
        settings.project_paths.memory_dir,
        compactor=ExtractiveCompactor(),  # deterministic offline option
    )


async def generate(controller):
    return await controller.generate_long(
        "launch-report",
        "Write a detailed local-first launch report with explicit constraints.",
        max_segments=8,
        max_tokens_per_segment=1200,
        target_tokens=6000,
    )


settings = load_settings()
# resident = existing guarded ResidentModel instance
# controller = make_controller(resident, settings)
# result = asyncio.run(generate(controller))
```

Omit `compactor` to use `LocalResidentCompactor` with the injected resident. Use `generate_turn()` for rolling multi-turn chat and `status()` for the telemetry snapshot.

## Examples

- [Sanitized JSONL transcript](examples/rolling_memory/transcript.jsonl) shows user, tool, accepted chunk, digest, later chunk, and rejected chunk records.
- [Before/after context](examples/rolling_memory/context_before_after.json) was generated with `ConservativeTokenCounter`. The naive full-history prompt is 327 tokens; the rebuilt seven-section prompt is 292 tokens. This small example demonstrates structure, not an overflow benchmark. Both retain the 1,200-token output reserve, and the raw transcript remains unchanged.

## Tests and benchmark

Focused offline tests:

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests\test_rolling_memory.py
<<<<<<< HEAD
.\.venv\Scripts\python.exe -m ruff check src\qwencpu\memory scripts\benchmark_rolling_memory.py tests\test_rolling_memory.py
=======
.\.venv\Scripts\python.exe -m ruff check src\literesident\memory scripts\benchmark_rolling_memory.py tests\test_rolling_memory.py
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
```

Full offline verification:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check src scripts tests
```

Focused offline verification on 2026-11-29: **59 passed**. The focused Ruff command above also passed.

Deterministic rolling-memory benchmark:

```powershell
.\.venv\Scripts\python.exe scripts\benchmark_rolling_memory.py
```

Measured deterministic run on 2026-11-29 with the default scripted resident:

| Metric | Result |
| --- | ---: |
| Continuous generated output | 4,561 tokens |
| Accepted segments | 12 |
| Peak active prompt | 2,060 tokens |
| Peak projected active context, including output reserve | 2,460 / 4,096 tokens |
| Compaction events | 10 |
| Process peak RSS | 44.9 MB |
| Harness throughput | 11,857.5 tokens/s |
| Lexical retrieval precision@5 / recall@5 | 1.0 / 1.0 |
| Scripted canonical-fact consistency | 1.0 |
| Quality consistency | 1.0 |

These are controller and scripted-resident measurements, not model speed, model quality, or a RAM ceiling for a live backend. RSS and throughput vary between runs. The default run leaves KV estimates unconfigured. Supplying `--kv-bytes-per-token` produces separate active-work and configured-capacity arithmetic estimates; it does not measure the native runtime's allocated KV buffer.

The benchmark reports continuous generated tokens, segment count, peak active prompt and projected context, compactions per segment/1,000 tokens, process and backend peak RAM where available, retrieval precision/recall, canonical-fact consistency, and quality retries. Live-model mode, when explicitly selected, uses the configured local backend and never calls a cloud API.

## Milestone 1 limits

- Retrieval is lexical; local embeddings and semantic recall are later work.
- API endpoints and UI telemetry are later work.
- Compaction is lossy. The digest limit is enforced, but factual consistency still depends on model output and the heuristic quality checks.
- Active transcript text is bounded, but duplicate-ID tracking and compacted/pending ID bookkeeping currently grow with total transcript cardinality. Very large multi-million-entry histories should use a future external index or a disk-backed ID store; the 32-session cache bounds only the number of cached windows, not their per-session ID sets.
- Full continuation text is assembled by default for caller convenience. Use `include_existing_text=False` to avoid that assembly; streaming a multi-gigabyte final document would still require a separate streaming-result API.
- JSONL is durable external memory, not a KV cache and not a prefix cache.
- The module does not train, fine-tune, download, or load the Qwen3.8 2.4T model.
