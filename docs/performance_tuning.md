<!-- This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
     email: ferdinjoe@gmail.com for any enquiry. -->

# Performance profiling and bounded context (phase one)

LiteResident runs the Qwen3.8-27B Q2_K artifact through native dense-layer
sharding: one core GGUF plus 65 streamable dense-layer shards. Phase one measured
why sustained decode was slow and corrected the dominant cause without changing
model files, adding shards, downloading anything, or touching system settings.

Measured answer: the global mmap window was too small. With the old 512 MiB
window, every token re-mapped and re-faulted the 8.8 GiB weight stream through
the window, so a 16-token request decoded at 0.20-0.28 tokens/s with a 24-47 s
TTFT and an 87-92% hit rate. With a 9 GiB window all 65 shards stay mapped (100%
hit rate, zero evictions), and a fixed-prompt baseline of 15 measured runs decodes
at **0.886 ± 0.063 tokens/s** with a 3.4 s TTFT and a 10.18 GiB peak working set,
inside this host's 20 GiB model budget. The window was the dominant cause, not
DRAM bandwidth, context size, or SSD I/O.

Decode now follows CPU clock state. The Windows processor-performance counter
holds at roughly 70-78% of the nominal clock during sustained 16-thread inference
(dips near 60%), versus
103-170% while idle, and a 16-token burst measures 0.85-1.84 tokens/s depending
on when it runs. Short probes from different sessions are therefore not
comparable; the 15-run baseline and its clock evidence are.

Phase-one scope:

- a reproducible five-run benchmark with a fixed prompt set and seed;
- an async resource sampler for per-core CPU, CPU frequency, system RAM, backend
  process RSS, and backend process I/O;
- a read-only hardware and acceleration report;
- an evidence-based bottleneck classifier;
- a bounded context optimizer that rebuilds each request from a digest, at most
  five compressed evidence chunks, and a bounded recent tail.

Deferred until the baseline exists: thread tuning, speculative decoding, the full
segmented generator with quality regeneration, and the real-time shard dashboard.

## Run the baseline

```powershell
# Hardware capability report only; no model request is sent.
.\.venv\Scripts\python.exe scripts\benchmark_performance.py --hardware-only

# Five measured runs per fixed prompt, one warmup, deterministic sampling.
.\.venv\Scripts\python.exe scripts\benchmark_performance.py

# Smaller quick check while investigating changes.
.\.venv\Scripts\python.exe scripts\benchmark_performance.py `
  --repeats 3 --max-tokens 96 --output data\logs\performance\quick

# One custom prompt.
.\.venv\Scripts\python.exe scripts\benchmark_performance.py `
  --prompt "Explain why CPU decode is slower than prompt processing." `
  --repeats 5
```

Defaults come from `performance.benchmark` in `config/settings.yaml`: five
repeats, one warmup, 128 tokens, 250 ms sampling, and seed 42. Generation uses
temperature 0 so the baseline is deterministic where the backend honours the
seed.

Each run writes:

| File | Contents |
| --- | --- |
| `runs.csv` | One row per measured run with throughput, timing, CPU, RAM, I/O, cache label, and shard counters |
| `report.md` | Per-prompt means, cache-state split, overall summary, bottleneck evidence, hardware report, measurement notes |
| `report.json` | Machine-readable report |
| `outputs.json` | Answer hashes and lengths for later quality comparison |

Run the benchmark while the runtime is otherwise idle. Concurrent chat requests
share the single native process and invalidate throughput comparisons.

## Cache state and paired A/B

Two measured numbers make every throughput claim on this host ambiguous: the
artifact volume streams at **40.7 MiB/s** (41.1 MiB/s cache-bypassing) while the
same bytes come back at **4,880.5 MiB/s** once the OS page cache holds them, and
the NVMe volume reads **4,586.7 MiB/s** (docs/model_sharding.md). That 120× span
is wider than any llama.cpp spawn flag measured here — threads, batch, affinity,
poll, priority and flash-attn all sat inside the baseline band — so a warm run and
a cold run are not comparable evidence even when every other argument matches. A
single unmodified sweep recorded **74.49** and **153.05** prompt tokens/s at its
two ends. The harness therefore labels the cache state instead of pretending to
control it.

`probe_cache` reads a few MiB from spread positions in the stream sidecars named by
the runtime manifest and times it. `>= cold_threshold_mib_per_s` (default 450 MiB/s,
which only has to sit between 40.7 and ~4,880) is `warm`, below is `cold`, and a
probe that reads nothing is `unknown` rather than a guess. The probe is benchmark
tooling only: the chat route never probes the cache, and `--no-cache-probe` turns it
off entirely. Its cost is stated in the report — about 8 MiB per run becomes page
cache.

`run_benchmark` attaches the label to every run, splits `cache_split` by label, and
never averages cold into warm. A mixed set is called out in the report.

```powershell
# Labelled baseline: each run carries cold/warm plus the probe rate that decided it.
.\.venv\Scripts\python.exe scripts\benchmark_performance.py --repeats 3

# Paired A/B: interleaved, alternating order, matched pairs only, config restored after.
.\.venv\Scripts\python.exe scripts\benchmark_performance.py `
  --paired t10:cpu_threads=10 --paired t16:cpu_threads=16 `
  --rounds 3 --output data\logs\performance\paired_threads

# Several profile fields at once, still one process-level override only.
.\.venv\Scripts\python.exe scripts\benchmark_performance.py `
  --paired base: --paired batch2048:batch_size=2048,ubatch_size=512
```

`plan_paired_runs` alternates the config order each round, so `needs_restart` reloads
and any drift in the machine fall on both configs. `paired_difference` keys each pair
on `(prompt, round, cache label)` and **drops** a pair whose two runs were labelled
differently instead of averaging them; `consistent` reports whether one config was
ahead in every surviving pair, which is the only ordering claim a handful of rounds
supports. Paired mode writes `paired.csv`, `paired_differences.csv`, `paired.md` and
`paired.json`.

Overrides reach the in-memory `ModelRegistry` only. `config/models.yaml` is never
written by a benchmark, so an interrupted A/B cannot leave a tuning change pinned in
the shipped profile.

## What is measured, and what is not

Measured or reported by the runtime:

- prompt tokens, generated tokens, decode tokens/s, prompt-processing tokens/s,
  TTFT, and total latency from backend timings;
- five-run mean, median, and standard deviation for decode throughput;
- per-core CPU utilisation, mean/peak aggregate CPU, and CPU frequency;
- processor performance as a percentage of the nominal clock from the Windows PDH
  counter (sampled once per second), which is the only clock signal that moves on
  this platform;
- backend process-tree RSS and system available RAM;
- backend process read/write bytes from OS I/O counters;
- native shard hit rate from `hits / (hits + misses)`, plus maps, unmaps,
  evictions, active stream shards, stream bytes, and the mmap window;
- absolute backend working set, private working set, peak working set, load
  latency and apparent load throughput, all from `/v1/shards/status`;
- the per-run page-cache label and the probe rate, probe bytes, and free RAM that
  produced it.

Explicitly unavailable and left `null`:

- **KV-cache bytes** — the runtime reports no measured bytes-per-token profile.
- **Speculative acceptance** — speculation is disabled; no acceptance counter
  exists.
- **Prefetch accuracy** — the native window exposes hit/miss counters, not a
  prediction-accuracy counter.
- **CPU temperature** — Windows does not expose it through psutil, so thermal
  throttling is inferred only from frequency loss.

Process read/write bytes describe the backend process tree, not whole-device SSD
throughput. Frequency loss is a coarse signal: a stable clock near its observed
maximum is reported as a zero drop.

Two measurement limits matter for this artifact:

- **Mapped-file page-in is invisible to process I/O counters.** During a cold
  shard load the llama-server process reported 0 read bytes while the whole device
  read about 38 MiB/s at roughly 900 IOPS. Pages faulted through the mmap window
  are charged to the system, not to the process. Use whole-device counters or
  ETW before blaming or clearing SSD I/O.
- **psutil's Windows CPU frequency is static.** It reports a fixed 2300 MHz for
  this CPU (minimum = mean = maximum), so there is no frequency-drop signal to
  derive. The sampler adds the Windows
  `\Processor Information(_Total)\% Processor Performance` counter as a clock
  level; it updates once per second and exceeds 100% during boost. It is not
  converted into a drop, because boost and idle phases would distort that number.
  Temperature remains unavailable.

Prompt-processing tokens/s comes from backend timings and, on a warm run, counts
only the uncached suffix of the prompt. Compare TTFT across configurations;
reserve prompt tok/s for uncached first requests.

## Measured baseline (2026-11-29)

Same Q2_K 27B weights throughout (the runtime shard set streams 8.20 GiB),
temperature 0, seed 42, 16 threads, CPU only.

| Configuration | Protocol | Decode tok/s | TTFT s | Total s | Peak RSS GiB | Hit rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Original build, 512 MiB window | 16 tokens, no warmup | 0.204 | 47.4 | 120.3 | 2.89 | 92.3% |
| Lease build, 512 MiB window | 16 tokens, no warmup | 0.275 | 23.7 | 79.3 | 2.91 | 87.5% |
| Lease build, 9 GiB window (18:42) | 16 tokens, no warmup | 1.843 | 19.6 | 26.8 | 10.21 | 100% |
| Lease build, 9 GiB window (19:54) | 16 tokens, no warmup | 0.975 | 41.2 | 56.7 | 10.27 | 100% |
| Current build, 9 GiB window (19:52) | 16 tokens, no warmup | 0.851 | 35.4 | 53.4 | 10.20 | 100% |
| Current build, 9 GiB window | 15 runs, 96-192 tokens, warmup 1 | **0.886 ± 0.063** | 3.4 | 103-218 | 10.18 | 100% |

Cold load for the 15-run baseline took 240.5 s from disk. The 16-token rows use
the single prompt `Name two primary colours of light.` (182-191 prompt tokens);
the last row uses the three fixed prompts with one warmup each. Per-prompt means
were 0.912 (91 tokens), 0.859 (92 tokens), and 0.887 (192 tokens); the code
prompt's longer answer is why its latency reaches 218 s.

What the comparison establishes:

- **The window was the bottleneck.** Rows 2 and 3 use the same binary, protocol,
  prompt, and seed 72 minutes apart: 512 MiB to 9 GiB raised decode 6.7x, cut
  latency 4.5x, and moved the shard hit rate from 87.5% to 100%. The same binary
  at 9 GiB reported zero evictions and zero unmaps.
- **Absolute throughput now follows clock state, not the build.** Rows 3 and 4 are
  the same lease binary and protocol in different sessions: 1.843 versus 0.975
  tokens/s. A Windows processor-performance sample during the next sustained run
  held at roughly 70-78% of the nominal clock (dips near 60%), versus 103-170%
  while idle. Rows 4 and 5,
  measured 90 seconds apart under the same load, differ by 14% (0.975 versus
  0.851), so the rebuilt canonical binary is not a regression.
- **Sustained decode matches the short probe at the same clock.** Row 6's
  0.886 ± 0.063 tokens/s sits in the same band as rows 4 and 5; throughput does
  not collapse as context grows to ~200 tokens. The 1.843 row is the boosted-clock
  outlier, not the sustained norm.
- **Prefill moves with the window too.** The 512 MiB original build took 47.4 s
  to first token versus 19.6 s at 9 GiB on the lease build. A decode-only DRAM
  bandwidth limit would not slow batch-parallel prefill by the same factor; the
  mapping path was the common cause.
- **Context was not the bottleneck.** The baseline averaged 197 prompt tokens,
  6.4% of the 3,072-token prompt budget. The bounded context optimizer matters for
  long sessions, not for these requests.
- **No case for more shards.** All 65 stream shards are mapped, the hit rate is
  100%, and evictions are zero. The remaining limits are sustained CPU clock
  state and per-token weight reads.

Withdrawn claims: the earlier stock-mmap control (2.656 tokens/s) and the "about
30% sharding residual" it implied are not used here. That control sent a different
prompt through a raw template (59 prompt tokens versus 182) and returned empty
text, so it was not a same-protocol measurement. The Ollama single-request
control (1.15 tokens/s after a 256.8 s load) and the 2026-11-27 history
(2.18-2.48 tokens/s over 512-token answers) ran at unrecorded clock states and
are not controlled comparisons either.

Window sizing is a RAM trade, not a free speedup: the window must hold
`stream_bytes` (9 GiB here), and the peak working set grows to weights + KV cache
+ compute buffers (10.2 GiB measured). Keep it inside `hardware.max_model_ram_gb`
and preserve `min_free_after_load_gb`. A host that cannot spare that memory
should keep the 512 MiB default and accept lower speed; a page file or RAM disk
is not a substitute for resident memory.

`gpt-oss:20b`, added 2026-12-07, is the second measured case for both halves of
that rule. Its 10.68 GiB stream needs the full 11,264 MiB window: cutting the
window to 6,144 MiB left the load-time peak working set unchanged at 19.07 GB
while decode fell from 14.40 to 1.89 tokens/s, so a narrower window buys no RAM
and costs an order of magnitude of speed. Reading the peak alone would also
overstate its cost — of that 19.07 GB working set, 9.93 GB is committed private
memory and the rest is the shard page cache Windows reclaims under pressure
(available RAM dipped to 0.43 GB during the cold load and recovered to 7.36 GB).
Compare `process_private_working_set_bytes` with
`process_peak_working_set_bytes` in `/v1/shards/status` before treating a peak as
a reservation.

## Bottleneck classification

`assess_bottleneck` evaluates the averaged run in this order and returns its
numeric evidence with every classification:

1. **Thermal throttling** — frequency drop at least 15% while CPU is at least 50%.
   Confidence is low without a temperature sensor. psutil reports a static clock on
   Windows, so this branch can only fire where the reported frequency moves; the
   report keeps the processor-performance level as separate evidence.
2. **SSD/shard I/O** — at least 64 MiB of observed process reads per generated
   token while decode is below 5 tokens/s.
3. **Shard-window thrash** — the configured mmap window is smaller than the
   streamed shard bytes and decode is below 5 tokens/s. Every token re-maps the
   weight set; rescale the window inside the RAM budget before blaming DRAM
   bandwidth.
4. **Speculative overhead** — speculation is enabled but acceptance is missing or
   below 50%.
5. **Context/KV pressure** — the prompt uses at least 80% of the prompt budget.
6. **Memory bandwidth** — prompt-processing throughput is at least 2× decode
   throughput while aggregate CPU is at least 45% or peak CPU reached 70%.
   Autoregressive decode reads model weights per token, so a high prompt/decode
   ratio with a loaded CPU supports a bandwidth explanation once I/O, throttling,
   and window thrash are excluded. Half-busy aggregate CPU is normal here: 16
   inference threads stall on memory while the 22 logical cores report about 50%.
7. **CPU compute** — CPU is at least 50% and the prompt/decode ratio is below 2.
8. **Insufficient evidence** — no threshold was met; the report asks for a
   complete run rather than naming a cause.

The classifier never recommends a RAM disk, an enlarged page file, or virtual-GPU
emulation as a performance solution. Storage-backed virtual memory prevents
allocation failures; it does not add RAM bandwidth or GPU-class compute.

## Bounded context optimizer

`ContextOptimizer` applies the `performance.context` policy:

| Allocation | Tokens |
| --- | ---: |
| Active context | 4,096 |
| Output reserve | 1,024 |
| Memory digest | 300 |
| Retrieved evidence | 600 |
| Recent transcript | 800 |
| Long-document segment | 1,200 |
| Retrieved chunks | at most 5 |

For each request it:

- loads the session's immutable JSONL transcript;
- summarizes entries older than the recent window into a 300-token digest stored
  as a transcript summary — the transcript itself is never deleted;
- retrieves at most five chunks, then compresses each query-aware by keeping
  relevant sentences in original order;
- rebuilds the prompt from digest + compressed evidence + bounded recent tail;
- asserts the final prompt fits the 3,072-token prompt budget and that each
  section respects its content allowance.

`segment_document` and `plan_document` split a long document on paragraph and
word boundaries into separate requests, each at most 1,200 content tokens. The
model never receives the full transcript or the full document in one prompt.

The chat API route is unchanged in phase one, so existing behavior is preserved.
These components are library and CLI tools until a later milestone wires them into
the route.

## Hardware and acceleration reality

`HardwareProfiler` uses read-only PowerShell CIM queries and a fixed
`llama-server --list-devices` probe. On this machine it reports an Intel Core
Ultra 9 185H (16 physical / 22 logical cores), 32 GiB DDR5-5600, an NVMe SSD plus
a USB SSD, and Intel Arc integrated graphics.

The configured native llama.cpp build reports:

```text
Available devices:
  (none)
```

A backend name appearing in a build's output is not proof of a usable device for
this model. A discrete GPU is absent, so software cannot create GPU-class
compute. The report also states that an integrated GPU or NPU requires a separate
controlled load before any speedup can be claimed.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_performance.py -q
```

The tests cover settings validation, seed propagation, prompt-timing parsing,
every bottleneck branch, shard-counter deltas, aggregation, CSV/Markdown/JSON
artifacts, the benchmark orchestrator, sampler accounting, the Windows clock
fallback, chunk compression, transcript summarization, section budgets, and
document segmentation. The cache probe is tested both ways: with an injected
clock, so the cold and warm labels and the `unknown` refusal to guess are
deterministic, and against real temporary sidecars, so the byte accounting, the
manifest-relative path filter, and the rule that a label always follows the
measured rate are all checked. Paired mode is tested for the alternating round
plan, in-memory override validation and restore, and matched-pair accounting that
drops a pair whose runs carried different cache labels.

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_performance.py tests\test_registry.py -q
.\.venv\Scripts\python.exe -m ruff check src scripts tests
```