<!-- This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
     email: ferdinjoe@gmail.com for any enquiry. -->

# Cross-engine benchmark plan: LiteResident vs Colibri vs Magnitude

Written 2026-12-12. **No model was downloaded, no engine was installed, and no third-party
code was copied into this repository.** This document describes the harness that is now in
the tree and the downloads it would need, and it stops at the approval gate.

## 1. Why this exists

Every speed claim for Colibri and Magnitude comes from their own READMEs, measured on other
machines. This laptop has one published CPU memory-bandwidth figure for the workload that
matters here: **40.7 MiB/s sustained from the volume the models live on**, against
**4,586.7 MiB/s from NVMe** and **11-14 GiB free RAM**. Under that constraint a vendor's
"2x faster than Ollama" says nothing, so it is recorded as a vendor claim and never as a
result. The numbers this project owns are:

| Profile | Quantization | Measured on this laptop | Source |
| --- | --- | --- | --- |
| `qwen38-27b-cpu` (Qwen3.8-27B) | UD-Q2_K_XL, 9,948,666,784 B | 0.886 ± 0.063 tok/s | 15 warm runs, `docs/performance_tuning.md:188` |
| `qwen3.5-4b` | 3,389,971,840 B source | ~11.8 tok/s | user-reported, this laptop |
| `param2-17b-a2-4b-cpu` (Param2-17B-A2.4B) | Q4_K_M, 10,543,617,344 B source | 21.2 tok/s warm | paired warm repeat, 2026-12-09 |

The point of a cross-engine run is to put a *second* number next to each of those on the same
prompts, the same seed, and the same cache state.

## 2. Environment facts, read locally on 2026-12-12

| Fact | Value | How it was read |
| --- | --- | --- |
| Free space on `D:` | **629.3 GiB** of 931.5 GiB | `shutil.disk_usage("D:/")` |
| RAM | 31.5 GiB total, **18.72 GiB available** now | `psutil.virtual_memory()` |
| CPU | 22 logical / 16 physical threads | `psutil.cpu_count()` |
| Installed runtime artifacts | 16 profiles under `data/runtime_shards/` | directory listing |

`settings.hardware` admits a model when `estimate <= total_ram_gb - reserved_system_ram_gb`
(32 − 8 = 24 GiB), caps a loaded model at 20 GiB, and refuses a load that would leave less
than 2 GiB free. A foreign engine is not run through that guard by this harness; the harness
only *measures* it. RAM admission for an external backend is Task 3.

## 3. The harness

| File | Role |
| --- | --- |
| [src/literesident/performance/engines.py](../src/literesident/performance/engines.py) | `EngineTarget` spec, `EngineClient`, fixed workload suite, `run_engine_benchmark()` |
| [src/literesident/performance/cache_probe.py](../src/literesident/performance/cache_probe.py) | `probe_paths()` — the same cold/warm probe, now usable for weight files this project did not shard |
| [src/literesident/performance/paired.py](../src/literesident/performance/paired.py) | matched-pair arithmetic, `paired.csv`, Markdown report; now also carries `peak_backend_rss_gib` and per-pair labels |
| [scripts/benchmark_performance.py](../scripts/benchmark_performance.py) | `--engine`, `--cross-workloads`, `--list-workloads` |
| [tests/test_engine_benchmark.py](../tests/test_engine_benchmark.py) | 13 offline tests: mocked transports, written temp manifests, no network, no models |

`run_engine_benchmark()` does not launch, install, download or restart anything. It speaks
HTTP to endpoints that already exist. Three or more endpoints produce one difference table per
unordered pair, so no engine is only ever compared against the first one listed.

### Engine spec grammar

```
--engine LABEL=BASE_URL[,model=ID][,quant=STRING][,process=A+B][,cache=PATH+PATH][,status=PATH]
```

* `LABEL=URL` splits at the **first** `=` so the URL keeps its scheme, colon and port.
* `+` separates multi-values (`process`, `cache`) because a Windows path can contain a comma.
* `cache` accepts a LiteResident `manifest.json`, a directory of `*.gguf`, or plain file paths;
  anything that does not resolve to a readable file is dropped and the target is reported as
  unlabelled rather than guessed warm.
* `status` is a path on that endpoint returning a LiteResident-shaped shard status document.
  Omit it for a foreign engine; the shard columns then read `n/a`.
* Unknown keys, bare words and non-HTTP base URLs are rejected before a request is sent.

### Fixed workload suite (`--cross-workloads`)

`scripts/benchmark_performance.py --list-workloads` prints this table. All four prompts are
self-contained, so retrieval, chat history and attachment handling cannot differ between
engines.

| Name | Task | Budget | What makes it comparable |
| --- | --- | --- | --- |
| `document_qa` | answer from an embedded passage about a grid tie-in study | 320 tok | requires the figures 412 MW, 96 MW, 1,184 MW, 3.4 %, 6.1 % |
| `lesson_plan` | produce a lesson plan with an exact heading list | 400 tok | structure is checkable without a judge model |
| `coding` | write `parse_range(text)` | 320 tok | one function, testable output |
| `tamil_english` | explain memory bandwidth in Tamil script with an analogy | 320 tok | non-Latin tokenizer behaviour |

## 4. What each run records

`paired.csv` writes one row per measured run. `engines.csv` writes the target definitions so a
report is re-readable months later.

| Column | LiteResident endpoint | Colibri `coli serve` | Magnitude server |
| --- | --- | --- | --- |
| `decode_tokens_per_second` | streamed usage / `timings.predicted_per_second` | if the engine returns usage | if the engine returns usage |
| `prompt_tokens_per_second` | `timings.prompt_per_second` | if returned | if returned |
| `time_to_first_token_s` | measured by this client | measured by this client | measured by this client |
| `total_latency_s`, token counts | measured / reported | reported | reported |
| `cache_state`, `cache_probe_mib_per_s`, `free_ram_gib` | from `cache=` file list | from `cache=` file list | from `cache=` file list |
| `peak_working_set_gib`, `peak_backend_rss_gib` | sampler over the whole process tree, needs `process=` | same | same |
| `mean_cpu_percent` | sampler | sampler | sampler |
| `text_sha256`, `text_chars`, `finish_reason` | always | always | always |
| `load_mib_per_s`, `warmup_*`, `admission_state`, `shard_hit_rate` | shard status document | `n/a` unless the engine publishes one | `n/a` |

Two columns are deliberately *not* invented for a foreign engine: load throughput and shard
hit rate. An engine that does not publish a status document shows `n/a` there, never the other
engine's value.

## 5. Cold/warm and ordering rules

These are inherited from the profile A/B runner and are the reason its earlier numbers were
trustworthy:

1. **Never average across cache states.** A pair whose two runs carry different labels is
   dropped, and the drop is counted and explained in `skip_reasons` in cache-state terms.
   With 40.7 MiB/s cold against ~1,195-4,880 MiB/s cached, the state is a bigger effect than
   the engine choice.
2. **Alternate order every round** (A,B then B,A), so page-cache warming and clock drift hit
   each engine in each position.
3. **Warm up first, discard it.** `--warmup 1` runs a full round that is measured but not
   reported, because the first generation of a process is dominated by weight reads.
4. Report cold and warm separately and quote the pair count. A difference from two rounds is
   a signal to investigate, not a result.

## 6. Commands (all safe, no downloads)

```bat
:: 0. the LiteResident service must already be listening; starting it is the user's action
::    D:\QwenCPU\.venv\Scripts\literesident.exe serve --host 127.0.0.1 --port 7777

:: 1. print the workload contract and exit
.venv\Scripts\python.exe scripts\benchmark_performance.py --list-workloads

:: 2. two-endpoint run, LiteResident vs an already-running coli serve
.venv\Scripts\python.exe scripts\benchmark_performance.py ^
  --engine literesident=http://127.0.0.1:7777/v1,model=qwen38-27b-cpu,quant=UD-Q2_K_XL,process=literesident+llama-server,cache=data/runtime_shards/qwen38-27b-cpu/manifest.json,status=/shards/status ^
  --engine coli=http://127.0.0.1:8000/v1,model=qwen3-coder-30b-a3b,quant=UD-Q3_K_XL,process=coli,cache=D:/coli/models ^
  --cross-workloads --rounds 2 --warmup 1 --max-tokens 128 --seed 42 --temperature 0 ^
  --output .scratch\engines-2026-12-12

:: 3. three endpoints: one extra --engine line produces all three pairwise tables
```

Outputs land in `--output`: `paired.md`, `paired.csv`, `paired_differences.csv`,
`paired.json`, `engines.csv`. Read `paired.md` before quoting any number; it states the pair
count and what was dropped.

## 7. Download plan — awaiting explicit approval

Model byte sizes below were read from the Hugging Face metadata API on 2026-12-12; they are
listed sizes, not verified local files. Engine paths and commands are vendor documentation and
are marked **UNVERIFIED** because nothing from either project has been run on this machine.

| # | Artifact | Size | Needed for | Status |
| --- | --- | --- | --- | --- |
| 1 | `unsloth/Qwen3-Coder-30B-A3B-GGUF:UD-Q3_K_XL` | 13,806,312,608 B (12.86 GiB) | small-active-MoE, the case Colibri targets | **not present, needs approval** |
| 1b | same repo `Q3_K_S` / `Q3_K_M` | 13,292,471,456 B / 14,711,850,144 B | alternative Q3 leaves | not present |
| 2 | `unsloth/Qwen3.8-27B-GGUF:UD-Q2_K_XL` | 9,948,666,784 B (9.27 GiB) | the 27B dense-quality point | **already installed** as `qwen38-27b-cpu` |
| 3 | `qwen3.5-4b` | 3,389,971,840 B (3.16 GiB) | the small-dense speed point | **already installed** |
| 4 | dense 7-8B control | see below | the "is MoE streaming worth it" control | **already installed** |
| 4b | `Qwen/Qwen3-8B-GGUF:Q4_K_M` | 5,027,783,488 B (4.68 GiB) | a modern control if Q6_K Llama is judged too far off | not present, needs approval |

Fit arithmetic, using the largest item in the plan (12.86 GiB) and 18.72 GiB available RAM:

* **Disk:** 12.86 GiB against 629.3 GiB free → 2.0 % of free space. No conflict. The whole
  plan (rows 1 and 4b) is 17.54 GiB → 2.8 %.
* **RAM if fully resident:** 12.86 GiB weights + a 4 K-token KV cache + runtime overhead leaves
  18.72 − 12.86 ≈ **5.9 GiB** free, above the 2 GiB reserve floor but with no room for a second
  engine process. So only one of the two foreign engines may hold a model at a time, and the
  LiteResident service should be idle during that run.
* **RAM under this project's own admission rule:** 12.86 GiB x 1.3 overhead = 16.7 GiB, under
  both the 24 GiB (32 − 8) admit ceiling and the 20 GiB loaded-model cap, so it would be
  admissible if it were sharded here too.
* **A 30B-A3B is the interesting case only if the engine streams experts.** If it mmaps the
  whole 12.86 GiB file and the volume path is 40.7 MiB/s, the ceiling is
  `active_bytes / 40.7 MiB/s`; at ~2.4 B active parameters that is a few GiB per thousand
  tokens, which is how LiteResident's Qwen3.8-27B run reached 0.886 tok/s. A claimed
  expert-streaming engine must therefore be measured **cold and warm**, or the comparison is
  meaningless.

Where each engine expects files is **UNVERIFIED vendor documentation**: Colibri is documented
around `coli serve` with a model reference it resolves itself, and Magnitude around a local
server with its own model directory. Before any install, the pinned commit's README and
LICENSE must be read (Task 5), because the brief describes Colibri as a pure-C CPU-only engine
while its own documentation presents it as GPU-hierarchical. That contradiction is unresolved
and is the reason no install command has been run or proposed for execution.

## 8. Acceptance criteria for the first real run

1. Every measured run carries a cache label, or the report says why it cannot.
2. At least two rounds survive the mixed-state filter per prompt before any tok/s is quoted.
3. `engines.csv` records the exact model id, quantization and base URL used.
4. Vendor speed claims appear in the write-up only next to a reproduced local number.
