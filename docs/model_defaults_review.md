<!-- This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
     email: ferdinjoe@gmail.com for any enquiry. -->

# Model defaults review: what this laptop has actually measured

Written **2026-12-12** (UTC). Read-only review. **No default is changed by this document, and no file
under `config/` was edited while writing it.** Task 4 of the cross-engine brief asked for the evidence
behind the registered profiles before any engine comparison, so that a later speed claim can be judged
against a number produced on this machine rather than against a vendor README.

`config/settings.yaml:169` sets `resident_model.model_name: qwen38-27b-cpu`, `config/settings.yaml:229`
sets `deep_model.model_name: qwen38-27b-cpu`, and `config/settings.yaml:175` keeps
`fallback_backend: null` so a native-sharded refusal is an error, never a quieter runtime. Those three
lines are the defaults this review examines and leaves alone.

---

## 0. Headline

| Question | Answer from the evidence |
| --- | --- |
| Is the default the fastest registered profile? | No. `qwen38-27b-cpu` is the **slowest profile with a measured decode rate** on this machine: 0.886 ± 0.063 tok/s. |
| Is the default an unsafe choice? | No. Its 11.5 GB admission estimate plus the 2 GB free reserve fits the 20 GiB budget, its 8.20 GiB stream fits the 11,264 MiB window, and it has completed the strict native smoke contract. |
| Is there a profile measured at chat speed? | Yes — `param2-17b-a2-4b-cpu` at **21.204 ± 0.774 tok/s warm** over nine matched pairs, and it also fits the budget (15.1 GB + 2 GB < 20 GiB). |
| Do we recommend switching the default? | **Not in this document.** See §5 for what the evidence supports and what it does not settle. |
| How many registered profiles have no decode measurement at all? | **8 of 16.** Their throughput cell is `unavailable`, not slow. |

---

## 1. What counts as evidence here

Three rules, taken from the project's own benchmark policy:

1. **A number is quoted only if it was measured on this 32 GB laptop**, with the recording source cited
   to a file and line. Vendor or cross-machine figures are labelled as claims and never enter the table.
2. **Warm paired repeats only.** At a 41 MiB-per-token stream, a cold run and a warm run of the same
   profile differ by roughly 2x, so a single cold number is not comparable to anything. The one exception
   is noted inline where a two-run clean check exists instead of a paired sweep.
3. **A smoke test is not a benchmark.** `README.md:565` states this directly: the per-profile smoke runs
   "establish runtime compatibility, not a quality ranking or representative throughput benchmark". Six
   profiles have only that, so their throughput is `unavailable`.

Two separate cost columns matter and must not be conflated:

- **Stream bytes** — what the mmap window has to hold. Read from each profile's own
  `data/runtime_shards/<profile>/manifest.json` by summing `files[].size_bytes` where `streamable` is
  true. This is a fact about the installed artefact, not an estimate.
- **Admission estimate** (`estimated_ram_gb`) — the number the RAM guard charges before spawning, which
  must fit `min(max_model_ram_gb, total_ram_gb - reserved_system_ram_gb)` = **20 GiB**, plus the 2 GB
  free-RAM reserve measured *after* the load.

---

## 2. The seventeen registered profiles

Stream bytes and shard counts were read from the manifests on 2026-12-12. The estimate-source column is
`estimate_source` from `config/models.yaml`: `measured` means a clean run recorded process-tree RSS;
`configured` means a conservative hand-set projection that no run has yet confirmed or corrected.

| Profile | Shards | Stream (GiB) | Estimate (GB) | `estimate_source` | Context | Decode tok/s, this laptop | Source |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `param2-17b-a2-4b-cpu` | 21 | 9.48 | 15.1 | measured | 4,096 | **21.204 ± 0.774** warm (20.396 ± 3.619 at 8 threads) | `README.md:147` |
| `nemotron-mini:4b` | 32 | 1.49 | 2.8 | measured | 4,096 | **19.21-19.31** warm, 2-run | `README.md:217` |
| `gpt-oss:20b` | 24 | 10.68 | 12.1 | measured | 4,096 | **14.29-14.50** warm, 2-run | `README.md:217` |
| `qwen3.5:4b` | 32 | 1.97 | 3.8 | measured | 4,096 | **11.79** (whole-model, 8 threads, 64-token) | `README.md:1284` |
| `twil-8b-cpu` | 40 | 4.45 | 7.3 | measured | 4,096 | **9.08 / 8.97** warm through the service, 7.88-8.78 across six harness runs | `README.md:100` |
| `llama3.1:8b-instruct-q6` | 32 | 5.33 | 6.5 | measured | 4,096 | **8.81** mean, 9.40 in the live request | `README.md:871` |
| `deepseek-r1:14b` | 48 | 7.36 | 12.1 | measured | 4,096 | **5.69-5.80** warm, 2-run (thinking on, so billed to the same window) | `README.md:217` |
| `qwen4-35b-a3b-cpu` | 41 | 10.46 | 11.0 | measured | 32,768 | **5.62** at 10 threads (0.88 at the old 9,216 MiB window; 4.21 at 16) | `README.md:839` |
| `qwen38-27b-cpu` ← default | 65 | 8.20 | 11.5 | measured | 4,096 | **0.886 ± 0.063** (15-run baseline, 10.18 GiB peak working set) | `docs/performance_tuning.md:188`, `README.md:631` |
| `gemma4:e4b` | 42 | 2.24 | 13.0 | configured | 4,096 | `unavailable` | — |
| `phi4-mini:latest` | 32 | 1.84 | 4.0 | configured | 4,096 | `unavailable` | — |
| `mistral:7b` | 32 | 3.90 | 6.0 | configured | 4,096 | `unavailable` | — |
| `mashriram/sarvam-1:latest` | 28 | 1.26 | 3.0 | configured | 4,096 | `unavailable` | — |
| `qwen2.5:14b` | 48 | 7.36 | 12.0 | configured | 4,096 | `unavailable` | — |
| `qwen2.5-coder:14b` | 48 | 7.36 | 12.0 | configured | 4,096 | `unavailable` | — |
| `qwen3:14b` | 40 | 7.63 | 12.0 | configured | 4,096 | `unavailable` | — |
| `qwen2.5-coder:7b` | 28 | 3.65 | 6.0 | configured | 4,096 | `unavailable` | — |

The table is sorted by measured decode rate, descending, with the unmeasured rows last. It is 17 rows for
the 17 registered profiles; `hf.co/unsloth/Qwen3.8-27B-GGUF:UD-Q2_K_XL` is an alias of `qwen38-27b-cpu`
and not an 18th row.

**Window check.** The widest installed stream is `gpt-oss:20b` at 11,464,605,696 B (10.68 GiB) and the
shipped window is 11,264 MiB (11,811,160,064 B), so no installed profile is refused at the current
settings — `README.md:175` records the same conclusion from the admission rule itself. `gpt-oss:20b` and
`qwen4-35b-a3b-cpu` are the two tight fits: 330 MiB and 557 MiB of margin respectively. Any future
profile whose stream exceeds the window is admitted with a shortfall verdict or refused; it is never
silently run with a narrower window, because a 6,144 MiB window on a 10,934 MiB stream decoded at
**1.89 instead of 14.40 tok/s** while leaving peak RAM unchanged at 19.07 GB (`README.md:175`). That
experiment is the strongest available argument for measuring before tuning.

---

## 3. Tiers

These tiers are statements about **measured decode bandwidth on this machine**, nothing else. They are
not a quality ranking, and §4 explains why that distinction is load-bearing.

- **Tier 1 — interactive (≥ 14 tok/s warm, measured).** `param2-17b-a2-4b-cpu`, `nemotron-mini:4b`,
  `gpt-oss:20b`. Text arrives faster than it is read. All three are MoE or small-dense profiles whose
  per-token stream is a small fraction of the weights: Param2 activates ~2.4 B of its 17.41 B
  parameters, and Nemotron-mini only streams 1.49 GiB.
- **Tier 2 — usable with patience (5-12 tok/s, measured).** `twil-8b-cpu`, `qwen3.5:4b`,
  `llama3.1:8b-instruct-q6`, `deepseek-r1:14b`, `qwen4-35b-a3b-cpu`. Fine for a considered answer; a
  500-token reply is a minute or more of waiting. `deepseek-r1:14b` feels slower than 5.7 tok/s because
  its chain of thought is billed against the same 4,096-token window.
- **Tier 3 — long-form only (< 2 tok/s, measured).** `qwen38-27b-cpu` at 0.886 tok/s. A 512-token answer
  is roughly ten minutes. It earns its place by capacity, not by speed.
- **Tier 4 — no measurement (`unavailable`).** `gemma4:e4b`, `phi4-mini:latest`, `mistral:7b`,
  `mashriram/sarvam-1:latest`, `qwen2.5:14b`, `qwen2.5-coder:14b`, `qwen3:14b`, `qwen2.5-coder:7b`.
  Eight profiles — just under half of the seventeen. Nothing is claimed about their speed in either
  direction.

The gap between tiers is explained by one mechanism, already documented: decode here is
memory-bandwidth-bound, so tok/s tracks **streamed bytes per token**, not parameter count or benchmark
leaderboards. `README.md:267` states the limits plainly — "decode is memory-bandwidth bound, so fewer
threads is faster" was the reading at the time, and the warm paired repeat for Param2 contradicts it as a
universal rule (`README.md:147`: 21.204 at 16 threads against 20.396 at 8, statistically tied).

---

## 4. What the evidence does *not* settle

1. **Quality.** Nothing in this repo measures answer quality across profiles. There is no scored prompt
   set, no held-out eval, no per-profile task comparison. `README.md:565` ends the smoke-test section with
   "Benchmark a model on your own coding prompts before making it a daily default", and that is the
   honest position. A tier-1 profile that writes worse code than the 0.886 tok/s default may still be the
   wrong daily model, and 10 minutes of waiting for a correct answer is sometimes cheaper than 5 seconds
   for a wrong one.
2. **The eight unmeasured profiles.** `unavailable` is a gap in this review, not a property of those
   models. Their RAM estimates are additionally `configured` rather than measured, so both cost columns
   for them are projections.
3. **Non-Qwen4 stream residency under load.** The manifests prove stream size; only the eight measured
   profiles have a live `/v1/shards/status` handshake recorded showing `maps == shards`,
   `unmaps == 0`, `evictions == 0`.
4. **Cross-engine speed.** That is Task 1's harness (`scripts/benchmark_performance.py --engine`,
   `docs/engine_benchmark_plan.md`), and no external engine has been run yet. Nothing here is a Colibri
   or Magnitude comparison.

---

## 5. Recommendation, and why nothing changed

The evidence supports one narrow, clearly-true statement and stops there.

**Supports:** for interactive daily use on this machine, `param2-17b-a2-4b-cpu` is the only profile that
is both measured at chat speed (21.2 tok/s warm, nine paired runs) and admissible under the current
guard (15.1 GB estimate + 2 GB reserve < 20 GiB budget, 9.48 GiB stream < the 11,264 MiB window). If a
human wanted a fast default, that is the profile the numbers point at, with `nemotron-mini:4b` (19.3
tok/s, 2.8 GB, smallest footprint) the low-RAM alternative and `gpt-oss:20b` (14.4 tok/s) the larger-model
alternative.

**Does not support:** making that change here. The brief for Task 4 is explicitly *evidence first, no
default change*, and a default swap is a behavior change to the chat route, which the standing
constraints keep opt-in. It also trades away capacity: Param2 is a 17.41 B `bailingmoe2` model whose
reasoning block is billed against the same output budget — its own verification run produced "a full
chain of thought and an empty answer" at every cap below 512 tokens (`README.md:544`) — while the
Qwen3.8-27B default is a dense model with no such dependency. Speed alone is not a sufficient reason to
move a default, and nothing measured here compares answer quality.

So the defaults stay exactly as recorded in §0. The action this review generates is measurement, not
configuration: close the eight `unavailable` cells and re-read this table afterwards.

---

## 6. How to fill the gaps

The harness already exists; no new code is needed and no configuration default changes.

```powershell
# One profile, every run labelled cold or warm by an actual page-cache probe.
.\.venv\Scripts\python.exe scripts\benchmark_performance.py --model gemma4:e4b --repeats 5 --max-tokens 128

# The same profile A/B-ed against two in-memory overrides, interleaved so drift hits both arms.
.\.venv\Scripts\python.exe scripts\benchmark_performance.py --model gemma4:e4b `
  --paired t8:cpu_threads=8 --paired t16:cpu_threads=16 --rounds 5

# What the running service says about shard residency after a load.
Invoke-RestMethod http://127.0.0.1:7777/v1/shards/status
```

`--paired` needs exactly two `LABEL:FIELD=VALUE` arguments; it is an A/B switch, not a "run warm"
switch, and the overrides apply to the in-memory profile only — `config/models.yaml` is left untouched.
A quotable number is one where the run printed a warm label; `--no-cache-probe` removes the labels and
with them the right to quote the run.

Order of interest, cheapest stream first, so the eight gaps close in the fewest minutes:
`mashriram/sarvam-1:latest` (1.26 GiB), `phi4-mini:latest` (1.84 GiB), `gemma4:e4b` (2.24 GiB),
`qwen2.5-coder:7b` (3.65 GiB), `mistral:7b` (3.90 GiB), `qwen2.5:14b` / `qwen2.5-coder:14b`
(7.36 GiB), `qwen3:14b` (7.63 GiB).

Rules for anyone running these: the service on port 7777 must be restarted after any edit to
`config/models.yaml` because the registry loads once at startup, the process answering the port must be
proven before restarting it, and a measurement is only quotable once every run in it carries a warm
label. Do **not** add CPU-flag sweeps to close these cells — the shipped profiles pin no thread count for
a reason (`README.md:147`), and the flag sweeps already run are recorded in `docs/performance_tuning.md`.

---

## 7. Installed models deliberately outside this review

Three installed Ollama models are intentionally unregistered (`README.md` "Installed models intentionally
not registered"): `nimble:latest` (decision capability only, no chat completion),
`MichelRosselli/bonsai-27b:latest` (Q1_0 quantization and a 262,144-token default context, outside the
quality and RAM-safety envelope), and `qwen2.5vl:3b` (no tool support). None of them can be selected in
the UI, so none of them belongs in a defaults review.

No quantization variant was changed, added, or downgraded by this review.
