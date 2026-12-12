<!-- This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
     email: ferdinjoe@gmail.com for any enquiry. -->

# Expert-range cache model: learned hot set and router lookahead — 2026-12-12

## Scope, and what this is not

This is the follow-up to `docs/model_sharding.md` §"Router trace hook and the expert-cache model —
2026-12-08", which recorded a **no-go** for leasing a single selected expert's byte range instead of
a whole layer shard. That decision rested on two-policies replay (`lru`, `lru_affinity`) and on one
argument: the bytes an expert cache *cannot* remove dominate the bytes it can. Here that argument is
attacked from the direction most likely to overturn it — the eviction *rule* — with three additions
to `scripts/expert_cache_sim.py`:

1. a third policy, `lru_hotset`, which models Colibri's on-disk `.coli_usage` table: the experts a
   warm-up prefix selected most often are pinned and plain LRU cannot evict them;
2. a router-lookahead predictability measure — the two ceilings a predictor would have to beat;
3. a 1/2/4/6/8 GiB sweep of all three policies over the **measured** GGUF geometry of the three MoE
   artifacts installed on this host.

Everything below is offline. No model was loaded, no port was opened, nothing was downloaded, no
inference ran, and the service configuration was not touched. The C++ leasing code is out of scope
and unmodified: `.scratch/llama.cpp` was not edited, and no lease path exists to test.

**Read this first: every hit rate, byte-path and lookahead percentage in this document is model
output.** There is no real router trace on this host. `data/expert_traces/` contains exactly two
files, both header-only stubs, and the reader says so:

```
$ ./.venv/Scripts/python.exe scripts/expert_cache_sim.py \
      --trace data/expert_traces/gpt-oss-document-qa.lret --synthesize document-qa:zipf
data\expert_traces\gpt-oss-document-qa.lret: skipped, data\expert_traces\gpt-oss-document-qa.lret: no geometry records, the trace captured no MoE layer

$ ls -l data/expert_traces/
total 6
-rw-r--r-- 1 Ferdin 197121  0 Dec  8 10:17 .gitkeep
-rw-r--r-- 1 Ferdin 197121 27 Dec  8 10:36 gpt-oss-document-qa.lret
-rw-r--r-- 1 Ferdin 197121 26 Dec  8 10:44 qwen35-4b-dense-noop.lret
```

27 bytes and 26 bytes: each is a header (magic, version, task length, task, flags) with no geometry
record and no routing record. The 26-byte file is the *expected* output for a dense model and is proof
the hook, the format and the reader work end to end; it is not routing. The 27-byte gpt-oss capture
holds a header and nothing else, because that run was aborted by the load-time RAM floor (see the
2026-12-08 section). So the comparison below is three eviction rules against four synthesised routing
models, over real byte geometry.

## Provenance of every number

| quantity | status | where it comes from |
| --- | --- | --- |
| per-expert stride, expert count, top-k, layer shard bytes | **measured** | `scripts/expert_cache_sim.py --dump-geometry` over the GGUF tensor tables of `data/runtime_shards/<profile>/manifest.json` |
| whole-layer stream MiB/token (10,933.5 / 9,660.4 / 10,706.9) | **measured** | same tensor tables, summed |
| unleaseable floor MiB/token (1,226.2 / 426.4 / 1,394.9) | **measured** | per-layer non-expert bytes (attention, router, norms) from the same tables |
| volume read rate 40.7 MiB/s | **measured** | `docs/model_sharding.md`: 26.13 GiB of shard files off `D:` in 657.3 s; cross-checked by a 41.1 MiB/s `FILE_FLAG_NO_BUFFERING` cold read |
| NVMe read rate 4,586.7 MiB/s | **measured** | `docs/model_sharding.md`: unbuffered read on the same volume, warm |
| decode 14.40 tok/s at the current window, 1.89 tok/s at 6,144 MiB | **measured** | `docs/model_sharding.md` gpt-oss A/B run |
| hit rate, miss bytes, every tok/s column in the sweep tables | **model** | synthesised routing (`--synthesize`, seed 0, 64 tokens) replayed by the simulator |
| lookahead percentages | **model** | same synthesised routing; a capture row would be measured, and none exists |
| per-generated-token byte paths in the "corrected" table | **arithmetic over model output** | derived by hand from the simulator's rows; the tool does not print this |

Nothing was invented. Where a number could not be computed offline it is marked unavailable, and the
only unavailable item in this document is real router routing.

## Method

### The replay (unchanged)

`scripts/expert_cache_sim.py` reads routing records and replays them against an LRU with a **byte**
budget, not a block-count budget: each visit to `(layer, expert)` needs `stride` bytes rounded up to
`--page-bytes 4096`, and a miss charges those bytes to the token. The two existing policies are
untouched, and `--policies` still defaults to `lru,lru_affinity`, so a run without the new name
selected is bit-for-bit what it was before. That was verified rather than asserted: the HEAD copy of
the script and the modified copy were run on the same gpt-oss command and `diff` reported no
difference.

### The third policy: `lru_hotset`

The Colibri idea is a learned hot set: a usage table recorded during previous runs pins the blocks a
model reliably needs, so LRU cannot evict them even when they are cold this second. Implemented here
as closely as an offline replay can:

1. take the first `--hotset-warmup` (default 0.25) of each trace's token events as "previous runs";
2. count, per `(layer, expert)`, how often that expert was selected in the warm-up prefix;
3. give each layer an equal share of `--hotset-pin-fraction` (default 0.5) × the byte budget — the
   budget is split, not replicated, or 41 layers would each claim the whole cache;
4. within a layer, rank experts by `(-count, expert id)` and pin them until that layer's share is
   full; layers the trace never selected are skipped, and an expert that cannot fit its share is not
   pinned at all;
5. replay normally, but eviction skips pinned keys. If the cache contains *only* pinned keys, LRU is
   allowed to evict one so the replay terminates — the byte budget always wins over the pin table.

Two properties matter for the decision and both are deliberate: a pinned block still **misses on its
first visit** (reading the usage table off disk costs the bytes the pin keeps resident, so a pin buys
retention, not a free load), and with `--shared-cache` all traces contribute to **one** usage table,
which is what a single `.coli_usage` file next to a single model means.

`--hotset-pin-fraction 0` makes `lru_hotset` reproduce `lru` exactly; a test asserts that, and a test
asserts the `lru` and `lru_affinity` golden rows did not move.

### Router lookahead: two ceilings

For each token frame (one per `(step, layer)` with routing ids, so a prefill record of *n* tokens
becomes *n* frames) the tool computes:

- **layer→layer**: of the expert ids layer *N+1* picked for this token, what share had layer *N* of
  the same token already picked. This is the signal a within-token lookahead could use to prefetch
  the rest of the token's expert set.
- **token→token**: of the ids this token picked at layer *N*, what share the previous token picked at
  layer *N*. This is what prefetching the next decode step could use.

Both are ceilings on a perfect predictor of that form, printed by `--lookahead` per trace and then
aggregated twice — by routing model and by workload. For `uniform` routing the answer must be the
chance rate `top-k / experts`, which is a free correctness check: gpt-oss 4/32 = 12.5 %, param2 6/64
= 9.375 %, qwen4 8/256 = 3.125 %.

### Commands that regenerate every table

```
# geometry only
./.venv/Scripts/python.exe scripts/expert_cache_sim.py --dump-geometry \
    --manifest data/runtime_shards/qwen4-35b-a3b-cpu/manifest.json

# one sweep profile, three policies, five capacities, separate caches
./.venv/Scripts/python.exe scripts/expert_cache_sim.py \
    --manifest data/runtime_shards/qwen4-35b-a3b-cpu/manifest.json --page-bytes 4096 \
    --synthesize document-qa:uniform --synthesize lesson-plan:zipf \
    --synthesize tamil-qa:task_affine --synthesize code-help:temporal \
    --policies lru,lru_affinity,lru_hotset --capacities 1,2,4,6,8

# the same four traces contending for one resident set (one session)
... --shared-cache --policies lru,lru_hotset --capacities 4,8

# the two lookahead ceilings
... --policies lru --capacities 1 --lookahead
```

Deterministic: seed 0, 64 tokens, `--page-bytes 4096`. The **sweep** runs pair one workload with one
routing model (4 traces per profile: `document-qa:uniform`, `lesson-plan:zipf`,
`tamil-qa:task_affine`, `code-help:temporal`), so a routing-model row in a sweep table is one trace.
The **lookahead** runs use the full cross product — 4 workloads × 4 routing models = 16 traces per
profile.

## Measured inputs: the three installed MoE artifacts

| profile | MoE layers | experts | top-k | per-expert stride B | stride % 4096 | layer shards MiB/token | unleaseable MiB/token | expert stacks MiB/token | top-k MiB/token |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gpt-oss-20b | 24 (0-23) | 32 | 4 | 13,253,760 | 3200 | 10933.5 | 1226.2 | 9707.3 | 1213.4 |
| param2-17b-a2-4b-cpu | 20 (1-20) | 64 | 6 | 7,077,888, 8,159,232 | 0, 0 | 9660.4 | 426.4 | 9234.0 | 865.7 |
| qwen4-35b-a3b-cpu | 41 (0-40) | 256 | 8 | 843,776, 942,080, 1,073,152, 1,769,472 | 0, 0, 0, 0 | 10706.9 | 1394.9 | 9312.0 | 291.0 |

`layer shards MiB/token` is what whole-layer streaming costs today; `unleaseable MiB/token` is the
part an expert cache cannot remove no matter how good it is. gpt-oss is the profile the 2026-12-08
no-go singled out: its per-expert stride of 13,253,760 B is **not** page aligned (`% 4096 = 3200`),
so a page-granular lease of expert *k* also drags in the tail of *k−1* and the head of *k+1*. param2
and qwen4 have page-exact strides at every depth and would lease cleanly. qwen4's stride changes with
depth in four steps, so a lease table must be per layer.

## Results: separate caches, three policies, five budgets

Tables are the simulator's own stdout, unedited. `hit` and `miss/tok` are per **layer event**; see
the denominator section below before using them as byte paths. Each run opens with the tool's own
label, which this document does not override:

```text
MODEL OUTPUT, NOT MEASUREMENTS. The tok/s columns divide a measured byte path
(volume 40.7 MiB/s, device 4586.7 MiB/s) by the modelled
bytes per token. Compute time, TLB and page-cache behaviour are absent, so each
tok/s figure is a ceiling, and capacity 0 is not a substitute for a run.

Routing for the synthetic:* rows was generated, not traced: the hit rates are
properties of the models ('uniform', 'zipf', 'task_affine', 'temporal'), not of these routers.
```

### gpt-oss-20b (24 MoE layers, 32 experts, top-4, not page aligned)

```text
task               policy         GiB       hit  miss/tok  MiB/tok tok/s vol  tok/s nv
--------------------------------------------------------------------------------------
synthetic:uniform: lru           1.00     0.00%   50.56 1276.72     0.03     3.59
synthetic:zipf:les lru           1.00     0.00%   50.56 1276.72     0.03     3.59
synthetic:task_aff lru           1.00     0.00%   50.56 1276.72     0.03     3.59
synthetic:temporal lru           1.00     0.00%   50.56 1276.72     0.03     3.59
synthetic:uniform: lru           2.00    12.53%   44.23 1270.38     0.03     3.61
synthetic:zipf:les lru           2.00    31.85%   34.46 1260.61     0.03     3.64
synthetic:task_aff lru           2.00    29.98%   35.40 1261.56     0.03     3.64
synthetic:temporal lru           2.00    62.92%   18.75 1244.90     0.03     3.68
synthetic:uniform: lru           4.00    38.80%   30.94 1257.10     0.03     3.65
synthetic:zipf:les lru           4.00    62.03%   19.20 1245.36     0.03     3.68
synthetic:task_aff lru           4.00    69.68%   15.33 1241.49     0.03     3.69
synthetic:temporal lru           4.00    77.57%   11.34 1237.50     0.03     3.71
synthetic:uniform: lru           6.00    57.50%   21.49 1247.64     0.03     3.68
synthetic:zipf:les lru           6.00    76.95%   11.65 1237.81     0.03     3.71
synthetic:task_aff lru           6.00    81.14%    9.54 1235.69     0.03     3.71
synthetic:temporal lru           6.00    85.04%    7.56 1233.72     0.03     3.72
synthetic:uniform: lru           8.00    76.35%   11.96 1238.11     0.03     3.70
synthetic:zipf:les lru           8.00    85.58%    7.29 1233.45     0.03     3.72
synthetic:task_aff lru           8.00    86.87%    6.64 1232.80     0.03     3.72
synthetic:temporal lru           8.00    88.53%    5.80 1231.96     0.03     3.72
synthetic:uniform: lru_affinity  1.00     0.00%   50.56 1276.72     0.03     3.59
synthetic:zipf:les lru_affinity  1.00     0.00%   50.56 1276.72     0.03     3.59
synthetic:task_aff lru_affinity  1.00     0.00%   50.56 1276.72     0.03     3.59
synthetic:temporal lru_affinity  1.00     0.00%   50.56 1276.72     0.03     3.59
synthetic:uniform: lru_affinity  2.00    12.53%   44.23 1270.38     0.03     3.61
synthetic:zipf:les lru_affinity  2.00    31.85%   34.46 1260.61     0.03     3.64
synthetic:task_aff lru_affinity  2.00    29.98%   35.40 1261.56     0.03     3.64
synthetic:temporal lru_affinity  2.00    62.92%   18.75 1244.90     0.03     3.68
synthetic:uniform: lru_affinity  4.00    38.80%   30.94 1257.10     0.03     3.65
synthetic:zipf:les lru_affinity  4.00    62.03%   19.20 1245.36     0.03     3.68
synthetic:task_aff lru_affinity  4.00    69.68%   15.33 1241.49     0.03     3.69
synthetic:temporal lru_affinity  4.00    77.57%   11.34 1237.50     0.03     3.71
synthetic:uniform: lru_affinity  6.00    57.50%   21.49 1247.64     0.03     3.68
synthetic:zipf:les lru_affinity  6.00    76.95%   11.65 1237.81     0.03     3.71
synthetic:task_aff lru_affinity  6.00    81.14%    9.54 1235.69     0.03     3.71
synthetic:temporal lru_affinity  6.00    85.04%    7.56 1233.72     0.03     3.72
synthetic:uniform: lru_affinity  8.00    76.35%   11.96 1238.11     0.03     3.70
synthetic:zipf:les lru_affinity  8.00    85.58%    7.29 1233.45     0.03     3.72
synthetic:task_aff lru_affinity  8.00    86.87%    6.64 1232.80     0.03     3.72
synthetic:temporal lru_affinity  8.00    88.53%    5.80 1231.96     0.03     3.72
synthetic:uniform: lru_hotset    1.00     4.13%   48.47 1274.63     0.03     3.60
synthetic:zipf:les lru_hotset    1.00    17.22%   41.86 1268.01     0.03     3.62
synthetic:task_aff lru_hotset    1.00     9.77%   45.62 1271.78     0.03     3.61
synthetic:temporal lru_hotset    1.00    24.61%   38.12 1264.28     0.03     3.63
synthetic:uniform: lru_hotset    2.00    19.82%   40.54 1266.70     0.03     3.62
synthetic:zipf:les lru_hotset    2.00    43.86%   28.38 1254.54     0.03     3.66
synthetic:task_aff lru_hotset    2.00    43.51%   28.56 1254.72     0.03     3.66
synthetic:temporal lru_hotset    2.00    65.72%   17.33 1243.49     0.03     3.69
synthetic:uniform: lru_hotset    4.00    37.53%   31.59 1257.74     0.03     3.65
synthetic:zipf:les lru_hotset    4.00    65.23%   17.58 1243.73     0.03     3.69
synthetic:task_aff lru_hotset    4.00    72.74%   13.78 1239.94     0.03     3.70
synthetic:temporal lru_hotset    4.00    78.53%   10.85 1237.01     0.03     3.71
synthetic:uniform: lru_hotset    6.00    57.70%   21.39 1247.54     0.03     3.68
synthetic:zipf:les lru_hotset    6.00    77.75%   11.25 1237.41     0.03     3.71
synthetic:task_aff lru_hotset    6.00    81.33%    9.44 1235.60     0.03     3.71
synthetic:temporal lru_hotset    6.00    85.32%    7.42 1233.58     0.03     3.72
synthetic:uniform: lru_hotset    8.00    76.86%   11.70 1237.86     0.03     3.71
synthetic:zipf:les lru_hotset    8.00    85.69%    7.23 1233.39     0.03     3.72
synthetic:task_aff lru_hotset    8.00    86.77%    6.69 1232.85     0.03     3.72
synthetic:temporal lru_hotset    8.00    88.66%    5.74 1231.89     0.03     3.72
```

### param2-17b-a2-4b-cpu (20 MoE layers, 64 experts, top-6, page aligned)

```text
task               policy         GiB       hit  miss/tok  MiB/tok tok/s vol  tok/s nv
--------------------------------------------------------------------------------------
synthetic:uniform: lru           1.00     9.05%   39.36  465.74     0.09     9.85
synthetic:zipf:les lru           1.00    26.15%   31.93  458.31     0.09    10.01
synthetic:task_aff lru           1.00    20.42%   34.45  460.82     0.09     9.95
synthetic:temporal lru           1.00    56.72%   18.73  445.11     0.09    10.30
synthetic:uniform: lru           2.00    17.47%   35.73  462.11     0.09     9.93
synthetic:zipf:les lru           2.00    45.44%   23.59  449.97     0.09    10.19
synthetic:task_aff lru           2.00    36.42%   27.51  453.88     0.09    10.11
synthetic:temporal lru           2.00    68.58%   13.60  439.97     0.09    10.42
synthetic:uniform: lru           4.00    39.53%   26.18  452.56     0.09    10.14
synthetic:zipf:les lru           4.00    67.63%   14.00  440.37     0.09    10.42
synthetic:task_aff lru           4.00    71.98%   12.14  438.51     0.09    10.46
synthetic:temporal lru           4.00    80.51%    8.44  434.81     0.09    10.55
synthetic:uniform: lru           6.00    61.18%   16.79  443.17     0.09    10.35
synthetic:zipf:les lru           6.00    79.05%    9.08  435.45     0.09    10.53
synthetic:task_aff lru           6.00    81.02%    8.22  434.59     0.09    10.55
synthetic:temporal lru           6.00    85.43%    6.31  432.68     0.09    10.60
synthetic:uniform: lru           8.00    77.75%    9.63  436.01     0.09    10.52
synthetic:zipf:les lru           8.00    84.54%    6.69  433.07     0.09    10.59
synthetic:task_aff lru           8.00    84.41%    6.75  433.12     0.09    10.59
synthetic:temporal lru           8.00    86.41%    5.88  432.26     0.09    10.61
synthetic:uniform: lru_affinity  1.00     9.05%   39.36  465.74     0.09     9.85
synthetic:zipf:les lru_affinity  1.00    26.15%   31.93  458.31     0.09    10.01
synthetic:task_aff lru_affinity  1.00    20.42%   34.45  460.82     0.09     9.95
synthetic:temporal lru_affinity  1.00    56.72%   18.73  445.11     0.09    10.30
synthetic:uniform: lru_affinity  2.00    17.47%   35.73  462.11     0.09     9.93
synthetic:zipf:les lru_affinity  2.00    45.44%   23.59  449.97     0.09    10.19
synthetic:task_aff lru_affinity  2.00    36.42%   27.51  453.88     0.09    10.11
synthetic:temporal lru_affinity  2.00    68.58%   13.60  439.97     0.09    10.42
synthetic:uniform: lru_affinity  4.00    39.53%   26.18  452.56     0.09    10.14
synthetic:zipf:les lru_affinity  4.00    67.63%   14.00  440.37     0.09    10.42
synthetic:task_aff lru_affinity  4.00    71.98%   12.14  438.51     0.09    10.46
synthetic:temporal lru_affinity  4.00    80.51%    8.44  434.81     0.09    10.55
synthetic:uniform: lru_affinity  6.00    61.18%   16.79  443.17     0.09    10.35
synthetic:zipf:les lru_affinity  6.00    79.05%    9.08  435.45     0.09    10.53
synthetic:task_aff lru_affinity  6.00    81.02%    8.22  434.59     0.09    10.55
synthetic:temporal lru_affinity  6.00    85.43%    6.31  432.68     0.09    10.60
synthetic:uniform: lru_affinity  8.00    77.75%    9.63  436.01     0.09    10.52
synthetic:zipf:les lru_affinity  8.00    84.54%    6.69  433.07     0.09    10.59
synthetic:task_aff lru_affinity  8.00    84.41%    6.75  433.12     0.09    10.59
synthetic:temporal lru_affinity  8.00    86.41%    5.88  432.26     0.09    10.61
synthetic:uniform: lru_hotset    1.00     6.86%   40.32  466.69     0.09     9.83
synthetic:zipf:les lru_hotset    1.00    29.82%   30.36  456.74     0.09    10.04
synthetic:task_aff lru_hotset    1.00    15.52%   36.57  462.95     0.09     9.91
synthetic:temporal lru_hotset    1.00    56.72%   18.73  445.11     0.09    10.30
synthetic:uniform: lru_hotset    2.00    20.55%   34.42  460.80     0.09     9.95
synthetic:zipf:les lru_hotset    2.00    51.46%   21.01  447.39     0.09    10.25
synthetic:task_aff lru_hotset    2.00    46.52%   23.18  449.55     0.09    10.20
synthetic:temporal lru_hotset    2.00    71.51%   12.35  438.72     0.09    10.45
synthetic:uniform: lru_hotset    4.00    41.07%   25.54  451.91     0.09    10.15
synthetic:zipf:les lru_hotset    4.00    69.52%   13.20  439.57     0.09    10.43
synthetic:task_aff lru_hotset    4.00    74.09%   11.23  437.61     0.09    10.48
synthetic:temporal lru_hotset    4.00    80.96%    8.24  434.62     0.09    10.55
synthetic:uniform: lru_hotset    6.00    61.26%   16.79  443.16     0.09    10.35
synthetic:zipf:les lru_hotset    6.00    79.67%    8.81  435.18     0.09    10.54
synthetic:task_aff lru_hotset    6.00    81.15%    8.17  434.54     0.09    10.56
synthetic:temporal lru_hotset    6.00    85.66%    6.21  432.58     0.09    10.60
synthetic:uniform: lru_hotset    8.00    77.43%    9.77  436.14     0.09    10.52
synthetic:zipf:les lru_hotset    8.00    84.60%    6.67  433.04     0.09    10.59
synthetic:task_aff lru_hotset    8.00    84.44%    6.74  433.11     0.09    10.59
synthetic:temporal lru_hotset    8.00    86.41%    5.88  432.26     0.09    10.61
```

### qwen4-35b-a3b-cpu (41 MoE layers, 256 experts, top-8, page aligned) — the biggest installed artifact

```text
task               policy         GiB       hit  miss/tok  MiB/tok tok/s vol  tok/s nv
--------------------------------------------------------------------------------------
synthetic:uniform: lru           1.00     9.04%    6.45 1401.33     0.03     3.27
synthetic:zipf:les lru           1.00    40.29%    4.24 1399.12     0.03     3.28
synthetic:task_aff lru           1.00    18.70%    5.77 1400.64     0.03     3.27
synthetic:temporal lru           1.00    66.21%    2.40 1397.27     0.03     3.28
synthetic:uniform: lru           2.00    18.90%    5.75 1400.63     0.03     3.27
synthetic:zipf:les lru           2.00    56.22%    3.11 1397.99     0.03     3.28
synthetic:task_aff lru           2.00    42.28%    4.09 1398.97     0.03     3.28
synthetic:temporal lru           2.00    73.89%    1.85 1396.73     0.03     3.28
synthetic:uniform: lru           4.00    37.86%    4.41 1399.28     0.03     3.28
synthetic:zipf:les lru           4.00    67.95%    2.27 1397.15     0.03     3.28
synthetic:task_aff lru           4.00    65.06%    2.48 1397.35     0.03     3.28
synthetic:temporal lru           4.00    77.97%    1.56 1396.44     0.03     3.28
synthetic:uniform: lru           6.00    51.21%    3.46 1398.34     0.03     3.28
synthetic:zipf:les lru           6.00    70.21%    2.11 1396.99     0.03     3.28
synthetic:task_aff lru           6.00    68.61%    2.22 1397.10     0.03     3.28
synthetic:temporal lru           6.00    77.97%    1.56 1396.44     0.03     3.28
synthetic:uniform: lru           8.00    56.64%    3.08 1397.95     0.03     3.28
synthetic:zipf:les lru           8.00    70.21%    2.11 1396.99     0.03     3.28
synthetic:task_aff lru           8.00    68.61%    2.22 1397.10     0.03     3.28
synthetic:temporal lru           8.00    77.97%    1.56 1396.44     0.03     3.28
synthetic:uniform: lru_affinity  1.00     9.04%    6.45 1401.33     0.03     3.27
synthetic:zipf:les lru_affinity  1.00    40.29%    4.24 1399.12     0.03     3.28
synthetic:task_aff lru_affinity  1.00    18.70%    5.77 1400.64     0.03     3.27
synthetic:temporal lru_affinity  1.00    66.21%    2.40 1397.27     0.03     3.28
synthetic:uniform: lru_affinity  2.00    18.90%    5.75 1400.63     0.03     3.27
synthetic:zipf:les lru_affinity  2.00    56.22%    3.11 1397.99     0.03     3.28
synthetic:task_aff lru_affinity  2.00    42.28%    4.09 1398.97     0.03     3.28
synthetic:temporal lru_affinity  2.00    73.89%    1.85 1396.73     0.03     3.28
synthetic:uniform: lru_affinity  4.00    37.86%    4.41 1399.28     0.03     3.28
synthetic:zipf:les lru_affinity  4.00    67.95%    2.27 1397.15     0.03     3.28
synthetic:task_aff lru_affinity  4.00    65.06%    2.48 1397.35     0.03     3.28
synthetic:temporal lru_affinity  4.00    77.97%    1.56 1396.44     0.03     3.28
synthetic:uniform: lru_affinity  6.00    51.21%    3.46 1398.34     0.03     3.28
synthetic:zipf:les lru_affinity  6.00    70.21%    2.11 1396.99     0.03     3.28
synthetic:task_aff lru_affinity  6.00    68.61%    2.22 1397.10     0.03     3.28
synthetic:temporal lru_affinity  6.00    77.97%    1.56 1396.44     0.03     3.28
synthetic:uniform: lru_affinity  8.00    56.64%    3.08 1397.95     0.03     3.28
synthetic:zipf:les lru_affinity  8.00    70.21%    2.11 1396.99     0.03     3.28
synthetic:task_aff lru_affinity  8.00    68.61%    2.22 1397.10     0.03     3.28
synthetic:temporal lru_affinity  8.00    77.97%    1.56 1396.44     0.03     3.28
synthetic:uniform: lru_hotset    1.00    10.15%    6.38 1401.26     0.03     3.27
synthetic:zipf:les lru_hotset    1.00    47.84%    3.72 1398.59     0.03     3.28
synthetic:task_aff lru_hotset    1.00    26.05%    5.26 1400.13     0.03     3.28
synthetic:temporal lru_hotset    1.00    68.93%    2.21 1397.09     0.03     3.28
synthetic:uniform: lru_hotset    2.00    21.36%    5.59 1400.47     0.03     3.28
synthetic:zipf:les lru_hotset    2.00    59.25%    2.91 1397.78     0.03     3.28
synthetic:task_aff lru_hotset    2.00    45.20%    3.90 1398.78     0.03     3.28
synthetic:temporal lru_hotset    2.00    75.11%    1.77 1396.65     0.03     3.28
synthetic:uniform: lru_hotset    4.00    37.64%    4.44 1399.31     0.03     3.28
synthetic:zipf:les lru_hotset    4.00    68.53%    2.24 1397.11     0.03     3.28
synthetic:task_aff lru_hotset    4.00    65.22%    2.47 1397.35     0.03     3.28
synthetic:temporal lru_hotset    4.00    77.97%    1.56 1396.44     0.03     3.28
synthetic:uniform: lru_hotset    6.00    51.07%    3.48 1398.36     0.03     3.28
synthetic:zipf:les lru_hotset    6.00    70.21%    2.11 1396.99     0.03     3.28
synthetic:task_aff lru_hotset    6.00    68.61%    2.22 1397.10     0.03     3.28
synthetic:temporal lru_hotset    6.00    77.97%    1.56 1396.44     0.03     3.28
synthetic:uniform: lru_hotset    8.00    56.64%    3.08 1397.95     0.03     3.28
synthetic:zipf:les lru_hotset    8.00    70.21%    2.11 1396.99     0.03     3.28
synthetic:task_aff lru_hotset    8.00    68.61%    2.22 1397.10     0.03     3.28
synthetic:temporal lru_hotset    8.00    77.97%    1.56 1396.44     0.03     3.28
```

Three things are visible without a calculator:

- `lru` and `lru_affinity` are **identical row for row**. With separate caches, no other task's block
  is ever in the set, so the affinity tie-break has nothing to prefer. This is the same result the
  2026-12-08 sweep reported, unchanged by this work.
- `lru_hotset` does move the hit rate, and the sign is not fixed. Gains are large where the budget is
  small and the routing is skewed; it also **loses** outright: gpt-oss `uniform` at 4 GiB −1.27 points,
  param2 `task_affine` at 1 GiB −4.90 points, qwen4 `uniform` at 4 GiB −0.22 points.
- The printed `MiB/tok` column moves by at most 1.0 % between `lru` and `lru_hotset` on any single row
  (the largest is gpt-oss `temporal` at 1 GiB: 1276.72 → 1264.28). `tok/s vol` is unchanged on every
  row of every table; `tok/s nv` moves by at most 0.04 tok/s, and on qwen4 not at all — every row
  there reads 3.27-3.28 whatever the rule.

### How much the hot set actually moves the hit rate

| profile | GiB | routing | LRU hit % | hot-set hit % | delta (points) |
| --- | --- | --- | --- | --- | --- |
| gpt-oss-20b | 1 | uniform | 0.00 | 4.13 | +4.13 |
| gpt-oss-20b | 1 | zipf | 0.00 | 17.22 | +17.22 |
| gpt-oss-20b | 1 | task_affine | 0.00 | 9.77 | +9.77 |
| gpt-oss-20b | 1 | temporal | 0.00 | 24.61 | +24.61 |
| gpt-oss-20b | 2 | uniform | 12.53 | 19.82 | +7.29 |
| gpt-oss-20b | 2 | zipf | 31.85 | 43.86 | +12.01 |
| gpt-oss-20b | 2 | task_affine | 29.98 | 43.51 | +13.53 |
| gpt-oss-20b | 2 | temporal | 62.92 | 65.72 | +2.80 |
| gpt-oss-20b | 4 | uniform | 38.80 | 37.53 | -1.27 |
| gpt-oss-20b | 4 | zipf | 62.03 | 65.23 | +3.21 |
| gpt-oss-20b | 4 | task_affine | 69.68 | 72.74 | +3.06 |
| gpt-oss-20b | 4 | temporal | 77.57 | 78.53 | +0.96 |
| gpt-oss-20b | 8 | uniform | 76.35 | 76.86 | +0.50 |
| gpt-oss-20b | 8 | zipf | 85.58 | 85.69 | +0.11 |
| gpt-oss-20b | 8 | task_affine | 86.87 | 86.77 | -0.10 |
| gpt-oss-20b | 8 | temporal | 88.53 | 88.66 | +0.13 |
| param2-17b-a2-4b-cpu | 1 | uniform | 9.05 | 6.86 | -2.19 |
| param2-17b-a2-4b-cpu | 1 | zipf | 26.15 | 29.82 | +3.67 |
| param2-17b-a2-4b-cpu | 1 | task_affine | 20.42 | 15.52 | -4.90 |
| param2-17b-a2-4b-cpu | 1 | temporal | 56.72 | 56.72 | +0.00 |
| param2-17b-a2-4b-cpu | 2 | uniform | 17.47 | 20.55 | +3.07 |
| param2-17b-a2-4b-cpu | 2 | zipf | 45.44 | 51.46 | +6.02 |
| param2-17b-a2-4b-cpu | 2 | task_affine | 36.42 | 46.52 | +10.10 |
| param2-17b-a2-4b-cpu | 2 | temporal | 68.58 | 71.51 | +2.93 |
| param2-17b-a2-4b-cpu | 4 | uniform | 39.53 | 41.07 | +1.54 |
| param2-17b-a2-4b-cpu | 4 | zipf | 67.63 | 69.52 | +1.89 |
| param2-17b-a2-4b-cpu | 4 | task_affine | 71.98 | 74.09 | +2.11 |
| param2-17b-a2-4b-cpu | 4 | temporal | 80.51 | 80.96 | +0.46 |
| param2-17b-a2-4b-cpu | 8 | uniform | 77.75 | 77.43 | -0.31 |
| param2-17b-a2-4b-cpu | 8 | zipf | 84.54 | 84.60 | +0.05 |
| param2-17b-a2-4b-cpu | 8 | task_affine | 84.41 | 84.44 | +0.03 |
| param2-17b-a2-4b-cpu | 8 | temporal | 86.41 | 86.41 | +0.00 |
| qwen4-35b-a3b-cpu | 1 | uniform | 9.04 | 10.15 | +1.11 |
| qwen4-35b-a3b-cpu | 1 | zipf | 40.29 | 47.84 | +7.55 |
| qwen4-35b-a3b-cpu | 1 | task_affine | 18.70 | 26.05 | +7.35 |
| qwen4-35b-a3b-cpu | 1 | temporal | 66.21 | 68.93 | +2.72 |
| qwen4-35b-a3b-cpu | 2 | uniform | 18.90 | 21.36 | +2.45 |
| qwen4-35b-a3b-cpu | 2 | zipf | 56.22 | 59.25 | +3.03 |
| qwen4-35b-a3b-cpu | 2 | task_affine | 42.28 | 45.20 | +2.92 |
| qwen4-35b-a3b-cpu | 2 | temporal | 73.89 | 75.11 | +1.22 |
| qwen4-35b-a3b-cpu | 4 | uniform | 37.86 | 37.64 | -0.22 |
| qwen4-35b-a3b-cpu | 4 | zipf | 67.95 | 68.53 | +0.57 |
| qwen4-35b-a3b-cpu | 4 | task_affine | 65.06 | 65.22 | +0.16 |
| qwen4-35b-a3b-cpu | 4 | temporal | 77.97 | 77.97 | +0.00 |
| qwen4-35b-a3b-cpu | 8 | uniform | 56.64 | 56.64 | +0.00 |
| qwen4-35b-a3b-cpu | 8 | zipf | 70.21 | 70.21 | +0.00 |
| qwen4-35b-a3b-cpu | 8 | task_affine | 68.61 | 68.61 | +0.00 |
| qwen4-35b-a3b-cpu | 8 | temporal | 77.97 | 77.97 | +0.00 |

### What the pin table holds

`hotset_pinned_blocks` is the simulator's own count of resident blocks that the usage table was
holding at the end of the replay; it is 0 for every non-hotset row.

| profile | GiB | pin budget per layer | blocks pinned at the end of the replay (one row per routing model) | implied experts per layer |
| --- | --- | --- | --- | --- |
| gpt-oss-20b | 1 | 21.3 MiB | 24 of 768 possible | 1.0 of 32 |
| gpt-oss-20b | 2 | 42.7 MiB | 72 of 768 possible | 3.0 of 32 |
| gpt-oss-20b | 4 | 85.3 MiB | 144 of 768 possible | 6.0 of 32 |
| gpt-oss-20b | 6 | 128.0 MiB | 240 of 768 possible | 10.0 of 32 |
| gpt-oss-20b | 8 | 170.7 MiB | 312 of 768 possible | 13.0 of 32 |
| param2-17b-a2-4b-cpu | 1 | 25.6 MiB | 60 of 1280 possible | 3.0 of 64 |
| param2-17b-a2-4b-cpu | 2 | 51.2 MiB | 131 of 1280 possible | 6.5 of 64 |
| param2-17b-a2-4b-cpu | 4 | 102.4 MiB | 282 of 1280 possible | 14.1 of 64 |
| param2-17b-a2-4b-cpu | 6 | 153.6 MiB | 413 of 1280 possible | 20.6 of 64 |
| param2-17b-a2-4b-cpu | 8 | 204.8 MiB | 540/560/564 of 1280 possible | 27.0/28.0/28.2 of 64 |
| qwen4-35b-a3b-cpu | 1 | 12.5 MiB | 567 of 10496 possible | 13.8 of 256 |
| qwen4-35b-a3b-cpu | 2 | 25.0 MiB | 1166 of 10496 possible | 28.4 of 256 |
| qwen4-35b-a3b-cpu | 4 | 50.0 MiB | 1886/2339/2341 of 10496 possible | 46.0/57.0/57.1 of 256 |
| qwen4-35b-a3b-cpu | 6 | 74.9 MiB | 1907/2777/3225/3524 of 10496 possible | 46.5/67.7/78.7/86.0 of 256 |
| qwen4-35b-a3b-cpu | 8 | 99.9 MiB | 1911/2800/3312/4092 of 10496 possible | 46.6/68.3/80.8/99.8 of 256 |

qwen4 is the interesting failure of the idea: at 4 GiB it pins ~46-57 experts of 256 **per layer** to
protect 50 % of the budget, which is a large slice of a top-8 router's choice set held hostage to a
warm-up prefix that may not represent the session. gpt-oss can only afford 6 of 32 at 4 GiB, because
its experts are 13.25 MB each.

## Results: one session, one cache (`--shared-cache`)

Four task-tagged traces contend for one resident set — the case where a learned hot set should shine,
because the block one task needs is exactly what another task's LRU would drop.

### gpt-oss-20b

```text
task               policy         GiB       hit  miss/tok  MiB/tok tok/s vol  tok/s nv
--------------------------------------------------------------------------------------
synthetic:uniform: lru           4.00    38.80%   30.94 1257.10     0.03     3.65
synthetic:zipf:les lru           4.00    63.33%   18.54 1244.70     0.03     3.69
synthetic:task_aff lru           4.00    71.06%   14.63 1240.79     0.03     3.70
synthetic:temporal lru           4.00    78.84%   10.70 1236.85     0.03     3.71
synthetic:uniform: lru           8.00    76.35%   11.96 1238.11     0.03     3.70
synthetic:zipf:les lru           8.00    92.48%    3.80 1229.96     0.03     3.73
synthetic:task_aff lru           8.00    93.70%    3.18 1229.34     0.03     3.73
synthetic:temporal lru           8.00    95.48%    2.29 1228.44     0.03     3.73
synthetic:uniform: lru_hotset    4.00    37.53%   31.59 1257.74     0.03     3.65
synthetic:zipf:les lru_hotset    4.00    64.83%   17.78 1243.94     0.03     3.69
synthetic:task_aff lru_hotset    4.00    66.89%   16.74 1242.90     0.03     3.69
synthetic:temporal lru_hotset    4.00    81.71%    9.25 1235.41     0.03     3.71
synthetic:uniform: lru_hotset    8.00    76.86%   11.70 1237.86     0.03     3.71
synthetic:zipf:les lru_hotset    8.00    92.64%    3.72 1229.88     0.03     3.73
synthetic:task_aff lru_hotset    8.00    93.51%    3.28 1229.44     0.03     3.73
synthetic:temporal lru_hotset    8.00    96.32%    1.86 1228.02     0.03     3.73
```

### param2-17b-a2-4b-cpu

```text
task               policy         GiB       hit  miss/tok  MiB/tok tok/s vol  tok/s nv
--------------------------------------------------------------------------------------
synthetic:uniform: lru           4.00    39.53%   26.18  452.56     0.09    10.14
synthetic:zipf:les lru           4.00    69.43%   13.22  439.60     0.09    10.43
synthetic:task_aff lru           4.00    73.89%   11.30  437.68     0.09    10.48
synthetic:temporal lru           4.00    82.55%    7.55  433.93     0.09    10.57
synthetic:uniform: lru           8.00    77.75%    9.63  436.01     0.09    10.52
synthetic:zipf:les lru           8.00    95.29%    2.04  428.42     0.10    10.71
synthetic:task_aff lru           8.00    95.22%    2.07  428.44     0.10    10.71
synthetic:temporal lru           8.00    96.74%    1.40  427.77     0.10    10.72
synthetic:uniform: lru_hotset    4.00    41.07%   25.54  451.91     0.09    10.15
synthetic:zipf:les lru_hotset    4.00    71.74%   12.24  438.61     0.09    10.46
synthetic:task_aff lru_hotset    4.00    72.24%   12.11  438.49     0.09    10.46
synthetic:temporal lru_hotset    4.00    84.99%    6.52  432.89     0.09    10.60
synthetic:uniform: lru_hotset    8.00    77.43%    9.77  436.14     0.09    10.52
synthetic:zipf:les lru_hotset    8.00    96.07%    1.71  428.09     0.10    10.71
synthetic:task_aff lru_hotset    8.00    95.72%    1.89  428.26     0.10    10.71
synthetic:temporal lru_hotset    8.00    97.90%    0.92  427.29     0.10    10.73
```

### qwen4-35b-a3b-cpu

```text
task               policy         GiB       hit  miss/tok  MiB/tok tok/s vol  tok/s nv
--------------------------------------------------------------------------------------
synthetic:uniform: lru           4.00    37.86%    4.41 1399.28     0.03     3.28
synthetic:zipf:les lru           4.00    73.73%    1.86 1396.74     0.03     3.28
synthetic:task_aff lru           4.00    71.00%    2.06 1396.93     0.03     3.28
synthetic:temporal lru           4.00    83.90%    1.14 1396.02     0.03     3.29
synthetic:uniform: lru           8.00    56.64%    3.08 1397.95     0.03     3.28
synthetic:zipf:les lru           8.00    94.42%    0.39 1395.27     0.03     3.29
synthetic:task_aff lru           8.00    94.12%    0.42 1395.29     0.03     3.29
synthetic:temporal lru           8.00    97.79%    0.16 1395.03     0.03     3.29
synthetic:uniform: lru_hotset    4.00    37.64%    4.44 1399.31     0.03     3.28
synthetic:zipf:les lru_hotset    4.00    77.09%    1.65 1396.52     0.03     3.28
synthetic:task_aff lru_hotset    4.00    62.75%    2.70 1397.57     0.03     3.28
synthetic:temporal lru_hotset    4.00    86.99%    0.94 1395.81     0.03     3.29
synthetic:uniform: lru_hotset    8.00    56.64%    3.08 1397.95     0.03     3.28
synthetic:zipf:les lru_hotset    8.00    94.60%    0.38 1395.26     0.03     3.29
synthetic:task_aff lru_hotset    8.00    94.63%    0.38 1395.26     0.03     3.29
synthetic:temporal lru_hotset    8.00    97.55%    0.18 1395.05     0.03     3.29
```

The hot set still wins `zipf` and `temporal` (qwen4 `zipf` at 4 GiB 73.73 → 77.09, +3.36; gpt-oss
`temporal` 78.84 → 81.71, +2.87) and still **loses** `task_affine` badly: gpt-oss 71.06 → 66.89,
qwen4 71.00 → 62.75, because a single merged pin table reserves space for the other tasks'
favourites. Byte paths again move by well under 1 %. Contention does not rescue the idea; it just changes which routing model the pin table
guesses wrong about.

## Router lookahead: what a predictor could ever know

Run as `--policies lru --capacities 1 --lookahead`. Each block below is one run's stdout: 16 trace
rows, then the aggregate by routing model, then by workload. The tool's own header states the caveat,
and it is not removable:

```text
ROUTER-LOOKAHEAD PREDICTABILITY. The same caveat applies: the routing of synthetic:*
rows was generated, so those shares are properties of the routing model. A row from a
capture is a measurement of the ids that run selected.
```

### gpt-oss-20b — chance for `uniform` is top-4 / 32 experts = 12.5 %

```text
task                         tok  lay  layer->layer  token->token
----------------------------------------------------------------
synthetic:uniform:document    64   24        12.62%        12.73%
synthetic:zipf:document-qa    64   24        28.72%        28.67%
synthetic:task_affine:docu    64   24        13.76%        27.61%
synthetic:temporal:documen    64   24        32.39%        58.02%
synthetic:uniform:lesson-p    64   24        12.40%        13.08%
synthetic:zipf:lesson-plan    64   24        28.14%        28.41%
synthetic:task_affine:less    64   24        13.30%        27.13%
synthetic:temporal:lesson-    64   24        25.05%        58.38%
synthetic:uniform:tamil-qa    64   24        12.92%        12.04%
synthetic:zipf:tamil-qa       64   24        28.04%        28.46%
synthetic:task_affine:tami    64   24        12.48%        27.13%
synthetic:temporal:tamil-q    64   24        32.25%        58.09%
synthetic:uniform:code-hel    64   24        12.50%        12.80%
synthetic:zipf:code-help      64   24        28.63%        28.84%
synthetic:task_affine:code    64   24        12.28%        27.61%
synthetic:temporal:code-he    64   24        28.33%        58.00%

routing model               layer->layer  token->token
-----------------------------------------------------
task_affine                       12.95%        27.37%
temporal                          29.50%        58.12%
uniform                           12.61%        12.66%
zipf                              28.38%        28.59%

workload                    layer->layer  token->token
-----------------------------------------------------
code-help                         20.44%        31.81%
document-qa                       21.87%        31.76%
lesson-plan                       19.72%        31.75%
tamil-qa                          21.42%        31.43%
```

### param2-17b-a2-4b-cpu — chance for `uniform` is top-6 / 64 experts = 9.375 %

```text
task                         tok  lay  layer->layer  token->token
----------------------------------------------------------------
synthetic:uniform:document    64   20         9.42%         9.19%
synthetic:zipf:document-qa    64   20        27.71%        27.18%
synthetic:task_affine:docu    64   20         9.31%        20.45%
synthetic:temporal:documen    64   20        24.95%        58.45%
synthetic:uniform:lesson-p    64   20         9.02%         9.23%
synthetic:zipf:lesson-plan    64   20        27.25%        26.56%
synthetic:task_affine:less    64   20         9.11%        20.42%
synthetic:temporal:lesson-    64   20        27.12%        57.16%
synthetic:uniform:tamil-qa    64   20         8.90%         8.74%
synthetic:zipf:tamil-qa       64   20        27.43%        27.58%
synthetic:task_affine:tami    64   20         9.50%        20.74%
synthetic:temporal:tamil-q    64   20        24.55%        58.32%
synthetic:uniform:code-hel    64   20         9.65%         9.43%
synthetic:zipf:code-help      64   20        27.37%        28.08%
synthetic:task_affine:code    64   20         8.10%        20.17%
synthetic:temporal:code-he    64   20        27.40%        57.62%

routing model               layer->layer  token->token
-----------------------------------------------------
task_affine                        9.00%        20.45%
temporal                          26.00%        57.89%
uniform                            9.24%         9.15%
zipf                              27.44%        27.35%

workload                    layer->layer  token->token
-----------------------------------------------------
code-help                         18.13%        28.83%
document-qa                       17.85%        28.82%
lesson-plan                       18.13%        28.34%
tamil-qa                          17.59%        28.85%
```

### qwen4-35b-a3b-cpu — chance for `uniform` is top-8 / 256 experts = 3.125 %

```text
task                         tok  lay  layer->layer  token->token
----------------------------------------------------------------
synthetic:uniform:document    64   41         3.09%         3.17%
synthetic:zipf:document-qa    64   41        20.38%        20.08%
synthetic:task_affine:docu    64   41         3.15%         7.06%
synthetic:temporal:documen    64   41        21.69%        55.38%
synthetic:uniform:lesson-p    64   41         3.17%         3.27%
synthetic:zipf:lesson-plan    64   41        19.97%        19.84%
synthetic:task_affine:less    64   41         3.13%         7.05%
synthetic:temporal:lesson-    64   41        22.71%        55.01%
synthetic:uniform:tamil-qa    64   41         3.16%         3.04%
synthetic:zipf:tamil-qa       64   41        20.67%        20.38%
synthetic:task_affine:tami    64   41         3.01%         6.84%
synthetic:temporal:tamil-q    64   41        19.94%        55.69%
synthetic:uniform:code-hel    64   41         2.81%         3.01%
synthetic:zipf:code-help      64   41        20.38%        19.90%
synthetic:task_affine:code    64   41         3.05%         7.44%
synthetic:temporal:code-he    64   41        22.93%        54.81%

routing model               layer->layer  token->token
-----------------------------------------------------
task_affine                        3.08%         7.10%
temporal                          21.82%        55.22%
uniform                            3.06%         3.12%
zipf                              20.35%        20.05%

workload                    layer->layer  token->token
-----------------------------------------------------
code-help                         12.29%        21.29%
document-qa                       12.08%        21.42%
lesson-plan                       12.25%        21.29%
tamil-qa                          11.70%        21.49%
```

Sanity check passes: `uniform` lands on the chance rate for all three profiles (12.61/12.66 against
12.5; 9.24/9.15 against 9.375; 3.06/3.12 against 3.125), so the two axes are computed correctly.

Interpretation, with the honest caveat attached:

- The **cross-layer** axis is nearly worthless even under the most favourable model: 21.82 % for
  qwen4, 26.00 % for param2, 29.50 % for gpt-oss. A lookahead that prefetches layer *N+1*'s experts
  from layer *N*'s would miss 3-5 times out of 4, and those bytes are inside an 88-96 % routed stack,
  so a miss costs full stride.
- The **cross-token** axis looks better (55-58 % under `temporal`), but that number is **imposed by
  the synthesiser**, not discovered: `temporal` is built with a 0.5 stickiness parameter, so ~50 %
  carry-over is the input, and the measured 55-58 % is carry-over plus chance. Likewise `zipf`'s
  cross-layer predictability comes from reusing one weight profile across all layers. No router was
  measured to produce either number.
- Per workload the pooled ceilings are 11.7-21.9 % cross-layer and 21.3-31.8 % cross-token. Any real
  predictor would hit strictly less than a ceiling that is partly an artefact of the generator.

So the lookahead does not supply the missing argument for expert leasing either: within the model
family that is most favourable to caching, two thirds to four fifths of next-step expert bytes are
still unpredictable.

## Reading the tool's MiB/token column honestly

`CacheStats.tokens` counts **layer events**, not generated tokens: gpt-oss at 64 generated tokens ×
24 MoE layers reports `tokens = 1536`. So `hit`, `miss/tok` and the modelled miss bytes are per
layer visit, while `fixed_bytes_per_token` (the unleaseable floor) is per generated token, and the
printed `MiB/tok` adds the two. Those numbers are left exactly as the tool prints them, per the brief.

Correcting the denominator is arithmetic — `floor + n_layers × per-layer-event miss bytes` — and the
result is a modelled byte path per generated token. The two "(tool)" columns are the simulator's
`model_miss_bytes_per_token` in MiB, which is per layer visit; `LRU MiB/token` and
`hot-set MiB/token` are the corrected per-generated-token paths; the last column is the corrected
hot-set path as a share of the measured whole-layer stream.

| profile | GiB | routing | LRU miss/tok (tool) | hot-set miss/tok (tool) | LRU MiB/token | hot-set MiB/token | hot-set saving | saving % | LRU tok/s (warm) | hot-set tok/s (warm) | vs whole-layer stream |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gpt-oss-20b | 1 | uniform | 50.56 | 48.47 | 2439.7 | 2389.5 | 50.2 | 2.06 % | 1.88 | 1.92 | 22.3 % |
| gpt-oss-20b | 1 | zipf | 50.56 | 41.86 | 2439.7 | 2230.7 | 209.0 | 8.57 % | 1.88 | 2.06 | 22.3 % |
| gpt-oss-20b | 1 | task_affine | 50.56 | 45.62 | 2439.7 | 2321.2 | 118.5 | 4.86 % | 1.88 | 1.98 | 22.3 % |
| gpt-oss-20b | 1 | temporal | 50.56 | 38.12 | 2439.7 | 2141.1 | 298.6 | 12.24 % | 1.88 | 2.14 | 22.3 % |
| gpt-oss-20b | 4 | uniform | 30.94 | 31.59 | 1968.8 | 1984.2 | -15.4 | -0.78 % | 2.33 | 2.31 | 18.0 % |
| gpt-oss-20b | 4 | zipf | 19.20 | 17.58 | 1687.0 | 1648.1 | 38.9 | 2.31 % | 2.72 | 2.78 | 15.4 % |
| gpt-oss-20b | 4 | task_affine | 15.33 | 13.78 | 1594.2 | 1557.0 | 37.1 | 2.33 % | 2.88 | 2.95 | 14.6 % |
| gpt-oss-20b | 4 | temporal | 11.34 | 10.85 | 1498.4 | 1486.7 | 11.7 | 0.78 % | 3.06 | 3.09 | 13.7 % |
| param2-17b-a2-4b-cpu | 1 | uniform | 39.36 | 40.32 | 1213.7 | 1232.7 | -19.0 | -1.57 % | 3.78 | 3.72 | 12.6 % |
| param2-17b-a2-4b-cpu | 1 | zipf | 31.93 | 30.36 | 1065.1 | 1033.7 | 31.4 | 2.95 % | 4.31 | 4.44 | 11.0 % |
| param2-17b-a2-4b-cpu | 1 | task_affine | 34.45 | 36.57 | 1115.4 | 1157.9 | -42.5 | -3.81 % | 4.11 | 3.96 | 11.5 % |
| param2-17b-a2-4b-cpu | 1 | temporal | 18.73 | 18.73 | 801.1 | 801.1 | 0.0 | 0.00 % | 5.73 | 5.73 | 8.3 % |
| param2-17b-a2-4b-cpu | 4 | uniform | 26.18 | 25.54 | 950.1 | 937.2 | 12.9 | 1.35 % | 4.83 | 4.89 | 9.8 % |
| param2-17b-a2-4b-cpu | 4 | zipf | 14.00 | 13.20 | 706.3 | 690.4 | 16.0 | 2.26 % | 6.49 | 6.64 | 7.3 % |
| param2-17b-a2-4b-cpu | 4 | task_affine | 12.14 | 11.23 | 669.1 | 651.0 | 18.1 | 2.71 % | 6.85 | 7.05 | 6.9 % |
| param2-17b-a2-4b-cpu | 4 | temporal | 8.44 | 8.24 | 595.1 | 591.3 | 3.9 | 0.65 % | 7.71 | 7.76 | 6.2 % |
| qwen4-35b-a3b-cpu | 1 | uniform | 6.45 | 6.38 | 1659.5 | 1656.6 | 2.9 | 0.18 % | 2.76 | 2.77 | 15.5 % |
| qwen4-35b-a3b-cpu | 1 | zipf | 4.24 | 3.72 | 1568.8 | 1547.3 | 21.5 | 1.37 % | 2.92 | 2.96 | 14.7 % |
| qwen4-35b-a3b-cpu | 1 | task_affine | 5.77 | 5.26 | 1631.3 | 1610.5 | 20.8 | 1.28 % | 2.81 | 2.85 | 15.2 % |
| qwen4-35b-a3b-cpu | 1 | temporal | 2.40 | 2.21 | 1493.2 | 1485.5 | 7.6 | 0.51 % | 3.07 | 3.09 | 13.9 % |
| qwen4-35b-a3b-cpu | 4 | uniform | 4.41 | 4.44 | 1575.6 | 1576.9 | -1.4 | -0.09 % | 2.91 | 2.91 | 14.7 % |
| qwen4-35b-a3b-cpu | 4 | zipf | 2.27 | 2.24 | 1488.1 | 1486.7 | 1.4 | 0.09 % | 3.08 | 3.09 | 13.9 % |
| qwen4-35b-a3b-cpu | 4 | task_affine | 2.48 | 2.47 | 1496.5 | 1496.2 | 0.3 | 0.02 % | 3.07 | 3.07 | 14.0 % |
| qwen4-35b-a3b-cpu | 4 | temporal | 1.56 | 1.56 | 1459.0 | 1459.0 | 0.0 | 0.00 % | 3.14 | 3.14 | 13.6 % |

After the correction the hot set saves 0.02-2.33 % of the per-token byte path at 4 GiB (qwen4: 0.02 %
on `task_affine`, 0.09 % on `zipf`; gpt-oss: 2.31 % on `zipf`), and it *lengthens* the path on 6 of the
24 rows shown. The derived warm ceiling moves by ≤ 0.07 tok/s on gpt-oss, ≤ 0.20 on param2 and 0.00-0.01
on qwen4 at 4 GiB; at 1 GiB, where a pin actually matters, up to 0.26 — and at 1 GiB the budget is
below what either MoE profile can serve with anyway.

And the bound that decides the question. The `perfect-cache floor MiB/token` column is the byte path of
a **perfect** expert cache — every routed expert resident, zero expert misses — and it is measured, not
modelled, because it is only the per-layer non-expert bytes (attention, router, norms) of the
installed GGUFs. It is an arithmetic bound, not a configuration: keeping every gpt-oss expert resident
would need 9,707 MiB of RAM on a host that already needs an 11,264 MiB window for the same model:

| profile | whole-layer stream MiB/token | perfect-cache floor MiB/token | top-k expert demand MiB/token | 4 GiB LRU MiB/token | 4 GiB hot-set MiB/token | hot-set path as a share of the stream | floor warm ceiling tok/s | 4 GiB hot-set warm ceiling tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gpt-oss-20b | 10933.5 | 1226.2 | 1213.4 | 1687.0 | 1648.1 | 15.1 % | 3.74 | 2.78 |
| param2-17b-a2-4b-cpu | 9660.4 | 426.4 | 865.7 | 706.3 | 690.4 | 7.1 % | 10.76 | 6.64 |
| qwen4-35b-a3b-cpu | 10706.9 | 1394.9 | 291.0 | 1488.1 | 1486.7 | 13.9 % | 3.29 | 3.09 |

Even with an infinitely good cache, the perfect-cache floor alone caps warm-NVMe decode at 3.74 tok/s
for gpt-oss and 3.29 tok/s for qwen4 — 10.76 tok/s for param2, the best case of the three — where the
machine already measures **14.40 tok/s** with the window at or above the stream. That floor is
11.2 % of the stream on gpt-oss, 13.0 % on qwen4 and 4.4 % on param2, and no eviction rule can shrink
it, because it contains no expert bytes at all.

## Difference against the current whole-layer lease

Today's path streams whole layer shards through an 11,264 MiB mmap window. Expert-range leasing would
replace "the whole layer's 238-278 MiB shard" with "top-k experts at `stride` each, plus the layer's
non-expert bytes". Concretely, from the measured geometry:

| profile | whole-layer stream MiB/token | unleaseable MiB/token | top-k expert demand MiB/token | 4 GiB hot-set byte path MiB/token | expert share of the stream |
| --- | --- | --- | --- | --- | --- |
| gpt-oss-20b | 10,933.5 | 1,226.2 | 1,213.4 | 1,648.1 | 88.8 % |
| param2-17b-a2-4b-cpu | 9,660.4 | 426.4 | 865.7 | 690.4 | 95.6 % |
| qwen4-35b-a3b-cpu | 10,706.9 | 1,394.9 | 291.0 | 1,486.7 | 87.0 % |

The gain is a **resident-set** gain, not a bandwidth gain: qwen4's window could shrink from 10.7 GiB of
shards to ~1.5 GiB of floor plus cache. On throughput the leasing story is unchanged by this work —
the window already covers the stream in the admitted configuration for both MoE profiles, so there is
no cold-byte path left for a cache to shorten; and gpt-oss additionally pays a 3,200 B misalignment
tax per lease at 4 KiB granularity, which the pin table cannot fix.

## Go / no-go for C++ expert-range leasing

**NO-GO on throughput. The 2026-12-08 no-go stands, unchanged by the hot-set result. Conditional go
on footprint only, still gated on a live MoE capture — and that gate is now the whole decision.**

Reasons, in the order they bind:

1. **The floor dominates and the hot set cannot touch it.** At 4 GiB the learned hot set moves the
   modelled per-token byte path by ≤ 2.31 % (≤ 0.09 % on the biggest artifact, qwen4-35b-a3b-cpu); in
   the tool's own printed columns no row changes by more than 1.0 % and no `tok/s` ceiling moves by
   more than 0.04. A perfect cache — the upper bound of every possible
   eviction rule — still needs 1,226-1,395 MiB/token that cannot be leased away on gpt-oss and qwen4,
   which is 3.74/3.29 tok/s on warm NVMe against the 14.40 tok/s already measured. Renting expert
   ranges cannot make a resident byte faster to read; it can only make fewer bytes resident.
2. **The gain is not robust.** The hot set loses on `uniform` (the no-locality control, −1.27 points on
   gpt-oss at 4 GiB) and loses on `task_affine` under shared caching (−8.25 points on qwen4), i.e. in
   the two cases that most resemble a mixed session. Pinning 46-57 of 256 experts per layer to protect
   half a budget is a bet on the warm-up prefix, and the prefix is synthesised here.
3. **Lookahead closes the prefetch alternative.** Best-case cross-layer predictability is 21.8 % on
   qwen4 and 29.5 % on gpt-oss, and the cross-token figure that looks good (55-58 %) is an artefact of
   the `temporal` model's own 0.5 stickiness input, not a property of any router. A lease driven by
   prediction would miss often enough to pay full stride on the misses.
4. **Implementation cost is unchanged and one profile still blocks it**: gpt-oss's 13,253,760 B stride
   is not page aligned, so an expert cannot be expressed as a page-aligned mapping; qwen4's stride
   varies across four byte sizes with depth, so the lease table is per layer, not per model.
5. **What would change the answer** is a measurement, not a policy: one live MoE capture from a host
   with room to load gpt-oss or qwen4. If a real router's hot set per layer fits inside a few hundred
   MiB and stays stable across turns, item 1's floor is the only number that matters and this becomes a
   memory-feature decision worth taking — param2 and qwen4, both page aligned, would lease cleanly.
   Until then the recorder (`LLAMA_LITERESIDENT_EXPERT_TRACE`) stays as the instrument, and the C++
   lease path stays unimplemented.
