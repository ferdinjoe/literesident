<!-- This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
     email: ferdinjoe@gmail.com for any enquiry. -->

# Licence review: Colibri, Magnitude, the llama.cpp fork, and the registered model artefacts

Written **2026-12-12** (UTC). Read-only review; no installer, package, script or binary from any
third-party project was downloaded, unpacked or executed. Only documentation and licence texts were
fetched over HTTPS, and only files already inside this repository were read.

**This document is a technical summary, not legal advice.** It records what a licence file says at a
pinned commit and what that implies for four concrete engineering actions. Nothing here has been
reviewed by counsel, and several entries are explicitly marked UNVERIFIED rather than assumed.

---

## 0. Headline

| Artefact | Licence actually found | Confidence |
| --- | --- | --- |
| Colibri (`JustVugg/colibri`) | Apache-2.0 (unmodified), `Copyright 2026 Vincenzo Fornaro` | High — LICENSE, NOTICE, README and `THIRD_PARTY_NOTICES.md` all read at one commit |
| Magnitude (`magnitudedev/magnitude`) | Apache-2.0 (unmodified), `Copyright 2026 Magnitude AI Inc.` | High for the code grant; Medium overall — no NOTICE file exists, so bundled third-party terms are unenumerated |
| llama.cpp fork (`.scratch/llama.cpp`) | MIT, upstream notice unmodified at the pinned commit | High — read the local file, verified against git |
| LiteResident itself | **No licence. No LICENSE file exists anywhere in the repo.** | High |
| 13 of 17 registered models | Apache-2.0 or MIT | High for the Qwen/Mistral/DeepSeek/Phi/Gemma rows |
| `llama3.1:8b-instruct-q6` | Meta Llama 3.1 Community License (2024-07-23) | Medium — public copy only; the vendor file on HF is gated |
| `nemotron-mini:4b` | **Conflicting NVIDIA terms, unread** | Low — UNVERIFIED |
| `mashriram/sarvam-1:latest` | **Sarvam AI Research License — non-commercial only** | High — agreement text read |
| `twil-8b-cpu` | **webAI Non-Commercial License ver. 1.0 — non-commercial research and educational use only** | High — `LICENSE.md` (4,383 B) read from the same HF repo the blob was pulled from |

Both candidate engines are permissively licensed. Neither is AGPL, neither has a network-use clause,
and neither uses a source-available/non-commercial licence. The licence risk in this project is **not**
in the engines; it is in three places: the missing licence for LiteResident's own code, the Llama,
Sarvam and webAI weight trees physically present under `data/runtime_shards/` — the last added on
2026-12-12, and the only one whose licence is both non-commercial and fully read — and the NVIDIA model
whose governing agreement could not be identified.

---

## 1. Provenance record — exactly what was read, where, and when

All reads are dated **2026-12-12**.

| # | Item | Source read | Pin / page identity |
| --- | --- | --- | --- |
| 1 | Colibri repo existence | `https://api.github.com/repos/JustVugg/colibri` | `id 1286080397`, `private: false`, not archived, `full_name "JustVugg/colibri"`, `license` object present, default branch `main`, `pushed_at 2026-12-11T11:40:27Z`, description `"A hierarchical inference engine for frontier MoE models"` |
| 2 | Colibri commit | `.../commits/main` | `3f367b9bd0b426db1856948c0df94219e1b1a0b7`, committed `2026-12-06T22:20:41Z`, author Vincenzo Fornaro, subject `Merge pull request #3286 from JustVugg/dev`, parents `2a89b1db88c2dac71d365c11385522da45e2e3b3` + `4ef6dc7c3dd425964d14d1f8e4591f81d16d0ff0` |
| 3 | Colibri LICENSE | `raw.githubusercontent.com/JustVugg/colibri/3f367b9b…/LICENSE` | Apache License, Version 2.0, January 2004; **no added or modified clauses**; copyright line `Copyright 2026 Vincenzo Fornaro`; blob SHA `17303f1b8e08ef6280318dd81dc418e8c5bfd340` |
| 4 | Colibri NOTICE | `…/3f367b9b…/NOTICE` | Full text: `Copyright 2026 Vincenzo Fornaro. Licensed under Apache License, Version 2.0. See THIRD_PARTY_NOTICES.md for bundled components and their licenses.` |
| 5 | Colibri THIRD_PARTY_NOTICES.md | `…/3f367b9b…/THIRD_PARTY_NOTICES.md` | ds4 — MIT; ggml — MIT; DeepSeek — MIT; vLLM — *"No code vendored; unmodified checkout used as oracle"*; Swiftlet — Apache-2.0; DeepGEMM — MIT (Copyright 2025 DeepSeek); NVIDIA CUTLASS / CuTe — BSD-3-Clause |
| 6 | Colibri README | `…/3f367b9b…/README.md` | License section, verbatim: *"Apache 2.0, Copyright 2026 Vincenzo Fornaro. See [LICENSE](LICENSE) and [NOTICE](NOTICE)."* Also *"colibri is free and open source"* and *"Each model keeps the licence its authors gave it (GLM-5.2 weights are released by Z.ai under MIT; Qwen-Image-2.1 is for non-commercial use only)"* |
| 7 | Colibri root file list | `…/contents/?ref=3f367b9b…` | `LICENSE` and `NOTICE` and `THIRD_PARTY_NOTICES.md` all exist at root; no `COPYING`. Tree contains `c/`, `colibri/`, `desktop/`, `ui/`, `docker/`, `site/`, `START-HERE.bat`, and 11 translated READMEs |
| 8 | Magnitude repo existence | `https://api.github.com/repos/magnitudedev/magnitude` | `id 1267145484`, `private: false`, `full_name "magnitudedev/magnitude"`, `license.key "apache-2.0"`, description: an open source inference engine, default branch `main`, `pushed_at 2026-12-11T23:56:50Z` |
| 9 | Magnitude commit | `.../commits/main` | `7b6ee6945995776aa16ea17b6eebad8363e3d0fc`, committed `2026-12-11T23:25:20Z`, author `github-actions[bot]`, subject `Version Packages (#521)`, parent `e0cf574ff451e90b679e3597a5f67e725d2035d5`. **Caveat:** this is an automated release commit, so it is a weak pin; a version tag should be pinned instead |
| 10 | Magnitude LICENSE | `raw.githubusercontent.com/magnitudedev/magnitude/7b6ee694…/LICENSE` | Apache License, Version 2.0, January 2004; **no added or modified clauses**; copyright line `Copyright 2026 Magnitude AI Inc.`; blob SHA `334d9b89cc24d372ee771cdabb54f55fae574bad` |
| 11 | Magnitude README | `…/7b6ee694…/README.md` | States *"Apache 2.0"* and *"100% free"*; confirms kernel autotuning, a speculative drafter, and CPU support. **Does not mention a quantized KV cache** |
| 12 | Magnitude root file list | `…/contents/?ref=7b6ee694…` | `LICENSE` exists. **No `NOTICE`, no `THIRD_PARTY_NOTICES`, no `COPYING` at root.** Tree is a Bun/TypeScript monorepo plus Rust: `cli/`, `desktop/`, `web/`, `inference/`, `integrations/`, `packages/`, `packaging/`, `patches/`, `rust-toolchain.toml` |
| 13 | Magnitude `patches/` | `…/contents/patches?ref=7b6ee694…` | Three third-party package patches: `@changesets/assemble-release-plan`, `@effect-atom/atom`, `just-git` |
| 14 | Magnitude `docs/` | directory listing at the same ref | `faq.mdx`, `get-started.mdx`, `hardware.mdx`, `models.mdx`, `reference.mdx`, `introduction.mdx`, `troubleshooting.mdx`, `api/`, `installation/`, `integrations/`, `reference/`. No file names architecture, autotuning, speculation, KV cache or prefix cache |
| 15 | llama.cpp fork LICENSE | `D:\QwenCPU\.scratch\llama.cpp\LICENSE` (authoritative local copy) | MIT; `Copyright (c) 2023-2026 The ggml authors`; both condition sentences present ("included in all copies or substantial portions"), full warranty disclaimer |
| 16 | llama.cpp fork identity | `git` in that checkout | `HEAD = 115deee8ecfbbacb1ab8a6137b62aac1f2f0724d`; `origin https://github.com/ggml-org/llama.cpp.git`; commit subject `metal : keep ADD chain fusion independent of batch size (#33217)`, dated `Sat Nov 28 17:42:15 2026 +0200`. `LICENSE` blob at HEAD = `e7dca554bcb802f98408383a864404e3aa4eacca`; `git status` shows LICENSE and AUTHORS **unmodified**, so the local file *is* upstream's file at the pinned commit |
| 17 | Pin agreement | `scripts/build_sharded_llama_cpp.py:15`, `native/llama-cpp-sharding.patch:1`, `docs/model_sharding.md:126` | All three state the same commit `115deee8ecfbbacb1ab8a6137b62aac1f2f0724d`; the build script refuses a checkout at any other HEAD and refuses a dirty tree, and the patch's own base-commit marker is verified before it is applied. **The pins agree; this review used that pin, not `latest`** |
| 18 | Model rows | Hugging Face metadata + card text; URLs in §4 | read 2026-12-12 |
| 19 | Python dependency licences | `D:\QwenCPU\.venv\Lib\site-packages\*.dist-info\METADATA` | read 2026-12-12 (installed wheels, not PyPI pages) |
| 20 | TwIL-8B licence text | `huggingface.co/webAI-Official/TwIL-8B/raw/main/LICENSE.md` | 4,383 B, full text read 2026-12-12. `webAI Non-Commercial License ver. 1.0`; §3.1 redistribution, §3.2 derivative terms, §3.3 non-commercial-only with the definition quoted in §4, §3.5 webAI, Inc. trademarks. The same repo API lists `apache-2.0-LICENSE.txt` (11,358 B) and names `ibm-granite/granite-4.2-8b` as `base_model` |
| 21 | TwIL-8B blob identity | `TwIL-8B-Q4_K_M-balanced.gguf` LFS pointer from that repo's `siblings` | SHA-256 `17bda82d2608ca61b6aca48394f212349ef1515d0d9a2e6edee06619152faa0e` at 5,347,917,568 B — **equal byte-for-byte to the Ollama blob** `D:\AI\Models\Ollama\blobs\sha256-17bda82d…`, so §4's row attaches to the exact file this machine serves |

### Falsified premises worth recording

- The brief described Colibri as *"pure-C"* — the README does say "Pure C", so that part holds.
- The brief described Colibri as a **CPU-only** engine. That is **not** what the repository presents:
  its root tree carries `GPU_BACKENDS.md` and `docs/` contains `cuda.md`, `metal.md`, `vulkan.md`,
  `xdna.md`, `gpu-parity.md` and several Metal perf reports. `docs/engine_benchmark_plan.md:174-179`
  already flags this contradiction; it is unresolved, and it is a *technical* mismatch, not a licence one.
- The brief attributed a *"quantized KV cache"* to Magnitude. **Not found** in its README at the pinned
  commit. Recorded as UNVERIFIED rather than accepted.
- The brief described Colibri as having a learned hot-set file `.coli_usage` and a `coli serve` command.
  Both confirmed: `docs/routing-telemetry.md` describes `.coli_usage` as routing history stored as
  "sparse" text records of layer, expert and count, consumed by `PIN=auto`; `coli serve` is a documented command.
- No file in this repository contains code copied from either engine. The only references are
  prose and an HTTP client: `src/literesident/performance/engines.py`, `src/literesident/models/external_engine.py`,
  `docs/engine_benchmark_plan.md`. Both modules state in their own docstrings that they never install,
  download or execute a third-party binary.

---

## 2. Per-artefact table — the two engines

| Field | Colibri | Magnitude |
| --- | --- | --- |
| **Licence + version** | Apache License 2.0 (01/2024 text, unmodified) | Apache License 2.0 (unmodified) |
| **Licensor / copyright** | `Copyright 2026 Vincenzo Fornaro` | `Copyright 2026 Magnitude AI Inc.` |
| **Commercial use** | Permitted, royalty-free, worldwide, irrevocable (§2), incl. sell/sublicense | Same grant |
| **Redistribution / bundling** | Permitted if you (a) ship the Apache-2.0 text, (b) keep `NOTICE`, (c) mark modified files, (d) keep attribution notices in the files. Colibri additionally asks you to carry `THIRD_PARTY_NOTICES.md` | Permitted under the same §4 conditions; there is **no NOTICE file**, so you must enumerate its dependencies yourself before shipping |
| **Copyleft / weak copyleft** | None. Bundled CUTLASS is BSD-3; bundled ggml/DeepGEMM are MIT; vLLM is explicitly *not* vendored | None found; unverifiable because no notices file exists |
| **Network-use (AGPL-style) obligations** | **None.** No AGPL, no SSPL, no "server use = distribution" clause | **None** |
| **Patent terms** | §3 patent grant from contributors, terminated on your patent assertion (§3 third paragraph) | Same |
| **Attribution requirement** | Keep `NOTICE` verbatim; keep the "Copyright 2026 Vincenzo Fornaro" header style in copies; §6 gives no right to use the licensor's trade names/trademarks | Keep the LICENSE; same §6 restriction; the project name "Magnitude" is a trademark of Magnitude AI Inc. — do not name your product after it |
| **What it forbids** | Nothing beyond standard §4 mechanics + no warranty/liable (§7) + no trademark endorsement (§6). Warranties are disclaimed | Same |
| **Non-commercial carve-outs** | None in the code licence. **But** its README notes shipped *models* keep their own licences, including *"Qwen-Image-2.1 is for non-commercial use only"* — relevant if you copy its model roster into a product | None found in README |
| **Source read + date** | `github.com/JustVugg/colibri` at `3f367b9b…`, LICENSE/NOTICE/THIRD_PARTY_NOTICES/README, read 2026-12-12 | `github.com/magnitudedev/magnitude` at `7b6ee694…`, LICENSE/README/dir listings, read 2026-12-12 |

---

## 3. Per-artefact table — the native runtime and this repository's own code

| Artefact | Licence + version | Commercial | Redistribute / bundle | Copyleft or network obligation | Attribution | What it forbids / requires | Source + date |
| --- | --- | --- | --- | --- | --- | --- | --- |
| llama.cpp upstream at `115deee8` | **MIT** | Yes | Yes, incl. sell | None | **Must keep** "The above copyright notice and this permission notice … in all copies or substantial portions of the Software" | No warranty. Provided "AS IS" | `D:\QwenCPU\.scratch\llama.cpp\LICENSE`, blob `e7dca554bcb802f98408383a864404e3aa4eacca`, read 2026-12-12 |
| The sharding modification on top of it | **MIT (as a derivative), but the *addition* is unlicensed** | Assumed yes — see risk | The patch ships inside the sdist (`MANIFEST.in`: `recursive-include native *.patch`) | None from upstream | Upstream notice is *not* carried next to the patch file | 1,046 added lines across 13 files (`git apply --stat`), incl. a new exported C API `ggml_shard_*` in `ggml/include/ggml-backend.h`. The patch text contains **no SPDX header, no copyright line and no licence statement** | `native/llama-cpp-sharding.patch` head, `scripts/build_sharded_llama_cpp.py:15`, read 2026-12-12 |
| Uncommitted fork edits | Same gap, worse | — | — | — | — | `git status` shows 16 modified files plus two untracked new source files (`src/llama-expert-trace.cpp/.h`) living only in this working tree | `git status` in `.scratch/llama.cpp`, read 2026-12-12 |
| Bundled 3rd-party texts inside the fork | `licenses/LICENSE-jsonhpp` (MIT), `gguf-py/LICENSE` (MIT, "Copyright (c) 2023 Georgi Gerganov") | Yes | Must travel with the built binary if the linked code ships | None | Keep both | Any `llama-server.exe` you ship is a substantial portion → the MIT notice must be in the product | fork tree listing, read 2026-12-12 |
| **LiteResident / `literesident` package** | **NONE.** No `LICENSE`, `LICENCE` or `COPYING` file exists (searched repo, excluding `.venv`/`.git`); `pyproject.toml` has no `license` field or licence classifier; the built `literesident-0.1.0.dist-info/METADATA` carries no `License` header | **Undetermined** — absent an express grant, use/redistribution defaults to "all rights reserved" for third parties, and even for an OEM you cannot demonstrate authority to grant downstream rights | Cannot be licensed onward by anyone but the copyright holders | — | — | This is the single blocking gap for any OEM deal: a permissive upstream (MIT + Apache-2.0) is fine, but *your* contribution has no terms attached | repo listing, `pyproject.toml`, `.venv` metadata, read 2026-12-12 |
| Python runtime deps (from installed wheels) | MIT: fastapi, pydantic, pydantic-core, pyyaml, anyio, h11, annotated-types/-doc, iniconfig, pytest, ruff. BSD-3: uvicorn, starlette, httpx, httpcore, idna, click, colorama, psutil, pypdf, python-dotenv. BSD-2: pygments. **MPL-2.0: certifi.** Apache-2.0: python-multipart, opentelemetry-api, `packaging` (Apache-2.0 **OR** BSD-2). PSF-2.0: typing_extensions | Yes, all | Yes, all | **No GPL/AGPL/LGPL in the tree.** MPL-2.0 is file-level weak copyleft: only the `certifi` files themselves must stay under MPL and remain available — no viral effect | Ship a notices file listing these | Nothing forbids OEM bundling; the gap is that no notices file exists yet | `.venv/Lib/site-packages/*.dist-info/METADATA`, read 2026-12-12 |

---

## 4. Per-artefact table — model weights registered in `config/models.yaml`

`data/runtime_shards/` currently holds **17 derived shard trees**, one per registry profile (the
seventeenth, `twil-8b-cpu-latest`, was created on 2026-12-12 after this table was first written).
Sharding a
GGUF into a core plus per-layer sidecars produces a **copy and a derivative of the weights** for the
purposes of every licence below: the redistribution clauses of Llama, Sarvam and NVIDIA therefore bite
on the *shards*, not just on the original blob.

| Model (registry id / `source:` / `quantization:`) | Licence found | Commercial | Redistribute / bundle | Copyleft / network | Attribution | Forbids / conditions | Source read (2026-12-12) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `qwen3.5:4b` — `qwen3.5:4b` (Ollama), Q4_K_M | Apache-2.0 | Yes | Yes | None | Keep notices | — | HF `Qwen/Qwen3.5-4B` API: `license:apache-2.0`, `cardData.license: apache-2.0`, modified 2026-03-02. Ollama blob→HF revision **not pinned** |
| `qwen38-27b-cpu` — `hf.co/unsloth/Qwen3.8-27B-GGUF:UD-Q2_K_XL`, UD-Q2_K_XL | Apache-2.0 (as declared by the converter) | Yes | Yes | None | Keep notices | Upstream vendor repo for "Qwen3.8" not independently located → provenance of the base licence rests on unsloth's card | HF `unsloth/Qwen3.8-27B-GGUF`: `license:apache-2.0`, modified 2026-11-12 |
| `qwen4-35b-a3b-cpu` — `hf.co/unsloth/Qwen4-35B-A3B-GGUF:UD-IQ2_XXS`, UD-IQ2_XXS | Apache-2.0 | Yes | Yes | None | Keep notices | Same caveat; artifact was merged locally from a two-part split (SHA-256 `70ea5163…`) — merging is a modification, still Apache | HF `unsloth/Qwen4-35B-A3B-GGUF`: `license:apache-2.0`, modified 2026-12-09 |
| `param2-17b-a2-4b-cpu` — `hf.co/militresearch/Param2-17B-A2.4B-Thinking-GGUF:Q4_K_M`, Q4_K_M | Apache-2.0 | Yes | Yes | None | Keep notices | Vendor namespace **`bharatgenai`/`Param2-17B-A2.4B-Thinking` is Apache-2.0, but `BharatGen/Param2-17B-A2.4B-Thinking` returned HTTP 401** — which org is the vendor is unresolved | HF `militresearch/…`: `license:apache-2.0`, `cardData.license: apache-2.0`, modified 2026-12-05; HF search for the base |
| `gpt-oss:20b` — `gpt-oss:20b` (Ollama), MXFP4 | Apache-2.0 | Yes | Yes | None | Keep notices | — | HF `openai/gpt-oss-20b`: `license:apache-2.0`, modified 2025-08-26 |
| `deepseek-r1:14b` — `deepseek-r1:14b` (Ollama), Q4_K_M | **MIT** | Yes | Yes | None | Keep the copyright + permission notice in all copies | — | HF `deepseek-ai/DeepSeek-R1-Distill-Qwen-14B`: `license:mit`, modified 2025-02-24 |
| `nemotron-mini:4b` — `nemotron-mini:4b` (Ollama), Q4_K_M | **UNRESOLVED — two different NVIDIA agreements point at the same weights** | **Cannot clear for OEM** | **Cannot clear** | None apparent | Unknown | `cardData`: `license: other`, `license_name: nvidia-open-model-license`, `license_link: …/nvidia-open-model-license-agreement-june-2024.pdf`. The repo's own `LICENSE` file is **0 bytes (empty)**, while the card's *License* heading links **`nvidia-community-model-license-aug2024.pdf` (145,733 B) shipped in the repo.** Neither PDF was successfully parsed by this review | HF `nvidia/Nemotron-Mini-4B-Instruct` API + card, read 2026-12-12 |
| `llama3.1:8b-instruct-q6` — `bartowski/Meta-Llama-3.1-8B-Instruct-GGUF:…-Q6_K.gguf`, Q6_K | **Meta Llama 3.1 Community License**, version dated **July 23, 2024** | Yes, but conditional | Yes, **only with the agreement attached** | Not copyleft; it is a contract with flow-down duties | §1.b.i: *"provide a copy of this Agreement with any such Llama Materials"*; you must display **"Built with Llama"**; any new model name must be **prefixed with "Llama"** | **§2: *"If … the monthly active users … is greater than 700 million monthly active users in the preceding calendar month, you must request a license from Meta."*** §5.a: *"No trademark licenses are granted under this Agreement."* Acceptable Use Policy is incorporated. The **shards under `data/runtime_shards/llama3.1-8b-instruct-q6/` are Llama Materials** and carry all of this | `dev.meta.ai/llama/llama3_1/license` (redirect chain: `llama.com` → `developer.meta.com` → `dev.meta.ai`), read 2026-12-12. `HF meta-llama/Llama-3.1-8B-Instruct/raw/main/LICENSE` → **HTTP 401 (gated)**; the `bartowski` mirror itself is tagged `license:llama3.1` and is **not** gated (`gated: false`), i.e. it was downloaded without accepting Meta's terms |
| `gemma4:e4b` — `gemma4:e4b` (Ollama), Q4_K_M | **Apache-2.0** (Gemma 4 is *not* under the old "Gemma Terms of Use") | Yes | Yes | None | Keep notices | Card states *"**License**: Apache 2.0"* → `ai.google.dev/gemma/docs/gemma_4_license`, which **301-redirects to `gemma.ai/resources/apache-2/`** — that page is plain Apache-2.0 with no added Gemma conditions | HF `google/gemma-4-E4B-it`: `license:apache-2.0`, modified 2026-11-03; card text; the two linked pages |
| *(same row)* packaged chat template copied into the artifact dir | Apache-2.0 (part of the same repo) | Yes | Yes — and `docs/model_sharding.md:136` says the file **is copied** into the artifact directory | None | Carry the notice with the copy | SHA-256 `0a2c8073c878ab1da004bee933a998606537bbb62016310352c7285c3f01c5b5` is verified, which is good provenance hygiene but not a licence grant | `huggingface.co/google/gemma-4-E4B-it/raw/main/chat_template.jinja` (path recorded in docs), 2026-12-12 |
| `phi4-mini:latest` — `phi4-mini:latest` (Ollama), Q4_K_M | **MIT** | Yes | Yes | None | Keep notice | Card: *"The model is licensed under the MIT license."* | HF `microsoft/Phi-4-mini-instruct`: `license:mit`, card, modified 2025-12-10 |
| `mistral:7b` — `mistral:7b` (Ollama), Q4_K_M | Apache-2.0 | Yes | Yes | None | Keep notices | The Ollama tag's exact upstream revision is **not pinned** — Mistral 7B v0.1/v0.2/v0.3 are all Apache-2.0, so the gap is provenance, not licence. Note v0.1's card carries an EU/US export note | HF `mistralai/Mistral-7B-Instruct-v0.2`: `license:apache-2.0`, modified 2026-11-24 |
| `qwen2.5:14b` — `qwen2.5:14b` (Ollama), Q4_K_M | Apache-2.0 | Yes | Yes | None | Keep notices | — | HF `Qwen/Qwen2.5-14B`: `license:apache-2.0` |
| `qwen2.5-coder:14b` — `qwen2.5-coder:14b`, Q4_K_M | Apache-2.0 | Yes | Yes | None | Keep notices | — | HF `Qwen/Qwen2.5-Coder-14B-Instruct`: `license:apache-2.0` |
| `qwen2.5-coder:7b` — `qwen2.5-coder:7b`, Q4_K_M | Apache-2.0 | Yes | Yes | None | Keep notices | — | HF `Qwen/Qwen2.5-Coder-7B-Instruct`: `license:apache-2.0` |
| `qwen3:14b` — `qwen3:14b`, Q4_K_M | Apache-2.0 | Yes | Yes | None | Keep notices | — | HF `Qwen/Qwen3-14B`: `license:apache-2.0`, modified 2025-07-26 |
| `mashriram/sarvam-1:latest` — `mashriram/sarvam-1:latest`, Q4_K_M | **Sarvam AI Research License** | **NO** — *"Any use of the Sarvam Model, Derivatives, or Outputs for commercial purposes requires explicit written permission from Sarvam AI"* (§2.4); §3.2 limits use to *"non-commercial and Research Purposes"* | Only with this Agreement attached, and *"You must make available a copy of this Agreement to third-party recipients"* (§2.2) | Not copyleft, but it **flows downstream and cannot be narrowed**: §2.3 forbids imposing terms that *"limit such third-party recipients' use … or conflict with"* the licence | §2.2: retain a `Notice` file stating *"Licensed by Sarvam AI under the Sarvam AI Research License"*; §2.3: prominent notices for modifications; §3.1: no misrepresenting derivatives as official | **The definition of "Research Purposes" excludes distribution by a commercial entity "whether in return for payment or free of charge … including but not limited to through a hosted or managed service (e.g. SaaS, cloud instances, etc.), or behind a software layer."** LiteResident *is* a software layer serving a model → this profile is incompatible with OEM/shipping use. §4.2 leaves Outputs unowned but still subject to §3 | `ollama.com/mashriram/sarvam-1` — *"License Sarvam non-commercial license: See the LICENSE file"*; `huggingface.co/sarvamai/sarvam-1/raw/main/LICENSE.md` (full text read). `sarvamai/sarvam-1` has **no `license:` tag at all**, only a `LICENSE.md` file |
| `twil-8b-cpu` — `hf.co/webAI-Official/TwIL-8B:Q4_K_M-balanced`, Q4_K_M | **webAI Non-Commercial License ver. 1.0** over an Apache-2.0 IBM Granite base (`cardData.base_model: ibm-granite/granite-4.2-8b`, and the repo ships `apache-2.0-LICENSE.txt`) | **NO** — §3.3: *"The Work and any derivative works thereof only may be used or intended for use non-commercially"*, and *"'non-commercially' means for non-commercial research and educational purposes only"* | Only under the same licence, with *"a complete copy of the license"* included and all existing notices retained unmodified (§3.1) | Not copyleft, but §3.2 permits *Your Terms* on derivatives **only if they keep the §3.3 non-commercial limit** | §3.1(c) retain every copyright, patent, trademark and attribution notice; §3.5 reserves webAI's trademarks and bars endorsement claims | The licence is a **contract on the weights, and the shards are derivatives of them**, so `data/runtime_shards/twil-8b-cpu-latest/` is non-commercial material. The doc's §5(a) "user runs it themselves" reasoning still applies to a personal install; **any OEM, hosted, SaaS or behind-a-software-layer delivery of this profile needs written permission from webAI, none of which this licence grants.** No MAU threshold, no usage-policy incorporation, no attribution-file duty beyond notice retention | `huggingface.co/webAI-Official/TwIL-8B/raw/main/LICENSE.md` (4,383 B, full text read 2026-12-12); HF repo API `cardData`: `license: other`, `license_name: webai-non-commercial-license-ver.-1.0`, `license_link` to that file; `siblings` list gives `TwIL-8B-Q4_K_M-balanced.gguf` LFS SHA-256 `17bda82d…` at 5,347,917,568 B — byte-identical to the local blob |
| **LiteResident's own code** | **none declared** | undetermined | undetermined | — | — | see §3 | repo + `pyproject.toml` + wheel metadata, 2026-12-12 |

---

## 5. The four actions

### (a) Running each tool unmodified, as a separate program the user installed — **SAFE**

Apache-2.0 §2 grants use "for any purpose", and running a program locally is not "distribution" under
§4, so no notice, marking or patent-duty is triggered by use alone. Neither project has an AGPL-style
network clause, so even serving your own machine through `coli serve` or Magnitude's local server creates
no obligation. One condition: this holds only while **the user installs it**. If *LiteResident* ships,
pre-installs or auto-downloads their binaries, that is distribution and the §4 bundle becomes mandatory.
`src/literesident/models/external_engine.py` is written correctly for this: its docstring says the engine
"is a separate program the user installed" and that the module "never installs, downloads or looks
anything up on `PATH`".

### (b) Calling them over HTTP from LiteResident — **SAFE**

Talking to a local OpenAI-compatible endpoint copies no code and creates no derivative work of theirs.
The existing harness (`src/literesident/performance/engines.py`) already keeps this clean: it takes
"an endpoint that is already listening", reports unsupported telemetry as unavailable instead of
inferring it, and downloads nothing. Residual duties are non-copyright ones: do not imply endorsement
(§6 of both licences), do not republish vendor benchmark claims as measurements, and do not copy their
UI text.

### (c) Copying or linking their code into this repository — **UNSAFE / HOLD, notwithstanding a permissive licence**

Legally, Apache-2.0 permits copying and permits linking (static or dynamic) into a proprietary product
— it is not copyleft, so "linking" creates no source-disclosure duty. **But do not do it yet**, for four
concrete reasons found in this repo rather than assumed:

1. This repository has **no licence of its own**. It cannot grant, cannot pass on, and cannot be sold to
   an OEM until that is fixed. Copying Apache code into an unlicensed tree does not make the tree Apache.
2. The §4 mechanics are not in place: there is no `NOTICE`, no `THIRD_PARTY_NOTICES`, and no precedent for
   carrying a licence header — `native/llama-cpp-sharding.patch` adds 1,046 lines with **zero** SPDX or
   copyright lines. The same discipline gap would swallow Colibri's `NOTICE`, its CUTLASS BSD-3 notices and
   ggml MIT notices the moment code moved in.
3. Magnitude publishes **no notices file at all**, and its `patches/` directory modifies three third-party
   packages. Anything copied from it starts an audit trail whose first entries you would have to reconstruct.
4. `docs/model_sharding.md:7` and `scripts/build_sharded_llama_cpp.py` describe a build that produces
   **binary artefacts you ship** (`llama-server.exe`). Code moving in now would change what the OEM image contains.

If approved later, the mechanical preconditions are: choose and commit a LiteResident licence; add `NOTICE`
and `THIRD_PARTY_NOTICES.md`; record, per copied file, the source repo and full commit SHA; add a
"modified" header to every touched file; ship the Apache text.

### (d) Reimplementing their documented ideas from public documentation — **SAFE, and the recommended path**

Copyright protects expression, not the behaviour described in a README or a design doc, so building the
same *mechanism* from this project's own shard manager is allowed. Two caveats that are not copyright:
(i) **patents** — the Apache §3 patent grant runs from *their contributors to their code*; a clean-room
implementation does not inherit it, so any patent actually filed on these methods would still be
infringed by an independent implementation (none is asserted in either README/LICENSE — ask, §6);
(ii) **documentation text is prose** — reimplementing from the *idea* is fine, lifting sentences, config
key names (`PIN=auto`, `COUPLE=`), file formats or `.coli_usage` record layout verbatim is copying.

---

## 6. UNVERIFIED register, with the exact question to ask

| # | Unverified item | Ask whom, using these words |
| --- | --- | --- |
| 1 | **Sarvam-1 is non-commercial.** Registered as a resident profile and present on disk as `data/runtime_shards/mashriram-sarvam-1-latest/` | Sarvam AI (legal@): *"Do we have written permission to bundle `sarvam-1` weights, and shards derived from them, in a commercial OEM image served behind our own software layer, and to keep the model selectable by end users?"* Absent a yes, remove the profile before any shipment |
| 2 | **Which NVIDIA agreement governs Nemotron-Mini-4B** — empty `LICENSE` file, `license_name: nvidia-open-model-license` (June 2024 PDF) in cardData, and an `nvidia-community-model-license-aug2024.pdf` (145,733 B) shipped in the repo; **neither PDF was readable by this review** | NVIDIA: *"Which single agreement governs the Nemotron-Mini-4B-Instruct weights we re-shard and bundle commercially, and what notices, naming or field-of-use conditions must appear in the product?"* Then read both PDFs in a browser and re-record |
| 3 | **The full Llama 3.1 agreement** — the authoritative `meta-llama` file is gated (HTTP 401); the wording of the grant sentence and the incorporated Acceptable Use Policy were read only from Meta's public licence page | Meta / counsel: *"Confirm the operative Llama 3.1 Community License text and AUP, and confirm whether a third-party GGUF mirror (bartowski) is an authorised redistribution channel, and whether our product UI satisfies the 'Built with Llama' requirement"* |
| 4 | **unsloth repack licence pass-through** — `UD-Q2_K_XL` / `UD-IQ2_XXS` are unsloth's own quants of vendor weights; only the converter's HF tag (`apache-2.0`) was read, no licence text file inside those repos | unsloth: *"Does your conversion carry the base model's Apache-2.0 terms unchanged, and which vendor repo/commit is the base for Qwen3.8-27B and Qwen4-35B-A3B?"* |
| 5 | **Param2 vendor identity** — `BharatGen/Param2-17B-A2.4B-Thinking` → HTTP 401; `bharatgenai/Param2-17B-A2.4B-Thinking` → Apache-2.0 | Vendor: *"Which organisation owns the Param2 trademark and weights, and is `militresearch/Param2-17B-A2.4B-Thinking-GGUF` an authorised conversion?"* |
| 6 | **Ollama-sourced tags have no pinned upstream revision** (`qwen3.5:4b`, `mistral:7b`, `qwen3:14b`, `phi4-mini:latest`, `gpt-oss:20b`, `deepseek-r1:14b`, `nemotron-mini:4b`, `mashriram/sarvam-1:latest`) | Internal task: run `ollama show --modelfile` per tag and record the GGUF SHA-256 → HF repo + commit, so every licence claim in §4 attaches to a specific file |
| 7 | **Magnitude's "quantized KV cache"** — asserted in our brief, absent from its README at the pinned commit | Magnitude AI Inc.: *"Does Magnitude implement a quantized KV cache, and is any part of it covered by a patent application or a licence other than Apache-2.0 (e.g. inside `inference/` or the desktop bundle)?"* |
| 8 | **Magnitude has no NOTICE / third-party list**, and its pin here is an automated release commit | Magnitude AI Inc.: *"Publish or supply the third-party notices for the shipped binary, and tell us which release tag we should pin (`7b6ee694…` is a bot commit)"* |
| 9 | **Colibri CPU-only status** — README says pure C / streaming CPU; the repo is documented as GPU-hierarchical (CUDA, Metal, Vulkan, xDNA) | Vincenzo Fornaro: *"At `3f367b9b…`, is there a Windows CPU-only path, and is any directory (`desktop/`, `ui/`, `site/`) under a licence other than Apache-2.0?"* |
| 10 | **Patent encumbrance on the mechanisms in §7** (learned hot set, router-lookahead prefetch, byte-range expert streaming, per-model autotuning) | Patent counsel: *"Run a prior-art/claim search on MoE expert disk-streaming with a learned pinning table and router-lookahead prefetch, in the US, EU and India, before we ship §7 implementations"* |
| 11 | **LiteResident's own licence is missing**, and `MANIFEST.in` ships the patch, config and docs into the distribution | Owner decision, then counsel: *"Apache-2.0, MIT or proprietary EULA for the `literesident` package, and what does the OEM agreement grant?"* |
| 12 | **No third-party notices file exists for the Python deps** (incl. MPL-2.0 `certifi`) or for the built `llama-server.exe` | Internal task: generate `THIRD_PARTY_NOTICES.md` from `.venv` wheel metadata + fork `licenses/` + `gguf-py/LICENSE` |

---

## 7. Clean-room design note

**Standing rule for everything in this section:** a clean-room implementation must be written by an
engineer who has **not read Colibri's or Magnitude's source**, from a specification written in
LiteResident's own words and derived only from the observable behaviour in their public documentation.
The descriptions below are written at that level of abstraction on purpose — they state what the
mechanism *does*, not how anyone coded it. Where reuse is not clearly allowed, **this section, not §5(c),
is the recommended path.** Do not open `colibri/c/`, `colibri/colibri/`, or `magnitude/inference/` while
implementing; record the implementer's name and the spec date so the clean-room claim is provable later.

| Mechanism | Public behaviour (what their docs say the tool does) | LiteResident's own equivalent | Clean-room notes / what must not be copied |
| --- | --- | --- | --- |
| **Expert byte-range streaming** | MoE expert bytes are not resident; they are fetched as ranges from the on-disk file when a token routes to them | Already the core design here, and it is *stronger* than the description: `docs/model_sharding.md` maps a resident core GGUF plus per-layer GGUF sidecars through a bounded Windows mmap window (`shard_window_mib`, 11,264 MiB shipped); `native/llama-cpp-sharding.patch` adds an acquire/release callback API so the runtime can demand a byte range on touch; `src/literesident/models/sharding/manager.py` owns "RAM-guarded shard leases, SSD/mmap caching, affinity, and prefetch" | Nothing to take. If the range granularity ever needs tuning, derive it from this repo's own measurements (Param2 experts are 4096-byte-aligned at 2,359,296 or 3,440,640 B strides — recorded in `config/models.yaml`), not from their config keys |
| **Learned hot set** (`.coli_usage`) | A file of routing history — sparse records of layer, expert and count — that lets the engine decide, from the user's own past conversations, which experts to pin; `PIN=auto` reads it | `src/literesident/models/sharding/telemetry.py` already records per-shard hit/miss and latency, and `data/expert_traces/*.lret` plus `scripts/expert_cache_sim.py` give trace capture plus a deterministic cache simulation. Add a persisted per-shard count keyed by the manifest's existing shard identity (`config/shard_manifest.yaml` holds `source_digest` and layer ranges), with an LRU/K-partition eviction policy driven by `estimated_ram_gb` and the guard in `models/guard.py` | Use LiteResident's own shard ids and its own on-disk format. Do not copy the `.coli_usage` filename, its record layout, or the `PIN=auto` spelling. Privacy note: LiteResident's telemetry module is deliberately "prompt-free" — a learned hot set must stay derivable from shard counts only, or the feature needs a disclosure |
| **Router-lookahead prefetch** | The next layers' routed experts are predicted ahead of the compute so the disk read overlaps the current layer; their docs describe deriving a cross-layer pairing table from a trace stream and feeding it into a coupling knob | This project can produce the same overlap without prediction: `sharding/manager.py` already does lease-based prefetch and the trace files record which experts a layer actually touched, so the honest version is *empirical* prefetch — pre-acquire the shard with the highest historical hit rate in layer *n+1* while layer *n* computes, and evict through the existing lease. `sharding/simulation.py` gives a prompt-free harness to prove the gain | The idea (prefetch the next layer's likely expert) is not protectable expression; the *table format*, the knob names, and any tuning defaults are. Derive every constant from `scripts/benchmark_shards.py` runs on this laptop — its measured 40.7 MiB/s volume is the constraint and no vendor number transfers |
| **O_DIRECT / uncached reads** | Reads that bypass the OS page cache so the working set is bounded by what the engine pins, not by how much RAM the cache will absorb | The native path is mmap-based, so the equivalent is Windows-specific: `FILE_FLAG_SEQUENTIAL_SCAN` / `DisallowSetFileInformation` style cache hints and `FlushViewOfFile`/`UnmapViewOfFile` discipline in the patch's mmap layer, plus `scripts/expert_cache_sim.py` and `src/literesident/performance/cache_probe.py` (which already distinguishes cached from uncached reads) to measure whether bypass actually helps | Do not port a POSIX `O_DIRECT` call. Alignment rules differ, and `docs/model_sharding.md` already documents the page-residue alignment this repo measures (1856-byte residue per expert stack); any alignment code must come from that measurement. Note the measured counter-example here: narrowing the window did *not* save RAM for gpt-oss, it cut decode from 14.40 to 1.89 tok/s |
| **Per-model kernel autotuning** | Kernels are benchmarked per model on the target machine and the winner is cached, rather than picking one code path for all models | Natural fit: this repo already pins `cpu_threads` per profile from sweeps (Qwen4 5.62 tok/s at 10 threads vs 3.51 at 20) and `config/models.yaml` documents *why*. The next step is a stored, model-keyed tuning record alongside the existing manifest — same shape as `estimate_source: measured`, extended to per-tensor kernel choices, invalidated automatically when `source_digest` changes | Autotune the *existing* knobs (`cpu_threads`, window size, batch shape) before inventing a kernel-selection layer; selecting among llama.cpp's compiled CPU variants would mean touching the fork's build graph, and any variant-dispatch code must be written against upstream's public interfaces, not against a copy of their selector |
| **Speculative drafter** | A small built-in draft model proposes tokens the main model verifies, raising decode throughput | On this hardware the arithmetic is the obstacle, not the design: decode is memory-bandwidth-bound at ~40.7 MiB/s, so a drafter must cost materially fewer streamed bytes than it saves. The native runtime already reserves a per-profile output budget and a `thinking` toggle, so a drafter would live as a second `ShardedLlamaCppBackend`-managed process behind `models/registry.py`, with `shard_admission.py` refusing the pair when the combined projection exceeds the RAM guard | `docs/model_sharding.md` records that a "separate MTP head" must not be enabled by default for the Qwen3.8 artifact — measure against that existing finding rather than against any vendor claim. Do not reuse their acceptance/sampling scheme's parameter names |
| **Quantized KV cache** | KV state stored at reduced precision to cut the memory a long context costs | Directly computable from this repo's own numbers: KV is priced per token in `config/models.yaml` — 83,968 B/token for `qwen4-35b-a3b-cpu` (2.24 GiB for +28,672 tokens) and 43,008 B/token for Param2. A quantized KV would let the 32,768-token window fit the 20 GiB budget without raising `estimated_ram_gb`; implement as a native-side option behind the existing `context_tokens` field, and re-measure the "two 64-token runs" protocol already documented | Any quality claim (perplexity, task scores) must be measured here before a profile's `context_tokens` is widened — this repo's convention is `estimate_source: measured`, and no vendor figure substitutes for it. Whether Magnitude does this at all is UNVERIFIED (§6 item 7), so treat it as an ordinary engineering idea, not a port |
| **Shared prefix cache** | A prefix appearing in several requests is computed once and its state reused | Belongs in the router/session layer, not the engine: `models/context.py` and the rolling-memory design (`docs/rolling_memory.md`) already trim and re-budget history per turn, and requests are serialised end-to-end by `ShardedLlamaCppBackend`, which removes the hard concurrency problem. A first version is a per-profile retained prefix keyed by a hash of the prompt's leading tokens, reusing the existing lease and eviction accounting in `sharding/manager.py` | KV state reuse is stateful and RAM-bearing, so it must be admitted by the RAM guard like a model load; and if the cache is keyed on user prompt content, it is user data at rest, which this project's current "prompt-free telemetry" stance does not yet cover |

---

## 8. Three riskiest findings for an OEM / redistribution scenario

1. **`mashriram/sarvam-1:latest` must come out of any shipped image.** The Sarvam AI Research License
   restricts use to non-commercial research, defines "Research Purposes" to exclude distribution by a
   commercial entity "behind a software layer", and requires the agreement itself to reach every
   downstream recipient. LiteResident is exactly such a layer, and the derived shards are already on disk.
2. **LiteResident has no licence file, so there is nothing to grant an OEM.** `pyproject.toml` declares
   no licence, the built dist-info carries none, and the repo ships `native/*.patch` (1,046 lines of
   unlabelled derivative work over MIT code) plus a dirty llama.cpp tree with two uncommitted source
   files. Meanwhile the MIT notice that *must* travel with `llama-server.exe` — and the fork's
   `licenses/LICENSE-jsonhpp` and `gguf-py/LICENSE` — have no notices bundle to live in.
3. **Two weight trees cannot be cleared at all as written.** `llama3.1:8b-instruct-q6` binds the product
   to the Llama 3.1 Community License flow-down ("provide a copy of this Agreement", "Built with Llama",
   the "Llama" name prefix, no trademark grant, and the 700M-MAU clause that must be passed to every OEM
   recipient); `nemotron-mini:4b` points at **two different NVIDIA agreements** while its repo's `LICENSE`
   file is an empty 0-byte placeholder and neither PDF has been read. Both are sharded onto disk today.

*(The two engines themselves are the low-risk part: both are unmodified Apache-2.0, non-copyleft, with no
network-use clause, and neither has any code in this repository.)*
