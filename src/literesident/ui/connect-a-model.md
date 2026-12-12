<!-- This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
     email: ferdinjoe@gmail.com for any enquiry. -->

# Connect a model

Every model this app can talk to reaches it through the same four layers. Learn the layers once
and any model — a GGUF file on disk, an Ollama tag, a vendor API, or a protocol that was
invented next month — is a few lines of configuration or one small class.

| Layer | Where it lives | What it decides |
| --- | --- | --- |
| Endpoint | `config/settings.yaml` → `backends:` / `providers:` | the URL, timeouts, process names, and which env var holds the key |
| Profile | `config/models.yaml` → `models:` | RAM cost, context window, sampling defaults, and which endpoint runs it |
| Adapter | `src/literesident/models/` → `build_backend()` | the wire protocol: how a `GenerationRequest` becomes bytes and back |
| Client | the HTTP API | your own software, using OpenAI-shaped requests against this machine |

Nothing is contacted and nothing is loaded unless you put it here. Local-first is the default: a
cloud provider appears in the model picker only once its key exists in `.env`.

---

## 1. A GGUF file on this machine (native sharded llama.cpp)

This is the required runtime: weights stream in per layer, so a model larger than free RAM can
still answer. Three steps, all local.

```bash
# 1. Split the weight file into streamable shards (writes data/runtime_shards/<model>/)
.venv/Scripts/python.exe scripts/generate_runtime_shards.py --models qwen3.5:4b

# 2. Register the profile: the RAM estimate is what the guard refuses or allows a load on
```

```yaml
# config/models.yaml
models:
  qwen3.5:4b:
    role: resident            # resident | deep | draft | general
    backend: llama_cpp_sharded
    quantization: Q4_K_M
    context_tokens: 4096
    estimated_ram_gb: 3.8          # measured peak RSS, rounded up
    estimate_source: measured      # measured | configured | disk_size | remote | unknown
    max_tokens: 512
    thinking: false
```

A weight file imported from outside the running runtime also records where it came from, which
is the name the shard generator and the inventory accept:

```yaml
    source: bartowski/Meta-Llama-3.1-8B-Instruct-GGUF:Meta-Llama-3.1-8B-Instruct-Q6_K.gguf
```

```bash
# 3. Ask it a question. No server needed; this drives the backend directly.
.venv/Scripts/python.exe -m literesident.main chat --prompt "Summarise shard streaming"
```

The native `llama-server.exe` that the backend spawns is built once with
`scripts/build_sharded_llama_cpp.py`; `backends.llama_cpp_sharded.executable` points at it.

Measure the real cost before you write `estimated_ram_gb`; a guessed number is how a laptop
thrashes its page file:

```bash
.venv/Scripts/python.exe scripts/benchmark.py --model qwen3.5:4b --prompt "hello"
# prints peak_backend_rss_gb -> copy that up a little into estimated_ram_gb
```

## 2. A model already installed in Ollama

Ollama is used for its library and inventory; inference on the resident model stays on the native
runtime, so an Ollama profile is how you reach models the sharded runtime does not have.

```yaml
# config/settings.yaml
backends:
  ollama:
    base_url: http://127.0.0.1:11434
    timeout_seconds: 300
    first_token_timeout_seconds: 900   # a cold load can be slow on CPU
    process_names: [ollama, "ollama app"]
```

```yaml
# config/models.yaml
models:
  qwen2.5-coder:14b:
    role: general
    backend: ollama
    context_tokens: 4096
    estimated_ram_gb: 12.0
    estimate_source: configured
```

```bash
.venv/Scripts/python.exe -m literesident.main models      # what Ollama reports right now
```

## 3. A llama.cpp server you started yourself

Anything that speaks `POST /v1/chat/completions` fits — `llama-server`, LM Studio, vLLM,
Ollama's own OpenAI shim, or a box on the LAN.

```yaml
backends:
  llama_cpp:
    base_url: http://127.0.0.1:8080/v1
    process_names: [llama-server]
```

```bash
# the server it points at, started by hand
llama-server -m model.gguf --host 127.0.0.1 --port 8080 --ctx-size 4096
```

Then register a profile with `backend: llama_cpp`, exactly as in section 2.

## 3b. A third-party engine that runs here (opt-in)

Section 3 shares one endpoint slot, one `backend` label and no gate. Use an
`external:<id>` engine when you want the process to be **addressable and labelled on its own** —
`coli serve`, Magnitude's local server, or any engine whose weights occupy this laptop's RAM but
which LiteResident does not shard.

```yaml
# config/settings.yaml
backends:
  external:
    coli:
      base_url: http://127.0.0.1:8081/v1
      process_names: [coli]     # peak working set is then measured over the engine's tree
      display_name: Colibri
      enabled: true             # absent or false => profiles naming it do not load
      supports_tools: false     # a tools request is refused, not answered with prose
      launch:                   # optional; without it the server must already be running
        command: D:\tools\colibri\build\coli.exe   # absolute path to an existing file
        args: ["serve", "--model", "qwen3-coder-30b"]
        ready_timeout_seconds: 600
```

```yaml
# config/models.yaml — the RAM figure is what the guard admits or refuses the load on
models:
  coli-qwen3-coder-30b:
    backend: external:coli
    role: general
    estimated_ram_gb: 12.9      # the UD-Q3_K_XL file is 13,806,312,608 B = 12.86 GiB
    estimate_source: configured
    context_tokens: 4096
```

What that buys you, and what it refuses to do:

- **Off by default, unreachable when off.** `ModelRegistry.load()` only accepts a profile whose
  engine id is enabled, so a disabled engine means the model 404s. It never silently reruns on the
  native runtime, and `select_backend()` never adopts an engine as the resident model.
- **The RAM guard still applies.** An `external:<id>` name is deliberately not a provider, so the
  profile needs a real `estimated_ram_gb`; without one the load is refused instead of assumed free.
- **Every answer says how it was made.** `literesident.runtime_note` reads
  `External engine: not LiteResident sharded runtime`, in streamed and non-streamed responses and in
  the model picker, and the model badge shows `External` instead of `CPU`.
- **Nothing is installed or fetched.** No `PATH` lookup, no download. If `launch` is configured and
  the engine never answers, LiteResident terminates the process it started and reports the exit
  code; a process the user started is left alone.

Benchmark it against the native runtime with `scripts/benchmark_performance.py --engine`; the plan
and the workload contract are in `docs/engine_benchmark_plan.md`. The harness talks to an endpoint
and starts nothing.

## 4. A cloud vendor whose wire format is OpenAI-compatible

OpenAI, Alibaba Cloud Model Studio (Qwen / DashScope), DeepSeek, Mistral, Groq, xAI and
OpenRouter all speak it, so no Python is written. The key goes in `.env` and nowhere else.

```bash
# .env  (never committed; .env.example is the tracked template)
DEEPSEEK_API_KEY=sk-...
```

```yaml
# config/settings.yaml — already present; edit only to retune or route elsewhere
providers:
  deepseek:
    base_url: https://api.deepseek.com
    api_key_env: DEEPSEEK_API_KEY
    timeout_seconds: 120
    first_token_timeout_seconds: 180
```

Ask the vendor for *its* list, then use the reference it returns. LiteResident never assumes a
model id exists:

```bash
curl http://127.0.0.1:8000/v1/providers/deepseek/models
# {"models":[{"id":"deepseek-chat","ref":"@deepseek:deepseek-chat",...}]}

curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"@deepseek:deepseek-chat\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}"
```

`@provider:model-id` is a reference, not a registry entry: it is resolved against the provider
settings, costs no local RAM (`estimate_source: remote`, `projected_ram_gb: 0`), and fails with the
vendor's own error if the id is stale. To pin one permanently — so the picker always shows it and
the token ledger names it — add a profile instead:

```yaml
models:
  deepseek-chat:
    role: general
    backend: deepseek            # any configured provider name
    context_tokens: 8192
    max_tokens: 1024
```

## 5. A vendor with its own protocol (Anthropic, Google Gemini)

Anthropic and Gemini do not speak the OpenAI JSON shape, so they have their own adapters —
`src/literesident/models/anthropic.py` and `gemini.py`. From your side nothing changes:

```bash
# .env
ANTHROPIC_API_KEY=sk-ant-...
GEMINI_API_KEY=...

# settings.yaml already declares both, with kind: anthropic / kind: gemini
curl http://127.0.0.1:8000/v1/providers/anthropic/models
curl http://127.0.0.1:8000/v1/providers/gemini/models
```

`providers.<name>.kind` picks the adapter: `openai_compat` (default), `anthropic`, or `gemini`.
The key is held privately on `Settings` (`PrivateAttr`), so it can never be serialised into a
settings dump, a health response, or a log line.

## 6. A vendor that is not in the catalogue yet

**Connect it from this page, with no file edited at all.** The *Add an external cloud model*
form above takes a display name, a base URL, the protocol, and the model ids your key serves.
Each id lands in the model picker as `@vendor:model` and is sent to that endpoint verbatim, so
the app never claims a model the vendor has not been told to serve.

```bash
# the same thing from the shell
curl -s -X POST http://127.0.0.1:7777/v1/providers/external \
  -H 'Content-Type: application/json' \
  -d '{"display_name":"Acme Inference","base_url":"https://api.acme.test/v1",
       "model_ids":["acme-large-1"],"kind":"openai_compat","api_key":"sk-…"}'
```

What the build does with it:

- The endpoint, protocol and ids persist to `data/external_providers.json`, which is Git-ignored.
  **A key is never written there.** A pasted key lives in this process's memory and is wiped from
  the page's input box as soon as the server accepts it.
- To keep a key across restarts, leave the key box empty and put the variable in `.env` — the
  form proposes `EXTERNAL_<VENDOR>_KEY`, and a restart reads it by the same rule as the nine
  authored vendors.
- `https://` is required for anything that is not this machine, and a key inside the URL
  (`https://user:token@host`) is refused, because that field is echoed in responses and logs.
- Up to 8 vendors and 12 model ids each. An authored vendor name cannot be repointed; removing
  one from the panel cannot touch `config/settings.yaml`.
- `Test` calls `GET /v1/providers/{name}/models`, which is the only action here that sends a
  request to the vendor.

**Route it with no code at all.** Every catalogue entry is just a name attached to a
`base_url`, a key variable and a protocol, so an OpenAI-compatible endpoint you run yourself
can borrow a slot. The picker shows the new display name and `@openai:<id>` now talks to your
server:

```yaml
# config/settings.yaml
providers:
  openai:
    display_name: Lab vLLM
    base_url: http://127.0.0.1:8001/v1   # loopback may be http; anything else must be https
    api_key_env: LAB_TOKEN               # a placeholder key is still sent, so the header exists
    timeout_seconds: 300
```

`base_url` is rejected unless it is `https://` for anything that is not this machine, because a
vendor key must never cross a network in cleartext. A mistyped key inside a provider block
fails at startup rather than being ignored.

**Give the vendor its own slot with one field.** `ProvidersSettings` in
`src/literesident/config.py` is the catalogue, and everything else reads it from there:
`/v1/providers`, `GET /v1/providers/{name}/models`, `@name:model` references, `build_backend()`
and the key lookup. Adding a field is the whole change:

```python
# src/literesident/config.py — inside class ProvidersSettings
azure_openai: ProviderEndpointSettings = Field(
    default_factory=lambda: ProviderEndpointSettings(
        base_url="https://your-resource.openai.azure.com/openai/deployments/gpt-4o",
        display_name="Azure OpenAI",
        api_key_env="AZURE_OPENAI_API_KEY",
    )
)
```

Field names are Python identifiers, so use underscores: the reference above is
`@azure_openai:gpt-4o`. A `config/models.yaml` profile *pinned* to the new name additionally
needs the name in the `BackendName` literal at the top of the same file; plain `@provider:id`
references do not. Environment overrides fold into the same structure, lowercased:

```bash
LITERESIDENT__PROVIDERS__AZURE_OPENAI__BASE_URL=https://staging.openai.azure.com/v1
```

## 7. A protocol nobody has written yet

When the wire format is genuinely new, implement the six-method `InferenceBackend` protocol and
register the name. Nothing else in the app knows or cares how the model is served.

```python
# src/literesident/models/my_backend.py
import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from literesident.config import BackendEndpointSettings
from literesident.models.base import (
    BackendError,
    BackendStatus,
    ChatMessage,
    FinishReason,
    GenerationRequest,
    GenerationStats,
    LoadedModel,
    RemoteModel,
    StreamEvent,
)
from literesident.models.http_utils import (
    bounded_get,
    client_timeout,
    describe_http_failure,
    open_client,
    read_error_excerpt,
)


class MyBackend:
    """Whatever protocol this model speaks, behind the app's normal contracts."""

    name = "my_backend"
    runs_remotely = True  # False if it loads weights on this machine and needs RAM budget

    def __init__(
        self,
        endpoint: BackendEndpointSettings,
        *,
        api_key: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._endpoint = endpoint
        self._transport = transport  # only for a test double; live traffic needs no proxy
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    async def stream(self, request: GenerationRequest) -> AsyncIterator[StreamEvent]:
        stats = GenerationStats(
            model=request.model,
            backend=self.name,
            prompt_tokens=None,
            completion_tokens=0,
            token_counts="estimated",
        )
        payload = {
            "input": [message.model_dump() for message in request.messages()],
            "max_output_tokens": request.max_tokens,
            "stop": request.stop,
        }
        try:
            async with open_client(
                self._endpoint, headers=self._headers, transport=self._transport
            ) as client:
                async with client.stream("POST", "/complete", json=payload) as response:
                    if response.status_code >= 400:
                        body = await read_error_excerpt(response)
                        raise BackendError(f"{self.name} HTTP {response.status_code}: {body}")
                    async for line in response.aiter_lines():
                        if not line:
                            continue
                        event: dict[str, Any] = json.loads(line)
                        text = event.get("delta") or ""
                        if text:
                            stats.completion_tokens = (stats.completion_tokens or 0) + 1
                            yield StreamEvent(text=text)
                        if event.get("done"):
                            yield StreamEvent(
                                done=True,
                                finish_reason=FinishReason.STOP,
                                stats=stats,
                            )
                            return
        except httpx.HTTPError as exc:
            raise describe_http_failure(exc, url=self._endpoint.base_url) from exc
        raise BackendError(f"{self.name} closed the stream without a completion event")

    async def ping(self) -> BackendStatus:
        try:
            async with open_client(self._endpoint, headers=self._headers) as client:
                response = await bounded_get(client, "/health", limit=4096)
        except httpx.HTTPError as exc:
            return BackendStatus(reachable=False, error=str(exc))
        return BackendStatus(reachable=response.status_code < 500)

    async def list_models(self) -> list[RemoteModel]:
        async with open_client(self._endpoint, headers=self._headers) as client:
            response = await bounded_get(client, "/models")
        return [RemoteModel(name=str(item["id"])) for item in response.json()["data"]]

    async def loaded_models(self) -> list[LoadedModel] | None:
        return None  # None means "this backend cannot tell", which the guard respects

    async def preload(self, request: GenerationRequest) -> None:
        return None  # nothing to warm for a hosted model

    async def unload_model(self, model_name: str) -> None:
        return None
```

Three rules make it a citizen of the app rather than a bolt-on:

1. **Always finish with a `done=True` event carrying `stats`.** The resident loop refuses an
   answer that never signals completion, and the token ledger is built from those stats.
2. **Raise the right error class.** `BackendUnavailableError` means "nothing was produced, a
   fallback may take over"; `BackendTimeoutError` and plain `BackendError` mean output may already
   exist, so no retry happens. That distinction is what stops duplicated answers.
3. **Never let a response body be unbounded.** Use `bounded_get` / `read_error_excerpt`; a lying
   server should cost you an error, not your RAM.

Then name it in two places:

```python
# src/literesident/config.py — BackendName is the whitelist every lookup checks
BackendName = Literal["ollama", "llama_cpp", "llama_cpp_sharded", ..., "my_backend"]
LOCAL_BACKEND_NAMES = ("ollama", "llama_cpp", "llama_cpp_sharded")  # add if it runs here

# src/literesident/models/resident.py — the single construction switch
def build_backend(name: BackendName, settings: Settings) -> InferenceBackend:
    if name == "my_backend":
        return MyBackend(settings.backends.endpoint(name), api_key=settings.provider_api_key(name))
    ...
```

`role: resident` in a profile additionally requires the backend to appear in
`resident_model.backend`'s allowed values, which is deliberately narrowed to the native runtime.

## 8. Calling any of it from software you are building

The public surface is OpenAI-shaped, so an existing client only needs a base URL. Start the
service first:

```bash
.venv/Scripts/python.exe -m literesident.main serve --port 8000
```

```python
# pip install openai
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="not-needed")

stream = client.chat.completions.create(
    model="qwen3.5:4b",              # a registry profile
    messages=[{"role": "user", "content": "Explain runtime sharding"}],
    stream=True,
)
for chunk in stream:
    piece = chunk.choices[0].delta.content
    if piece:
        print(piece, end="", flush=True)
    if chunk.choices[0].finish_reason:
        print("\n", chunk.model_extra["literesident"]["stats"]["peak_backend_rss_gb"], "GB peak")

answer = client.chat.completions.create(
    model="@openai:gpt-4o-mini",     # a cloud reference, resolved from .env
    messages=[{"role": "user", "content": "Draft a one-paragraph summary"}],
)
```

```javascript
// Browser or Node: the same endpoint, no SDK required
const response = await fetch("http://127.0.0.1:8000/v1/chat/completions", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    model: "qwen3.5:4b",
    stream: true,
    knowledge_base_id: "kb_12fa90",
    attachment_ids: ["att_41c7be"],
    messages: [{ role: "user", content: "What did the attached lecture say about drift?" }],
  }),
});
```

`/v1/chat/completions` answers are complete by construction: an unclosed code fence is continued
automatically, up to twice, and the request is re-fitted to the backend's window instead of
returning a raw overflow 400.

### Responses your code should expect

| Status | Meaning | What to do |
| --- | --- | --- |
| `200` | answer, or an SSE stream ending in `finish_reason` | read `literesident.stats` for token and RAM accounting |
| `400` | malformed body, oversized conversation, or context overflow | shorten the transcript or attach a document |
| `404` | model not registered, or provider unknown | `GET /v1/models` or `GET /v1/providers` |
| `413` | body over `api.max_request_body_bytes` | upload the file to a knowledge base instead |
| `503` | RAM guard refused the load, no key set, or backend down | free RAM, unload a model, or set the key |

The RAM guard never loads what does not fit: `projected_ram_gb` comes from
`estimated_ram_gb` when measured, otherwise on-disk size × `hardware.ram_estimate_overhead`, and
`hardware.min_free_after_load_gb` must still be free afterwards. A cloud reference is exempt
because no weights reach this machine.

## 9. Making it visible in the UI

A profile or a key is enough — the picker reads `/v1/ui/bootstrap`, so no UI change is needed:

* local profiles show their RAM estimate, install state and load state;
* providers appear under **Cloud models** with their key status, and expanding one lists that
  vendor's own catalogue to pick `@provider:id` from;
* picking a cloud model survives a status refresh, because availability for a reference is judged
  by its key rather than by the local registry.

## 10. Checklist for a model type that does not exist yet

1. `config/settings.yaml`: endpoint (URL, timeouts, `process_names`, `api_key_env`, `kind`).
2. `.env`: the key, if any. Never in `settings.yaml` or `models.yaml`.
3. Adapter: reuse `openai_compat`, or add a class implementing the six-method protocol.
4. `config.py`: add the name to `BackendName` (and `LOCAL_BACKEND_NAMES` if it loads weights here).
5. `resident.py`: extend `build_backend()`; keep `runs_remotely` honest so the guard budgets RAM.
6. `config/models.yaml`: a profile with a *measured* `estimated_ram_gb` for anything local.
7. `tests/test_providers.py` / `tests/test_backends.py`: one streaming test per new path,
   including the failure it must not retry.
8. `README.md` and this guide: what to set, and what the app refuses to do.
