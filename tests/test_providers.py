"""Offline tests for the cloud-provider adapters. Every request goes through a mock transport."""

import asyncio
import json

import httpx
import pytest

<<<<<<< HEAD
from qwencpu.config import ProviderEndpointSettings, load_settings
from qwencpu.models.anthropic import AnthropicBackend, merge_turns
from qwencpu.models.base import (
=======
from literesident.config import ProviderEndpointSettings, load_settings
from literesident.models.anthropic import AnthropicBackend, merge_turns
from literesident.models.base import (
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
    BackendError,
    BackendStatus,
    BackendUnavailableError,
    ChatMessage,
    FinishReason,
    GenerationRequest,
    ProviderHTTPError,
)
<<<<<<< HEAD
from qwencpu.models.cloud import cloud_ref, parse_cloud_ref
from qwencpu.models.gemini import GeminiBackend
from qwencpu.models.openai_compat import OpenAiCompatBackend
from qwencpu.models.registry import EstimateSource, ModelRegistry, ModelSpec
from qwencpu.models.resident import ResidentModel, build_backend
=======
from literesident.models.cloud import cloud_ref, parse_cloud_ref
from literesident.models.gemini import GeminiBackend
from literesident.models.openai_compat import OpenAiCompatBackend
from literesident.models.registry import EstimateSource, ModelRegistry, ModelSpec
from literesident.models.resident import ResidentModel, build_backend
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
from tests.fakes import FakeBackend, completion_events

SECRET = "sk-prov-abcdefghijklmnopqrstuvwxyz-0123456789"


def collect(stream):
    async def run():
        return [event async for event in stream]

    return asyncio.run(run())


def generation_request(**overrides):
    base = dict(
        model="provider-model",
        prompt="Hello",
        system_prompt="Be concise.",
        max_tokens=32,
        temperature=0.7,
        top_p=0.8,
        top_k=20,
        thinking=False,
    )
    base.update(overrides)
    return GenerationRequest(**base)


def openai_endpoint(**overrides):
    base = dict(
        base_url="https://api.openai.test/v1",
        api_key_env="OPENAI_API_KEY",
        display_name="OpenAI",
        timeout_seconds=30,
        first_token_timeout_seconds=30,
    )
    base.update(overrides)
    return ProviderEndpointSettings(**base)


def anthropic_endpoint(**overrides):
    return openai_endpoint(
        base_url="https://api.anthropic.test/v1",
        api_key_env="ANTHROPIC_API_KEY",
        display_name="Anthropic",
        kind="anthropic",
        **overrides,
    )


def gemini_endpoint(**overrides):
    return openai_endpoint(
        base_url="https://generativelanguage.test/v1beta",
        api_key_env="GEMINI_API_KEY",
        display_name="Google Gemini",
        kind="gemini",
        **overrides,
    )


def sse(payloads):
    return "\n".join(
        item if isinstance(item, str) else f"data: {json.dumps(item)}" for item in payloads
    )


class Recorder:
    """Captures the outgoing request so a test can assert on headers and body."""

    def __init__(self, response: httpx.Response):
        self.response = response
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.response

    @property
    def request(self) -> httpx.Request:
        assert len(self.requests) == 1
        return self.requests[0]

    @property
    def body(self) -> dict:
        return json.loads(self.request.content)


def backend_with(backend, response):
    recorder = Recorder(response)
    transport = httpx.MockTransport(recorder)
    backend._transport = transport
    return recorder


# --------------------------------------------------------------------------------------
# OpenAI-compatible providers
# --------------------------------------------------------------------------------------


def openai_events(text="Hello", prompt_tokens=11, completion_tokens=3):
    return sse(
        [
            {"choices": [{"delta": {"content": text}}]},
            {
                "choices": [{"delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
            },
            "data: [DONE]",
        ]
    )


def test_openai_provider_sends_the_key_as_a_bearer_token_and_streams_the_answer():
    backend = OpenAiCompatBackend(
        openai_endpoint(), name="openai", api_key=SECRET, runs_remotely=True
    )
    recorder = backend_with(backend, httpx.Response(200, text=openai_events()))
    events = collect(backend.stream(generation_request()))
    assert "".join(event.text for event in events) == "Hello"
    assert events[-1].done
    assert events[-1].stats.prompt_tokens == 11
    assert events[-1].stats.completion_tokens == 3
    assert events[-1].stats.token_counts == "backend"
    assert recorder.request.headers["authorization"] == f"Bearer {SECRET}"
    assert recorder.request.url.path == "/v1/chat/completions"
    assert recorder.body["model"] == "provider-model"
    assert recorder.body["messages"][0] == {"role": "system", "content": "Be concise."}


def test_openai_provider_omits_top_k_unless_the_vendor_declares_it():
    without = OpenAiCompatBackend(
        openai_endpoint(), name="openai", api_key=SECRET, runs_remotely=True
    )
    recorder = backend_with(without, httpx.Response(200, text=openai_events()))
    collect(without.stream(generation_request()))
    assert "top_k" not in recorder.body

    with_top_k = OpenAiCompatBackend(
        openai_endpoint(),
        name="groq",
        api_key=SECRET,
        runs_remotely=True,
        include_top_k=True,
    )
    recorder = backend_with(with_top_k, httpx.Response(200, text=openai_events()))
    collect(with_top_k.stream(generation_request()))
    assert recorder.body["top_k"] == 20


def test_provider_without_a_key_refuses_before_reaching_the_network():
    backend = OpenAiCompatBackend(openai_endpoint(), name="openai", runs_remotely=True)

    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"no request may be sent without a key: {request.url}")

    backend._transport = httpx.MockTransport(handler)
    with pytest.raises(BackendUnavailableError, match=r"OPENAI_API_KEY"):
        collect(backend.stream(generation_request()))
    status = asyncio.run(backend.ping())
    assert status.reachable is False
    assert "OPENAI_API_KEY" in status.error


def test_provider_health_is_key_presence_rather_than_a_request():
    backend = OpenAiCompatBackend(
        openai_endpoint(), name="openai", api_key=SECRET, runs_remotely=True
    )

    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("health must not contact the provider on every poll")

    backend._transport = httpx.MockTransport(handler)
    assert asyncio.run(backend.ping()) == BackendStatus(
        reachable=True, version="api key configured"
    )


@pytest.mark.parametrize(
    ("status_code", "fragment"),
    [
        (401, "rejected the credentials"),
        (403, "rejected the credentials"),
        (404, "has no such model"),
        (429, "rate-limiting"),
        (503, "server-side failure"),
        (400, "rejected the request"),
    ],
)
def test_provider_error_statuses_are_described_actionably(status_code, fragment):
    backend = OpenAiCompatBackend(
        openai_endpoint(), name="openai", api_key=SECRET, runs_remotely=True
    )
    backend._transport = httpx.MockTransport(
        lambda request: httpx.Response(status_code, text='{"error":{"message":"no"}}')
    )
    with pytest.raises(ProviderHTTPError) as refused:
        collect(backend.stream(generation_request()))
    assert fragment in str(refused.value)
    assert refused.value.status_code == status_code


def test_a_provider_error_never_echoes_the_api_key():
    backend = OpenAiCompatBackend(
        openai_endpoint(), name="openai", api_key=SECRET, runs_remotely=True
    )
    backend._transport = httpx.MockTransport(
        lambda request: httpx.Response(401, text=f'{{"error":"bad key {SECRET}"}}')
    )
    with pytest.raises(ProviderHTTPError) as refused:
        collect(backend.stream(generation_request()))
    assert SECRET not in str(refused.value)
    assert SECRET not in repr(refused.value.__dict__.get("advice", ""))


def test_openai_provider_lists_models_from_the_vendor():
    backend = OpenAiCompatBackend(
        openai_endpoint(), name="openai", api_key=SECRET, runs_remotely=True
    )
    recorder = backend_with(
        backend, httpx.Response(200, json={"data": [{"id": "provider-model"}]})
    )
    assert [model.name for model in asyncio.run(backend.list_models())] == ["provider-model"]
    assert recorder.request.headers["authorization"] == f"Bearer {SECRET}"


def test_provider_backends_report_no_locally_loaded_models():
    backend = OpenAiCompatBackend(
        openai_endpoint(), name="openai", api_key=SECRET, runs_remotely=True
    )
    assert asyncio.run(backend.loaded_models()) is None


# --------------------------------------------------------------------------------------
# Anthropic
# --------------------------------------------------------------------------------------


def anthropic_lines(text="Hello", input_tokens=9, output_tokens=2, stop_reason="end_turn"):
    events = [
        {"type": "message_start", "message": {"usage": {"input_tokens": input_tokens}}},
        {"type": "content_block_delta", "delta": {"type": "text_delta", "text": text}},
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason},
            "usage": {"output_tokens": output_tokens},
        },
        {"type": "message_stop"},
    ]
    return "\n".join(f"data: {json.dumps(event)}" for event in events)


def test_anthropic_stream_parses_text_usage_and_completion():
    backend = AnthropicBackend(anthropic_endpoint(), api_key=SECRET)
    recorder = backend_with(backend, httpx.Response(200, text=anthropic_lines()))
    events = collect(backend.stream(generation_request()))
    assert "".join(event.text for event in events) == "Hello"
    completion = events[-1]
    assert completion.done and completion.finish_reason is FinishReason.STOP
    assert completion.stats.prompt_tokens == 9
    assert completion.stats.completion_tokens == 2
    assert recorder.request.headers["x-api-key"] == SECRET
    assert recorder.request.headers["anthropic-version"] == "2023-06-01"
    assert recorder.request.url.path == "/v1/messages"


def test_anthropic_payload_moves_system_out_and_alternates_roles():
    backend = AnthropicBackend(anthropic_endpoint(), api_key=SECRET)
    recorder = backend_with(backend, httpx.Response(200, text=anthropic_lines()))
    request = generation_request(
        context=(
            ChatMessage(role="user", content="first"),
            ChatMessage(role="user", content="second before an answer"),
            ChatMessage(role="assistant", content="an answer"),
        )
    )
    collect(backend.stream(request))
    body = recorder.body
    assert body["system"] == "Be concise."
    assert body["max_tokens"] == 32
    assert [turn["role"] for turn in body["messages"]] == ["user", "assistant", "user"]
    assert body["messages"][0]["content"] == "first\n\nsecond before an answer"
    assert "top_k" not in body


def test_anthropic_length_finish_reason_is_preserved():
    backend = AnthropicBackend(anthropic_endpoint(), api_key=SECRET)
    backend_with(backend, httpx.Response(200, text=anthropic_lines(stop_reason="max_tokens")))
    events = collect(backend.stream(generation_request()))
    assert events[-1].finish_reason is FinishReason.LENGTH


def test_anthropic_reports_a_streamed_error_event():
    backend = AnthropicBackend(anthropic_endpoint(), api_key=SECRET)
    body = "data: " + json.dumps(
        {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}
    )
    backend_with(backend, httpx.Response(200, text=body))
    with pytest.raises(BackendError, match="overloaded_error"):
        collect(backend.stream(generation_request()))


def test_anthropic_requires_the_key_before_streaming():
    backend = AnthropicBackend(anthropic_endpoint())
    with pytest.raises(BackendUnavailableError, match="ANTHROPIC_API_KEY"):
        collect(backend.stream(generation_request()))


def test_merge_turns_starts_with_a_user_turn():
    turns = merge_turns([ChatMessage(role="assistant", content="prose")])
    assert [turn["role"] for turn in turns] == ["user", "assistant"]


def test_anthropic_lists_models_and_holds_no_local_memory():
    backend = AnthropicBackend(anthropic_endpoint(), api_key=SECRET)
    recorder = backend_with(
        backend, httpx.Response(200, json={"data": [{"id": "claude-model"}]})
    )
    assert [model.name for model in asyncio.run(backend.list_models())] == ["claude-model"]
    assert recorder.response.status_code == 200
    assert asyncio.run(backend.loaded_models()) == []


# --------------------------------------------------------------------------------------
# Gemini
# --------------------------------------------------------------------------------------


def gemini_lines(
    text="Hello", prompt_tokens=7, candidate_tokens=2, finish_reason="STOP", parts=None
):
    chunk = {
        "candidates": [
            {
                "content": {"role": "model", "parts": parts or [{"text": text}]},
                "finishReason": finish_reason,
            }
        ],
        "usageMetadata": {
            "promptTokenCount": prompt_tokens,
            "candidatesTokenCount": candidate_tokens,
        },
    }
    return "\n".join(
        [
            f"data: {json.dumps(chunk)}",
            "data: " + json.dumps({"candidates": []}),
        ]
    )


def test_gemini_stream_parses_text_and_usage():
    backend = GeminiBackend(gemini_endpoint(), api_key=SECRET)
    recorder = backend_with(backend, httpx.Response(200, text=gemini_lines()))
    events = collect(backend.stream(generation_request()))
    assert "".join(event.text for event in events) == "Hello"
    completion = events[-1]
    assert completion.done and completion.finish_reason is FinishReason.STOP
    assert completion.stats.prompt_tokens == 7
    assert completion.stats.completion_tokens == 2
    assert recorder.request.headers["x-goog-api-key"] == SECRET
    assert recorder.request.url.path == "/v1beta/models/provider-model:streamGenerateContent"
    assert recorder.request.url.params["alt"] == "sse"


def test_gemini_payload_maps_roles_system_and_sampling():
    backend = GeminiBackend(gemini_endpoint(), api_key=SECRET)
    recorder = backend_with(backend, httpx.Response(200, text=gemini_lines()))
    request = generation_request(
        context=(
            ChatMessage(role="user", content="earlier"),
            ChatMessage(role="assistant", content="earlier answer"),
        ),
        stop=["###"],
    )
    collect(backend.stream(request))
    body = recorder.body
    assert body["systemInstruction"]["parts"][0]["text"] == "Be concise."
    assert [turn["role"] for turn in body["contents"]] == ["user", "model", "user"]
    assert body["generationConfig"]["maxOutputTokens"] == 32
    assert body["generationConfig"]["stopSequences"] == ["###"]
    assert body["generationConfig"]["topK"] == 20


def test_gemini_skips_reasoning_parts_and_reports_length_completion():
    backend = GeminiBackend(gemini_endpoint(), api_key=SECRET)
    body = gemini_lines(
        finish_reason="MAX_TOKENS",
        parts=[{"text": "hidden reasoning", "thought": True}, {"text": "visible"}],
    )
    backend_with(backend, httpx.Response(200, text=body))
    events = collect(backend.stream(generation_request()))
    assert "".join(event.text for event in events) == "visible"
    assert events[-1].finish_reason is FinishReason.LENGTH


def test_gemini_reports_a_blocked_prompt():
    backend = GeminiBackend(gemini_endpoint(), api_key=SECRET)
    body = "data: " + json.dumps({"promptFeedback": {"blockReason": "SAFETY"}})
    backend_with(backend, httpx.Response(200, text=body))
    with pytest.raises(BackendError, match="safety filter"):
        collect(backend.stream(generation_request()))


def test_gemini_requires_the_key_and_lists_models():
    without_key = GeminiBackend(gemini_endpoint())
    with pytest.raises(BackendUnavailableError, match="GEMINI_API_KEY"):
        collect(without_key.stream(generation_request()))

    backend = GeminiBackend(gemini_endpoint(), api_key=SECRET)
    backend_with(
        backend,
        httpx.Response(200, json={"models": [{"name": "models/gemini-test"}]}),
    )
    assert [model.name for model in asyncio.run(backend.list_models())] == ["gemini-test"]


# --------------------------------------------------------------------------------------
# Construction from settings
# --------------------------------------------------------------------------------------


def test_build_backend_selects_the_adapter_each_provider_needs():
    settings = load_settings(
        environ={
            "OPENAI_API_KEY": SECRET,
            "ANTHROPIC_API_KEY": SECRET,
            "GEMINI_API_KEY": SECRET,
        }
    )
    assert isinstance(build_backend("openai", settings), OpenAiCompatBackend)
    assert isinstance(build_backend("anthropic", settings), AnthropicBackend)
    assert isinstance(build_backend("gemini", settings), GeminiBackend)
    assert isinstance(build_backend("dashscope", settings), OpenAiCompatBackend)
    assert build_backend("openai", settings).runs_remotely is True
    assert build_backend("llama_cpp_sharded", settings).runs_remotely is False


def test_local_backends_are_untouched_by_the_provider_settings():
<<<<<<< HEAD
    from qwencpu.models.ollama import OllamaBackend
=======
    from literesident.models.ollama import OllamaBackend
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)

    settings = load_settings(environ={})
    assert isinstance(build_backend("ollama", settings), OllamaBackend)
    assert getattr(build_backend("ollama", settings), "runs_remotely", False) is False


# --------------------------------------------------------------------------------------
# Cloud references through the resident path
# --------------------------------------------------------------------------------------


def cloud_resident(monkeypatch, settings, *, provider_backend, local_backend):
    """A resident whose local runtime and one provider are both fakes."""
    settings.resident_model.model_name = "test-model"
    settings.resident_model.backend = "llama_cpp_sharded"
    settings.resident_model.fallback_backend = None
    settings.hardware.min_free_after_load_gb = 0
    settings.telemetry.sample_interval_ms = 0
    monkeypatch.setattr(
<<<<<<< HEAD
        "qwencpu.models.resident.build_backend",
=======
        "literesident.models.resident.build_backend",
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
        lambda name, configured: provider_backend if name == "openai" else local_backend,
    )
    registry = ModelRegistry(
        {
            "test-model": ModelSpec(
                name="test-model",
                estimated_ram_gb=0.5,
                estimate_source=EstimateSource.CONFIGURED,
            )
        }
    )
    return ResidentModel(settings, registry)


def provider_pair():
    local = FakeBackend("llama_cpp_sharded", events=completion_events(model="test-model"))
    remote = FakeBackend("openai", events=completion_events(model="gpt-4o-mini", backend="openai"))
    remote.runs_remotely = True
    return local, remote


def test_a_cloud_reference_names_only_its_own_provider(settings):
    assert parse_cloud_ref("@openai:gpt-4o-mini", settings.providers) == ("openai", "gpt-4o-mini")
    assert cloud_ref("openai", "gpt-4o-mini") == "@openai:gpt-4o-mini"
    # A vendor id may itself contain a colon separator only for the model tag, so the first
    # one wins and the rest is the id.
    assert parse_cloud_ref("@gemini:models/gemini-test", settings.providers) == (
        "gemini",
        "models/gemini-test",
    )


def test_an_ordinary_name_is_never_read_as_a_cloud_reference(settings):
    assert parse_cloud_ref("gpt-4o-mini", settings.providers) is None
    assert parse_cloud_ref("@openai", settings.providers) is None
    assert parse_cloud_ref("@openai:", settings.providers) is None
    assert parse_cloud_ref("@nope:model", settings.providers) is None


def test_a_cloud_reference_streams_from_the_provider_not_a_local_model(monkeypatch, settings):
    local, remote = provider_pair()
    resident = cloud_resident(monkeypatch, settings, provider_backend=remote, local_backend=local)
    events = collect(resident.stream("Hello", model="@openai:gpt-4o-mini"))
    assert "".join(event.text for event in events if not event.done) == "Hello world"
    assert [request.model for request in remote.requests] == ["gpt-4o-mini"]
    assert local.requests == []


def test_a_provider_backend_never_joins_the_local_rotation(monkeypatch, settings):
    local, remote = provider_pair()
    resident = cloud_resident(monkeypatch, settings, provider_backend=remote, local_backend=local)
    collect(resident.stream("Hello", model="@openai:gpt-4o-mini"))
    # select_backend() and health() iterate the local dict only, so a cloud endpoint that
    # answers a ping cannot become the resident runtime.
    assert resident._backends == {"llama_cpp_sharded": local}
    assert resident._provider_backends == {"openai": remote}
    assert asyncio.run(resident.select_backend()) == ("llama_cpp_sharded", "test-model")
    assert "openai" not in asyncio.run(resident.health()).backends


def test_a_cloud_model_needs_no_registry_entry_and_no_ram(monkeypatch, settings):
    local, remote = provider_pair()
    resident = cloud_resident(monkeypatch, settings, provider_backend=remote, local_backend=local)
    assert resident.supports_model("@openai:gpt-4o-mini") is True
    assert resident.supports_model("gpt-4o-mini") is False
    decision = asyncio.run(resident._guard.check(remote, "gpt-4o-mini", role="general"))
    assert decision.allowed is True
    assert decision.projected_ram_gb == 0.0
    assert decision.estimate_source is EstimateSource.REMOTE


def test_preloading_a_cloud_reference_is_refused(monkeypatch, settings):
    local, remote = provider_pair()
    resident = cloud_resident(monkeypatch, settings, provider_backend=remote, local_backend=local)
    with pytest.raises(BackendError, match="cloud provider"):
        asyncio.run(resident.preload("@openai:gpt-4o-mini"))
    assert remote.load_requests == []
    assert local.load_requests == []


def test_an_unnamed_provider_reference_fails_before_any_request(monkeypatch, settings):
    local, remote = provider_pair()
    resident = cloud_resident(monkeypatch, settings, provider_backend=remote, local_backend=local)
    with pytest.raises(ValueError, match="names a provider"):
        collect(resident.stream("Hello", model="@nope:model"))
    assert remote.requests == [] and local.requests == []
