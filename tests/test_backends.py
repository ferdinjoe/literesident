# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

import asyncio
import json

import httpx
import pytest
from pydantic import ValidationError

from literesident.config import BackendEndpointSettings, OpenAiCompatEndpointSettings
from literesident.models import GenerationRequest
from literesident.models.base import (
    BackendHTTPError,
    BackendTimeoutError,
    FinishReason,
    measure_stream,
)
from literesident.models.ollama import OllamaBackend
from literesident.models.openai_compat import OpenAiCompatBackend


def collect(stream):
    async def run():
        return [event async for event in stream]

    return asyncio.run(run())


def generation_request():
    return GenerationRequest(
        model="test-model",
        prompt="Hello",
        system_prompt="Be concise.",
        max_tokens=32,
        temperature=0.7,
        top_p=0.8,
        top_k=20,
        num_gpu=0,
        num_thread=8,
        thinking=False,
    )


def test_a_request_carries_no_native_tuning_until_a_profile_pins_it():
    request = generation_request()
    assert (request.batch_size, request.ubatch_size, request.batch_threads) == (None, None, None)
    assert request.flash_attn is None


def test_a_request_refuses_a_physical_batch_larger_than_its_logical_batch():
    with pytest.raises(ValidationError, match="ubatch_size"):
        GenerationRequest(model="test-model", prompt="Hello", batch_size=512, ubatch_size=1024)


def test_a_request_rejects_a_flash_attn_mode_the_runtime_does_not_offer():
    with pytest.raises(ValidationError, match="flash_attn"):
        GenerationRequest(model="test-model", prompt="Hello", flash_attn="always")


class ScriptedStream(httpx.AsyncByteStream):
    def __init__(self, lines: list[str], error: httpx.HTTPError | None = None) -> None:
        self.lines = lines
        self.error = error

    async def __aiter__(self):
        for line in self.lines:
            yield f"{line}\n".encode()
        if self.error is not None:
            raise self.error


def test_ollama_stream_parses_text_counts_and_timing():
    lines = [
        {"message": {"content": "Hel"}, "done": False},
        {"message": {"content": "lo"}, "done": False},
        {
            "message": {"content": ""},
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 9,
            "eval_count": 2,
            "eval_duration": 500_000_000,
            "load_duration": 100_000_000,
        },
    ]
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        body = "\n".join(json.dumps(line) for line in lines)
        return httpx.Response(200, content=body)

    endpoint = BackendEndpointSettings(base_url="http://ollama.test")
    backend = OllamaBackend(endpoint, transport=httpx.MockTransport(handler))
    events = collect(backend.stream(generation_request()))
    assert "".join(event.text for event in events) == "Hello"
    assert events[-1].done
    assert events[-1].stats.prompt_tokens == 9
    assert events[-1].stats.completion_tokens == 2
    assert events[-1].stats.backend_tokens_per_second == 4.0
    assert events[-1].stats.tokens_per_second == 4.0
    assert seen["think"] is False
    assert seen["options"]["num_gpu"] == 0
    assert seen["options"]["num_thread"] == 8


def test_ollama_stream_preserves_length_finish_reason():
    lines = [
        {"message": {"content": "```python\nprint('hello')"}, "done": False},
        {
            "message": {"content": ""},
            "done": True,
            "done_reason": "length",
            "prompt_eval_count": 9,
            "eval_count": 32,
        },
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content="\n".join(json.dumps(line) for line in lines))

    endpoint = BackendEndpointSettings(base_url="http://ollama.test")
    backend = OllamaBackend(endpoint, transport=httpx.MockTransport(handler))

    events = collect(backend.stream(generation_request()))

    assert events[-1].finish_reason == FinishReason.LENGTH
    assert events[-1].stats.completion_tokens == 32


def test_ollama_silent_cold_start_uses_first_token_timeout():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["read_timeout"] = request.extensions["timeout"]["read"]
        return httpx.Response(200, stream=ScriptedStream([], httpx.ReadTimeout("silent")))

    endpoint = BackendEndpointSettings(base_url="http://ollama.test")
    backend = OllamaBackend(endpoint, transport=httpx.MockTransport(handler))
    with pytest.raises(BackendTimeoutError, match="900 s"):
        collect(backend.stream(generation_request()))
    assert seen["read_timeout"] == 900


def test_ollama_stream_switches_to_idle_timeout_after_first_event():
    seen = {}
    line = json.dumps({"message": {"content": "Hello"}, "done": False})

    def handler(request: httpx.Request) -> httpx.Response:
        seen["read_timeout"] = request.extensions["timeout"]["read"]
        return httpx.Response(
            200,
            stream=ScriptedStream([line], httpx.ReadTimeout("silent after output")),
        )

    endpoint = BackendEndpointSettings(base_url="http://ollama.test")
    backend = OllamaBackend(endpoint, transport=httpx.MockTransport(handler))
    with pytest.raises(BackendTimeoutError, match="300 s"):
        collect(backend.stream(generation_request()))
    assert seen["read_timeout"] == 900


def test_openai_stream_waits_for_usage_and_emits_one_completion():
    chunks = [
        {"choices": [{"delta": {"content": "Hi"}}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        {
            "usage": {"prompt_tokens": 5, "completion_tokens": 1},
            "timings": {"predicted_per_second": 12.5},
        },
    ]
    body = "\n\n".join(f"data: {json.dumps(chunk)}" for chunk in chunks)
    body += "\n\ndata: [DONE]\n\n"
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    endpoint = OpenAiCompatEndpointSettings(base_url="http://llama.test/v1")
    backend = OpenAiCompatBackend(endpoint, transport=httpx.MockTransport(handler))
    events = collect(backend.stream(generation_request()))
    assert "".join(event.text for event in events) == "Hi"
    assert sum(event.done for event in events) == 1
    assert events[-1].stats.prompt_tokens == 5
    assert events[-1].stats.backend_tokens_per_second == 12.5
    assert events[-1].stats.tokens_per_second == 12.5
    assert seen["stream_options"]["include_usage"] is True
    assert seen["chat_template_kwargs"]["enable_thinking"] is False


def test_openai_stream_keeps_the_reasoning_channel_out_of_the_answer():
    chunks = [
        {"choices": [{"delta": {"reasoning_content": "Thin"}}]},
        {"choices": [{"delta": {"reasoning_content": "king"}}]},
        {"choices": [{"delta": {"content": "Answer"}}]},
        {"choices": [{"delta": {"reasoning": "legacy field"}, "finish_reason": "stop"}]},
        {"usage": {"prompt_tokens": 5, "completion_tokens": 3}},
    ]
    body = "\n\n".join(f"data: {json.dumps(chunk)}" for chunk in chunks)
    body += "\n\ndata: [DONE]\n\n"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    endpoint = OpenAiCompatEndpointSettings(base_url="http://llama.test/v1")
    backend = OpenAiCompatBackend(endpoint, transport=httpx.MockTransport(handler))
    events = collect(backend.stream(generation_request()))
    assert "".join(event.reasoning_text for event in events) == "Thinkinglegacy field"
    assert "".join(event.text for event in events) == "Answer"
    assert sum(event.done for event in events) == 1


def test_reasoning_counts_as_generated_output_without_backend_usage():
    chunks = [
        {"choices": [{"delta": {"reasoning_content": "plan"}}]},
        {"choices": [{"delta": {"reasoning_content": "check"}}]},
        {"choices": [{"delta": {"content": "done"}}]},
        {"choices": [{"delta": {}, "finish_reason": "length"}]},
    ]
    body = "\n\n".join(f"data: {json.dumps(chunk)}" for chunk in chunks)
    body += "\n\ndata: [DONE]\n\n"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    endpoint = OpenAiCompatEndpointSettings(base_url="http://llama.test/v1")
    backend = OpenAiCompatBackend(endpoint, transport=httpx.MockTransport(handler))
    events = collect(backend.stream(generation_request()))
    assert events[-1].stats is not None
    assert events[-1].stats.completion_tokens == 3


def test_openai_stream_switches_to_idle_timeout_after_first_event():
    seen = {}
    chunk = json.dumps({"choices": [{"delta": {"content": "Hi"}}]})

    def handler(request: httpx.Request) -> httpx.Response:
        seen["read_timeout"] = request.extensions["timeout"]["read"]
        return httpx.Response(
            200,
            stream=ScriptedStream([f"data: {chunk}", ""], httpx.ReadTimeout("silent")),
        )

    endpoint = OpenAiCompatEndpointSettings(base_url="http://llama.test/v1")
    backend = OpenAiCompatBackend(endpoint, transport=httpx.MockTransport(handler))
    with pytest.raises(BackendTimeoutError, match="300 s"):
        collect(backend.stream(generation_request()))
    assert seen["read_timeout"] == 900


def test_stream_stats_fall_back_to_client_timing(monkeypatch):
    monkeypatch.setattr("literesident.models.base.perf_counter", lambda: 12.0)
    stats = measure_stream(
        "test-model",
        "ollama",
        prompt_tokens=5,
        completion_tokens=10,
        fallback_completion_tokens=1,
        started=10.0,
        first_token_at=11.0,
    )
    assert stats.tokens_per_second == 10.0
    assert stats.backend_tokens_per_second is None


def test_backend_http_error_is_classified():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "model not found"})

    endpoint = BackendEndpointSettings(base_url="http://ollama.test")
    backend = OllamaBackend(endpoint, transport=httpx.MockTransport(handler))
    try:
        collect(backend.stream(generation_request()))
    except BackendHTTPError as exc:
        assert exc.status_code == 404
        assert "model not found" in exc.detail
    else:
        raise AssertionError("expected BackendHTTPError")


def test_ollama_ping_and_model_listing():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.18"})
        return httpx.Response(
            200,
            json={
                "models": [
                    {
                        "name": "tiny:latest",
                        "size": 2 * 1024**3,
                        "details": {"quantization_level": "Q4_K_M"},
                    }
                ]
            },
        )

    endpoint = BackendEndpointSettings(base_url="http://ollama.test")
    backend = OllamaBackend(endpoint, transport=httpx.MockTransport(handler))

    async def run():
        status = await backend.ping()
        models = await backend.list_models()
        return status, models

    status, models = asyncio.run(run())
    assert status.reachable
    assert status.version == "0.40.18"
    assert models[0].name == "tiny:latest"
    assert models[0].size_gb == 2.0


def test_ollama_unload_uses_empty_prompt_and_zero_keep_alive():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"done": True})

    endpoint = BackendEndpointSettings(base_url="http://ollama.test")
    backend = OllamaBackend(endpoint, transport=httpx.MockTransport(handler))
    asyncio.run(backend.unload_model("tiny"))
    assert seen == {"model": "tiny", "prompt": "", "keep_alive": 0, "stream": False}


def test_ollama_preload_uses_cpu_options_and_resident_keep_alive():
    seen = {}
    timeouts = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen.update(json.loads(request.content))
        timeouts.append(request.extensions["timeout"]["read"])
        return httpx.Response(200, json={"done": True})

    request = generation_request()
    request.keep_alive = "30m"
    endpoint = BackendEndpointSettings(base_url="http://ollama.test")
    backend = OllamaBackend(endpoint, transport=httpx.MockTransport(handler))
    asyncio.run(backend.preload(request))
    assert seen == {
        "path": "/api/generate",
        "model": "test-model",
        "prompt": "",
        "stream": False,
        "think": False,
        "keep_alive": "30m",
        "options": {"num_ctx": 4096, "num_gpu": 0, "num_thread": 8, "num_predict": 1},
    }
    assert timeouts == [900]
