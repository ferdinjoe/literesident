# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

import asyncio
import json
from collections.abc import AsyncIterator
from types import SimpleNamespace

import psutil
import pytest

from literesident.config import BYTES_PER_GB
from literesident.models import (
    BackendError,
    BackendHTTPError,
    BackendTimeoutError,
    BackendUnavailableError,
    FinishReason,
    GenerationRequest,
    GenerationStats,
    RamBudgetError,
    ResidentModel,
    StreamEvent,
)
from literesident.models.base import BackendStatus, ChatMessage, LoadedModel
from literesident.models.context import ContextOverflowError
from literesident.models.registry import EstimateSource, ModelRegistry, ModelRole, ModelSpec
from literesident.models.sharded_llama_cpp import ShardedLlamaCppBackend
from tests.fakes import FakeBackend, completion_events


def install_backends(monkeypatch, settings, backends, model_specs=None):
    primary = "ollama" if "ollama" in backends else next(iter(backends))
    settings.resident_model.model_name = "test-model"
    settings.resident_model.backend = primary
    settings.deep_model.backend = primary
    settings.resident_model.fallback_backend = "llama_cpp" if "llama_cpp" in backends else None
    settings.resident_model.fallback_model_name = "fallback-model"
    settings.hardware.min_free_after_load_gb = 0
    settings.telemetry.sample_interval_ms = 0
    settings.backends.ollama.process_names = ()
    settings.backends.llama_cpp.process_names = ()
    monkeypatch.setattr(
        "literesident.models.resident.build_backend",
        lambda name, configured: backends[name],
    )
    specs = {
        name: ModelSpec(
            name=name,
            estimated_ram_gb=0.5,
            estimate_source=EstimateSource.CONFIGURED,
        )
        for name in ("test-model", "fallback-model")
    }
    specs.update(model_specs or {})
    registry = ModelRegistry(specs)
    return ResidentModel(settings, registry)


def collect(stream):
    async def run():
        return [event async for event in stream]

    return asyncio.run(run())


def scripted_backend(name, turns):
    class ScriptedBackend(FakeBackend):
        async def stream(self, request: GenerationRequest) -> AsyncIterator[StreamEvent]:
            self.requests.append(request)
            turn = turns[len(self.requests) - 1]
            if isinstance(turn, Exception):
                raise turn
            for event in turn:
                yield event

    return ScriptedBackend(name)


def completion_event(
    text: str = "",
    *,
    completion_tokens: int | None = 10,
    prompt_tokens: int | None = 10,
    finish_reason: FinishReason = FinishReason.STOP,
    latency_s: float = 1.0,
    backend_rate: float | None = None,
    load_latency_s: float | None = None,
    first_token_s: float | None = None,
) -> StreamEvent:
    return StreamEvent(
        text=text,
        done=True,
        finish_reason=finish_reason,
        stats=GenerationStats(
            model="test-model",
            backend="ollama",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            token_counts="backend" if completion_tokens is not None else "estimated",
            time_to_first_token_s=first_token_s,
            total_latency_s=latency_s,
            tokens_per_second=(
                completion_tokens / latency_s
                if completion_tokens is not None and latency_s > 0
                else None
            ),
            backend_tokens_per_second=backend_rate,
            load_latency_s=load_latency_s,
        ),
    )


def test_reasoning_streams_ahead_of_the_answer_and_stays_out_of_it(settings, monkeypatch):
    events = completion_events(backend="ollama", reasoning="Step one. Step two.")
    backend = FakeBackend("ollama", events=events)
    resident = install_backends(monkeypatch, settings, {"ollama": backend})
    result = asyncio.run(resident.generate("Hello", max_tokens=32))
    assert result.text == "Hello world"
    assert result.reasoning_text == "Step one. Step two."

    seen = asyncio.run(_collect_stream(resident, "Hello"))
    streamed = [event.reasoning_text for event in seen if event.reasoning_text]
    assert streamed == ["Step one. Step two."]
    assert "".join(event.text for event in seen) == "Hello world"


async def _collect_stream(resident, prompt: str) -> list[StreamEvent]:
    events: list[StreamEvent] = []
    async for event in resident.stream(prompt, max_tokens=32):
        events.append(event)
    return events


def test_generate_uses_cpu_settings_and_returns_text(settings, monkeypatch):
    backend = FakeBackend("ollama", events=completion_events(backend="ollama"))
    resident = install_backends(monkeypatch, settings, {"ollama": backend})
    result = asyncio.run(resident.generate("Hello", max_tokens=32))
    assert result.text == "Hello world"
    assert result.stats.backend == "ollama"
    assert result.stats.peak_backend_rss_gb is not None
    request = backend.requests[0]
    assert request.num_gpu == 0
    assert request.num_thread == settings.hardware.cpu_threads
    assert request.context_tokens == 4096
    assert request.thinking is False


def test_profile_cpu_threads_override_beats_the_global_setting(settings, monkeypatch):
    backend = FakeBackend("ollama", events=completion_events(backend="ollama"))
    resident = install_backends(
        monkeypatch,
        settings,
        {"ollama": backend},
        model_specs={
            "test-model": ModelSpec(
                name="test-model",
                estimated_ram_gb=0.5,
                estimate_source=EstimateSource.MEASURED,
                cpu_threads=10,
            )
        },
    )
    asyncio.run(resident.generate("Hello", max_tokens=32))
    request = backend.requests[0]
    assert request.num_thread == 10
    assert settings.hardware.cpu_threads == 16


def test_profile_without_a_thread_override_keeps_the_global_setting(settings, monkeypatch):
    backend = FakeBackend("ollama", events=completion_events(backend="ollama"))
    resident = install_backends(
        monkeypatch,
        settings,
        {"ollama": backend},
        model_specs={
            "test-model": ModelSpec(
                name="test-model",
                estimated_ram_gb=0.5,
                estimate_source=EstimateSource.MEASURED,
            )
        },
    )
    asyncio.run(resident.generate("Hello", max_tokens=32))
    assert backend.requests[0].num_thread == settings.hardware.cpu_threads


def test_profile_native_tuning_reaches_the_backend_request(settings, monkeypatch):
    backend = FakeBackend("ollama", events=completion_events(backend="ollama"))
    resident = install_backends(
        monkeypatch,
        settings,
        {"ollama": backend},
        model_specs={
            "test-model": ModelSpec(
                name="test-model",
                estimated_ram_gb=0.5,
                estimate_source=EstimateSource.MEASURED,
                batch_size=4096,
                ubatch_size=1024,
                batch_threads=4,
                flash_attn="auto",
            )
        },
    )
    asyncio.run(resident.generate("Hello", max_tokens=32))
    request = backend.requests[0]
    assert (request.batch_size, request.ubatch_size, request.batch_threads) == (4096, 1024, 4)
    assert request.flash_attn == "auto"


def test_generation_without_a_profile_leaves_tuning_to_the_native_default(settings, monkeypatch):
    backend = FakeBackend("ollama", events=completion_events(backend="ollama"))
    resident = install_backends(
        monkeypatch,
        settings,
        {"ollama": backend},
        model_specs={
            "test-model": ModelSpec(
                name="test-model",
                estimated_ram_gb=0.5,
                estimate_source=EstimateSource.MEASURED,
            )
        },
    )
    asyncio.run(resident.generate("Hello", max_tokens=32))
    request = backend.requests[0]
    assert request.batch_size is request.ubatch_size is request.batch_threads is None
    assert request.flash_attn is None


def test_unreachable_primary_selects_fallback(settings, monkeypatch):
    primary = FakeBackend("ollama", reachable=False)
    fallback = FakeBackend(
        "llama_cpp",
        events=completion_events(model="fallback-model", backend="llama_cpp"),
    )
    resident = install_backends(monkeypatch, settings, {"ollama": primary, "llama_cpp": fallback})
    result = asyncio.run(resident.generate("Hello"))
    assert result.stats.backend == "llama_cpp"
    assert result.stats.model == "fallback-model"
    assert primary.requests == []


def test_connect_failure_before_output_retries_fallback(settings, monkeypatch):
    primary = FakeBackend("ollama", stream_error=BackendUnavailableError("connection lost"))
    fallback = FakeBackend(
        "llama_cpp",
        events=completion_events(model="fallback-model", backend="llama_cpp"),
    )
    resident = install_backends(monkeypatch, settings, {"ollama": primary, "llama_cpp": fallback})
    result = asyncio.run(resident.generate("Hello"))
    assert result.text == "Hello world"
    assert len(primary.requests) == 1
    assert len(fallback.requests) == 1


@pytest.mark.parametrize("error_type", [BackendUnavailableError, BackendTimeoutError])
def test_partial_output_never_switches_backends(settings, monkeypatch, error_type):
    class InterruptingBackend(FakeBackend):
        async def stream(self, request: GenerationRequest) -> AsyncIterator[StreamEvent]:
            self.requests.append(request)
            yield StreamEvent(text="partial")
            raise error_type("connection lost after output")

    primary = InterruptingBackend("ollama")
    fallback = FakeBackend(
        "llama_cpp",
        events=completion_events(model="fallback-model", backend="llama_cpp"),
    )
    resident = install_backends(monkeypatch, settings, {"ollama": primary, "llama_cpp": fallback})

    async def run():
        events = []
        with pytest.raises(error_type):
            async for event in resident.stream("Hello"):
                events.append(event)
        return events

    events = asyncio.run(run())
    assert events[0].text == "partial"
    assert fallback.requests == []


def test_timeout_before_output_does_not_start_a_competing_fallback(settings, monkeypatch):
    primary = FakeBackend("ollama", stream_error=BackendTimeoutError("silent"))
    fallback = FakeBackend(
        "llama_cpp",
        events=completion_events(model="fallback-model", backend="llama_cpp"),
    )
    resident = install_backends(monkeypatch, settings, {"ollama": primary, "llama_cpp": fallback})
    with pytest.raises(BackendTimeoutError, match="silent"):
        asyncio.run(resident.generate("Hello"))
    assert len(primary.requests) == 1
    assert fallback.requests == []


def test_missing_completion_event_is_an_error(settings, monkeypatch):
    backend = FakeBackend("ollama", events=[])
    resident = install_backends(monkeypatch, settings, {"ollama": backend})
    with pytest.raises(BackendError, match="before signalling completion"):
        asyncio.run(resident.generate("Hello"))


def test_unclosed_code_fence_is_continued_with_remaining_budget(settings, monkeypatch):
    partial = '```python\nprint("hello")'
    backend = scripted_backend(
        "ollama",
        [
            [
                StreamEvent(text=partial),
                completion_event(
                    completion_tokens=20,
                    prompt_tokens=10,
                    latency_s=2.0,
                    backend_rate=10.0,
                    load_latency_s=0.5,
                    first_token_s=0.1,
                ),
            ],
            [
                StreamEvent(text="\n```"),
                completion_event(
                    text="\nDone.",
                    completion_tokens=10,
                    prompt_tokens=30,
                    latency_s=1.0,
                    backend_rate=20.0,
                    load_latency_s=0.25,
                    first_token_s=0.2,
                ),
            ],
        ],
    )
    resident = install_backends(monkeypatch, settings, {"ollama": backend})

    events = collect(resident.stream("Show a Python example", max_tokens=64))

    assert "".join(event.text for event in events) == f'{partial}\n```\nDone.'
    assert sum(event.done for event in events) == 1
    assert events[-1].text == ""
    assert events[-1].finish_reason == FinishReason.STOP
    assert len(backend.requests) == 2
    continuation = backend.requests[1]
    assert continuation.max_tokens == 44
    assert continuation.prompt.startswith("Continue the previous assistant answer")
    assert "do not repeat" in continuation.prompt.lower()
    assert continuation.context[-2].content == "Show a Python example"
    assert continuation.context[-1].role == "assistant"
    assert continuation.context[-1].content == partial
    stats = events[-1].stats
    assert stats.prompt_tokens == 40
    assert stats.completion_tokens == 30
    assert stats.total_latency_s == 3.0
    assert stats.tokens_per_second == 10.0
    assert stats.backend_tokens_per_second == pytest.approx(40 / 3)
    assert stats.time_to_first_token_s == 0.1
    assert stats.load_latency_s == 0.75


def test_explicit_continuation_can_close_an_existing_code_fence(settings, monkeypatch):
    partial = "```python\nprint('hello')"
    backend = scripted_backend(
        "ollama",
        [[StreamEvent(text="\n```\nDone."), completion_event()]],
    )
    resident = install_backends(monkeypatch, settings, {"ollama": backend})
    context = (
        ChatMessage(role="user", content="Show a Python example"),
        ChatMessage(role="assistant", content=partial),
    )

    events = collect(resident.stream("Continue", context=context, max_tokens=64))

    assert len(backend.requests) == 1
    assert "".join(event.text for event in events) == "\n```\nDone."
    assert events[-1].finish_reason == FinishReason.STOP


def test_explicit_continuation_filters_fragmented_repeated_output(settings, monkeypatch):
    partial = "```python\nprint('hello')"
    backend = scripted_backend(
        "ollama",
        [
            [
                StreamEvent(text="```py"),
                StreamEvent(text="thon\nprint('hel"),
                StreamEvent(text="lo')\n"),
                StreamEvent(text="\n```\nDone."),
                completion_event(),
            ]
        ],
    )
    resident = install_backends(monkeypatch, settings, {"ollama": backend})
    context = (
        ChatMessage(role="user", content="Show a Python example"),
        ChatMessage(role="assistant", content=partial),
    )

    events = collect(resident.stream("Continue answer", context=context, max_tokens=64))

    assert "".join(event.text for event in events) == "\n```\nDone."
    assert events[-1].stats.completion_tokens == 10


def test_automatic_continuation_filters_repeated_code_and_closes_fence(settings, monkeypatch):
    partial = "```python\nprint('hello')"
    backend = scripted_backend(
        "ollama",
        [
            [StreamEvent(text=partial), completion_event(completion_tokens=20)],
            [
                StreamEvent(text="```python\nprint('hello')\n"),
                StreamEvent(text="```\nDone."),
                completion_event(completion_tokens=10),
            ],
        ],
    )
    resident = install_backends(monkeypatch, settings, {"ollama": backend})

    events = collect(resident.stream("Show a Python example", max_tokens=64))

    assert "".join(event.text for event in events) == f"{partial}\n```\nDone."
    assert len(backend.requests) == 2
    assert events[-1].stats.completion_tokens == 30


def test_continuation_filter_preserves_new_lines(settings, monkeypatch):
    partial = "```python\nprint('hello')"
    backend = scripted_backend(
        "ollama",
        [
            [
                StreamEvent(text="\nprint('hello')\n"),
                StreamEvent(text="print('this line is new')\n"),
                StreamEvent(text="```\nFinished."),
                completion_event(),
            ]
        ],
    )
    resident = install_backends(monkeypatch, settings, {"ollama": backend})
    context = (
        ChatMessage(role="user", content="Show a Python example"),
        ChatMessage(role="assistant", content=partial),
    )

    events = collect(resident.stream("keep going", context=context, max_tokens=64))

    assert "".join(event.text for event in events) == (
        "\nprint('this line is new')\n```\nFinished."
    )


def test_typed_continue_trims_old_history_but_keeps_partial_answer(settings, monkeypatch):
    partial = "```python\nprint('hello')"
    backend = scripted_backend(
        "ollama",
        [[StreamEvent(text="\n```\nDone."), completion_event()]],
    )
    resident = install_backends(monkeypatch, settings, {"ollama": backend})
    settings.resident_model.context_tokens = 256
    context = (
        ChatMessage(role="user", content="old question " * 100),
        ChatMessage(role="assistant", content="old answer " * 100),
        ChatMessage(role="user", content="Show a Python example"),
        ChatMessage(role="assistant", content=partial),
    )

    events = collect(
        resident.stream(
            "Continue",
            system_prompt="",
            context=context,
            max_tokens=64,
        )
    )

    assert len(backend.requests) == 1
    assert backend.requests[0].context[-1].content == partial
    assert all("old" not in message.content for message in backend.requests[0].context)
    assert backend.requests[0].max_tokens == 64
    assert "".join(event.text for event in events) == "\n```\nDone."
    assert events[-1].finish_reason == FinishReason.STOP


def test_continuation_remembers_model_proven_active_by_previous_turn(settings, monkeypatch):
    class TransientLoadedBackend(FakeBackend):
        def __init__(self) -> None:
            super().__init__("ollama")
            self.loaded_reports = 0

        async def loaded_models(self):
            self.loaded_reports += 1
            if self.loaded_reports == 1:
                return [LoadedModel(name="test-model")]
            return []

        async def stream(self, request: GenerationRequest) -> AsyncIterator[StreamEvent]:
            self.requests.append(request)
            if len(self.requests) == 1:
                yield StreamEvent(text="```python\nprint('hello')")
                yield completion_event()
            else:
                yield StreamEvent(text="\n```\nDone.")
                yield completion_event()

    monkeypatch.setattr("literesident.models.resident.OllamaBackend", TransientLoadedBackend)
    monkeypatch.setattr(
        "literesident.models.guard.psutil.virtual_memory",
        lambda: SimpleNamespace(
            available=0.25 * BYTES_PER_GB,
            used=31.75 * BYTES_PER_GB,
            total=32 * BYTES_PER_GB,
        ),
    )
    backend = TransientLoadedBackend()
    resident = install_backends(monkeypatch, settings, {"ollama": backend})

    result = asyncio.run(resident.generate("Show a Python example", max_tokens=64))

    assert result.text == "```python\nprint('hello')\n```\nDone."
    assert len(backend.requests) == 2
    assert backend.loaded_reports == 2
    assert backend.load_requests == []


def test_length_finish_is_not_automatically_extended(settings, monkeypatch):
    backend = scripted_backend(
        "ollama",
        [[StreamEvent(text="```python\nprint('hello')"), completion_event(
            completion_tokens=32,
            finish_reason=FinishReason.LENGTH,
        )]],
    )
    resident = install_backends(monkeypatch, settings, {"ollama": backend})

    events = collect(resident.stream("Show a Python example", max_tokens=64))

    assert len(backend.requests) == 1
    assert events[-1].finish_reason == FinishReason.LENGTH
    assert "".join(event.text for event in events) == "```python\nprint('hello')"


def test_explicit_stop_sequences_disable_automatic_continuation(settings, monkeypatch):
    backend = scripted_backend(
        "ollama",
        [[StreamEvent(text="```python\nprint('hello')"), completion_event()]],
    )
    resident = install_backends(monkeypatch, settings, {"ollama": backend})

    events = collect(resident.stream("Show a Python example", max_tokens=64, stop=("END",)))

    assert len(backend.requests) == 1
    assert events[-1].finish_reason == FinishReason.STOP


def test_continuation_requires_minimum_remaining_token_budget(settings, monkeypatch):
    backend = scripted_backend(
        "ollama",
        [[StreamEvent(text="```python"), completion_event(completion_tokens=49)]],
    )
    resident = install_backends(monkeypatch, settings, {"ollama": backend})

    with pytest.raises(BackendError, match="fewer than 16 output tokens remaining"):
        asyncio.run(resident.generate("Show a Python example", max_tokens=64))
    assert len(backend.requests) == 1


def test_automatic_continuation_is_capped_at_two_turns(settings, monkeypatch):
    backend = scripted_backend(
        "ollama",
        [
            [StreamEvent(text="```python\n"), completion_event()],
            [StreamEvent(text="print('first')\n"), completion_event()],
            [StreamEvent(text="print('second')\n"), completion_event()],
        ],
    )
    resident = install_backends(monkeypatch, settings, {"ollama": backend})

    with pytest.raises(BackendError, match="after 2 automatic continuations"):
        asyncio.run(resident.generate("Show a Python example", max_tokens=64))
    assert len(backend.requests) == 3


def test_continuation_failure_never_switches_to_fallback(settings, monkeypatch):
    primary = scripted_backend(
        "ollama",
        [
            [StreamEvent(text="```python\n"), completion_event()],
            BackendUnavailableError("connection lost during continuation"),
        ],
    )
    fallback = FakeBackend(
        "llama_cpp",
        events=completion_events(model="fallback-model", backend="llama_cpp"),
    )
    resident = install_backends(
        monkeypatch,
        settings,
        {"ollama": primary, "llama_cpp": fallback},
    )

    with pytest.raises(BackendUnavailableError, match="during continuation"):
        asyncio.run(resident.generate("Show a Python example", max_tokens=64))
    assert len(primary.requests) == 2
    assert fallback.requests == []


def test_continuation_context_overflow_is_reported_clearly(settings, monkeypatch):
    backend = scripted_backend(
        "ollama",
        [[StreamEvent(text=f"```python\n{'x' * 300}"), completion_event()]],
    )
    resident = install_backends(monkeypatch, settings, {"ollama": backend})
    settings.resident_model.context_tokens = 128

    with pytest.raises(BackendError, match="cannot continue the incomplete answer"):
        asyncio.run(
            resident.generate("Show a Python example", system_prompt="", max_tokens=32)
        )
    assert len(backend.requests) == 1


def test_continuation_requires_backend_token_counts(settings, monkeypatch):
    backend = scripted_backend(
        "ollama",
        [[StreamEvent(text="```python"), completion_event(completion_tokens=None)]],
    )
    resident = install_backends(monkeypatch, settings, {"ollama": backend})

    with pytest.raises(BackendError, match="without token counts"):
        asyncio.run(resident.generate("Show a Python example", max_tokens=64))
    assert len(backend.requests) == 1


def test_context_overflow_is_rejected_before_backend_call(settings, monkeypatch):
    backend = FakeBackend("ollama", events=completion_events(backend="ollama"))
    resident = install_backends(monkeypatch, settings, {"ollama": backend})
    settings.resident_model.context_tokens = 128
    with pytest.raises(ContextOverflowError):
        asyncio.run(resident.generate("a" * 10_000))
    assert backend.requests == []


def overflow_body(prompt_tokens: int, ctx: int) -> str:
    return json.dumps(
        {
            "error": {
                "code": 400,
                "message": f"request ({prompt_tokens} tokens) exceeds the available context "
                f"size ({ctx} tokens), try increasing it",
                "type": "exceed_context_size_error",
                "n_prompt_tokens": prompt_tokens,
                "n_ctx": ctx,
            }
        }
    )


def chat_history():
    return [
        ChatMessage(role="user", content="first question about the quarterly report"),
        ChatMessage(role="assistant", content="first answer with a summary of the report"),
        ChatMessage(role="user", content="second question about the revenue lines"),
        ChatMessage(role="assistant", content="second answer listing the revenue lines"),
    ]


def ask_about_history(resident, **kwargs):
    return resident.generate(
        "And the margins?",
        system_prompt="Be concise.",
        context=chat_history(),
        max_tokens=32,
        **kwargs,
    )


def test_backend_overflow_retried_with_authoritative_token_counts(settings, monkeypatch):
    backend = scripted_backend(
        "ollama",
        [BackendHTTPError(400, overflow_body(240, 256)), completion_events(backend="ollama")],
    )
    fallback = FakeBackend(
        "llama_cpp",
        events=completion_events(model="fallback-model", backend="llama_cpp"),
    )
    resident = install_backends(monkeypatch, settings, {"ollama": backend, "llama_cpp": fallback})
    settings.resident_model.context_tokens = 256

    result = asyncio.run(ask_about_history(resident))

    assert result.text == "Hello world"
    first, second = backend.requests
    assert len(first.context) == 4
    assert 0 < len(second.context) < len(first.context)
    assert second.context[-1].content == first.context[-1].content
    assert fallback.requests == []


def test_backend_overflow_retry_is_bounded_to_one_attempt(settings, monkeypatch):
    backend = scripted_backend(
        "ollama",
        [
            BackendHTTPError(400, overflow_body(240, 256)),
            BackendHTTPError(400, overflow_body(250, 256)),
            completion_events(backend="ollama"),
        ],
    )
    resident = install_backends(monkeypatch, settings, {"ollama": backend})
    settings.resident_model.context_tokens = 256

    with pytest.raises(ContextOverflowError, match="the backend needs 250 tokens") as refused:
        asyncio.run(ask_about_history(resident))
    assert isinstance(refused.value.__cause__, BackendHTTPError)
    assert len(backend.requests) == 2


def test_backend_overflow_after_partial_output_is_not_retried(settings, monkeypatch):
    class OverflowingHalfAnswer(FakeBackend):
        async def stream(self, request: GenerationRequest) -> AsyncIterator[StreamEvent]:
            self.requests.append(request)
            yield StreamEvent(text="partial")
            raise BackendHTTPError(400, overflow_body(240, 256))

    backend = OverflowingHalfAnswer("ollama")
    resident = install_backends(monkeypatch, settings, {"ollama": backend})
    settings.resident_model.context_tokens = 256

    async def run():
        events = []
        with pytest.raises(ContextOverflowError, match="the backend needs 240 tokens"):
            async for event in resident.stream(
                "And the margins?",
                system_prompt="Be concise.",
                context=chat_history(),
                max_tokens=32,
            ):
                events.append(event)
        return events

    events = asyncio.run(run())
    assert events[0].text == "partial"
    assert len(backend.requests) == 1


def test_backend_overflow_with_an_unaffordable_window_is_reported_clearly(settings, monkeypatch):
    backend = scripted_backend("ollama", [BackendHTTPError(400, overflow_body(480, 416))])
    resident = install_backends(monkeypatch, settings, {"ollama": backend})
    history = [*chat_history(), ChatMessage(role="assistant", content="x" * 1_600)]

    with pytest.raises(ContextOverflowError, match="leaving no room"):
        asyncio.run(
            resident.generate(
                "And the margins?",
                system_prompt="Be concise.",
                context=history,
                max_tokens=32,
            )
        )
    assert len(backend.requests) == 1


def test_other_backend_http_errors_are_not_retried(settings, monkeypatch):
    backend = scripted_backend(
        "ollama", [BackendHTTPError(500, '{"error":{"type":"server_error"}}')]
    )
    resident = install_backends(monkeypatch, settings, {"ollama": backend})
    settings.resident_model.context_tokens = 256

    with pytest.raises(BackendHTTPError, match="server_error"):
        asyncio.run(ask_about_history(resident))
    assert len(backend.requests) == 1


def test_ram_refusal_happens_before_backend_call(settings, monkeypatch):
    backend = FakeBackend("ollama", events=completion_events(backend="ollama"))
    resident = install_backends(monkeypatch, settings, {"ollama": backend})
    resident._guard._registry._specs["test-model:latest"].estimated_ram_gb = 30
    with pytest.raises(RamBudgetError):
        asyncio.run(resident.generate("Hello"))
    assert backend.requests == []


def test_cold_ollama_model_is_preloaded_before_generation(settings, monkeypatch):
    monkeypatch.setattr("literesident.models.resident.OllamaBackend", FakeBackend)
    backend = FakeBackend("ollama", events=completion_events(backend="ollama"))
    resident = install_backends(monkeypatch, settings, {"ollama": backend})
    result = asyncio.run(resident.generate("Hello"))
    assert result.text == "Hello world"
    assert len(backend.load_requests) == 1
    assert len(backend.requests) == 1
    assert [model.name for model in backend.loaded] == ["test-model"]


def test_concurrent_cold_requests_share_one_ollama_load(settings, monkeypatch):
    class BlockingBackend(FakeBackend):
        def __init__(self) -> None:
            super().__init__("ollama", events=completion_events(backend="ollama"))
            self.load_started = asyncio.Event()
            self.release_load = asyncio.Event()
            self.active_loads = 0
            self.peak_loads = 0

        async def preload(self, request: GenerationRequest) -> None:
            self.load_requests.append(request)
            self.active_loads += 1
            self.peak_loads = max(self.peak_loads, self.active_loads)
            self.load_started.set()
            await self.release_load.wait()
            self.active_loads -= 1
            self.loaded.append(LoadedModel(name=request.model))

    monkeypatch.setattr("literesident.models.resident.OllamaBackend", BlockingBackend)
    backend = BlockingBackend()
    resident = install_backends(monkeypatch, settings, {"ollama": backend})

    async def run():
        first = asyncio.create_task(resident.generate("first"))
        await backend.load_started.wait()
        second = asyncio.create_task(resident.generate("second"))
        await asyncio.sleep(0)
        assert len(backend.load_requests) == 1
        backend.release_load.set()
        return await asyncio.gather(first, second)

    results = asyncio.run(run())
    assert [result.text for result in results] == ["Hello world", "Hello world"]
    assert len(backend.load_requests) == 1
    assert backend.peak_loads == 1


def test_concurrent_different_ollama_models_recheck_aggregate_ram(settings, monkeypatch):
    class BlockingBackend(FakeBackend):
        def __init__(self) -> None:
            super().__init__("ollama", events=completion_events(backend="ollama"))
            self.load_started = asyncio.Event()
            self.release_load = asyncio.Event()

        async def preload(self, request: GenerationRequest) -> None:
            self.load_requests.append(request)
            self.load_started.set()
            await self.release_load.wait()
            self.loaded.append(LoadedModel(name=request.model))

    monkeypatch.setattr("literesident.models.resident.OllamaBackend", BlockingBackend)
    fake_memory = psutil.virtual_memory()._replace(available=24 * BYTES_PER_GB)
    monkeypatch.setattr(
        "literesident.models.guard.psutil",
        SimpleNamespace(virtual_memory=lambda: fake_memory),
    )
    backend = BlockingBackend()
    resident = install_backends(monkeypatch, settings, {"ollama": backend})
    settings.hardware.max_model_ram_gb = 20
    resident._guard._registry._specs["test-model:latest"].estimated_ram_gb = 12
    resident._guard._registry._specs["fallback-model:latest"].estimated_ram_gb = 12

    async def run():
        first = asyncio.create_task(resident.generate("first"))
        await backend.load_started.wait()
        second = asyncio.create_task(resident.generate("second", model="fallback-model"))
        await asyncio.sleep(0)
        assert len(backend.load_requests) == 1
        backend.release_load.set()
        return await asyncio.gather(first, second, return_exceptions=True)

    results = asyncio.run(run())
    assert results[0].text == "Hello world"
    assert isinstance(results[1], RamBudgetError)
    assert "total projected RAM" in str(results[1])
    assert [request.model for request in backend.load_requests] == ["test-model"]
    assert len(backend.requests) == 1


def test_automatic_cold_load_still_checks_ram_first(settings, monkeypatch):
    monkeypatch.setattr("literesident.models.resident.OllamaBackend", FakeBackend)
    backend = FakeBackend("ollama", events=completion_events(backend="ollama"))
    resident = install_backends(monkeypatch, settings, {"ollama": backend})
    resident._guard._registry._specs["test-model:latest"].estimated_ram_gb = 30
    with pytest.raises(RamBudgetError):
        asyncio.run(resident.generate("Hello"))
    assert backend.load_requests == []
    assert backend.requests == []


def test_health_reports_all_backends_without_loading_model(settings, monkeypatch):
    primary = FakeBackend("ollama", reachable=False)
    fallback = FakeBackend("llama_cpp")
    resident = install_backends(monkeypatch, settings, {"ollama": primary, "llama_cpp": fallback})
    health = asyncio.run(resident.health())
    assert health.status == "ok"
    assert health.active_backend == "llama_cpp"
    assert health.backends["ollama"].reachable is False
    assert primary.requests == []
    assert fallback.requests == []


def test_no_reachable_backend_has_clear_error(settings, monkeypatch):
    primary = FakeBackend("ollama", reachable=False)
    resident = install_backends(monkeypatch, settings, {"ollama": primary})
    with pytest.raises(BackendUnavailableError, match="no local inference backend"):
        asyncio.run(resident.generate("Hello"))


def test_empty_prompt_is_rejected(settings, monkeypatch):
    backend = FakeBackend("ollama", events=completion_events(backend="ollama"))
    resident = install_backends(monkeypatch, settings, {"ollama": backend})
    with pytest.raises(ValueError, match="prompt must not be empty"):
        asyncio.run(resident.generate("   "))
    assert backend.requests == []


def test_registered_deep_model_uses_its_own_cpu_profile(settings, monkeypatch):
    backend = FakeBackend("ollama", events=completion_events(model="deep-model", backend="ollama"))
    resident = install_backends(monkeypatch, settings, {"ollama": backend})
    resident._registry._specs["deep-model:latest"] = ModelSpec(
        name="deep-model",
        role=ModelRole.DEEP,
        backend="ollama",
        context_tokens=8192,
        estimated_ram_gb=0.5,
        estimate_source=EstimateSource.CONFIGURED,
        temperature=1.0,
        top_p=0.95,
        top_k=40,
        max_tokens=123,
        thinking=True,
    )
    result = asyncio.run(resident.generate("Hello", model="deep-model"))
    request = backend.requests[0]
    assert result.stats.model == "deep-model"
    assert request.context_tokens == 8192
    assert request.temperature == 1.0
    assert request.top_p == 0.95
    assert request.top_k == 40
    assert request.max_tokens == 123
    assert request.thinking is True
    assert request.num_gpu == 0
    assert request.keep_alive == "300s"


def test_registered_coding_model_uses_guarded_cpu_defaults(settings, monkeypatch):
    real = psutil.virtual_memory()
    monkeypatch.setattr(
        "literesident.models.guard.psutil.virtual_memory",
        lambda: real._replace(available=24 * BYTES_PER_GB),
    )
    backend = FakeBackend(
        "ollama",
        events=completion_events(model="qwen2.5-coder:7b", backend="ollama"),
    )
    resident = install_backends(monkeypatch, settings, {"ollama": backend})
    resident._registry._specs["qwen2.5-coder:7b"] = ModelSpec(
        name="qwen2.5-coder:7b",
        role=ModelRole.RESIDENT,
        backend="ollama",
        context_tokens=4096,
        estimated_ram_gb=6.0,
        estimate_source=EstimateSource.CONFIGURED,
        temperature=0.7,
        top_p=0.8,
        top_k=20,
        max_tokens=512,
        thinking=False,
    )
    result = asyncio.run(resident.generate("Write a Python function", model="qwen2.5-coder:7b"))
    request = backend.requests[0]
    assert result.stats.model == "qwen2.5-coder:7b"
    assert request.context_tokens == 4096
    assert request.temperature == 0.7
    assert request.top_p == 0.8
    assert request.top_k == 20
    assert request.max_tokens == 512
    assert request.thinking is False
    assert request.num_gpu == 0
    assert request.num_thread == settings.hardware.cpu_threads
    assert request.keep_alive == "30m"


def _thinker_spec(**overrides):
    base = {
        "role": ModelRole.RESIDENT,
        "backend": "ollama",
        "estimated_ram_gb": 6.0,
        "estimate_source": EstimateSource.CONFIGURED,
        "thinking": True,
    }
    base.update(overrides)
    return base


def test_locked_profile_ignores_a_client_that_turns_thinking_off(settings, monkeypatch):
    real = psutil.virtual_memory()
    monkeypatch.setattr(
        "literesident.models.guard.psutil.virtual_memory",
        lambda: real._replace(available=24 * BYTES_PER_GB),
    )
    backend = FakeBackend(
        "ollama", events=completion_events(backend="ollama", reasoning="Step one. Step two.")
    )
    resident = install_backends(monkeypatch, settings, {"ollama": backend})
    resident._registry._specs["always-thinks"] = ModelSpec(
        name="always-thinks",
        **_thinker_spec(thinking_locked=True, max_tokens=512),
    )
    result = asyncio.run(
        resident.generate("Hello", model="always-thinks", thinking=False, max_tokens=96)
    )
    assert backend.requests[0].thinking is True
    # The measured failure: at a 96-token cap every token went inside the think block, so the
    # caller got a full chain of thought and an empty answer. The profile budget is a floor.
    assert backend.requests[0].max_tokens == 512
    assert result.text == "Hello world"
    assert result.reasoning_text == "Step one. Step two."


def test_locked_profile_keeps_a_budget_larger_than_its_floor(settings, monkeypatch):
    real = psutil.virtual_memory()
    monkeypatch.setattr(
        "literesident.models.guard.psutil.virtual_memory",
        lambda: real._replace(available=24 * BYTES_PER_GB),
    )
    backend = FakeBackend("ollama", events=completion_events(backend="ollama"))
    resident = install_backends(monkeypatch, settings, {"ollama": backend})
    resident._registry._specs["always-thinks"] = ModelSpec(
        name="always-thinks",
        **_thinker_spec(thinking_locked=True, max_tokens=512),
    )
    asyncio.run(resident.generate("Hello", model="always-thinks", max_tokens=1024))
    assert backend.requests[0].max_tokens == 1024


def test_unlocked_profile_still_honours_an_explicit_thinking_choice(settings, monkeypatch):
    real = psutil.virtual_memory()
    monkeypatch.setattr(
        "literesident.models.guard.psutil.virtual_memory",
        lambda: real._replace(available=24 * BYTES_PER_GB),
    )
    backend = FakeBackend("ollama", events=completion_events(backend="ollama"))
    resident = install_backends(monkeypatch, settings, {"ollama": backend})
    resident._registry._specs["optional-thinker"] = ModelSpec(
        name="optional-thinker", **_thinker_spec(max_tokens=512)
    )
    asyncio.run(
        resident.generate("Hello", model="optional-thinker", thinking=False, max_tokens=96)
    )
    assert backend.requests[0].thinking is False
    # A model that can be talked out of thinking has no hidden first charge on its budget, so
    # the caller's short cap stands.
    assert backend.requests[0].max_tokens == 96


def test_unload_models_releases_requested_backend_model(settings, monkeypatch):
    backend = FakeBackend("ollama", loaded=[LoadedModel(name="test-model")])
    resident = install_backends(monkeypatch, settings, {"ollama": backend})
    unloaded = asyncio.run(resident.unload_models("test-model"))
    assert unloaded == ["test-model"]
    assert backend.loaded == []


def test_sharded_unload_does_not_require_native_inventory(settings, monkeypatch):
    backend = ShardedLlamaCppBackend(settings)
    backend._active_manifest = SimpleNamespace(model="test-model")
    unloaded: list[str] = []

    async def reachable():
        return BackendStatus(reachable=True, version="sharded-test")

    async def unavailable():
        raise BackendError("native status unavailable")

    async def unload_model(model_name: str) -> None:
        unloaded.append(model_name)

    monkeypatch.setattr(backend, "ping", reachable)
    monkeypatch.setattr(backend, "loaded_models", unavailable)
    monkeypatch.setattr(backend, "unload_model", unload_model)
    resident = install_backends(
        monkeypatch, settings, {"llama_cpp_sharded": backend}
    )

    assert asyncio.run(resident.unload_models()) == ["test-model"]
    assert unloaded == ["test-model"]


def test_preload_uses_cpu_profile_and_reports_loaded_model(settings, monkeypatch):
    backend = FakeBackend("ollama")
    resident = install_backends(monkeypatch, settings, {"ollama": backend})
    result = asyncio.run(resident.preload())
    request = backend.load_requests[0]
    assert request.model == "test-model"
    assert request.num_gpu == 0
    assert request.num_thread == settings.hardware.cpu_threads
    assert request.context_tokens == 4096
    assert request.keep_alive == "30m"
    assert result["loaded"] is True
    assert result["backend"] == "ollama"
    assert [model.name for model in backend.loaded] == ["test-model"]


def test_preload_ram_refusal_happens_before_backend_call(settings, monkeypatch):
    backend = FakeBackend("ollama")
    resident = install_backends(monkeypatch, settings, {"ollama": backend})
    resident._guard._registry._specs["test-model:latest"].estimated_ram_gb = 30
    with pytest.raises(RamBudgetError):
        asyncio.run(resident.preload())
    assert backend.load_requests == []


def test_sharded_generation_serializes_model_access(settings, monkeypatch):
    class BlockingShardedBackend(FakeBackend):
        def __init__(self) -> None:
            super().__init__(
                "llama_cpp_sharded", events=completion_events(backend="llama_cpp_sharded")
            )
            self.started = asyncio.Event()
            self.release = asyncio.Event()
            self.active = 0
            self.peak_active = 0

        async def stream(self, request: GenerationRequest) -> AsyncIterator[StreamEvent]:
            self.requests.append(request)
            self.active += 1
            self.peak_active = max(self.peak_active, self.active)
            try:
                if len(self.requests) == 1:
                    self.started.set()
                    await self.release.wait()
                for event in self.events:
                    yield event
            finally:
                self.active -= 1

    settings.resident_model.backend = "llama_cpp_sharded"
    backend = BlockingShardedBackend()
    resident = install_backends(
        monkeypatch, settings, {"llama_cpp_sharded": backend}
    )

    async def run():
        first = asyncio.create_task(resident.generate("first"))
        await backend.started.wait()
        second = asyncio.create_task(resident.generate("second"))
        await asyncio.sleep(0)
        assert len(backend.requests) == 1
        backend.release.set()
        return await asyncio.gather(first, second)

    results = asyncio.run(run())
    assert [result.text for result in results] == ["Hello world", "Hello world"]
    assert backend.peak_active == 1


def test_restore_native_runtime_delegates_to_the_configured_shard_backend(settings, monkeypatch):
    resident = ResidentModel(settings, ModelRegistry({}))
    backend = resident._backend("llama_cpp_sharded")
    assert isinstance(backend, ShardedLlamaCppBackend)
    calls = []

    async def restore():
        calls.append(True)
        return {"adopted": True, "model": "qwen38-27b-cpu", "reaped": 1, "error": None}

    monkeypatch.setattr(backend, "restore", restore)

    assert asyncio.run(resident.restore_native_runtime()) == {
        "adopted": True,
        "model": "qwen38-27b-cpu",
        "reaped": 1,
        "error": None,
    }
    assert calls == [True]


def test_admission_restores_the_native_runtime_before_the_ram_guard(settings, monkeypatch):
    sharded = ShardedLlamaCppBackend(settings)
    resident = install_backends(monkeypatch, settings, {"llama_cpp_sharded": sharded})
    calls = []

    async def restore():
        calls.append("restore")
        return {"adopted": True, "model": "test-model", "reaped": 0, "error": None}

    async def loaded_models():
        calls.append("loaded")
        return [LoadedModel(name="test-model")]

    monkeypatch.setattr(sharded, "restore", restore)
    monkeypatch.setattr(sharded, "loaded_models", loaded_models)

    request = GenerationRequest(model="test-model", prompt="hi", max_tokens=8)
    asyncio.run(
        resident._ensure_backend_ready("llama_cpp_sharded", sharded, request, "resident")
    )

    assert calls == ["restore", "loaded"]


def _channel_events(parts, model="test-model", backend="ollama"):
    events = [StreamEvent(text=part) for part in parts]
    events.append(
        StreamEvent(
            text="",
            done=True,
            finish_reason=FinishReason.STOP,
            stats=GenerationStats(
                model=model,
                backend=backend,
                prompt_tokens=5,
                completion_tokens=len(parts),
                token_counts="backend",
                total_latency_s=0.2,
            ),
        )
    )
    return events


#: Measured shape of a gpt-oss reply: the analysis prose, then the channel transition the
#: pinned llama.cpp build leaves in delta.content, then the final answer.
CHANNEL_PARTS = [
    "The user wants three branches. Provide three",
    "<|end|><|start|>assis",
    "tant<|channel|>final<|message|>",
    "- Legislative makes laws.",
]


def test_chatml_scrubber_strips_gpt_oss_channel_markup(settings, monkeypatch):
    backend = FakeBackend("ollama", events=_channel_events(CHANNEL_PARTS))
    resident = install_backends(
        monkeypatch,
        settings,
        {"ollama": backend},
        model_specs={
            "test-model": ModelSpec(
                name="test-model",
                estimated_ram_gb=0.5,
                estimate_source=EstimateSource.MEASURED,
                scrub_chatml_markers=True,
            )
        },
    )
    result = asyncio.run(resident.generate("Hello", max_tokens=32))
    assert "<|" not in result.text
    assert "|>" not in result.text
    # Scrubbing removes scaffolding only: analysis prose and the final answer both survive.
    assert "The user wants three branches" in result.text
    assert "- Legislative makes laws." in result.text


def test_chatml_scrubber_is_opt_in_for_every_other_profile(settings, monkeypatch):
    backend = FakeBackend("ollama", events=_channel_events(CHANNEL_PARTS))
    resident = install_backends(monkeypatch, settings, {"ollama": backend})
    result = asyncio.run(resident.generate("Hello", max_tokens=32))
    assert "<|channel|>final<|message|>" in result.text


def test_chatml_scrubber_covers_a_transition_split_across_every_fragment(settings, monkeypatch):
    # The live gpt-oss stream emitted one marker per fragment, with the template newline
    # between the role and the channel, which left bare "assistant" and "final" lines behind.
    parts = [
        "Provide three bullet lines.",
        "<|end|>",
        "<|start|>",
        "assistant",
        "\n",
        "<|channel|>",
        "final",
        "<|message|>",
        "- Legislative makes laws.",
    ]
    backend = FakeBackend("ollama", events=_channel_events(parts))
    resident = install_backends(
        monkeypatch,
        settings,
        {"ollama": backend},
        model_specs={
            "test-model": ModelSpec(
                name="test-model",
                estimated_ram_gb=0.5,
                estimate_source=EstimateSource.MEASURED,
                scrub_chatml_markers=True,
            )
        },
    )
    result = asyncio.run(resident.generate("Hello", max_tokens=32))
    assert "<|" not in result.text
    lines = [line.strip() for line in result.text.splitlines()]
    assert "assistant" not in lines
    assert "final" not in lines
    assert "Provide three bullet lines." in result.text
    assert "- Legislative makes laws." in result.text
