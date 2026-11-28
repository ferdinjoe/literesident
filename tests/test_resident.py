import asyncio
from collections.abc import AsyncIterator
from types import SimpleNamespace

import pytest

from literesident.config import BYTES_PER_GB
from literesident.models import (
    BackendError,
    BackendTimeoutError,
    BackendUnavailableError,
    FinishReason,
    GenerationRequest,
    GenerationStats,
    RamBudgetError,
    ResidentModel,
    StreamEvent,
)
from literesident.models.base import ChatMessage, LoadedModel
from literesident.models.context import ContextOverflowError
from literesident.models.registry import EstimateSource, ModelRegistry, ModelRole, ModelSpec
from tests.fakes import FakeBackend, completion_events


def install_backends(monkeypatch, settings, backends):
    settings.resident_model.model_name = "test-model"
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
    registry = ModelRegistry(
        {
            name: ModelSpec(
                name=name,
                estimated_ram_gb=0.5,
                estimate_source=EstimateSource.CONFIGURED,
            )
            for name in ("test-model", "fallback-model")
        }
    )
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


def test_unload_models_releases_requested_backend_model(settings, monkeypatch):
    backend = FakeBackend("ollama", loaded=[LoadedModel(name="test-model")])
    resident = install_backends(monkeypatch, settings, {"ollama": backend})
    unloaded = asyncio.run(resident.unload_models("test-model"))
    assert unloaded == ["test-model"]
    assert backend.loaded == []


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
