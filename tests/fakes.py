# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

from collections.abc import AsyncIterator
from typing import Any

from literesident.models.base import (
    BackendStatus,
    FinishReason,
    GenerationRequest,
    GenerationResult,
    GenerationStats,
    LoadedModel,
    RemoteModel,
    StreamEvent,
)
from literesident.models.resident import ResidentHealth


class FakeBackend:
    def __init__(
        self,
        name: str,
        *,
        reachable: bool = True,
        events: list[StreamEvent] | None = None,
        stream_error: Exception | None = None,
        models: list[RemoteModel] | None = None,
        loaded: list[LoadedModel] | None = None,
    ) -> None:
        self.name = name
        self.reachable = reachable
        self.events = events or []
        self.stream_error = stream_error
        self.models = models or []
        self.loaded = loaded or []
        self.requests: list[GenerationRequest] = []
        self.load_requests: list[GenerationRequest] = []

    async def stream(self, request: GenerationRequest) -> AsyncIterator[StreamEvent]:
        self.requests.append(request)
        if self.stream_error is not None:
            raise self.stream_error
        for event in self.events:
            yield event

    async def ping(self) -> BackendStatus:
        return BackendStatus(
            reachable=self.reachable,
            version="fake" if self.reachable else None,
            error=None if self.reachable else "offline",
        )

    async def list_models(self) -> list[RemoteModel]:
        return self.models

    async def loaded_models(self) -> list[LoadedModel] | None:
        return self.loaded

    async def preload(self, request: GenerationRequest) -> None:
        self.load_requests.append(request)
        if not any(model.name == request.model for model in self.loaded):
            self.loaded.append(LoadedModel(name=request.model))

    async def unload_model(self, model_name: str) -> None:
        self.loaded = [model for model in self.loaded if model.name != model_name]


def completion_events(
    model: str = "test-model",
    backend: str = "fake",
    reasoning: str = "",
) -> list[StreamEvent]:
    events = [
        StreamEvent(text="Hello"),
        StreamEvent(text=" world"),
        StreamEvent(
            text="",
            done=True,
            finish_reason=FinishReason.STOP,
            stats=GenerationStats(
                model=model,
                backend=backend,
                prompt_tokens=7,
                completion_tokens=2,
                token_counts="backend",
                total_latency_s=0.25,
                tokens_per_second=8.0,
            ),
        ),
    ]
    if reasoning:
        events.insert(0, StreamEvent(reasoning_text=reasoning))
    return events


class FakeResident:
    configured_model = "test-model"
    active_backend = "fake"
    settings: Any = None

    def __init__(self, *, error: Exception | None = None) -> None:
        self.error = error
        self.reasoning = ""
        self.generate_options: dict[str, Any] = {}
        self.load_options: dict[str, Any] = {}
        self.loaded: list[LoadedModel] = []
        self.closed = False
        self.provider_requests: list[str] = []
        self.provider_catalogue: list[str] = []
        self.invalidated_providers: list[str] = []

    def invalidate_provider(self, name: str) -> None:
        self.invalidated_providers.append(name)

    async def health(self) -> ResidentHealth:
        return ResidentHealth(
            status="ok",
            active_backend=self.active_backend,
            configured_model=self.configured_model,
            available_ram_gb=12.5,
            model_budget_gb=20.0,
            backends={self.active_backend: BackendStatus(reachable=True, version="fake")},
        )

    async def list_models(self) -> list[RemoteModel]:
        return [RemoteModel(name=self.configured_model, size_gb=1.0)]

    async def provider_models(self, provider: str) -> list[RemoteModel]:
        self.provider_requests.append(provider)
        return [RemoteModel(name=name) for name in self.provider_catalogue]

    async def loaded_models(self) -> list[LoadedModel] | None:
        return self.loaded

    async def shard_status(self) -> dict[str, Any]:
        return {"runtime_attached": False, "active_model": None}

    async def preload(self, model_name: str | None = None) -> dict[str, Any]:
        selected = model_name or self.configured_model
        self.load_options = {"model": selected}
        self.loaded = [LoadedModel(name=selected)]
        return {
            "model": selected,
            "backend": self.active_backend,
            "loaded": True,
            "num_gpu": 0,
            "num_thread": 16,
            "context_tokens": 4096,
            "keep_alive": "30m",
        }

    async def generate(self, prompt: str, **options: Any) -> GenerationResult:
        self.generate_options = {"prompt": prompt, **options}
        if self.error is not None:
            raise self.error
        return GenerationResult(
            text="Hello from fake",
            reasoning_text=self.reasoning,
            finish_reason=FinishReason.STOP,
            stats=GenerationStats(
                model=self.configured_model,
                backend=self.active_backend,
                prompt_tokens=7,
                completion_tokens=3,
                token_counts="backend",
                total_latency_s=0.1,
                tokens_per_second=30.0,
            ),
        )

    async def stream(self, prompt: str, **options: Any) -> AsyncIterator[StreamEvent]:
        self.generate_options = {"prompt": prompt, **options}
        if self.error is not None:
            raise self.error
        events = completion_events(self.configured_model, self.active_backend, self.reasoning)
        for event in events:
            yield event

    async def unload_models(self, model_name: str | None = None) -> list[str]:
        return []

    async def close(self) -> None:
        self.closed = True
