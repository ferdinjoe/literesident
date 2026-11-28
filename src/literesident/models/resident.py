"""Resident model orchestration, backend fallback, and generation telemetry."""

import asyncio
from collections.abc import AsyncIterator, Sequence
from typing import Any

import psutil
from pydantic import BaseModel

from literesident.config import BYTES_PER_GB, BackendName, Settings
from literesident.models.base import (
    BackendError,
    BackendStatus,
    BackendUnavailableError,
    ChatMessage,
    FinishReason,
    GenerationRequest,
    GenerationResult,
    GenerationStats,
    InferenceBackend,
    LoadedModel,
    RemoteModel,
    StreamEvent,
    has_unclosed_code_fence,
)
from literesident.models.context import ContextOverflowError, fit_to_context
from literesident.models.guard import ModelMemoryGuard
from literesident.models.ollama import OllamaBackend
from literesident.models.openai_compat import OpenAiCompatBackend
from literesident.models.registry import ModelRegistry, same_model_name
from literesident.telemetry import GenerationMonitor


class ResidentHealth(BaseModel):
    status: str
    active_backend: str | None
    configured_model: str
    available_ram_gb: float
    model_budget_gb: float
    backends: dict[str, BackendStatus]


def build_backend(name: BackendName, settings: Settings) -> InferenceBackend:
    endpoint = settings.backends.endpoint(name)
    if name == "ollama":
        return OllamaBackend(endpoint)
    return OpenAiCompatBackend(endpoint, name=name)


_MAX_CONTINUATIONS = 2
_MIN_CONTINUATION_TOKENS = 16
_CONTINUATION_PROMPT = (
    "Continue the previous assistant answer exactly where it stopped. "
    "The previous message already contains all code written so far; do not repeat it. "
    "If its last Markdown code fence is open, output only the closing fence, then any "
    "missing brief conclusion. Do not explain the continuation. Close every open "
    "Markdown code fence and finish the answer."
)


def _is_continuation_prompt(prompt: str) -> bool:
    normalized = prompt.strip().lower()
    return normalized.startswith("continue") or normalized == "keep going"


class _ContinuationFilter:
    def __init__(self, previous_answer: str) -> None:
        lines = [line.strip() for line in previous_answer.splitlines()]
        self._seen_lines = {
            line for line in lines if len(line) >= 12 and not line.startswith("```")
        }
        self._seen_fences = {line for line in lines if line.startswith("```")}
        self._open_fence = has_unclosed_code_fence(previous_answer)
        self._needs_separator = bool(previous_answer) and not previous_answer.endswith(
            ("\n", "\r")
        )
        self._buffer = ""

    def feed(self, text: str) -> str:
        self._buffer += text
        output: list[str] = []
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            filtered = self._filter_line(line)
            if filtered is not None:
                if self._needs_separator:
                    if filtered:
                        filtered = "\n" + filtered
                    self._needs_separator = False
                output.append(filtered + "\n")
        return "".join(output)

    def finish(self) -> str:
        if not self._buffer:
            return ""
        line, self._buffer = self._buffer, ""
        filtered = self._filter_line(line)
        if filtered is not None and self._needs_separator:
            if filtered:
                filtered = "\n" + filtered
            self._needs_separator = False
        return filtered if filtered is not None else ""

    def _filter_line(self, line: str) -> str | None:
        stripped = line.strip()
        if stripped.startswith("```"):
            if stripped == "```":
                if not self._open_fence:
                    return None
                self._open_fence = False
                return line
            if self._open_fence or stripped in self._seen_fences:
                return None
            self._open_fence = True
            return line
        if len(stripped) >= 12 and stripped in self._seen_lines:
            return None
        return line


def _add_optional(left: int | float | None, right: int | float | None) -> int | float | None:
    if left is None:
        return right
    if right is None:
        return left
    return left + right


def _merge_generation_stats(
    total: GenerationStats | None, new: GenerationStats
) -> GenerationStats:
    if total is None:
        return new
    completion_tokens = _add_optional(total.completion_tokens, new.completion_tokens)
    latency_s = total.total_latency_s + new.total_latency_s
    weighted_rates = [
        (stats.backend_tokens_per_second, stats.completion_tokens)
        for stats in (total, new)
        if stats.backend_tokens_per_second is not None and stats.completion_tokens
    ]
    backend_rate = (
        sum(rate * tokens for rate, tokens in weighted_rates)
        / sum(tokens for _, tokens in weighted_rates)
        if weighted_rates
        else total.backend_tokens_per_second or new.backend_tokens_per_second
    )
    return total.model_copy(
        update={
            "prompt_tokens": _add_optional(total.prompt_tokens, new.prompt_tokens),
            "completion_tokens": completion_tokens,
            "prompt_tokens_estimated": _add_optional(
                total.prompt_tokens_estimated, new.prompt_tokens_estimated
            ),
            "token_counts": (
                "backend"
                if total.token_counts == new.token_counts == "backend"
                else "estimated"
            ),
            "time_to_first_token_s": (
                total.time_to_first_token_s
                if total.time_to_first_token_s is not None
                else new.time_to_first_token_s
            ),
            "total_latency_s": latency_s,
            "tokens_per_second": (
                completion_tokens / latency_s
                if completion_tokens is not None and latency_s > 0
                else None
            ),
            "backend_tokens_per_second": backend_rate,
            "load_latency_s": _add_optional(total.load_latency_s, new.load_latency_s),
        }
    )


class ResidentModel:
    """The small, permanently configured model used by the resident path."""

    def __init__(self, settings: Settings, registry: ModelRegistry) -> None:
        self._settings = settings
        self._registry = registry
        self._guard = ModelMemoryGuard(settings, registry)
        self._backends: dict[BackendName, InferenceBackend] = {
            settings.resident_model.backend: build_backend(
                settings.resident_model.backend, settings
            )
        }
        fallback = settings.resident_model.fallback_backend
        if fallback and fallback not in self._backends:
            self._backends[fallback] = build_backend(fallback, settings)
        self._active_backend: BackendName | None = None
        self._ollama_load_locks: dict[tuple[BackendName, str], asyncio.Lock] = {}

    @property
    def settings(self) -> Settings:
        return self._settings

    @property
    def configured_model(self) -> str:
        return self._settings.resident_model.model_name

    @property
    def active_backend(self) -> str | None:
        return self._active_backend

    def supports_model(self, model_name: str) -> bool:
        return (
            same_model_name(model_name, self.configured_model)
            or self._registry.get(model_name) is not None
        )

    def _backend(self, name: BackendName) -> InferenceBackend:
        if name not in self._backends:
            self._backends[name] = build_backend(name, self._settings)
        return self._backends[name]

    async def unload_models(self, model_name: str | None = None) -> list[str]:
        backend_name, _ = await self.select_backend()
        backend = self._backend(backend_name)
        loaded = await backend.loaded_models()
        if loaded is None:
            raise BackendError("the active backend cannot report or unload loaded models")
        targets = [
            item.name
            for item in loaded
            if item.name and (model_name is None or same_model_name(item.name, model_name))
        ]
        for target in targets:
            await backend.unload_model(target)
        return targets

    async def loaded_models(self) -> list[LoadedModel] | None:
        backend_name, _ = await self.select_backend()
        return await self._backend(backend_name).loaded_models()

    async def preload(self, model_name: str | None = None) -> dict[str, Any]:
        requested_model = model_name or self.configured_model
        if not self.supports_model(requested_model):
            raise ValueError(f"model {requested_model!r} is not present in the model registry")
        if same_model_name(requested_model, self.configured_model):
            backend_name, selected_model = await self.select_backend()
            role = "resident"
        else:
            spec = self._registry.get(requested_model)
            if spec is None:
                raise ValueError(f"model {requested_model!r} is not present in the model registry")
            backend_name = spec.backend or self._settings.resident_model.backend
            selected_model = requested_model
            role = spec.role.value
        request = self._request(
            selected_model,
            "",
            None,
            (),
            1,
            None,
            (),
            None,
            None,
            None,
            role=role,
        )
        await self._ensure_backend_ready(
            backend_name,
            self._backend(backend_name),
            request,
            role,
            force_preload=True,
        )
        return {
            "model": request.model,
            "backend": backend_name,
            "loaded": True,
            "num_gpu": request.num_gpu,
            "num_thread": request.num_thread,
            "context_tokens": request.context_tokens,
            "keep_alive": request.keep_alive,
        }

    async def select_backend(self, *, force: bool = False) -> tuple[BackendName, str]:
        if self._active_backend is not None and not force:
            return self._active_backend, self._model_for(self._active_backend)
        failures: list[str] = []
        for name in self._backends:
            status = await self._backends[name].ping()
            if status.reachable:
                self._active_backend = name
                return name, self._model_for(name)
            failures.append(f"{name}: {status.error or 'unreachable'}")
        raise BackendUnavailableError(
            "no local inference backend is reachable (" + "; ".join(failures) + ")"
        )

    async def health(self) -> ResidentHealth:
        statuses = {name: await backend.ping() for name, backend in self._backends.items()}
        reachable = [name for name, status in statuses.items() if status.reachable]
        active = self._active_backend if self._active_backend in reachable else None
        if active is None and reachable:
            active = reachable[0]
            self._active_backend = active
        memory = psutil.virtual_memory()
        return ResidentHealth(
            status="ok" if active else "unavailable",
            active_backend=active,
            configured_model=self.configured_model,
            available_ram_gb=memory.available / BYTES_PER_GB,
            model_budget_gb=self._settings.hardware.model_budget_gb,
            backends=statuses,
        )

    async def stream(
        self,
        prompt: str,
        system_prompt: str | None = None,
        context: Sequence[ChatMessage] = (),
        max_tokens: int | None = None,
        temperature: float | None = None,
        stop: Sequence[str] = (),
        *,
        top_p: float | None = None,
        top_k: int | None = None,
        thinking: bool | None = None,
        model: str | None = None,
    ) -> AsyncIterator[StreamEvent]:
        if not prompt.strip():
            raise ValueError("prompt must not be empty")
        requested_model = model or self.configured_model
        if not self.supports_model(requested_model):
            raise ValueError(f"model {requested_model!r} is not present in the model registry")
        if same_model_name(requested_model, self.configured_model):
            selected, selected_model = await self.select_backend()
            candidates: list[tuple[BackendName, str, str]] = [
                (selected, selected_model, "resident"),
                *(
                    (name, self._model_for(name), "resident")
                    for name in self._backends
                    if name != selected
                ),
            ]
        else:
            spec = self._registry.get(requested_model)
            if spec is None:
                raise ValueError(f"model {requested_model!r} is not present in the model registry")
            backend_name = spec.backend or self._settings.resident_model.backend
            candidates = [(backend_name, requested_model, spec.role.value)]
        for index, (backend_name, model_name, role) in enumerate(candidates):
            backend = self._backend(backend_name)
            request = self._request(
                model_name,
                prompt,
                system_prompt,
                context,
                max_tokens,
                temperature,
                stop,
                top_p,
                top_k,
                thinking,
                role=role,
            )
            request, prompt_tokens = fit_to_context(request)
            answer_budget = request.max_tokens
            await self._ensure_backend_ready(backend_name, backend, request, role)
            endpoint = self._settings.backends.endpoint(backend_name)
            produced_text = False
            completion: StreamEvent | None = None
            answer_parts: list[str] = []
            continuation_filter = (
                _ContinuationFilter(request.context[-1].content)
                if _is_continuation_prompt(prompt)
                and request.context
                and request.context[-1].role == "assistant"
                else None
            )
            fence_parts = (
                [request.context[-1].content] if continuation_filter is not None else []
            )
            generated_tokens = 0
            stats: GenerationStats | None = None
            continuations = 0
            try:
                async with GenerationMonitor(
                    endpoint.process_names, self._settings.telemetry.sample_interval_ms
                ) as monitor:
                    while True:
                        turn_completion: StreamEvent | None = None
                        async for event in backend.stream(request):
                            text = event.text
                            if text:
                                produced_text = True
                            if continuation_filter is not None:
                                text = continuation_filter.feed(text)
                                if event.done:
                                    text += continuation_filter.finish()
                            if text:
                                answer_parts.append(text)
                                fence_parts.append(text)
                            if event.done:
                                if text:
                                    yield StreamEvent(text=text)
                                if event.stats is None:
                                    raise RuntimeError(
                                        "backend completion event did not include statistics"
                                    )
                                if event.stats.prompt_tokens is None:
                                    event.stats.prompt_tokens_estimated = prompt_tokens
                                turn_completion = event
                            else:
                                yield event.model_copy(update={"text": text})
                        if turn_completion is None:
                            raise BackendError(
                                f"{backend_name} closed the stream before signalling completion"
                            )
                        generated_tokens += turn_completion.stats.completion_tokens or 0
                        stats = _merge_generation_stats(stats, turn_completion.stats)
                        monitor.track_stats(stats)
                        answer_text = "".join(answer_parts)
                        needs_continuation = (
                            turn_completion.finish_reason == FinishReason.STOP
                            and not request.stop
                            and has_unclosed_code_fence("".join(fence_parts))
                        )
                        if not needs_continuation:
                            completion = turn_completion.model_copy(
                                update={"text": "", "stats": stats}
                            )
                            break
                        if turn_completion.stats.completion_tokens is None:
                            raise BackendError(
                                "cannot continue an incomplete answer without token counts"
                            )
                        if continuations >= _MAX_CONTINUATIONS:
                            raise BackendError(
                                "model ended with an unclosed code fence after "
                                f"{_MAX_CONTINUATIONS} automatic continuations"
                            )
                        remaining = answer_budget - generated_tokens
                        if remaining < _MIN_CONTINUATION_TOKENS:
                            raise BackendError(
                                "cannot continue an unclosed code fence with fewer than "
                                f"{_MIN_CONTINUATION_TOKENS} output tokens remaining"
                            )
                        continuations += 1
                        continuation_context = (
                            *context,
                            ChatMessage(role="user", content=prompt),
                            ChatMessage(role="assistant", content=answer_text),
                        )
                        continuation_filter = _ContinuationFilter(answer_text)
                        request = self._request(
                            model_name,
                            _CONTINUATION_PROMPT,
                            system_prompt,
                            continuation_context,
                            remaining,
                            temperature,
                            stop,
                            top_p,
                            top_k,
                            thinking,
                            role=role,
                        )
                        try:
                            request, prompt_tokens = fit_to_context(request)
                        except ContextOverflowError as exc:
                            raise BackendError(
                                "cannot continue the incomplete answer within the "
                                "model context limit"
                            ) from exc
                        await self._ensure_backend_ready(
                            backend_name,
                            backend,
                            request,
                            role,
                            confirmed_loaded=True,
                        )
            except BackendUnavailableError:
                if produced_text or index == len(candidates) - 1:
                    raise
                continue
            if completion is None or stats is None:
                raise BackendError(f"{backend_name} closed the stream before signalling completion")
            yield completion
            return
        raise BackendUnavailableError("no local inference backend is available")

    async def _ensure_backend_ready(
        self,
        backend_name: BackendName,
        backend: InferenceBackend,
        request: GenerationRequest,
        role: str,
        *,
        force_preload: bool = False,
        confirmed_loaded: bool = False,
    ) -> None:
        if not isinstance(backend, OllamaBackend):
            await self._guard.ensure_allowed(
                backend,
                request.model,
                role=role,
                confirmed_loaded=confirmed_loaded,
            )
            if force_preload:
                await backend.preload(request)
            return
        key = (backend_name, request.model)
        lock = self._ollama_load_locks.setdefault(key, asyncio.Lock())
        async with lock:
            decision = await self._guard.ensure_allowed(
                backend,
                request.model,
                role=role,
                confirmed_loaded=confirmed_loaded,
            )
            if force_preload or not decision.already_loaded:
                await backend.preload(request)

    async def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        context: Sequence[ChatMessage] = (),
        max_tokens: int | None = None,
        temperature: float | None = None,
        stop: Sequence[str] = (),
        *,
        top_p: float | None = None,
        top_k: int | None = None,
        thinking: bool | None = None,
        model: str | None = None,
    ) -> GenerationResult:
        text: list[str] = []
        finish_reason = FinishReason.STOP
        stats: GenerationStats | None = None
        async for event in self.stream(
            prompt,
            system_prompt,
            context,
            max_tokens,
            temperature,
            stop,
            top_p=top_p,
            top_k=top_k,
            thinking=thinking,
            model=model,
        ):
            text.append(event.text)
            if event.finish_reason is not None:
                finish_reason = event.finish_reason
            if event.stats is not None:
                stats = event.stats
        if stats is None:
            raise RuntimeError("generation ended without a completion event")
        return GenerationResult(text="".join(text), finish_reason=finish_reason, stats=stats)

    async def list_models(self) -> list[RemoteModel]:
        backend_name, _ = await self.select_backend()
        return await self._backends[backend_name].list_models()

    async def close(self) -> None:
        return None

    def _model_for(self, backend_name: BackendName) -> str:
        if backend_name == self._settings.resident_model.backend:
            return self._settings.resident_model.model_name
        return (
            self._settings.resident_model.fallback_model_name
            or self._settings.resident_model.model_name
        )

    def _request(
        self,
        model_name: str,
        prompt: str,
        system_prompt: str | None,
        context: Sequence[ChatMessage],
        max_tokens: int | None,
        temperature: float | None,
        stop: Sequence[str],
        top_p: float | None,
        top_k: int | None,
        thinking: bool | None,
        *,
        role: str,
    ) -> GenerationRequest:
        settings = self._settings.resident_model
        spec = self._registry.get(model_name)
        deep = role == "deep"
        default_max_tokens = (
            spec.max_tokens if spec and spec.max_tokens is not None else settings.max_tokens
        )
        default_temperature = (
            spec.temperature if spec and spec.temperature is not None else settings.temperature
        )
        default_top_p = spec.top_p if spec and spec.top_p is not None else settings.top_p
        default_top_k = spec.top_k if spec and spec.top_k is not None else settings.top_k
        default_thinking = spec.thinking if spec else None
        if default_thinking is None:
            default_thinking = settings.thinking
        context_tokens = settings.context_tokens
        if spec and not same_model_name(model_name, self.configured_model):
            context_tokens = spec.context_tokens
        return GenerationRequest(
            model=model_name,
            prompt=prompt,
            system_prompt=settings.system_prompt if system_prompt is None else system_prompt,
            context=tuple(context),
            max_tokens=default_max_tokens if max_tokens is None else max_tokens,
            temperature=default_temperature if temperature is None else temperature,
            top_p=default_top_p if top_p is None else top_p,
            top_k=default_top_k if top_k is None else top_k,
            stop=tuple(stop),
            context_tokens=context_tokens,
            num_gpu=self._settings.deep_model.num_gpu if deep else settings.num_gpu,
            num_thread=self._settings.hardware.cpu_threads,
            keep_alive=(
                f"{self._settings.deep_model.idle_unload_seconds}s" if deep else settings.keep_alive
            ),
            thinking=default_thinking if thinking is None else thinking,
        )
