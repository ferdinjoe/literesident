# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""Resident model orchestration, backend fallback, and generation telemetry."""

import asyncio
import re
from collections.abc import AsyncIterator, Sequence
from contextlib import nullcontext
from typing import Any

import psutil
from pydantic import BaseModel

from literesident.config import (
    BYTES_PER_GB,
    BackendName,
    Settings,
    external_engine_key,
    is_external_backend,
    is_provider_backend,
)
from literesident.models.anthropic import AnthropicBackend
from literesident.models.base import (
    BackendError,
    BackendHTTPError,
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
from literesident.models.cloud import REF_PREFIX, parse_cloud_ref
from literesident.models.context import (
    ContextOverflowError,
    estimate_tokens,
    fit_to_context,
    parse_backend_overflow,
    refit_for_backend_overflow,
)
from literesident.models.external_engine import ExternalEngineBackend
from literesident.models.gemini import GeminiBackend
from literesident.models.guard import ModelMemoryGuard
from literesident.models.ollama import OllamaBackend
from literesident.models.openai_compat import OpenAiCompatBackend
from literesident.models.registry import ModelRegistry, ModelRole, same_model_name
from literesident.models.sharded_llama_cpp import ShardedLlamaCppBackend
from literesident.telemetry.monitor import GenerationMonitor


class ResidentHealth(BaseModel):
    status: str
    active_backend: str | None
    configured_model: str
    available_ram_gb: float
    model_budget_gb: float
    backends: dict[str, BackendStatus]


def build_backend(name: BackendName, settings: Settings) -> InferenceBackend:
    """Construct the backend a name selects: a local runtime or a cloud provider."""
    key = external_engine_key(name)
    if key is not None:
        config = settings.backends.external.get(key)
        if config is None or not config.enabled:
            raise BackendError(
                f"external engine {key!r} is not enabled under backends.external in "
                "config/settings.yaml"
            )
        return ExternalEngineBackend(key, config)
    if name == "ollama":
        return OllamaBackend(settings.backends.endpoint(name))
    if name == "llama_cpp_sharded":
        return ShardedLlamaCppBackend(settings)
    provider = settings.providers.get(name)
    if provider is None:
        return OpenAiCompatBackend(settings.backends.endpoint(name), name=name)
    api_key = settings.provider_api_key(name)
    if provider.kind == "anthropic":
        return AnthropicBackend(provider, name=name, api_key=api_key)
    if provider.kind == "gemini":
        return GeminiBackend(provider, name=name, api_key=api_key)
    return OpenAiCompatBackend(
        provider,
        name=name,
        api_key=api_key,
        runs_remotely=True,
        extra_headers=provider.extra_headers,
    )


_MAX_CONTINUATIONS = 2
_MIN_CONTINUATION_TOKENS = 16

#: A backend is asked for ``max_tokens`` but cannot be required to honour it, so the answer a
#: stream produces is capped in characters. 16 characters per requested token is generous even
#: for scripts the estimator charges two tokens per character.
_STREAM_CEILING_CHARS_PER_TOKEN = 16
_MIN_STREAM_CEILING_CHARS = 4096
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


#: gpt-oss writes its reasoning into a ChatML channel, and the pinned llama.cpp build leaves the
#: channel-transition tokens in ``delta.content`` rather than a reasoning field even with
#: ``--reasoning off``, so a reply arrives as ``...analysis...<|end|><|start|>assistant
#: <|channel|>final<|message|>...answer``.  The pieces reach us in separate stream fragments,
#: sometimes with the newline the template emits between them, so the whitespace inside a
#: transition is tolerated here.
_CHATML_TRANSITION = re.compile(
    r"<\|start\|>\s*[A-Za-z]*\s*<\|channel\|>\s*[A-Za-z]*\s*<\|message\|>"
)
_CHATML_TOKEN = re.compile(
    r"<\|start\|>\s*(?:assistant|system|user)?"
    r"|<\|channel\|>\s*(?:analysis|final|commentary)?"
    r"|<\|message\|>"
    r"|<\|end\|>"
)
#: A tail made only of marker characters may still grow into a marker, so it is held back
#: instead of being emitted as prose.  Anything else cannot continue a marker.
_CHATML_TAIL = re.compile(r"<[|A-Za-z>\s]{0,80}$")


class _ChatMLScrubber:
    """Removes ChatML channel markup from a stream without holding back ordinary prose."""

    def __init__(self) -> None:
        self._pending = ""

    def feed(self, text: str) -> str:
        self._pending += text
        held = _CHATML_TAIL.search(self._pending)
        cut = len(self._pending) - (len(held.group(0)) if held else 0)
        emitted, self._pending = self._pending[:cut], self._pending[cut:]
        return self._clean(emitted)

    def finish(self) -> str:
        emitted, self._pending = self._pending, ""
        return self._clean(emitted)

    @staticmethod
    def _clean(text: str) -> str:
        return _CHATML_TOKEN.sub("\n", _CHATML_TRANSITION.sub("\n", text))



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
    weighted_prompt_rates = [
        (stats.prompt_tokens_per_second, stats.prompt_tokens)
        for stats in (total, new)
        if stats.prompt_tokens_per_second is not None and stats.prompt_tokens
    ]
    prompt_rate = (
        sum(rate * tokens for rate, tokens in weighted_prompt_rates)
        / sum(tokens for _, tokens in weighted_prompt_rates)
        if weighted_prompt_rates
        else total.prompt_tokens_per_second or new.prompt_tokens_per_second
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
            "prompt_tokens_per_second": prompt_rate,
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
        # Provider backends live apart from the local ones: select_backend() and health()
        # iterate _backends, and a cloud endpoint that answers a ping must never be chosen
        # as the resident runtime.
        self._provider_backends: dict[BackendName, InferenceBackend] = {}
        # An external engine holds local RAM and answers to no fallback, so it is neither of the
        # two caches above: select_backend() must never choose it as the resident runtime, and the
        # guard must not treat it as a provider that reserves nothing.
        self._external_backends: dict[BackendName, InferenceBackend] = {}
        self._ollama_admission_locks: dict[BackendName, asyncio.Lock] = {}
        self._managed_generation_locks: dict[BackendName, asyncio.Lock] = {}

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
            or self._target(model_name) is not None
        )

    def _target(self, model_name: str) -> tuple[BackendName, str, str] | None:
        """Resolve a ``@provider:model`` reference to a (backend, model, role) candidate."""
        reference = parse_cloud_ref(model_name, self._settings.providers)
        if reference is None:
            return None
        provider, provider_model = reference
        return provider, provider_model, ModelRole.GENERAL.value

    def _require_model(self, requested_model: str) -> None:
        if self.supports_model(requested_model):
            return
        if requested_model.strip().startswith(REF_PREFIX):
            raise ValueError(
                f"{requested_model!r} names a provider that config/settings.yaml does not "
                "define; pick a model from the cloud list in the chat UI"
            )
        raise ValueError(f"model {requested_model!r} is not present in the model registry")

    def _backend(self, name: BackendName) -> InferenceBackend:
        if name in self._backends:
            return self._backends[name]
        if name in self._provider_backends:
            return self._provider_backends[name]
        if is_external_backend(name):
            cached = self._external_backends.get(name)
            if cached is None:
                cached = build_backend(name, self._settings)
                self._external_backends[name] = cached
            return cached
        backend = build_backend(name, self._settings)
        if is_provider_backend(name):
            self._provider_backends[name] = backend
        else:
            self._backends[name] = backend
        return backend

    def invalidate_provider(self, name: str) -> None:
        """Drop a cached provider client so a reconnected vendor's new key or endpoint is used."""
        self._provider_backends.pop(name, None)

    async def unload_models(self, model_name: str | None = None) -> list[str]:
        backend_name, _ = await self.select_backend()
        backend = self._backend(backend_name)
        lock = (
            self._managed_generation_locks.setdefault(backend_name, asyncio.Lock())
            if backend_name == "llama_cpp_sharded"
            else None
        )
        async with lock or nullcontext():
            if isinstance(backend, ShardedLlamaCppBackend):
                active_model = backend.active_model_name
                targets = [
                    active_model
                ] if active_model and (
                    model_name is None or same_model_name(active_model, model_name)
                ) else []
                for target in targets:
                    await backend.unload_model(target)
                return targets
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

    async def shard_status(self) -> dict[str, Any]:
        backend_name, _ = await self.select_backend()
        backend = self._backend(backend_name)
        if isinstance(backend, ShardedLlamaCppBackend):
            return await backend.shard_status()
        return {"runtime_attached": False, "active_model": None}

    async def restore_native_runtime(self) -> dict[str, Any] | None:
        """Reattach to a native server that survived a previous app process."""
        backend = self._backend(self._settings.resident_model.backend)
        if isinstance(backend, ShardedLlamaCppBackend):
            return await backend.restore()
        return None

    async def preload(self, model_name: str | None = None) -> dict[str, Any]:
        requested_model = model_name or self.configured_model
        self._require_model(requested_model)
        if same_model_name(requested_model, self.configured_model):
            backend_name, selected_model = await self.select_backend()
            role = "resident"
        else:
            target = self._target(requested_model)
            spec = None if target is not None else self._registry.get(requested_model)
            if target is None and spec is None:
                raise ValueError(f"model {requested_model!r} is not present in the model registry")
            if target is not None:
                backend_name, selected_model, role = target
            else:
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
        lock = (
            self._managed_generation_locks.setdefault(backend_name, asyncio.Lock())
            if backend_name == "llama_cpp_sharded"
            else None
        )
        async with lock or nullcontext():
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
        seed: int | None = None,
    ) -> AsyncIterator[StreamEvent]:
        requested_model = model or self.configured_model
        target = self._target(requested_model)
        spec = None if target is not None else self._registry.get(requested_model)
        if target is not None:
            backend_name = target[0]
        elif spec is not None and not same_model_name(requested_model, self.configured_model):
            backend_name = spec.backend or self._settings.resident_model.backend
        else:
            backend_name = self._settings.resident_model.backend
        lock = (
            self._managed_generation_locks.setdefault(backend_name, asyncio.Lock())
            if backend_name == "llama_cpp_sharded"
            else None
        )
        async with lock or nullcontext():
            async for event in self._stream(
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
                seed=seed,
            ):
                yield event

    async def _stream(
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
        seed: int | None = None,
    ) -> AsyncIterator[StreamEvent]:
        if not prompt.strip():
            raise ValueError("prompt must not be empty")
        requested_model = model or self.configured_model
        self._require_model(requested_model)
        target = self._target(requested_model)
        if target is not None:
            # A cloud reference has one route: the provider that names it. Falling back to a
            # local model here would answer the user with a model they did not pick.
            candidates = [target]
        elif same_model_name(requested_model, self.configured_model):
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
                seed=seed,
            )
            request, prompt_tokens = fit_to_context(request)
            answer_budget = request.max_tokens
            await self._ensure_backend_ready(backend_name, backend, request, role)
            endpoint = self._settings.endpoint(backend_name)
            produced_text = False
            completion: StreamEvent | None = None
            answer_parts: list[str] = []
            selected_spec = self._registry.get(model_name)
            scrubber = (
                _ChatMLScrubber()
                if selected_spec is not None and selected_spec.scrub_chatml_markers
                else None
            )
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
            output_ceiling = max(
                _MIN_STREAM_CEILING_CHARS,
                (answer_budget or 0) * _STREAM_CEILING_CHARS_PER_TOKEN,
            )
            emitted_chars = 0
            ceiling_hit = False
            stats: GenerationStats | None = None
            continuations = 0
            overflow_retries = 0
            try:
                async with GenerationMonitor(
                    endpoint.process_names, self._settings.telemetry.sample_interval_ms
                ) as monitor:
                    while True:
                        turn_completion: StreamEvent | None = None
                        turn_stream = backend.stream(request)
                        try:
                            async for event in turn_stream:
                                text = event.text
                                if text:
                                    produced_text = True
                                if scrubber is not None:
                                    text = scrubber.feed(text)
                                    if event.done:
                                        text += scrubber.finish()
                                if continuation_filter is not None:
                                    text = continuation_filter.feed(text)
                                    if event.done:
                                        text += continuation_filter.finish()
                                if text:
                                    answer_parts.append(text)
                                    fence_parts.append(text)
                                emitted_chars += len(text) + len(event.reasoning_text)
                                if event.done:
                                    if text:
                                        yield StreamEvent(text=text)
                                    if event.reasoning_text:
                                        yield StreamEvent(reasoning_text=event.reasoning_text)
                                    if event.stats is None:
                                        raise RuntimeError(
                                            "backend completion event did not include statistics"
                                        )
                                    if event.stats.prompt_tokens is None:
                                        event.stats.prompt_tokens_estimated = prompt_tokens
                                    turn_completion = event
                                else:
                                    yield event.model_copy(update={"text": text})
                                    if emitted_chars >= output_ceiling:
                                        ceiling_hit = True
                                        break
                        except BackendHTTPError as exc:
                            overflow = parse_backend_overflow(exc.detail)
                            if overflow is None:
                                raise
                            if not produced_text and overflow_retries < 1:
                                overflow_retries += 1
                                request, prompt_tokens = refit_for_backend_overflow(
                                    request, overflow
                                )
                                answer_budget = request.max_tokens
                                output_ceiling = max(
                                    _MIN_STREAM_CEILING_CHARS,
                                    (answer_budget or 0) * _STREAM_CEILING_CHARS_PER_TOKEN,
                                )
                                continue
                            raise ContextOverflowError(
                                f"the backend needs {overflow.prompt_tokens} tokens of its "
                                f"{overflow.context_tokens}-token context for this request, "
                                "leaving no room to answer; shorten the conversation, detach "
                                "the knowledge base, or lower the answer length"
                            ) from exc
                        finally:
                            await turn_stream.aclose()
                        if ceiling_hit:
                            answer_text = "".join(answer_parts)
                            if stats is None:
                                stats = GenerationStats(
                                    model=model_name,
                                    backend=backend_name,
                                    completion_tokens=estimate_tokens(answer_text),
                                    prompt_tokens_estimated=prompt_tokens,
                                    token_counts="estimated",
                                )
                            monitor.track_stats(stats)
                            completion = StreamEvent(
                                done=True, finish_reason=FinishReason.LENGTH, stats=stats
                            )
                            break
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
                                update={"text": "", "reasoning_text": "", "stats": stats}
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
                            seed=seed,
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
            if isinstance(backend, ShardedLlamaCppBackend):
                await backend.restore()
            await self._guard.ensure_allowed(
                backend,
                request.model,
                role=role,
                confirmed_loaded=confirmed_loaded,
            )
            if force_preload:
                if getattr(backend, "runs_remotely", False):
                    raise BackendError(
                        f"{backend_name} is a cloud provider: its weights never load locally, "
                        "so there is nothing to preload"
                    )
                await backend.preload(request)
            return
        lock = self._ollama_admission_locks.setdefault(backend_name, asyncio.Lock())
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
        seed: int | None = None,
    ) -> GenerationResult:
        text: list[str] = []
        reasoning: list[str] = []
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
            seed=seed,
        ):
            text.append(event.text)
            reasoning.append(event.reasoning_text)
            if event.finish_reason is not None:
                finish_reason = event.finish_reason
            if event.stats is not None:
                stats = event.stats
        if stats is None:
            raise RuntimeError("generation ended without a completion event")
        return GenerationResult(
            text="".join(text),
            reasoning_text="".join(reasoning),
            finish_reason=finish_reason,
            stats=stats,
        )

    async def list_models(self) -> list[RemoteModel]:
        backend_name, _ = await self.select_backend()
        return await self._backends[backend_name].list_models()

    async def provider_models(self, provider: str) -> list[RemoteModel]:
        """What a provider's key can reach right now, straight from that provider."""
        if self._settings.providers.get(provider) is None:
            raise ValueError(f"{provider!r} is not a configured provider")
        return await self._backend(provider).list_models()

    async def close(self) -> None:
        for backend in (
            *self._backends.values(),
            *self._provider_backends.values(),
            *self._external_backends.values(),
        ):
            close = getattr(backend, "close", None)
            if close is not None:
                await close()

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
        seed: int | None = None,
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
        # A locked profile ignores the caller: its template opens a reasoning block that no
        # request flag can close, so honouring thinking=false would only yield a stub answer.
        if thinking is None or (spec is not None and spec.thinking_locked):
            thinking = default_thinking
        if spec is not None and spec.thinking_locked and max_tokens is not None:
            # That block is billed against the same budget, and it goes first: a request capped
            # below the profile's own budget can end with a full chain of thought and an empty
            # answer. For a locked profile the profile budget is a floor, not a default.
            max_tokens = max(max_tokens, default_max_tokens)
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
            num_thread=(
                spec.cpu_threads
                if spec is not None and spec.cpu_threads is not None
                else self._settings.hardware.cpu_threads
            ),
            batch_size=spec.batch_size if spec is not None else None,
            ubatch_size=spec.ubatch_size if spec is not None else None,
            batch_threads=spec.batch_threads if spec is not None else None,
            flash_attn=spec.flash_attn if spec is not None else None,
            keep_alive=(
                f"{self._settings.deep_model.idle_unload_seconds}s" if deep else settings.keep_alive
            ),
            thinking=default_thinking if thinking is None else thinking,
            seed=seed,
        )
