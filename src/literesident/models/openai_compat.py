# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""Backend for any OpenAI-compatible ``/v1`` server, in practice llama.cpp's llama-server.

Uses ``POST /chat/completions`` with ``stream: true`` and ``stream_options.include_usage``.
Events arrive as server-sent events. When the server honours the usage option, the usage
object comes in a chunk with an empty ``choices`` list after the chunk that carries
``finish_reason``; the completion event is held back until then.

Answer text is ``delta.content``; a server that thinks first streams that phase in the
non-standard ``delta.reasoning_content`` (llama.cpp) or ``delta.reasoning`` field, and it is
forwarded as ``StreamEvent.reasoning_text`` rather than merged into the answer.  Callers that
want no thinking phase switch it off through ``no_thinking_extra``, but a model whose template
always opens a think block cannot be silenced that way and only yields an empty answer if the
reasoning channel is dropped.
"""

import json
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

from literesident.config import OpenAiCompatEndpointSettings
from literesident.models.base import (
    BackendError,
    BackendHTTPError,
    BackendStatus,
    BackendUnavailableError,
    FinishReason,
    GenerationRequest,
    LoadedModel,
    ProviderHTTPError,
    RemoteModel,
    StreamEvent,
    measure_stream,
)
from literesident.models.http_utils import (
    bounded_get,
    client_timeout,
    describe_http_failure,
    describe_provider_failure,
    open_client,
    read_error_excerpt,
)


def _optional_int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _chat_payload(
    request: GenerationRequest,
    endpoint: OpenAiCompatEndpointSettings,
    *,
    include_top_k: bool = True,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": request.model,
        "messages": [message.model_dump() for message in request.messages()],
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": request.max_tokens,
    }
    optional: dict[str, Any] = {
        "temperature": request.temperature,
        "top_p": request.top_p,
        "top_k": request.top_k if include_top_k else None,
        "stop": list(request.stop) or None,
        "seed": request.seed,
    }
    body.update({key: value for key, value in optional.items() if value is not None})
    body.update(endpoint.request_extra)
    if not request.thinking:
        body.update(endpoint.no_thinking_extra)
    return body


class _SseStreamParser:
    """Consumes ``text/event-stream`` lines from ``/chat/completions``."""

    def __init__(self, server_url: str) -> None:
        self._server_url = server_url
        self.chunks = 0
        self.reasoning_chunks = 0
        self.prompt_tokens: int | None = None
        self.completion_tokens: int | None = None
        self.backend_tokens_per_second: float | None = None
        self.prompt_tokens_per_second: float | None = None
        self.finish_reason: FinishReason | None = None
        self.done_emitted = False
        self._usage_seen = False

    def feed(self, line: str) -> StreamEvent | None:
        if not line or line.startswith(":"):
            return None
        field, _, value = line.partition(":")
        if field != "data":
            return None
        data = value.strip()
        if data == "[DONE]":
            return self._completion_event()
        try:
            chunk = json.loads(data)
        except ValueError as exc:
            raise BackendError(f"the server sent a line that is not JSON: {data[:200]!r}") from exc
        if not isinstance(chunk, dict):
            raise BackendError(f"the server sent an unexpected event: {data[:200]!r}")
        if chunk.get("error"):
            raise BackendError(f"{self._server_url} reported an error: {chunk['error']}")

        self._absorb_usage(chunk.get("usage"), chunk.get("timings"))
        text = ""
        reasoning = ""
        choices = chunk.get("choices") or []
        if choices:
            choice = choices[0] or {}
            delta = choice.get("delta") or {}
            text = delta.get("content") or ""
            reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
            if choice.get("finish_reason"):
                reason = str(choice["finish_reason"])
                self.finish_reason = (
                    FinishReason.LENGTH if reason == "length" else FinishReason.STOP
                )
        if text:
            self.chunks += 1
        if reasoning:
            self.reasoning_chunks += 1
        if self.finish_reason is not None and self._usage_seen:
            return self._completion_event(text, reasoning)
        if not text and not reasoning:
            return None
        return StreamEvent(text=text, reasoning_text=reasoning)

    def flush(self) -> StreamEvent | None:
        """Call once the stream has ended: emits a completion still waiting for usage."""
        return self._completion_event()

    def _absorb_usage(self, usage: Any, timings: Any) -> None:
        if isinstance(usage, dict):
            self.prompt_tokens = _optional_int(usage.get("prompt_tokens"))
            self.completion_tokens = _optional_int(usage.get("completion_tokens"))
            self._usage_seen = True
        # llama-server and Ollama both attach a non-standard `timings` object.
        if isinstance(timings, dict):
            predicted = timings.get("predicted_per_second")
            if isinstance(predicted, (int, float)) and predicted > 0:
                self.backend_tokens_per_second = float(predicted)
            prompt = timings.get("prompt_per_second")
            if isinstance(prompt, (int, float)) and prompt > 0:
                self.prompt_tokens_per_second = float(prompt)

    def _completion_event(self, text: str = "", reasoning: str = "") -> StreamEvent | None:
        if self.finish_reason is None or self.done_emitted:
            if not text and not reasoning:
                return None
            return StreamEvent(text=text, reasoning_text=reasoning)
        self.done_emitted = True
        return StreamEvent(
            text=text, reasoning_text=reasoning, done=True, finish_reason=self.finish_reason
        )


class OpenAiCompatBackend:
    """`name` defaults to the settings key so logs match the configuration.

    A cloud provider uses the same adapter with ``api_key`` and ``runs_remotely=True``: the
    OpenAI wire format is what most vendors publish. Remote mode changes only the local
    behaviour - the key goes in a header, readiness is key presence rather than a network
    probe, and error statuses are explained in terms of the key or the quota.
    """

    runs_remotely = False

    def __init__(
        self,
        endpoint: OpenAiCompatEndpointSettings,
        *,
        name: str = "llama_cpp",
        transport: httpx.AsyncBaseTransport | None = None,
        api_key: str | None = None,
        extra_headers: dict[str, str] | None = None,
        runs_remotely: bool = False,
        include_top_k: bool | None = None,
        display_name: str | None = None,
        api_key_env: str | None = None,
    ) -> None:
        self.name = name
        self._endpoint = endpoint
        self._transport = transport
        self._api_key = api_key or None
        self._extra_headers = dict(extra_headers or {})
        self.runs_remotely = runs_remotely
        # A provider endpoint states which optional parameters it accepts.
        self._include_top_k = (
            getattr(endpoint, "supports_top_k", True) if include_top_k is None else include_top_k
        )
        self._display_name = display_name or getattr(endpoint, "display_name", None) or name
        self._api_key_env = (
            api_key_env or getattr(endpoint, "api_key_env", None) or "the provider API key"
        )

    @property
    def base_url(self) -> str:
        return self._endpoint.base_url

    @property
    def api_key_configured(self) -> bool:
        return bool(self._api_key)

    def _headers(self) -> dict[str, str]:
        headers = dict(self._extra_headers)
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def _require_key(self) -> None:
        if not self._api_key:
            raise BackendUnavailableError(
                f"{self._display_name} needs an API key: set {self._api_key_env} in .env, or "
                "pick a local model"
            )

    def _http_error(self, status_code: int, detail: str) -> BackendHTTPError:
        if not self.runs_remotely:
            return BackendHTTPError(status_code, detail)
        return ProviderHTTPError(
            status_code,
            detail,
            advice=describe_provider_failure(
                status_code,
                display_name=self._display_name,
                api_key_env=self._api_key_env,
                detail=detail,
            ),
        )

    async def stream(self, request: GenerationRequest) -> AsyncIterator[StreamEvent]:
        if self.runs_remotely:
            self._require_key()
        parsed = _SseStreamParser(self._endpoint.base_url)
        started = time.perf_counter()
        first_token_at: float | None = None
        read_timeout = self._endpoint.first_token_timeout_seconds
        try:
            async with open_client(
                self._endpoint,
                read_timeout=read_timeout,
                transport=self._transport,
                headers=self._headers(),
            ) as client:
                async with client.stream(
                    "POST",
                    "/chat/completions",
                    json=_chat_payload(request, self._endpoint, include_top_k=self._include_top_k),
                ) as response:
                    if response.status_code >= 400:
                        body = await read_error_excerpt(response)
                        raise self._http_error(response.status_code, body.strip()[:400])
                    async for line in response.aiter_lines():
                        event = parsed.feed(line)
                        if event is None:
                            continue
                        read_timeout = self._endpoint.timeout_seconds
                        client.timeout = client_timeout(read_timeout)
                        if event.text and first_token_at is None:
                            first_token_at = time.perf_counter()
                        if event.done:
                            event.stats = measure_stream(
                                request.model,
                                self.name,
                                prompt_tokens=parsed.prompt_tokens,
                                completion_tokens=parsed.completion_tokens,
                                fallback_completion_tokens=parsed.chunks + parsed.reasoning_chunks,
                                backend_tokens_per_second=parsed.backend_tokens_per_second,
                                prompt_tokens_per_second=parsed.prompt_tokens_per_second,
                                started=started,
                                first_token_at=first_token_at,
                            )
                        yield event
        except httpx.HTTPError as exc:
            raise describe_http_failure(
                exc,
                url=self._endpoint.base_url,
                read_timeout=read_timeout,
            ) from exc

        tail = parsed.flush()
        if tail is not None:
            tail.stats = measure_stream(
                request.model,
                self.name,
                prompt_tokens=parsed.prompt_tokens,
                completion_tokens=parsed.completion_tokens,
                fallback_completion_tokens=parsed.chunks + parsed.reasoning_chunks,
                backend_tokens_per_second=parsed.backend_tokens_per_second,
                prompt_tokens_per_second=parsed.prompt_tokens_per_second,
                started=started,
                first_token_at=first_token_at,
            )
            yield tail
        elif not parsed.done_emitted:
            raise BackendError(
                f"{self._endpoint.base_url} closed the stream before signalling completion"
            )

    async def ping(self) -> BackendStatus:
        if self.runs_remotely:
            # Readiness is the key, not a network round trip: health() runs on every UI poll.
            if not self._api_key:
                return BackendStatus(
                    reachable=False,
                    error=f"{self._display_name} has no API key; set {self._api_key_env} in .env",
                )
            return BackendStatus(reachable=True, version="api key configured")
        try:
            response = await self._get("/models")
        except BackendError as exc:
            return BackendStatus(reachable=False, error=str(exc))
        if response.status_code != 200:
            return BackendStatus(
                reachable=False, error=f"GET /models returned HTTP {response.status_code}"
            )
        return BackendStatus(reachable=True)

    async def list_models(self) -> list[RemoteModel]:
        if self.runs_remotely:
            self._require_key()
        response = await self._get("/models")
        if response.status_code != 200:
            raise self._http_error(response.status_code, response.text)
        models: list[RemoteModel] = []
        for item in response.json().get("data", []):
            models.append(RemoteModel(name=str(item.get("id") or "")))
        return models

    async def loaded_models(self) -> list[LoadedModel] | None:
        # The OpenAI format has no way to ask what the server holds in memory.
        return None

    async def preload(self, request: GenerationRequest) -> None:
        raise BackendError("the OpenAI-compatible backend does not expose model preloading")

    async def unload_model(self, model_name: str) -> None:
        raise BackendError("the OpenAI-compatible backend does not expose model unloading")

    async def _get(self, path: str) -> httpx.Response:
        try:
            async with open_client(
                self._endpoint, transport=self._transport, headers=self._headers()
            ) as client:
                return await bounded_get(client, path)
        except httpx.HTTPError as exc:
            raise describe_http_failure(
                exc,
                url=self._endpoint.base_url,
                read_timeout=self._endpoint.timeout_seconds,
            ) from exc
